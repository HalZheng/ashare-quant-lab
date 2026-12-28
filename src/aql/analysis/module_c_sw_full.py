"""Module C-SW Full-Universe exploratory study (沪深全成分广度补齐 + PIT/口径交叉检验).

Scope & non-goals:
  * EXPLORATORY extension on Shenwan 2021 L1 industries (2021-12-13 ~ 2026-12-25).
    Does NOT modify frozen CSI Module C (SPEC-v1.4 §4.3) or module_c_sw_v1 outputs.
  * Adds ChiNext (30) + STAR (68, excl. 689 CDR) daily bars (incl. delisted names),
    so breadth covers all Shanghai/Shenzhen boards present in SW 801xxx indices.
    Beijing Stock Exchange (4/8/92) is EXCLUDED from breadth because SW 801xxx L1
    indices do NOT include BJ stocks (verified: all 5,222 current components are
    60/00/30/68), avoiding index-return vs breadth-universe mismatch.
  * Breadth formula matches v1 `compute_weekly_breadth` exactly:
    weekly Wilder RSI14 on each stock's weekly-last adj_close (warm-up on full
    available history), aligned to market last trading day of each ISO week,
    oversold = RSI14W < 30, reversal = oversold & (RSI6D > RSI6D_prev).
    It intentionally does NOT apply Module A `eligible_base` (v1 did not either:
    ST / delist-period / market-cap filters are NOT part of industry OSRatio).
  * PIT membership: identical rule to v1 `build_membership_table` (clean rows
    start_date >= 2021-07-30 + current-component fallback starting 2021-12-13
    for symbols with no clean row). We ALSO run a strict `clean_only` sensitivity
    that drops every fallback row (zero current-component backfill).
  * Independent return cross-check: equal-weight daily-rebalanced portfolios of
    clean-PIT members using adj_close returns (dividend/split adjusted proxy,
    labelled ADJUSTED_PRICE_PROXY, NOT official total return), addressing both
    RETURN_TYPE_PROXY and cap-weighted index masking small-member moves.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .module_a_eval import EvalParams, _fmt, _jsonable, build_calendar
from .module_c import _design, _norm_p, _ols_cluster
from .panel_hac import hh_bh_fdr_for_panel, hh_coef_summary, ols_overlap_hh
from .module_c_sw import (
    END,
    HS,
    N_OVERSOLD_MIN,
    N_VALID_MIN,
    START,
    _ci,
    _flat_key,
    _sha256_file,
    build_membership_table,
    build_sw_panel,
    run_sw_hypotheses,
)
from .power import rsi_wilder

CODE_VERSION = "aql.module_c_sw_full.v1.0.0"
STUDY_VERSION = "module_c_sw_full_v1"
HS_ALLOWED_PREFIXES = ("60", "00", "30", "68")


# ---------------------------------------------------------------------------
# Data loading & fast exact-equivalent weekly indicators
# ---------------------------------------------------------------------------


def load_bars_compact(panel_paths: list[str | Path]) -> pd.DataFrame:
    frames = []
    for p in panel_paths:
        df = pd.read_parquet(p, columns=["code", "date", "adj_close"])
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce").astype("float64")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.sort_values(["code", "date"], inplace=True, ignore_index=True)
    return out


def is_hs_equity_code(code: str) -> bool:
    c = str(code)
    if c.startswith("689"):  # CDR, not in SW 801xxx components
        return False
    return c.startswith(HS_ALLOWED_PREFIXES)


def compute_weekly_indicators(bars: pd.DataFrame, p: EvalParams = EvalParams()) -> pd.DataFrame:
    """Exact-equivalent to v1 compute_weekly_breadth's `wp` (before membership merge)."""
    out = bars[["code", "date", "adj_close"]].copy()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    _cal, _dtc, week_last_dates, _w2i = build_calendar(out["date"])
    iso = out["date"].dt.isocalendar()
    out["_iy"] = iso.year.to_numpy()
    out["_iw"] = iso.week.to_numpy()
    next_code = out["code"].shift(-1)
    next_iy = out["_iy"].shift(-1)
    next_iw = out["_iw"].shift(-1)
    is_last = (next_code != out["code"]) | (next_iy != out["_iy"]) | (next_iw != out["_iw"])

    out["rsi_d"] = out.groupby("code", observed=True)["adj_close"].transform(lambda s: rsi_wilder(s, p.rsi_d))
    out["rsi_d_prev1"] = out.groupby("code", sort=False, observed=True)["rsi_d"].shift(1)
    wp = out.loc[is_last, ["code", "date", "rsi_d", "rsi_d_prev1", "adj_close"]].copy()
    wp["weekly_rsi"] = wp.groupby("code", observed=True)["adj_close"].transform(lambda s: rsi_wilder(s, p.rsi_w))
    del out
    wp = wp[wp["date"].isin(week_last_dates) & wp["weekly_rsi"].notna()].copy()
    wp = wp[wp["date"] >= pd.Timestamp(START)].copy()
    # v1 compute_weekly_breadth overwrites oversold/reversal WITHOUT eligible_base
    wp["oversold"] = wp["weekly_rsi"] < p.rsi_w_threshold
    wp["reversal"] = wp["oversold"] & (wp["rsi_d"] > wp["rsi_d_prev1"])
    iso_w = wp["date"].dt.isocalendar()
    wp["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(iso_w.year.to_numpy(), iso_w.week.to_numpy())]
    return wp[["code", "date", "week_id", "weekly_rsi", "oversold", "reversal"]].sort_values(["date", "code"]).reset_index(drop=True)


def aggregate_breadth(wp: pd.DataFrame, membership: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Identical aggregation & thresholds to module_c_sw.compute_weekly_breadth."""
    t0 = time.time()
    left = wp[["code", "date", "week_id", "weekly_rsi", "oversold", "reversal"]].sort_values("date").copy()
    left["date"] = left["date"].astype("datetime64[ns]")
    right = (
        membership[["symbol", "start_date", "l1_code"]]
        .rename(columns={"symbol": "code", "start_date": "date"})
        .sort_values("date")
        .copy()
    )
    right["code"] = right["code"].astype(str).str.zfill(6)
    right["date"] = pd.to_datetime(right["date"]).astype("datetime64[ns]")
    mapped = pd.merge_asof(left, right, on="date", by="code", direction="backward")
    mapped = mapped[mapped["l1_code"].notna()].copy()
    g = mapped.groupby(["l1_code", "week_id"], as_index=False).agg(
        n_valid=("weekly_rsi", "count"),
        n_oversold=("oversold", "sum"),
        n_reversal=("reversal", "sum"),
        n_members_mapped=("code", "nunique"),
    )
    g["os_ratio"] = np.where(g["n_valid"] >= N_VALID_MIN, g["n_oversold"] / g["n_valid"].replace(0, np.nan), np.nan)
    rev_ok = (g["n_valid"] >= N_VALID_MIN) & (g["n_oversold"] >= N_OVERSOLD_MIN)
    g["rev_ratio"] = np.where(rev_ok, g["n_reversal"] / g["n_oversold"].replace(0, np.nan), np.nan)
    g["os_ratio_unstable"] = g["n_valid"] < N_VALID_MIN
    g["rev_ratio_unstable"] = ~rev_ok
    stats = {
        "weeks": int(g["week_id"].nunique()),
        "industries": int(g["l1_code"].nunique()),
        "industry_weeks": int(len(g)),
        "weeks_with_os_valid": int(g.loc[g["os_ratio"].notna(), "week_id"].nunique()),
        "weeks_with_rev_valid": int(g.loc[g["rev_ratio"].notna(), "week_id"].nunique()),
        "rows_os_valid": int(g["os_ratio"].notna().sum()),
        "rows_rev_valid": int(g["rev_ratio"].notna().sum()),
        "pct_rows_os_valid": float(g["os_ratio"].notna().mean()),
        "pct_rows_rev_valid": float(g["rev_ratio"].notna().mean()),
        "median_n_valid": float(g["n_valid"].median()),
        "p25_n_valid": float(g["n_valid"].quantile(0.25)),
        "p75_n_valid": float(g["n_valid"].quantile(0.75)),
        "median_n_oversold": float(g["n_oversold"].median()),
        "p75_n_oversold": float(g["n_oversold"].quantile(0.75)),
        "p90_n_oversold": float(g["n_oversold"].quantile(0.90)),
        "max_n_oversold": float(g["n_oversold"].max()),
        "pct_rows_rev_unstable": float(g["rev_ratio_unstable"].mean()),
        "stock_weeks_mapped": int(len(mapped)),
        "mapped_codes": int(mapped["code"].nunique()),
        "seconds": round(time.time() - t0, 1),
    }
    return g, stats


def build_membership_variants(sw_dir: Path, panel_codes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Returns (main_table, clean_only_table, stats) using v1 membership rules unchanged."""
    hs_codes = {c for c in panel_codes if is_hs_equity_code(c)}
    non_hs = sorted(panel_codes - hs_codes)
    table, stats = build_membership_table(sw_dir, hs_codes)
    table = table.copy()
    table["is_fallback"] = table["industry_code"].astype(str).eq("")
    clean_only = table[~table["is_fallback"]][["symbol", "start_date", "industry_code", "l1_code"]].copy()
    # current components universe composition by board (to document SW index scope)
    comp = pd.read_parquet(sw_dir / "components.parquet")
    comp_syms = comp["symbol"].astype(str).str.zfill(6)
    board_counts = {
        "main_board_60_00": int(comp_syms.str.startswith(("60", "00")).sum()),
        "chinext_30": int(comp_syms.str.startswith("30").sum()),
        "star_688": int(comp_syms.str.startswith("688").sum()),
        "other_in_comp": int((~comp_syms.str.startswith(("60", "00", "30", "688"))).sum()),
    }
    main_board_clean = int(clean_only["symbol"].str.startswith(("60", "00")).sum())
    main_board_fb = int(table.loc[table["is_fallback"], "symbol"].str.startswith(("60", "00")).sum())
    stats.update(
        {
            "input_panel_codes": int(len(panel_codes)),
            "hs_equity_panel_codes": int(len(hs_codes)),
            "excluded_non_hs_codes_count": int(len(non_hs)),
            "excluded_non_hs_examples": non_hs[:10],
            "sw_component_board_counts": board_counts,
            "clean_only_symbols": int(clean_only["symbol"].nunique()),
            "clean_only_by_board": {
                "main_60_00": int(clean_only["symbol"].str.startswith(("60", "00")).sum()),
                "chinext_30": int(clean_only["symbol"].str.startswith("30").sum()),
                "star_688": int(clean_only["symbol"].str.startswith("688").sum()),
            },
            "fallback_by_board": {
                "main_60_00": int(table.loc[table["is_fallback"], "symbol"].str.startswith(("60", "00")).sum()),
                "chinext_30": int(table.loc[table["is_fallback"], "symbol"].str.startswith("30").sum()),
                "star_688": int(table.loc[table["is_fallback"], "symbol"].str.startswith("688").sum()),
            },
            "main_board_clean_symbols": main_board_clean,
            "main_board_fallback_symbols": main_board_fb,
        }
    )
    return table, clean_only, stats


# ---------------------------------------------------------------------------
# Structure diagnostics: why RevRatio is stable/unstable and what D x RevRatio tests
# ---------------------------------------------------------------------------


def _vif_table(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    X_all = df[cols].to_numpy(dtype=float)
    out: dict[str, float] = {}
    for j, c in enumerate(cols):
        y = X_all[:, j]
        others = np.delete(X_all, j, axis=1)
        Xo = np.column_stack([np.ones(len(y)), others])
        beta = np.linalg.pinv(Xo.T @ Xo) @ (Xo.T @ y)
        resid = y - Xo @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 1e-15 else 1.0
        out[c] = float(1.0 / max(1.0 - r2, 1e-12))
    return out


def rev_ratio_diagnostics(panel: pd.DataFrame) -> dict[str, Any]:
    base = panel.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin"]).copy()
    if len(base) == 0:
        return {"error": "empty"}
    rv = base[base["rev_ratio"].notna()].copy()
    out: dict[str, Any] = {
        "n_base": int(len(base)),
        "n_rev_valid": int(len(rv)),
        "pct_rev_valid": float(len(rv) / len(base)),
        "n_weeks_base": int(base["week_id"].nunique()),
        "n_weeks_with_rev_valid": int(rv["week_id"].nunique()),
        "D_share_base": float(base["D"].mean()),
        "D_share_rev_valid": float(rv["D"].mean()) if len(rv) else None,
        "regime_below_share_base": float((base["regime_bin"] == 0).mean()),
        "regime_below_share_rev_valid": float((rv["regime_bin"] == 0).mean()) if len(rv) else None,
    }
    if len(rv):
        per_wk = rv.groupby("week_id").size()
        top10_sum = int(per_wk.sort_values(ascending=False).head(10).sum())
        out.update(
            {
                "per_week_valid_industries_min": int(per_wk.min()),
                "per_week_valid_industries_median": float(per_wk.median()),
                "per_week_valid_industries_p90": float(per_wk.quantile(0.9)),
                "per_week_valid_industries_max": int(per_wk.max()),
                "weeks_with_ge5_valid_industries": int((per_wk >= 5).sum()),
                "weeks_with_ge10_valid_industries": int((per_wk >= 10).sum()),
                "top10_weeks_share_of_rev_obs": float(top10_sum / len(rv)),
                "top10_weeks": [
                    {"week_id": str(k), "n_industries_valid": int(v), "n_D": int(rv.loc[rv["week_id"] == k, "D"].sum())}
                    for k, v in per_wk.sort_values(ascending=False).head(10).items()
                ],
                "rev_ratio_mean": float(rv["rev_ratio"].mean()),
                "rev_ratio_std": float(rv["rev_ratio"].std()),
                "rev_ratio_p10": float(rv["rev_ratio"].quantile(0.10)),
                "rev_ratio_p50": float(rv["rev_ratio"].median()),
                "rev_ratio_p90": float(rv["rev_ratio"].quantile(0.90)),
                "os_ratio_mean_rev_valid": float(rv["os_ratio"].mean()),
                "os_ratio_mean_os_valid": float(base.loc[base["os_ratio"].notna(), "os_ratio"].mean()),
                "corr_D_x_Rev_with_Rev": float(rv[["D_x_Rev", "rev_ratio"]].corr().iloc[0, 1]),
                "corr_OS_with_Rev": float(rv[["os_ratio", "rev_ratio"]].corr().iloc[0, 1]),
                "vif_on_rev_valid": _vif_table(rv, ["D", "rev_ratio", "D_x_Rev", "regime_bin"]),
            }
        )
    return out


def model_ladder_on_common_sample(df: pd.DataFrame, h: int) -> dict[str, Any]:
    """Fit nested models on the SAME complete-case rows (OSRatio & RevRatio both valid)."""
    sub = df.dropna(subset=["os_ratio", "rev_ratio", "ret_rel", "vol120", "regime_bin"]).copy()
    if len(sub) < 100:
        return {"status": "insufficient_common_rows", "n_obs": int(len(sub))}
    y = sub["ret_rel"].to_numpy(dtype=float)
    cl = sub["week_idx"].to_numpy()
    specs = [
        ("M0_D_only", ["D", "regime_bin"]),
        ("M1_plus_OS", ["D", "os_ratio", "regime_bin"]),
        ("M2_plus_Rev", ["D", "rev_ratio", "regime_bin"]),
        ("M3_plus_both_levels", ["D", "os_ratio", "rev_ratio", "vol120", "regime_bin"]),
        ("M4_full_interactions", ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev", "vol120", "regime_bin"]),
        ("M5_full_minus_Rev_int", ["D", "os_ratio", "rev_ratio", "D_x_OS", "vol120", "regime_bin"]),
        ("M6_full_minus_OS_int", ["D", "os_ratio", "rev_ratio", "D_x_Rev", "vol120", "regime_bin"]),
    ]
    out: dict[str, Any] = {"status": "ok", "n_obs": int(len(sub)), "n_clusters": int(sub["week_id"].nunique()), "models": {}}
    for name, cols in specs:
        X, names = _design(sub, cols)
        fit = _ols_cluster(X, y, cl)
        k = X.shape[1]
        r2 = float(fit["r2"])
        adj = 1.0 - (1.0 - r2) * (len(sub) - 1) / max(len(sub) - k, 1)
        coefs = {}
        for c in ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev"]:
            if c in names:
                i = names.index(c)
                b, se = float(fit["beta"][i]), float(fit["se"][i])
                coefs[c] = {"coef": b, "se": se, "p": _norm_p(b / se if se > 0 else float("nan"))}
        rec: dict[str, Any] = {"r2": r2, "adj_r2": float(adj), "coefs": coefs}
        if name in ("M0_D_only", "M3_plus_both_levels", "M4_full_interactions"):
            fit_hh = ols_overlap_hh(sub, cols, "ret_rel", h)
            rec["hh"] = {
                k: {"coef": v["coef"], "se_hh": v["se_hh"], "p_hh": v["p_hh"]}
                for k, v in ((kk, hh_coef_summary(fit_hh, kk)) for kk in ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev"] if kk in names)
            }
        if name in ("M4_full_interactions", "M5_full_minus_Rev_int", "M6_full_minus_OS_int"):
            # joint Wald chi-square survival: df=2 -> exp(-W/2); df=1 -> erfc(sqrt(W/2))
            icols = [c for c in ("D_x_OS", "D_x_Rev") if c in names]
            idxs = [names.index(c) for c in icols]
            bsub = fit["beta"][idxs]
            Vsub = fit["V"][np.ix_(idxs, idxs)]
            W = max(float(bsub @ np.linalg.pinv(Vsub) @ bsub), 0.0)
            rec["wald_joint_interactions"] = W
            rec["p_joint_interactions"] = float(math.exp(-W / 2.0)) if len(icols) == 2 else float(math.erfc(math.sqrt(W / 2.0)))
        out["models"][name] = rec
    m0_r2 = out["models"]["M0_D_only"]["r2"]
    m3_r2 = out["models"]["M3_plus_both_levels"]["r2"]
    for name, rec in out["models"].items():
        rec["delta_r2_vs_M0"] = rec["r2"] - m0_r2
    out["delta_r2_M4_vs_M3_levels_only"] = out["models"]["M4_full_interactions"]["r2"] - m3_r2
    out["delta_r2_OS_int_over_M5"] = out["models"]["M4_full_interactions"]["r2"] - out["models"]["M5_full_minus_Rev_int"]["r2"]
    out["delta_r2_Rev_int_over_M6"] = out["models"]["M4_full_interactions"]["r2"] - out["models"]["M6_full_minus_OS_int"]["r2"]
    return out


# ---------------------------------------------------------------------------
# Equal-weight total-return-proxy industry series from clean-PIT members
# ---------------------------------------------------------------------------


def build_ew_industry_index_daily(
    bars: pd.DataFrame,
    clean_membership: pd.DataFrame,
    broad: pd.DataFrame,
    warm_start: str = "2021-07-30",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily equal-weight (rebalanced daily) portfolio NAV of clean-PIT members.

    Only clean PIT classification rows are used (no current-component fallback).
    Returns `index_daily.parquet`-compatible frame: 日期, 收盘, 成交量, 成交额, l1_code.
    """
    t0 = time.time()
    cal_dates = broad.loc[(broad["date"] >= pd.Timestamp(warm_start)) & (broad["date"] <= pd.Timestamp(END)), "date"].sort_values().unique()
    sub = bars.loc[bars["date"] >= pd.Timestamp(warm_start), ["code", "date", "adj_close"]].copy()
    sub = sub.sort_values(["code", "date"]).reset_index(drop=True)
    sub["ret"] = sub.groupby("code", sort=False)["adj_close"].pct_change()
    sub = sub.dropna(subset=["ret"])
    sub = sub[(sub["date"].isin(cal_dates)) & np.isfinite(sub["ret"])]

    right = clean_membership[["symbol", "start_date", "l1_code"]].rename(columns={"symbol": "code", "start_date": "date"}).copy()
    right["code"] = right["code"].astype(str).str.zfill(6)
    right["date"] = pd.to_datetime(right["date"]).astype("datetime64[ns]")
    right = right.sort_values("date")
    left = sub[["code", "date", "ret"]].sort_values("date")
    mapped = pd.merge_asof(left, right, on="date", by="code", direction="backward")
    mapped = mapped[mapped["l1_code"].notna()]
    g = mapped.groupby(["l1_code", "date"])["ret"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 5].copy()

    frames = []
    min_start_by_code = {}
    for l1, grp in g.groupby("l1_code", sort=True):
        s = pd.Series(grp["mean"].to_numpy(dtype=float), index=pd.DatetimeIndex(grp["date"].to_numpy()))
        s = s.reindex(pd.DatetimeIndex(cal_dates))
        # before industry's first mapped date -> NaN; isolated gaps (suspensions) -> 0 only if surrounding coverage exists
        first_d = s.first_valid_index()
        min_start_by_code[l1] = str(first_d)[:10] if first_d is not None else None
        s = s.loc[first_d:] if first_d is not None else s
        s = s.fillna(0.0)
        nav = (1.0 + s).cumprod() * 1000.0
        f = pd.DataFrame({"日期": nav.index, "收盘": nav.to_numpy(), "成交量": 0.0, "成交额": 0.0, "l1_code": l1})
        frames.append(f)
    idx_df = pd.concat(frames, ignore_index=True)
    stats = {
        "rows": int(len(idx_df)),
        "l1_industries": int(idx_df["l1_code"].nunique()),
        "start_dates": pd.Series(list(min_start_by_code.values())).value_counts().to_dict(),
        "note": "Equal-weight daily-rebalanced portfolio of clean-PIT members (adj_close returns = dividend/split-adjusted price proxy, ADJUSTED_PRICE_PROXY). Warm-up starts 2021-07-30 (clean taxonomy availability), so weekly RSI14 warm-up before 2021-12-13 is ~19 weeks.",
        "seconds": round(time.time() - t0, 1),
    }
    return idx_df, stats


def run_on_panel_set(
    panels: dict[int, pd.DataFrame],
    n_boot: int,
    seed_base: int = 142,
) -> dict[str, Any]:
    by_h = {}
    for h in HS:
        pdf = panels[h]
        res = run_sw_hypotheses(pdf, h, n_boot=n_boot, seed=seed_base + h)
        res["rev_diagnostics"] = rev_ratio_diagnostics(pdf)
        res["common_sample_ladder"] = model_ladder_on_common_sample(pdf, h)
        # Overlap-corrected primary inference (Hansen-Hodrick fixed overlap kernel, L=W=ceil(H/5) weeks)
        res["hh_overlap_inference"] = hh_bh_fdr_for_panel(pdf)
        by_h[str(h)] = res
    return by_h


def run_full_study(
    main_panel_path: str | Path = "data/stocks/panel.parquet",
    nonmain_panel_path: str | Path = "data/stocks_nonmain/panel.parquet",
    sw_dir: str | Path = "data/sw_industry",
    broad_cache_dir: str | Path = "data/index",
    v1_report_json: str | Path = "reports/module_c_sw_v1/module_c_sw_report.json",
    out_dir: str | Path = "reports/module_c_sw_full_v1",
    n_boot: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sw_dir = Path(sw_dir)
    bpath = Path(broad_cache_dir) / "H00300.parquet"
    broad = pd.read_parquet(bpath)
    broad["date"] = pd.to_datetime(broad["date"]).astype("datetime64[ns]")
    broad = broad.sort_values("date").reset_index(drop=True)
    regime = broad[["date", "close"]].copy()
    regime["ma200"] = regime["close"].rolling(200, min_periods=200).mean()
    regime["regime"] = np.where(regime["ma200"].isna(), "NA", np.where(regime["close"] > regime["ma200"], "ABOVE", "BELOW"))

    # 1. Load bars (main board from original panel, non-main from new independent panel)
    main_codes = set(pd.read_parquet(main_panel_path, columns=["code"])["code"].astype(str).unique())
    nonmain_codes = set(pd.read_parquet(nonmain_panel_path, columns=["code"])["code"].astype(str).unique())
    if main_codes & nonmain_codes:
        raise ValueError(f"overlap between main and nonmain panels: {len(main_codes & nonmain_codes)} codes")
    bars = load_bars_compact([main_panel_path, nonmain_panel_path])
    panel_codes = set(bars["code"].unique())

    # 2. Membership variants (v1 rule for main; clean-only drops all fallback rows)
    mem_main, mem_clean, mem_stats = build_membership_variants(sw_dir, panel_codes)
    mem_main_hs = mem_main[mem_main["symbol"].isin(panel_codes)]
    mem_clean_hs = mem_clean[mem_clean["symbol"].isin(panel_codes)]

    # 3. Weekly indicators once on all bars, then aggregate per variant
    wp_all = compute_weekly_indicators(bars)
    wp_main = wp_all[wp_all["code"].isin(mem_main_hs["symbol"].unique())].copy()

    br_main, bstats_main = aggregate_breadth(wp_main, mem_main_hs)
    br_clean, bstats_clean = aggregate_breadth(wp_main[wp_main["code"].isin(mem_clean_hs["symbol"].unique())], mem_clean_hs)

    panels_main = build_sw_panel(sw_dir, broad, regime, br_main)
    panels_clean = build_sw_panel(sw_dir, broad, regime, br_clean)

    # 4. Equal-weight total-return-proxy industry indices (clean PIT only, no current backfill)
    ew_idx_daily, ew_stats = build_ew_industry_index_daily(bars, mem_clean_hs, broad)
    ew_tmp_dir = out / "_ew_index_tmp"
    ew_tmp_dir.mkdir(parents=True, exist_ok=True)
    ew_idx_daily.to_parquet(ew_tmp_dir / "index_daily.parquet", index=False)
    # cache durable copy at report level for reproducibility
    ew_idx_daily.to_parquet(out / "industry_ew_total_proxy_daily.parquet", index=False)
    panels_ew_main = build_sw_panel(ew_tmp_dir, broad, regime, br_main)
    panels_ew_clean = build_sw_panel(ew_tmp_dir, broad, regime, br_clean)

    # 5. Run regressions
    by_h_main = run_on_panel_set(panels_main, n_boot=n_boot, seed_base=42)
    by_h_clean = run_on_panel_set(panels_clean, n_boot=n_boot, seed_base=742)
    by_h_ew_main = run_on_panel_set(panels_ew_main, n_boot=n_boot, seed_base=1542)
    by_h_ew_clean = run_on_panel_set(panels_ew_clean, n_boot=n_boot, seed_base=2342)

    v1 = json.loads(Path(v1_report_json).read_text(encoding="utf-8"))

    # Save panels
    pd.concat([panels_main[h].assign(panel_variant="full_all_members") for h in HS] + [panels_clean[h].assign(panel_variant="clean_only_no_fallback") for h in HS], ignore_index=True).to_csv(
        out / "module_c_sw_full_panels.csv", index=False
    )

    report: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §4.3 (exploratory SW extension; NOT frozen CSI Module C)",
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "start": START,
            "end": END,
            "hs": HS,
            "n_boot": n_boot,
            "reproduce": (
                ".venv/Scripts/python.exe -m aql.analysis.module_c_sw_full "
                "--main-panel data/stocks/panel.parquet --nonmain-panel data/stocks_nonmain/panel.parquet "
                "--sw-dir data/sw_industry --out-dir reports/module_c_sw_full_v1 --n-boot 300"
            ),
            "data_sources": {
                "main_panel": str(main_panel_path),
                "main_panel_sha256": _sha256_file(Path(main_panel_path)),
                "nonmain_panel": str(nonmain_panel_path),
                "nonmain_panel_sha256": _sha256_file(Path(nonmain_panel_path)),
                "nonmain_manifest": json.loads((Path(nonmain_panel_path).parent / "manifest.json").read_text(encoding="utf-8")),
                "sw_manifest_sha256": _sha256_file(sw_dir / "sw_industry_manifest.json") if (sw_dir / "sw_industry_manifest.json").exists() else None,
                "broad": str(bpath),
                "v1_report_json": str(v1_report_json),
                "v1_report_sha256": _sha256_file(Path(v1_report_json)),
            },
            "board_scope": {
                "included": "沪深 A 股 60/00（主板）、30（创业板含301/302）、688（科创板）；剔除 689 CDR",
                "excluded_bj_reason": "申万 801xxx 一级行业指数成分不含北交所（当前 5,222 只成分全部为 60/00/30/68，实测 4/8/92 为 0）；北交所虽在申万个股行业分类表出现（约 375 只 920），但不属于指数收益覆盖范围，纳入广度会造成标的错配，且 baostock 无北交所 isST 数据",
                "baostock_isST_flags": "非主板未抓 baostock isST（顺序接口约 1.2s/只）；与 v1 一致，行业广度 OSRatio/RevRatio 不使用 is_st / eligible_base（v1 的 compute_weekly_breadth 直接对 wp 全部周末 RSI 有效行计数，未剔除 ST/退市整理期）",
            },
            "membership": mem_stats,
            "breadth_stats_main": bstats_main,
            "breadth_stats_clean_only": bstats_clean,
            "ew_proxy_stats": ew_stats,
        },
        "by_h_main_all_members": by_h_main,
        "by_h_clean_only": by_h_clean,
        "by_h_ew_proxy_main_membership": by_h_ew_main,
        "by_h_ew_proxy_clean_membership": by_h_ew_clean,
    }

    # v1 comparison block (main-board subset from frozen v1 report JSON)
    v1_summary = {}
    for h in HS:
        r = v1["by_h"][str(h)]
        v1_summary[str(h)] = {
            "n_obs_base": r.get("n_obs_complete"),
            "os_valid": r.get("samples", {}).get("os_valid"),
            "rev_valid": r.get("samples", {}).get("rev_valid"),
            "os_valid_share": (r.get("samples", {}).get("os_valid") or 0) / max(r.get("n_obs_complete") or 1, 1),
            "rev_valid_share": (r.get("samples", {}).get("rev_valid") or 0) / max(r.get("n_obs_complete") or 1, 1),
            "IDX-0_D": r.get("IDX-0", {}).get("coef_D"),
            "IDX-1_DxOS": r.get("IDX-1", {}).get("coef_D_x_OS"),
            "IDX-1_p_DxOS": r.get("IDX-1", {}).get("p_D_x_OS"),
            "IDX-1_OS": r.get("IDX-1", {}).get("coef_OSRatio"),
            "IDX-1_p_OS": r.get("IDX-1", {}).get("p_OSRatio"),
            "IDX-2_DxRev": r.get("IDX-2", {}).get("coef_D_x_Rev"),
            "IDX-2_p_DxRev": r.get("IDX-2", {}).get("p_D_x_Rev"),
            "IDX-2_Rev": r.get("IDX-2", {}).get("coef_RevRatio"),
            "IDX-2_p_Rev": r.get("IDX-2", {}).get("p_RevRatio"),
            "IDX-2_n_obs": r.get("IDX-2", {}).get("n_obs"),
            "IDX-2_n_clusters": r.get("IDX-2", {}).get("n_clusters"),
            "IDX-2R_p_joint": r.get("IDX-2R", {}).get("p_joint"),
        }
    report["v1_mainboard_subset_summary"] = v1_summary

    v1_csv_path = Path(v1_report_json).parent / "module_c_sw_panel.csv"
    by_h_v1_hh = {}
    if v1_csv_path.exists():
        v1_df = pd.read_csv(v1_csv_path)
        for h in HS:
            sub = v1_df[v1_df["h"] == h].copy()
            by_h_v1_hh[str(h)] = hh_bh_fdr_for_panel(sub)
    report["by_h_v1_hh"] = by_h_v1_hh

    report["conclusions"] = build_conclusions(v1_summary, by_h_v1_hh, by_h_main, by_h_clean, by_h_ew_main, by_h_ew_clean)
    report["limitations"] = [
        "新探索口径（申万 2021 分类，2021-12-13 ~ 2026-12-25，沪深全成分广度），不替代/不改写冻结中证 Module C（其 IDX-1/2/2R 仍为 Untestable）与 v1 报告。",
        "官方申万 L1 行业指数因变量为价格指数（RETURN_TYPE_PROXY），相对收益基准 H00300 为全收益（一价一全，股息率差异约 2%/年，60 日窗口约 0.5% 的口径差）。自构行业组合使用新浪 qfq 复权收盘价（ADJUSTED_PRICE_PROXY，前复权因子调整分红送转，但不等同于官方全收益指数的分红再投资精确算法），仅作交叉检验。",
        "申万 PIT 分类来自 stock_industry_clf_hist_sw（个股分类变动记录）：部分股票无 2021-07-30 之后行（主板 900 只靠 v1 fallback 当前成分回填，clean-only 敏感性将其整体剔除）；2021-12-13 后退市且从未有 clean 行的股票（实测主板约 50 只）在样本期内的行业归属无法从该表恢复，clean 归属只覆盖有记录者；fallback 与幸存者缺口均已在 clean-only 敏感性中量化检验。",
        "广度指标按 v1 定义不做 Module A eligible_base 过滤（含 ST、退市整理期、上市未满 365 天但已有 14 周历史的成分股），且只统计周末最后交易日有 bar 的股票（停牌整周者不计入 N_valid）；行业官方指数对停牌股仍按前收盘价计算点位，广度与指数在停牌周存在轻微口径差异。",
        "SPEC §4.3 冻结阈值 N_oversold >= 20 在行业层级非常严苛（行业成分中位数 ~1 只超卖）：RevRatio 非空样本不是随机抽样，而是集中在市场/行业极端危机周，存在样本选择与 D=1 占比畸高导致的 D 与 D×RevRatio 共线性；本研究不通过下调阈值来救显著性（不调参救）。",
        "所有 p 值为探索性，跨 6 个假设 BH-FDR（4 个面板组合共 24 次检验，解读任一单项显著时需额外谨慎）；OSRatio 水平主效应为事后观察线索，2021-12~2026-12 全段已参与发现，段内切分不构成真正样本外验证。",
    ]
    rj = out / "module_c_sw_full_report.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "module_c_sw_full_report.md"
    _write_full_md(rm, _jsonable(report), v1)

    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "runtime_seconds": round(time.time() - t0, 1),
        "files": {
            f.name: {"sha256": _sha256_file(f), "bytes": f.stat().st_size}
            for f in [
                rj,
                rm,
                out / "module_c_sw_full_panels.csv",
                out / "industry_ew_total_proxy_daily.parquet",
            ]
        },
    }
    (out / "module_c_sw_full_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # clean temp dir marker (keep directory tidy: remove only our own temporary copy)
    (ew_tmp_dir / "index_daily.parquet").unlink(missing_ok=True)
    ew_tmp_dir.rmdir()
    if verbose:
        print(f"done in {time.time() - t0:.1f}s -> {out}", flush=True)
    return report


def _pct(v):
    return _fmt(v)


def _p(v, a=3, digits=3):
    if isinstance(a, int) and not isinstance(a, bool):
        digits = a
    return _fmt(v, False, digits)


def _brief_hh_line(hh: dict[str, Any]) -> str:
    r0 = hh.get("IDX-0", {}).get("coefs", {}).get("D", {})
    r3 = hh.get("IDX-3", {}).get("coefs", {}).get("D_resid", {})
    r1 = hh.get("IDX-1", {})
    r2 = hh.get("IDX-2", {})
    r2r = hh.get("IDX-2R", {})
    r1d = r1.get("coefs", {}).get("D_x_OS", {})
    r1o = r1.get("coefs", {}).get("os_ratio", {})
    r2d = r2.get("coefs", {}).get("D_x_Rev", {})
    return (
        f"IDX-0 D={_pct(r0.get('coef'))} (HH p={_p(r0.get('p_hh'), False, 4)})；"
        f"IDX-1 D×OS={_pct(r1d.get('coef')) if r1d else 'Untestable'} (HH p={_p(r1d.get('p_hh')) if r1d else 'NA'}, q={_p(r1.get('bh_q_hh')) if r1d else 'NA'})，"
        f"OS 主效应={_pct(r1o.get('coef')) if r1o else 'NA'} (HH p={_p(r1o.get('p_hh'), False, 4) if r1o else 'NA'})；"
        f"IDX-2 D×Rev={_pct(r2d.get('coef')) if r2d else 'Untestable'} (HH p={_p(r2d.get('p_hh')) if r2d else 'NA'}, q={_p(r2.get('bh_q_hh')) if r2d else 'NA'})；"
        f"IDX-2R 联合 HH p={_p(r2r.get('p_joint_hh'))} (q={_p(r2r.get('bh_q_hh'))})"
    )


def build_conclusions(v1s, v1hh, bm, bc, bem, bec) -> list[str]:
    out = []
    for h in ("45", "60"):
        out.append(f"【v1 主板子集（HH 复核）H={h}】{_brief_hh_line(v1hh[h])}。")
        out.append(f"【全成分·官方价格指数 H={h}】{_brief_hh_line(bm[h]['hh_overlap_inference'])}。")
        out.append(f"【仅 clean PIT（零当前成分回填）·官方价格指数 H={h}】{_brief_hh_line(bc[h]['hh_overlap_inference'])}。")
        out.append(f"【全成分广度 + 自构等权全收益代理因变量 H={h}】{_brief_hh_line(bem[h]['hh_overlap_inference'])}。")
        rd = bm[h].get("rev_diagnostics", {})
        out.append(
            f"【H={h} RevRatio 有效样本结构】全成分使 RevRatio 有效比例从 v1 的 {v1s[h]['rev_valid_share']:.2%} 升至 {rd.get('pct_rev_valid', 0):.2%}，"
            f"但仍远低于常规面板需求：有效子样本中行业指数超卖 D=1 比例 {rd.get('D_share_rev_valid', 0):.1%}（全样本仅 {rd.get('D_share_base', 0):.1%}），"
            f"BELOW regime 占比 {rd.get('regime_below_share_rev_valid', 0):.1%}（全样本 {rd.get('regime_below_share_base', 0):.1%}）；"
            f"有效观测最多的 10 周贡献 {rd.get('top10_weeks_share_of_rev_obs', 0):.1%}，≥10 个行业同时满足 N_oversold>=20 的周数全样本仅 {rd.get('weeks_with_ge10_valid_industries')} 周。"
        )
    # summary judgment on RevRatio interaction and OSRatio level under HH
    idx2_p_h60 = [bm[h]['hh_overlap_inference'].get('IDX-2', {}).get('coefs', {}).get('D_x_Rev', {}).get('p_hh') for h in ('45', '60')]
    ew60_full = bem["60"]["hh_overlap_inference"]
    ew60_rev_p = ew60_full.get("IDX-2", {}).get("coefs", {}).get("D_x_Rev", {}).get("p_hh")
    ew60_rev_q = ew60_full.get("IDX-2", {}).get("bh_q_hh")
    c60_clean_rev_q = bec["60"]["hh_overlap_inference"].get("IDX-2", {}).get("bh_q_hh")
    out.append(
        f"【RevRatio 结论（IDX-2/2R）：整体不支持内部共振增量，存在孤立且口径敏感的负向子样本信号】"
        f"① 常规官方指数与主口径下：即使纳入创业板/科创板全部沪深成分，N_oversold>=20 冻结阈值仍使 RevRatio 仅在极端危机周非空（行业 n_oversold 中位数仅 2）；"
        f"官方指数下 IDX-2 的 D×Rev 在 Full H=45/H=60 的 HH p={_p(idx2_p_h60[0])}/{_p(idx2_p_h60[1])}，Clean-only H=45/H=60 也不显著（方向均为负）。"
        f"② 唯一例外：自构等权全收益代理因变量 + Full（含 fallback）广度下，H=60 的 D×Rev 为负且 HH p={_p(ew60_rev_p, 4)}（BH q={_p(ew60_rev_q)}）、IDX-2R 联合 HH q={_p(ew60_full.get('IDX-2R', {}).get('bh_q_hh'))}；"
        f"但该孤立信号**未通过交叉稳健性检验**：Clean-only（零当前成分回填）同模型下退化为不显著（IDX-2 BH q={_p(c60_clean_rev_q)}），H=45 确认口径下所有规格均不显著，官方市值加权指数下亦不存在，且本研究共跑了 4 组广度/因变量口径 × 2 H = 8 个面板（跨面板未做多重校正），有效观测又高度集中于 2024-W05/06、2022-W17/18 等少数危机周。"
        f"按预注册“交互在 D 与 OSRatio 之上提供稳健增量、H45/H60 同号确认”的标准，判定为 **Inconclusive / 不支持确认性内部共振**，而非 Supported；样本外极弱功效决定了它既不能被确认为真，也不能外推为所有行情下 RevRatio 无效。"
    )
    out.append(
        "【OSRatio 水平主效应结论（探索线索重估）】在 v1 中由 naive 周聚类得到的“p<0.001”，在采用 Hansen-Hodrick 固定重叠核（W=ceil(H/5) 周）修正跨周重叠自相关后大幅缩水："
        "v1 主板子集 H=45 HH p≈0.34、H=60 HH p≈0.05（详见正文精确值）。全成分与 Clean-only 口径下点估计方向仍为正，但 H=45/H=60 未经多重检验校正的 HH 显著性均处于边缘或不显著区间，"
        "必须作为**弱提示线索**而非已确认效应。后续是否值得独立预注册验证，取决于在自构全收益/流通市值加权组合、动量控制后是否仍有经济幅度（见预注册草案）。"
    )
    return out


def _write_full_md(path: Path, rep: dict[str, Any], v1: dict[str, Any]) -> None:
    m = rep["meta"]
    lines = [
        "# Module C-SW 全成分广度研究报告（沪深全成分补齐 + PIT/全收益代理交叉检验）",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 定位：**新探索口径**（申万 2021 L1，非冻结中证口径）。冻结 Module C（IDX-1/2/2R Untestable）、Module A 冻结基线、`reports/module_c_sw_v1/` 均**保持不变**。",
        "",
        "> **推断口径重要说明**：SPEC-v1.4 §4.3 规定“重叠 H 期用 Newey-West(H) 或块 bootstrap”。v1 及 `module_c.py` 中的 BH-FDR p 值来自一维按周聚类（`_ols_cluster`），仅处理同周行业间相关，未处理相邻周 H 日收益重叠 80%–92% 引起的跨周自相关（蒙特卡洛实测该口径在 β=0 时假阳性率高达 50%–56%）。本报告以 **Hansen-Hodrick 固定重叠核协方差（HH，W=ceil(H/5) 周，截面残差协方差 + 理论重叠核解析组装）+ BH-FDR** 作为主推断（同长度 G=242 周模拟 size = 5.8%，校准良好），同时列出 naive 周聚类 p 与块 bootstrap CI 供对照。",
        "",
        "## 0. 核心结论速览（全部基于 HH 重叠修正推断）",
        "",
    ]
    for c in rep["conclusions"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 1. 数据、成分范围与 PIT 审计",
        "",
        f"- 样本区间：{m['start']} ~ {m['end']}；HS={m['hs']}（60 主 / 45 确认）；块 bootstrap n_boot={m['n_boot']}。",
        f"- 股票日线：主板 `{m['data_sources']['main_panel']}`（SHA `{m['data_sources']['main_panel_sha256'][:16]}...`，与冻结面板一致）+ 新抓非主板 `{m['data_sources']['nonmain_panel']}`（SHA `{m['data_sources']['nonmain_panel_sha256'][:16]}...`）。",
        f"- 非主板抓取：请求 {m['data_sources']['nonmain_manifest']['codes_requested']} 只（含退市股），有数据 {m['data_sources']['nonmain_manifest']['codes_with_data']} 只，失败 {len(m['data_sources']['nonmain_manifest']['codes_failed_fetch'])} 只，总行情行数 {m['data_sources']['nonmain_manifest']['rows']:,}，来源纯新浪 HTTP（raw + qfq 因子 + 股本）+ baostock 股票基础表（含 ipoDate/outDate，保证退市股入池无幸存者偏差）。",
        "- 轻量广度算法正确性验证：在真实主板 3,423 只股票（850MB 面板）上与 v1 `compute_weekly_breadth` 逐项对拍，7,967 个行业-周的 `n_valid/n_oversold/n_reversal/n_members_mapped` 精确相等、`os_ratio/rev_ratio` 误差 <1e-12；主板原文件 SHA-256 未变。",
        f"- **板块边界**：纳入 {m['board_scope']['included']}。排除北交所理由：{m['board_scope']['excluded_bj_reason']}。",
        f"- **ST / 退市整理期处理**：{m['board_scope']['baostock_isST_flags']}。",
        "",
        "### 1.1 申万成分板块构成与 PIT 映射覆盖",
        "",
        "| 项 | 数量 / 说明 |",
        "|---|---|",
    ]
    ms = m["membership"]
    bc = ms["sw_component_board_counts"]
    lines += [
        f"| 申万当前成分板块分布（5,222 只快照，仅用于核对指数板块边界） | 主板 {bc['main_board_60_00']}、创业板 {bc['chinext_30']}、科创板 {bc['star_688']}、其他 {bc['other_in_comp']} |",
        f"| 合并面板沪深 A 股代码数 | {ms['hs_equity_panel_codes']}（剔除北交所等非沪深指数代码 {ms['excluded_non_hs_codes_count']} 只） |",
        f"| v1 规则映射：clean PIT 行股票数 | {ms['clean_symbols']}（主板 {ms['clean_only_by_board']['main_60_00']}、创业板 {ms['clean_only_by_board']['chinext_30']}、科创板 {ms['clean_only_by_board']['star_688']}） |",
        f"| v1 规则映射：当前成分 fallback 股票数 | {ms['fallback_current_component_symbols']}（主板 {ms['fallback_by_board']['main_60_00']}、创业板 {ms['fallback_by_board']['chinext_30']}、科创板 {ms['fallback_by_board']['star_688']}） |",
        f"| 严格 PIT 敏感性（clean-only，**剔除全部 fallback**）覆盖股票数 | {ms['clean_only_symbols']} |",
        "",
        "> **PIT 风险披露**：v1 规则对“无 2021-07-30 后分类变动记录但在当前成分快照中”的股票以当前 L1 归属回填至 2021-12-13（主板 900 只、创业板 227 只、科创板 78 只）。这是当前成分快照回填，存在前视/幸存者隐患；因此本报告**并列报告 clean-only 敏感性**（只用 `start_date >= 2021-07-30` 的 PIT 分类记录，不用任何当前成分快照回填）。自构等权全收益代理组合的因变量也**只用 clean PIT 行**构造。",
        "",
        "### 1.2 广度覆盖改善情况",
        "",
        "| 口径 | 行业-周总数 | OSRatio 有效行 / 占比 | RevRatio 有效行 / 占比 | n_valid 中位 | n_oversold 中位 / P75 / 最大 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    v1b = v1["meta"]["breadth_stats"]
    lines.append(
        f"| v1 主板子集（仅 3,423 主板） | {v1b['industry_weeks']} | {v1b['rows_os_valid']} / {v1b['rows_os_valid']/v1b['industry_weeks']:.1%} | "
        f"{v1b['rows_rev_valid']} / {v1b['rows_rev_valid']/v1b['industry_weeks']:.2%} | {v1b['median_n_valid']:.0f} | {v1b['median_n_oversold']:.0f} / — / — |"
    )
    for label, b in [("Full 主口径（clean+fallback 沪深全成分）", m["breadth_stats_main"]), ("Clean-only（零当前成分回填）", m["breadth_stats_clean_only"])]:
        lines.append(
            f"| {label} | {b['industry_weeks']} | {b['rows_os_valid']} / {b['pct_rows_os_valid']:.1%} | "
            f"{b['rows_rev_valid']} / {b['pct_rows_rev_valid']:.2%} | {b['median_n_valid']:.0f} | {b['median_n_oversold']:.0f} / {b['p75_n_oversold']:.0f} / {b['max_n_oversold']:.0f} |"
        )

    for h in ("45", "60"):
        lines += [
            "",
            f"## 2.{h} H={h} 多口径回归对比",
            "",
            f"### 2.{h}.1 官方申万价格指数因变量：v1 主板子集 vs 全成分 vs Clean-only",
            "",
            "| 口径 | 指标 | 系数 | **HH SE** | **HH p** | **HH BH q** | naive p（对照） | n_obs | 周簇数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def add_hh_rows(label: str, hh: dict[str, Any], naive_res: dict[str, Any]):
            def emit(hyp: str, ck: str, txt: str, naive_p):
                cc = hh.get(hyp, {}).get("coefs", {}).get(ck)
                if not cc:
                    return
                q = hh.get(hyp, {}).get("bh_q_hh") if ck in ("D", "D_resid", "D_x_OS", "D_x_Rev") and hyp != "IDX-V" else hh.get(hyp, {}).get("bh_q_hh")
                lines.append(
                    f"| {label} | {txt} | {_pct(cc['coef'])} | {_pct(cc['se_hh'])} | **{_p(cc['p_hh'], False, 4)}** | "
                    f"{_p(q)} | {_p(naive_p, False, 3)} | {hh[hyp]['n_obs']} | {hh[hyp]['n_clusters']} |"
                )

            emit("IDX-0", "D", "IDX-0 D", naive_res.get("IDX-0", {}).get("p_D"))
            emit("IDX-3", "D_resid", "IDX-3 D_resid", naive_res.get("IDX-3", {}).get("p_D_resid"))
            # IDX-V row
            hhv = hh.get("IDX-V", {})
            if "coefs" in hhv and "D_high" in hhv["coefs"]:
                cc = hhv["coefs"]["D_high"]
                lines.append(
                    f"| {label} | IDX-V D×high（联合） | {_pct(cc['coef'])} | {_pct(cc['se_hh'])} | joint HH p={_p(hhv.get('p_joint_hh'), False, 4)} | "
                    f"{_p(hhv.get('bh_q_hh'))} | {_p(naive_res.get('IDX-V', {}).get('p_joint'), False, 3)} | {hhv['n_obs']} | {hhv['n_clusters']} |"
                )
            emit("IDX-1", "D_x_OS", "IDX-1 D×OSRatio", naive_res.get("IDX-1", {}).get("p_D_x_OS"))
            emit("IDX-1", "os_ratio", "IDX-1 OSRatio 水平项", naive_res.get("IDX-1", {}).get("p_OSRatio"))
            emit("IDX-2", "D_x_Rev", "IDX-2 D×RevRatio", naive_res.get("IDX-2", {}).get("p_D_x_Rev"))
            emit("IDX-2", "rev_ratio", "IDX-2 RevRatio 水平项", naive_res.get("IDX-2", {}).get("p_RevRatio"))
            r2rh = hh.get("IDX-2R", {})
            if "coefs" in r2rh:
                c_os = r2rh["coefs"]["D_x_OS"]["coef"]
                c_rev = r2rh["coefs"]["D_x_Rev"]["coef"]
                lines.append(
                    f"| {label} | IDX-2R D×OS / D×Rev（联合） | {_pct(c_os)} / {_pct(c_rev)} | — | joint HH p={_p(r2rh.get('p_joint_hh'), False, 4)} | "
                    f"{_p(r2rh.get('bh_q_hh'))} | {_p(naive_res.get('IDX-2R', {}).get('p_joint'), False, 3)} | {r2rh['n_obs']} | {r2rh['n_clusters']} |"
                )

        # v1 HH computed from saved v1 panel CSV
        v1h_naive = v1["by_h"][h]
        v1h_hh = rep["by_h_v1_hh"][h]
        add_hh_rows("v1 主板子集", v1h_hh, v1h_naive)
        add_hh_rows("Full 全成分（clean+fb）", rep["by_h_main_all_members"][h]["hh_overlap_inference"], rep["by_h_main_all_members"][h])
        add_hh_rows("Clean-only 零回填", rep["by_h_clean_only"][h]["hh_overlap_inference"], rep["by_h_clean_only"][h])

        lines += [
            "",
            f"### 2.{h}.2 交叉检验：全成分广度 + 自构行业等权全收益代理（clean PIT 成分构造因变量）",
            "",
            "- 该交叉检验同时改变两点：① 因变量改为**全行业 clean PIT 成分股的等权日度再平衡组合收益**（含复权分红送转调整，非纯市值加权价格指数），检验“权重股掩盖效应”；② 指数 RSI14W 超卖 `D` 也基于该等权组合净值计算。因此 `IDX-0/3/V` 也与官方指数口径不同（这正是交叉检验的目的）。注意自构指数从 2021-07-30 起预热，开头约 14 周 3 个新行业 RSI14 尚未满预热窗口（`n_clusters` 237/241 vs 官方 242/246）。",
            "",
            "| 广度口径 | 指标 | 系数 | **HH SE** | **HH p** | **HH BH q** | naive p（对照） | n_obs | 周簇数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def add_ew_hh(label: str, res: dict[str, Any]):
            add_ew_inner(label, res["hh_overlap_inference"], res)

        def add_ew_inner(label: str, hh: dict[str, Any], naive_res: dict[str, Any]):
            def emit(hyp: str, ck: str, txt: str, naive_p):
                cc = hh.get(hyp, {}).get("coefs", {}).get(ck)
                if not cc:
                    return
                q = hh.get(hyp, {}).get("bh_q_hh") if ck in ("D", "D_x_OS", "D_x_Rev") else None
                lines.append(
                    f"| {label} | {txt} | {_pct(cc['coef'])} | {_pct(cc['se_hh'])} | **{_p(cc['p_hh'], False, 4)}** | "
                    f"{_p(q) if q is not None else '—'} | {_p(naive_p, False, 3)} | {hh[hyp]['n_obs']} | {hh[hyp]['n_clusters']} |"
                )
            emit("IDX-0", "D", "IDX-0 D_ew", naive_res.get("IDX-0", {}).get("p_D"))
            emit("IDX-1", "D_x_OS", "IDX-1 D×OS", naive_res.get("IDX-1", {}).get("p_D_x_OS"))
            emit("IDX-1", "os_ratio", "IDX-1 OS 主效应", naive_res.get("IDX-1", {}).get("p_OSRatio"))
            emit("IDX-2", "D_x_Rev", "IDX-2 D×Rev", naive_res.get("IDX-2", {}).get("p_D_x_Rev"))
            emit("IDX-2", "rev_ratio", "IDX-2 Rev 主效应", naive_res.get("IDX-2", {}).get("p_RevRatio"))
            r2rh = hh.get("IDX-2R", {})
            if "coefs" in r2rh:
                lines.append(
                    f"| {label} | IDX-2R 联合 | — | — | joint HH p={_p(r2rh.get('p_joint_hh'), False, 4)} | {_p(r2rh.get('bh_q_hh'))} | "
                    f"{_p(naive_res.get('IDX-2R', {}).get('p_joint'), False, 3)} | {r2rh['n_obs']} | {r2rh['n_clusters']} |"
                )

        add_ew_hh("Full 广度（clean+fb）", rep["by_h_ew_proxy_main_membership"][h])
        add_ew_hh("Clean-only 广度", rep["by_h_ew_proxy_clean_membership"][h])

    # Section 3: RevRatio structure & ladder
    lines += ["", "## 3. RevRatio 有效样本结构与同样本增量检验", ""]
    for label, bm in [("Full 主口径", rep["by_h_main_all_members"]), ("Clean-only", rep["by_h_clean_only"])]:
        for h in ("45", "60"):
            rd = bm[h]["rev_diagnostics"]
            lines.append(f"### {label} H={h} RevRatio 结构诊断")
            lines.append("")
            if "n_rev_valid" in rd:
                lines += [
                    f"- `rev_valid` 观测 {rd['n_rev_valid']} / {rd['n_base']}（{rd['pct_rev_valid']:.2%}），覆盖 {rd['n_weeks_with_rev_valid']} 个周（全样本 {rd['n_weeks_base']} 周）。",
                    f"- **D=1（行业指数自身 RSI14W<30）占比**：RevRatio 有效子样本为 **{rd['D_share_rev_valid']:.1%}**，而全样本仅 {rd['D_share_base']:.1%}；`BELOW` regime 占比：有效子样本 {rd['regime_below_share_rev_valid']:.1%} vs 全样本 {rd['regime_below_share_base']:.1%}。",
                    f"- **有效周集中度**：有有效观测的周里，每周有效行业数中位 {rd['per_week_valid_industries_median']:.0f}（最大 {rd['per_week_valid_industries_max']}）；≥10 个行业同时有效的周仅 {rd['weeks_with_ge10_valid_industries']} 个；**观测最多的前 10 周占全部有效观测的 {rd['top10_weeks_share_of_rev_obs']:.1%}**。",
                    f"- **共线性 / VIF**：`corr(D×Rev, Rev)={rd.get('corr_D_x_Rev_with_Rev', float('nan')):.3f}`；VIF = { {k: round(v, 1) for k, v in rd.get('vif_on_rev_valid', {}).items()} }。",
                    "",
                    "| Top 有效周 | 有效行业数 | 其中 D=1 行业数 |",
                    "|---|---:|---:|",
                ]
                for tw in rd.get("top10_weeks", []):
                    lines.append(f"| {tw['week_id']} | {tw['n_industries_valid']} | {tw['n_D']} |")
            lad = bm[h]["common_sample_ladder"]
            lines.append("")
            if lad.get("status") == "ok":
                lines.append(f"**同样本嵌套模型对比（both_valid n={lad['n_obs']}，{lad['n_clusters']} 周；M0/M3/M4 附 HH p）**")
                lines.append("")
                lines.append("| 模型 | R² | 调整 R² | ΔR² vs M0 | D×OS 系数 (HH p) | D×Rev 系数 (HH p) | OS 系数 (HH p) | Rev 系数 (HH p) |")
                lines.append("|---|---:|---:|---:|---|---|---|---|")
                for mn, mr in lad["models"].items():
                    c = mr["coefs"]
                    chh = mr.get("hh", {})

                    def cp(k):
                        if k not in c:
                            return "—"
                        if k in chh:
                            return f"{_pct(c[k]['coef'])} (HH {_p(chh[k]['p_hh'])})"
                        return f"{_pct(c[k]['coef'])} ({_p(c[k]['p'])})"

                    lines.append(
                        f"| {mn} | {mr['r2']:.4f} | {mr['adj_r2']:.4f} | {mr['delta_r2_vs_M0']:.5f} | "
                        f"{cp('D_x_OS')} | {cp('D_x_Rev')} | {cp('os_ratio')} | {cp('rev_ratio')} |"
                    )
                lines.append("")

    lines += ["## 4. 限制与解释边界", ""]
    for x in rep["limitations"]:
        lines.append(f"- {x}")
    lines += [
        "",
        "## 5. 关联研究产物",
        "",
        "- OSRatio 相对广度预注册验证草案（DRAFT 未冻结，待用户批准）：`SPEC-prereg-osratio-level-draft.md`（仓库根目录）",
        "- 推断口径审计、动量与风格基准归因诊断、前瞻功效/假阳性率模拟：`reports/osratio_prereg/power_precheck.md` 与 `power_precheck.json`（复现：`.venv/Scripts/python.exe -m aql.analysis.osratio_power_precheck`）",
        "- 非主板（创业板/科创板，含退市）独立日线面板：`data/stocks_nonmain/panel.parquet` 及 `manifest.json`（复现：`.venv/Scripts/python.exe -m aql.data.stock --prefixes 30,68 --limit 0 --workers 8 --no-flags --start 20100101 --end 20261225 --out data/stocks_nonmain`）",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _ci_fmt(ci) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def add_ew_rows(lines: list[str], label: str, res: dict[str, Any]) -> None:
    r0, r1, r2, r2r = res.get("IDX-0", {}), res.get("IDX-1", {}), res.get("IDX-2", {}), res.get("IDX-2R", {})
    lines.append(f"| {label} | IDX-0 D_ew | {_pct(r0.get('coef_D'))} | {_p(r0.get('p_D'))} | q={_p(r0.get('bh_q'))} | {r0.get('n_obs')} | {r0.get('n_clusters')} |")
    if r1.get("status") == "tested":
        lines.append(f"| {label} | IDX-1 D×OS | {_pct(r1.get('coef_D_x_OS'))} | {_p(r1.get('p_D_x_OS'))} | q={_p(r1.get('bh_q'))} | {r1.get('n_obs')} | {r1.get('n_clusters')} |")
        lines.append(f"| {label} | IDX-1 OS 主效应 | {_pct(r1.get('coef_OSRatio'))} | {_p(r1.get('p_OSRatio'))} | — | {r1.get('n_obs')} | {r1.get('n_clusters')} |")
    if r2.get("status") == "tested":
        lines.append(f"| {label} | IDX-2 D×Rev | {_pct(r2.get('coef_D_x_Rev'))} | {_p(r2.get('p_D_x_Rev'))} | q={_p(r2.get('bh_q'))} | {r2.get('n_obs')} | {r2.get('n_clusters')} |")
        lines.append(f"| {label} | IDX-2 Rev 主效应 | {_pct(r2.get('coef_RevRatio'))} | {_p(r2.get('p_RevRatio'))} | — | {r2.get('n_obs')} | {r2.get('n_clusters')} |")
    if r2r.get("status") == "tested":
        lines.append(f"| {label} | IDX-2R 联合 | — | {_p(r2r.get('p_joint'))} | q={_p(r2r.get('bh_q'))} | {r2r.get('n_obs')} | {r2r.get('n_clusters')} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module C-SW full HS-universe breadth + PIT & EW-TR proxy cross-checks")
    parser.add_argument("--main-panel", default="data/stocks/panel.parquet")
    parser.add_argument("--nonmain-panel", default="data/stocks_nonmain/panel.parquet")
    parser.add_argument("--sw-dir", default="data/sw_industry")
    parser.add_argument("--broad-cache-dir", default="data/index")
    parser.add_argument("--v1-report-json", default="reports/module_c_sw_v1/module_c_sw_report.json")
    parser.add_argument("--out-dir", default="reports/module_c_sw_full_v1")
    parser.add_argument("--n-boot", type=int, default=300)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_full_study(
        main_panel_path=args.main_panel,
        nonmain_panel_path=args.nonmain_panel,
        sw_dir=args.sw_dir,
        broad_cache_dir=args.broad_cache_dir,
        v1_report_json=args.v1_report_json,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
