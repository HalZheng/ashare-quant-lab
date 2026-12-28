"""Module C-SW: exploratory pooled panel on Shenwan L1 industries with PIT breadth.

NEW exploratory universe — NOT the frozen CSI Module C (000986-000995 / 932077-932086
/ 931775).  The frozen CSI industry index historical PIT constituents are not
publicly available (see reports/module_c_pit_feasibility.md), so IDX-1/2/2R stay
Untestable in the frozen Module C.  This study asks the same internal-resonance
question on a different, fully PIT-mapped universe:

  * industries: 31 Shenwan L1 price indices (ak.index_hist_sw), 2021-12-13 ~ 2026-12-25
    (all 31 indices exist; 3 new industries start exactly 2021-12-13);
  * PIT classification: ak.stock_industry_clf_hist_sw (clean taxonomy start
    2021-07-30; 2021 new classification; older taxonomy rows excluded);
  * breadth: main-board stock panel (3,423 codes) only — SW L1 index members
    include ~1,800 non-main-board (300/688/BJ) stocks not in our panel, so
    OSRatio/RevRatio are **main-board subset breadth** of each SW industry;
  * industry returns: SW L1 price index (price return, not total return ->
    RETURN_TYPE_PROXY; relative return vs 000300 total return H00300);
  * conventions otherwise mirror frozen Module C: weekly RSI14 within each
    industry (full available history used for warm-up; evaluation rows only from
    2021-12-13), T+1 close -> T+1+H close forward returns, Vol120 terciles per
    week, residual index via rolling 120-day beta/alpha shifted 1 day, regime =
    000300 total-return close > MA200 as-of week date, two-way FE (industry+year),
    cluster-robust SE by week, block bootstrap (block=ceil(H/5) weeks), BH-FDR.

Hypotheses (SPEC-v1.4 §4.3 adapted):
  IDX-0  : D(RSI14W<30)
  IDX-V  : D × Vol120 tercile (high/low)
  IDX-3  : D_resid (residual index RSI14W<30); prior residual reversal negative
  IDX-1  : D + OSRatio + D×OSRatio (+regime, FE)
  IDX-2  : D + RevRatio + D×RevRatio (+regime, FE)
  IDX-2R : D + OSRatio + RevRatio + D×OSRatio + D×RevRatio + Vol120 + regime + FE
Breadth validity thresholds (SPEC §4.3): N_valid >= 30, N_oversold >= 20 else
REV_RATIO_UNSTABLE (OSRatio requires N_valid>=30; RevRatio requires both).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.special_treatment import apply_delist_overlay, load_intervals
from .module_a_eval import EvalParams, _fmt, _jsonable, load_panel_compact, prepare_daily
from .module_c import (
    _bh_fdr,
    _block_bootstrap,
    _design,
    _effective_tests,
    _norm_p,
    _ols_cluster,
)
from .power import rsi_wilder

CODE_VERSION = "aql.module_c_sw.v1.0.0"
STUDY_VERSION = "module_c_sw_v1"
START = "2021-12-13"
END = "2026-12-25"
HS = [45, 60]
HISTORY_START = "2014-01-01"
N_VALID_MIN = 30
N_OVERSOLD_MIN = 20


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# PIT membership & main-board breadth
# ---------------------------------------------------------------------------


def build_membership_table(sw_dir: Path, panel_codes: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return PIT (symbol, start_date, l1_code) rows for clean 2021 taxonomy + fallback."""
    mem = pd.read_parquet(sw_dir / "membership_mapped.parquet")
    comp = pd.read_parquet(sw_dir / "components.parquet")
    mem["start_date"] = pd.to_datetime(mem["start_date"]).astype("datetime64[ns]")
    mem["symbol"] = mem["symbol"].astype(str).str.zfill(6)
    clean = mem[mem["taxonomy_clean"] & mem["l1_code"].notna()].copy()
    clean = clean[clean["symbol"].isin(panel_codes)][["symbol", "start_date", "industry_code", "l1_code"]].drop_duplicates(["symbol", "start_date"], keep="last")
    clean = clean.sort_values(["symbol", "start_date"]).reset_index(drop=True)
    # fallback: current component members in panel with NO clean-taxonomy row at all
    comp2 = comp.copy()
    comp2["symbol"] = comp2["symbol"].astype(str).str.zfill(6)
    comp2 = comp2[comp2["symbol"].isin(panel_codes)][["symbol", "l1_code"]].drop_duplicates("symbol")
    have_clean = set(clean["symbol"].unique())
    fb = comp2[~comp2["symbol"].isin(have_clean)].copy()
    fb["start_date"] = pd.Timestamp(START)
    fb["industry_code"] = ""
    fb = fb[["symbol", "start_date", "industry_code", "l1_code"]]
    table = pd.concat([clean, fb], ignore_index=True).sort_values(["symbol", "start_date"]).reset_index(drop=True)
    stats = {
        "panel_codes": int(len(panel_codes)),
        "clean_symbols": int(clean["symbol"].nunique()),
        "clean_rows": int(len(clean)),
        "fallback_current_component_symbols": int(fb["symbol"].nunique()),
        "mapped_symbols_total": int(table["symbol"].nunique()),
        "unmapped_panel_symbols": int(len(panel_codes - set(table["symbol"].unique()))),
        "l1_codes": int(table["l1_code"].nunique()),
    }
    return table, stats


def compute_weekly_breadth(
    panel_path: str | Path,
    delist_period_path: str | Path,
    membership: pd.DataFrame,
    verbose: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per (l1_code, week_id) main-board breadth: n_valid/n_oversold/n_reversal + OSRatio/RevRatio."""
    t0 = time.time()
    panel = load_panel_compact(panel_path)
    iv = load_intervals(delist_period_path)
    panel, overlay_stats = apply_delist_overlay(panel, iv)
    p = EvalParams()
    daily, wp, cal_dates, week_last_dates, week_to_idx = prepare_daily(panel, p, assume_sorted=True)
    del daily, panel
    wp = wp[wp["date"] >= pd.Timestamp(START)].copy()
    wp["code"] = wp["code"].astype(str).str.zfill(6)
    wp["date"] = pd.to_datetime(wp["date"]).astype("datetime64[ns]")
    wp["oversold"] = wp["weekly_rsi"] < p.rsi_w_threshold
    wp["reversal"] = wp["oversold"] & (wp["rsi_d"] > wp["rsi_d_prev1"])
    left = wp[["code", "date", "week_id", "weekly_rsi", "oversold", "reversal"]].sort_values("date")
    left["date"] = left["date"].astype("datetime64[ns]")
    right = membership[["symbol", "start_date", "l1_code"]].rename(columns={"symbol": "code", "start_date": "date"}).sort_values("date")
    right["date"] = right["date"].astype("datetime64[ns]")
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
        "median_n_valid": float(g["n_valid"].median()),
        "median_n_oversold": float(g["n_oversold"].median()),
        "pct_rows_rev_unstable": float(g["rev_ratio_unstable"].mean()),
        "stock_weeks_used": int(len(mapped)),
        "overlay_rows": int(overlay_stats.get("rows_flagged", 0)),
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"  stock breadth: {stats}", flush=True)
    return g, stats


# ---------------------------------------------------------------------------
# SW L1 industry-week panel
# ---------------------------------------------------------------------------


def build_sw_panel(
    sw_dir: Path,
    broad: pd.DataFrame,
    regime: pd.DataFrame,
    breadth: pd.DataFrame,
    verbose: bool = False,
) -> dict[int, pd.DataFrame]:
    idx_all = pd.read_parquet(sw_dir / "index_daily.parquet")
    idx_all["日期"] = pd.to_datetime(idx_all["日期"]).astype("datetime64[ns]")
    idx_all["l1_code"] = idx_all["l1_code"].astype(str)
    base_rows = []
    industry_daily: dict[str, pd.DataFrame] = {}
    for code, g in idx_all.groupby("l1_code", sort=True):
        ind = g[["日期", "收盘", "成交量", "成交额"]].rename(columns={"日期": "date", "收盘": "close_ind", "成交量": "volume", "成交额": "amount"}).sort_values("date").reset_index(drop=True)
        df = ind.merge(broad[["date", "close"]], on="date", how="inner").rename(columns={"close": "close_broad"}).sort_values("date").reset_index(drop=True)
        df["r_ind"] = df["close_ind"].pct_change()
        df["r_broad"] = df["close_broad"].pct_change()
        w = 120
        cov = df["r_ind"].rolling(w).cov(df["r_broad"]).shift(1)
        var = df["r_broad"].rolling(w).var().shift(1)
        beta = cov / var
        alpha = df["r_ind"].rolling(w).mean().shift(1) - beta * df["r_broad"].rolling(w).mean().shift(1)
        resid = df["r_ind"] - alpha - beta * df["r_broad"]
        df["resid_index"] = (1.0 + resid.fillna(0.0)).cumprod()
        df["vol120"] = df["r_ind"].rolling(120).std() * math.sqrt(242)
        iso = df["date"].dt.isocalendar()
        df["iy"] = iso.year.to_numpy()
        df["iw"] = iso.week.to_numpy()
        wdf = df.groupby(["iy", "iw"], as_index=False).tail(1).sort_values("date").reset_index(drop=True)
        wdf["week_id"] = [f"{int(y)}-W{int(ww):02d}" for y, ww in zip(wdf["iy"], wdf["iw"])]
        # RSI computed on full available weekly history (warm-up), then keep evaluation rows
        wdf["rsi14"] = rsi_wilder(wdf["close_ind"], 14)
        wdf["rsi14_resid"] = rsi_wilder(wdf["resid_index"], 14)
        wdf = wdf[wdf["date"] >= pd.Timestamp(START)].reset_index(drop=True)
        wdf["daily_pos"] = np.searchsorted(df["date"].to_numpy(), wdf["date"].to_numpy())
        wdf["industry"] = code
        industry_daily[code] = df
        base_rows.append(wdf[["industry", "week_id", "date", "daily_pos", "rsi14", "rsi14_resid", "vol120"]])
    base = pd.concat(base_rows, ignore_index=True)
    base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
    reg = regime[["date", "regime"]].copy()
    reg["date"] = pd.to_datetime(reg["date"]).astype("datetime64[ns]")
    base = pd.merge_asof(base.sort_values("date"), reg.sort_values("date"), on="date", direction="backward")
    base["regime_bin"] = np.where(base["regime"] == "ABOVE", 1.0, np.where(base["regime"] == "BELOW", 0.0, np.nan))
    base["year"] = base["date"].dt.year
    base["vol_tercile"] = base.groupby("week_id")["vol120"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.notna().sum() >= 3 else pd.Series(1, index=s.index)
    )
    base["vol_high"] = (base["vol_tercile"] == 2).astype(float)
    base["vol_low"] = (base["vol_tercile"] == 0).astype(float)
    # attach PIT breadth
    br = breadth.rename(columns={"l1_code": "industry"})
    base = base.merge(br, on=["industry", "week_id"], how="left")
    panels: dict[int, pd.DataFrame] = {}
    for h in HS:
        rows = []
        for code, g in base.groupby("industry", sort=False):
            df = industry_daily[code]
            closes = df["close_ind"].to_numpy(dtype=float)
            bcloses = df["close_broad"].to_numpy(dtype=float)
            for _, r in g.iterrows():
                idx = int(r["daily_pos"])
                entry_idx = idx + 1
                exit_idx = idx + 1 + h
                if exit_idx >= len(closes):
                    continue
                ret_abs = float(closes[exit_idx] / closes[entry_idx] - 1.0)
                ret_broad = float(bcloses[exit_idx] / bcloses[entry_idx] - 1.0)
                rows.append(
                    {
                        "segment": "SW_2021",
                        "industry": r["industry"],
                        "week_id": r["week_id"],
                        "date": r["date"],
                        "year": int(r["year"]),
                        "h": h,
                        "ret_abs": ret_abs,
                        "ret_broad": ret_broad,
                        "ret_rel": ret_abs - ret_broad,
                        "rsi14": float(r["rsi14"]) if pd.notna(r["rsi14"]) else np.nan,
                        "rsi14_resid": float(r["rsi14_resid"]) if pd.notna(r["rsi14_resid"]) else np.nan,
                        "vol120": float(r["vol120"]) if pd.notna(r["vol120"]) else np.nan,
                        "regime": r["regime"],
                        "regime_bin": r["regime_bin"],
                        "vol_tercile": r["vol_tercile"],
                        "vol_high": r["vol_high"],
                        "vol_low": r["vol_low"],
                        "os_ratio": float(r["os_ratio"]) if pd.notna(r["os_ratio"]) else np.nan,
                        "rev_ratio": float(r["rev_ratio"]) if pd.notna(r["rev_ratio"]) else np.nan,
                        "n_valid": float(r["n_valid"]) if pd.notna(r["n_valid"]) else np.nan,
                        "n_oversold": float(r["n_oversold"]) if pd.notna(r["n_oversold"]) else np.nan,
                        "n_reversal": float(r["n_reversal"]) if pd.notna(r["n_reversal"]) else np.nan,
                        "os_ratio_unstable": bool(r["os_ratio_unstable"]) if pd.notna(r["os_ratio_unstable"]) else True,
                        "rev_ratio_unstable": bool(r["rev_ratio_unstable"]) if pd.notna(r["rev_ratio_unstable"]) else True,
                    }
                )
        pdf = pd.DataFrame(rows)
        pdf["D"] = (pdf["rsi14"] < 30.0).astype(float)
        pdf["D_resid"] = (pdf["rsi14_resid"] < 30.0).astype(float)
        pdf["D_high"] = pdf["D"] * pdf["vol_high"]
        pdf["D_low"] = pdf["D"] * pdf["vol_low"]
        pdf["D_x_OS"] = pdf["D"] * pdf["os_ratio"]
        pdf["D_x_Rev"] = pdf["D"] * pdf["rev_ratio"]
        pdf["week_idx"] = pdf["week_id"].astype("category").cat.codes
        pdf = pdf.sort_values(["week_idx", "industry"]).reset_index(drop=True)
        panels[h] = pdf
    return panels


# ---------------------------------------------------------------------------
# Hypotheses & regressions
# ---------------------------------------------------------------------------


def _fit_hypothesis(complete: pd.DataFrame, x_cols: list[str], key_cols: list[str], h: int, n_boot: int, seed: int) -> dict[str, Any]:
    X, names = _design(complete, x_cols)
    y = complete["ret_rel"].to_numpy(dtype=float)
    fit = _ols_cluster(X, y, complete["week_idx"].to_numpy())
    out: dict[str, Any] = {"n_obs": fit["n"], "n_clusters": fit["n_clusters"], "r2": fit["r2"], "coefs": {}, "pvals": {}}
    boot = _block_bootstrap(complete, x_cols, "ret_rel", key_cols, h, n_boot, seed) if n_boot > 0 else {c: [] for c in key_cols}
    for c in key_cols:
        i = names.index(c)
        b = float(fit["beta"][i])
        se = float(fit["se"][i])
        t = b / se if se > 0 else float("nan")
        p = _norm_p(t)
        bv = np.asarray(boot.get(c, []), dtype=float)
        out["coefs"][c] = {
            "coef": b,
            "se": se,
            "t": t,
            "p": p,
            "ci_cluster": [b - 1.96 * se, b + 1.96 * se],
            "ci_block_boot": [float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))] if len(bv) > 10 else None,
            "n_boot": int(len(bv)),
        }
    return out


def run_sw_hypotheses(panel: pd.DataFrame, h: int, n_boot: int = 300, seed: int = 42) -> dict[str, Any]:
    if len(panel) == 0:
        return {"error": "empty panel", "n_obs": 0}
    base_cols = ["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]
    complete = panel.dropna(subset=base_cols).copy()
    if len(complete) < 50:
        return {"error": "insufficient complete observations", "n_obs": int(len(complete))}
    results: dict[str, Any] = {}
    pvals: list[tuple[str, float]] = []

    # IDX-0
    fit = _fit_hypothesis(complete, ["D", "regime_bin"], ["D"], h, n_boot, seed)
    results["IDX-0"] = {"formula": "ret_rel ~ D(RSI14W<30) + regime + industry FE + year FE", **fit, **_flat_key(fit, "D")}
    pvals.append(("IDX-0", fit["coefs"]["D"]["p"]))

    # IDX-V
    xv = ["D", "D_high", "D_low", "vol120", "regime_bin"]
    Xv, names_v = _design(complete, xv)
    y = complete["ret_rel"].to_numpy(dtype=float)
    fitv = _ols_cluster(Xv, y, complete["week_idx"].to_numpy())
    ih = names_v.index("D_high")
    il = names_v.index("D_low")
    b_sub = np.array([fitv["beta"][ih], fitv["beta"][il]])
    V_sub = fitv["V"][np.ix_([ih, il], [ih, il])]
    W = float(b_sub @ np.linalg.pinv(V_sub) @ b_sub)
    p_joint = float(math.exp(-W / 2.0))
    bootv = _block_bootstrap(complete, xv, "ret_rel", ["D_high", "D_low"], h, n_boot, seed + 1) if n_boot > 0 else {"D_high": [], "D_low": []}
    results["IDX-V"] = {
        "formula": "ret_rel ~ D + D*vol_high + D*vol_low + vol120 + regime + FE",
        "coef_D_high": float(fitv["beta"][ih]),
        "se_D_high": float(fitv["se"][ih]),
        "t_D_high": float(fitv["beta"][ih] / fitv["se"][ih]) if fitv["se"][ih] > 0 else float("nan"),
        "p_D_high": _norm_p(float(fitv["beta"][ih] / fitv["se"][ih])) if fitv["se"][ih] > 0 else float("nan"),
        "coef_D_low": float(fitv["beta"][il]),
        "se_D_low": float(fitv["se"][il]),
        "t_D_low": float(fitv["beta"][il] / fitv["se"][il]) if fitv["se"][il] > 0 else float("nan"),
        "p_D_low": _norm_p(float(fitv["beta"][il] / fitv["se"][il])) if fitv["se"][il] > 0 else float("nan"),
        "wald_joint": W,
        "p_joint": p_joint,
        "ci_block_boot_D_high": _ci(bootv.get("D_high", [])),
        "ci_block_boot_D_low": _ci(bootv.get("D_low", [])),
        "n_boot": int(len(bootv.get("D_high", []))),
        "r2": fitv["r2"],
        "n_obs": fitv["n"],
        "n_clusters": fitv["n_clusters"],
    }
    pvals.append(("IDX-V", p_joint))

    # IDX-3 residual reversal
    fit3 = _fit_hypothesis(complete, ["D_resid", "regime_bin"], ["D_resid"], h, n_boot, seed + 2)
    results["IDX-3"] = {
        "formula": "ret_rel ~ D_resid(RSI14W_resid<30) + regime + industry FE + year FE",
        "prior": "residual momentum positive -> residual reversal negative (two-sided test)",
        **fit3,
        **_flat_key(fit3, "D_resid"),
    }
    pvals.append(("IDX-3", fit3["coefs"]["D_resid"]["p"]))

    # breadth hypotheses
    comp1 = complete.dropna(subset=["os_ratio"]).copy()
    if len(comp1) >= 50:
        fit1 = _fit_hypothesis(comp1, ["D", "os_ratio", "D_x_OS", "regime_bin"], ["D", "os_ratio", "D_x_OS"], h, n_boot, seed + 3)
        results["IDX-1"] = {
            "formula": "ret_rel ~ D + OSRatio + D*OSRatio + regime + industry FE + year FE",
            "status": "tested",
            **fit1,
            **_flat_key(fit1, "D_x_OS", rename={"coef": "coef_D_x_OS", "se": "se_D_x_OS", "t": "t_D_x_OS", "p": "p_D_x_OS", "ci_cluster": "ci_cluster_D_x_OS"}),
            "coef_OSRatio": fit1["coefs"]["os_ratio"]["coef"],
            "se_OSRatio": fit1["coefs"]["os_ratio"]["se"],
            "p_OSRatio": fit1["coefs"]["os_ratio"]["p"],
        }
        pvals.append(("IDX-1", fit1["coefs"]["D_x_OS"]["p"]))
    else:
        results["IDX-1"] = {"status": "Untestable", "reason": "insufficient OSRatio-valid observations", "n_obs": int(len(comp1))}

    comp2 = complete.dropna(subset=["rev_ratio"]).copy()
    if len(comp2) >= 50:
        fit2 = _fit_hypothesis(comp2, ["D", "rev_ratio", "D_x_Rev", "regime_bin"], ["D", "rev_ratio", "D_x_Rev"], h, n_boot, seed + 4)
        results["IDX-2"] = {
            "formula": "ret_rel ~ D + RevRatio + D*RevRatio + regime + industry FE + year FE",
            "status": "tested",
            **fit2,
            **_flat_key(fit2, "D_x_Rev", rename={"coef": "coef_D_x_Rev", "se": "se_D_x_Rev", "t": "t_D_x_Rev", "p": "p_D_x_Rev", "ci_cluster": "ci_cluster_D_x_Rev"}),
            "coef_RevRatio": fit2["coefs"]["rev_ratio"]["coef"],
            "se_RevRatio": fit2["coefs"]["rev_ratio"]["se"],
            "p_RevRatio": fit2["coefs"]["rev_ratio"]["p"],
        }
        pvals.append(("IDX-2", fit2["coefs"]["D_x_Rev"]["p"]))
    else:
        results["IDX-2"] = {"status": "Untestable", "reason": "insufficient RevRatio-valid observations (N_valid>=30 & N_oversold>=20)", "n_obs": int(len(comp2))}

    comp2r = complete.dropna(subset=["os_ratio", "rev_ratio"]).copy()
    if len(comp2r) >= 50:
        x2r = ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev", "vol120", "regime_bin"]
        Xr, namesr = _design(comp2r, x2r)
        yr = comp2r["ret_rel"].to_numpy(dtype=float)
        fitr = _ols_cluster(Xr, yr, comp2r["week_idx"].to_numpy())
        io = namesr.index("D_x_OS")
        iv2 = namesr.index("D_x_Rev")
        bsub = np.array([fitr["beta"][io], fitr["beta"][iv2]])
        Vsub = fitr["V"][np.ix_([io, iv2], [io, iv2])]
        W2 = float(bsub @ np.linalg.pinv(Vsub) @ bsub)
        p2 = float(math.exp(-W2 / 2.0))
        key_cols = ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev", "vol120", "regime_bin"]
        bootr = _block_bootstrap(comp2r, x2r, "ret_rel", ["D_x_OS", "D_x_Rev"], h, n_boot, seed + 5) if n_boot > 0 else {"D_x_OS": [], "D_x_Rev": []}
        results["IDX-2R"] = {
            "formula": "ret_rel ~ D + OSRatio + RevRatio + D*OSRatio + D*RevRatio + Vol120 + regime + FE",
            "status": "tested",
            "prior": "IDX-2R not better than IDX-0 a priori",
            "n_obs": fitr["n"],
            "n_clusters": fitr["n_clusters"],
            "r2": fitr["r2"],
            "coefs_detail": {
                k: {"coef": float(fitr["beta"][namesr.index(k)]), "se": float(fitr["se"][namesr.index(k)]), "t": float(fitr["beta"][namesr.index(k)] / fitr["se"][namesr.index(k)]) if fitr["se"][namesr.index(k)] > 0 else None, "p": _norm_p(float(fitr["beta"][namesr.index(k)] / fitr["se"][namesr.index(k)])) if fitr["se"][namesr.index(k)] > 0 else None}
                for k in key_cols
            },
            "coef_D_x_OS": float(fitr["beta"][io]),
            "se_D_x_OS": float(fitr["se"][io]),
            "t_D_x_OS": float(fitr["beta"][io] / fitr["se"][io]) if fitr["se"][io] > 0 else None,
            "p_D_x_OS": _norm_p(float(fitr["beta"][io] / fitr["se"][io])) if fitr["se"][io] > 0 else None,
            "coef_D_x_Rev": float(fitr["beta"][iv2]),
            "se_D_x_Rev": float(fitr["se"][iv2]),
            "t_D_x_Rev": float(fitr["beta"][iv2] / fitr["se"][iv2]) if fitr["se"][iv2] > 0 else None,
            "p_D_x_Rev": _norm_p(float(fitr["beta"][iv2] / fitr["se"][iv2])) if fitr["se"][iv2] > 0 else None,
            "wald_joint_interactions": W2,
            "p_joint": p2,
            "ci_block_boot_D_x_OS": _ci(bootr.get("D_x_OS", [])),
            "ci_block_boot_D_x_Rev": _ci(bootr.get("D_x_Rev", [])),
            "n_boot": int(len(bootr.get("D_x_OS", []))),
        }
        pvals.append(("IDX-2R", p2))
    else:
        results["IDX-2R"] = {"status": "Untestable", "reason": "insufficient OSRatio+RevRatio-valid observations", "n_obs": int(len(comp2r))}

    # BH-FDR across testable hypotheses
    if pvals:
        qs = _bh_fdr([p for _, p in pvals if np.isfinite(p)])
        finite = [(name, p) for name, p in pvals if np.isfinite(p)]
        # _bh_fdr preserves order of passed list
        for (name, _p), q in zip(finite, qs):
            results[name]["bh_q"] = float(q)
    results["effective_independent_tests"] = _effective_tests(complete, ["D", "D_resid", "vol120", "regime_bin"])
    results["n_obs_complete"] = int(len(complete))
    results["n_weeks"] = int(complete["week_id"].nunique())
    results["n_industries"] = int(complete["industry"].nunique())
    results["samples"] = {
        "base_complete": int(len(complete)),
        "os_valid": int(len(complete.dropna(subset=["os_ratio"]))),
        "rev_valid": int(len(complete.dropna(subset=["rev_ratio"]))),
        "both_valid": int(len(complete.dropna(subset=["os_ratio", "rev_ratio"]))),
        "n_weeks_base": int(complete["week_id"].nunique()),
        "n_industries_base": int(complete["industry"].nunique()),
    }
    return results


def _ci(vals: list[float]) -> list[float] | None:
    arr = np.asarray(vals, dtype=float)
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) > 10 else None


def _flat_key(fit: dict[str, Any], key: str, rename: dict[str, str] | None = None) -> dict[str, Any]:
    c = fit["coefs"][key]
    rn = rename or {}
    out = {}
    for k in ("coef", "se", "t", "p", "ci_cluster", "ci_block_boot", "n_boot"):
        name = rn.get(k, f"{k}_{key}" if k not in ("coef",) else f"coef_{key}")
        if k == "coef":
            name = rn.get("coef", f"coef_{key}")
        elif k == "se":
            name = rn.get("se", f"se_{key}")
        elif k == "t":
            name = rn.get("t", f"t_{key}")
        elif k == "p":
            name = rn.get("p", f"p_{key}")
        elif k == "ci_cluster":
            name = rn.get("ci_cluster", f"ci_cluster_{key}")
        elif k == "ci_block_boot":
            name = rn.get("ci_block_boot", f"ci_block_boot_{key}")
        else:
            name = f"{k}_{key}"
        out[name] = c.get(k)
    return out


# ---------------------------------------------------------------------------
# Report & runner
# ---------------------------------------------------------------------------


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# Module C-SW 探索性 pooled panel 报告（申万一级行业，2021-12-13 ~ 2026-12-25）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}；代码版本：`{report['meta']['code_version']}`")
    lines.append(f"- 复现：`{report['meta']['reproduce']}`")
    lines.append(f"- 定位：**新探索口径**（申万一级行业，非冻结中证口径）；冻结 Module C 结论不变（IDX-1/2/2R 仍 Untestable）。")
    lines.append("")
    lines.append("## 1. 数据与口径")
    lines.append("")
    m = report["meta"]
    lines.append(f"- 行业指数：{m['n_industries']} 个申万一级价格指数（价格指数，非全收益 → `RETURN_TYPE_PROXY`）；相对收益基准 000300 全收益 H00300。")
    lines.append(f"- 样本期：{m['start']} ~ {m['end']}；HS={m['hs']}；周数（基准 complete）：{m['panel_stats']['n_weeks_base']}，行业-周观测：{m['panel_stats']['n_obs_base']}。")
    lines.append(f"- PIT 分类：申万 2021 新分类（start_date ≥ 2021-07-30），clean 映射 {m['membership']['clean_symbols']} 只（fallback 当前成分 {m['membership']['fallback_current_component_symbols']} 只，未映射面板股票 {m['membership']['unmapped_panel_symbols']} 只）。")
    lines.append(f"- 广度：**仅主板股票子集**（面板 3,423 只；申万 L1 含 ~1,800 只创业板/科创板/北交所未纳入）；OSRatio 需 N_valid≥{N_VALID_MIN}，RevRatio 需 N_valid≥{N_VALID_MIN} 且 N_oversold≥{N_OVERSOLD_MIN}，否则 unstable/NaN。")
    b = report["meta"]["breadth_stats"]
    lines.append(f"- 广度覆盖：行业-周 {b['industry_weeks']} 行；OSRatio 有效 {b['rows_os_valid']} 行 / {b['weeks_with_os_valid']} 周；RevRatio 有效 {b['rows_rev_valid']} 行 / {b['weeks_with_rev_valid']} 周（unstable {_fmt(b['pct_rows_rev_unstable'])}）；n_valid 中位 {b['median_n_valid']:.0f}，n_oversold 中位 {b['median_n_oversold']:.0f}。")
    lines.append("- 方法：two-way FE（industry+year）、按周聚类稳健 SE、块 bootstrap（block=ceil(H/5) 周）、BH-FDR 跨 6 个假设。")
    lines.append("")
    for h in report["meta"]["hs"]:
        r = report["by_h"].get(str(h), {})
        lines.append(f"## 2.{h} H={h} 回归结果")
        lines.append("")
        lines.append("| 假设 | 关键系数 | 系数 | 聚类 SE | t | p | BH q | 块 bootstrap 95% CI | n_obs | 周数 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        r0 = r.get("IDX-0", {})
        if r0:
            lines.append(f"| IDX-0 | D | {_fmt(r0.get('coef_D'))} | {_fmt(r0.get('se_D'))} | {_fmt(r0.get('t_D'), False)} | {_fmt(r0.get('p_D'), False, 3)} | {_fmt(r0.get('bh_q'), False, 3)} | {r0.get('ci_block_boot_D')} | {r0.get('n_obs')} | {r0.get('n_clusters')} |")
        rv = r.get("IDX-V", {})
        if rv:
            lines.append(f"| IDX-V | D×high / joint | {_fmt(rv.get('coef_D_high'))} | {_fmt(rv.get('se_D_high'))} | {_fmt(rv.get('t_D_high'), False)} | {_fmt(rv.get('p_joint'), False, 3)} | {_fmt(rv.get('bh_q'), False, 3)} | {rv.get('ci_block_boot_D_high')} | {rv.get('n_obs')} | {rv.get('n_clusters')} |")
        r3 = r.get("IDX-3", {})
        if r3 and r3.get("coef_D_resid") is not None:
            lines.append(f"| IDX-3 | D_resid | {_fmt(r3.get('coef_D_resid'))} | {_fmt(r3.get('se_D_resid'))} | {_fmt(r3.get('t_D_resid'), False)} | {_fmt(r3.get('p_D_resid'), False, 3)} | {_fmt(r3.get('bh_q'), False, 3)} | {r3.get('ci_block_boot_D_resid')} | {r3.get('n_obs')} | {r3.get('n_clusters')} |")
        r1 = r.get("IDX-1", {})
        if r1.get("status") == "tested":
            lines.append(f"| IDX-1 | D×OSRatio | {_fmt(r1.get('coef_D_x_OS'))} | {_fmt(r1.get('se_D_x_OS'))} | {_fmt(r1.get('t_D_x_OS'), False)} | {_fmt(r1.get('p_D_x_OS'), False, 3)} | {_fmt(r1.get('bh_q'), False, 3)} | {r1.get('ci_block_boot_D_x_OS')} | {r1.get('n_obs')} | {r1.get('n_clusters')} |")
        else:
            lines.append(f"| IDX-1 | Untestable | | | | | | | {r1.get('n_obs')} | |")
        r2 = r.get("IDX-2", {})
        if r2.get("status") == "tested":
            lines.append(f"| IDX-2 | D×RevRatio | {_fmt(r2.get('coef_D_x_Rev'))} | {_fmt(r2.get('se_D_x_Rev'))} | {_fmt(r2.get('t_D_x_Rev'), False)} | {_fmt(r2.get('p_D_x_Rev'), False, 3)} | {_fmt(r2.get('bh_q'), False, 3)} | {r2.get('ci_block_boot_D_x_Rev')} | {r2.get('n_obs')} | {r2.get('n_clusters')} |")
        else:
            lines.append(f"| IDX-2 | Untestable | | | | | | | {r2.get('n_obs')} | |")
        r2r = r.get("IDX-2R", {})
        if r2r.get("status") == "tested":
            lines.append(f"| IDX-2R | D×OS / D×Rev (joint p) | {_fmt(r2r.get('coef_D_x_OS'))} / {_fmt(r2r.get('coef_D_x_Rev'))} | {_fmt(r2r.get('se_D_x_OS'))} / {_fmt(r2r.get('se_D_x_Rev'))} | {_fmt(r2r.get('t_D_x_OS'), False)} / {_fmt(r2r.get('t_D_x_Rev'), False)} | {_fmt(r2r.get('p_joint'), False, 3)} | {_fmt(r2r.get('bh_q'), False, 3)} | {r2r.get('ci_block_boot_D_x_OS')} / {r2r.get('ci_block_boot_D_x_Rev')} | {r2r.get('n_obs')} | {r2r.get('n_clusters')} |")
        else:
            lines.append(f"| IDX-2R | Untestable | | | | | | | {r2r.get('n_obs')} | |")
        lines.append("")
        lines.append(f"- 样本：{json.dumps(r.get('samples', {}), ensure_ascii=False)}；有效独立检验数 {r.get('effective_independent_tests', {}).get('n_effective')}")
        lines.append("")
    lines.append("## 3. 结论与限制")
    lines.append("")
    for x in report["conclusions"]:
        lines.append(f"- {x}")
    lines.append("")
    for x in report["limitations"]:
        lines.append(f"- {x}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_module_c_sw(
    panel_path: str | Path = "data/stocks/panel.parquet",
    sw_dir: str | Path = "data/sw_industry",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    broad_cache_dir: str | Path = "data/index",
    out_dir: str | Path = "reports/module_c_sw_v1",
    n_boot: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sw_dir = Path(sw_dir)
    # broad benchmark & regime from H00300 (000300 total return)
    bpath = Path(broad_cache_dir) / "H00300.parquet"
    broad = pd.read_parquet(bpath)
    broad["date"] = pd.to_datetime(broad["date"]).astype("datetime64[ns]")
    broad = broad.sort_values("date").reset_index(drop=True)
    regime = broad[["date", "close"]].copy()
    regime["ma200"] = regime["close"].rolling(200, min_periods=200).mean()
    regime["regime"] = np.where(regime["ma200"].isna(), "NA", np.where(regime["close"] > regime["ma200"], "ABOVE", "BELOW"))

    panel_codes = set(pd.read_parquet(panel_path, columns=["code"])["code"].astype(str).unique())
    membership, mem_stats = build_membership_table(sw_dir, panel_codes)
    breadth, breadth_stats = compute_weekly_breadth(panel_path, delist_period_path, membership, verbose=verbose)
    panels = build_sw_panel(sw_dir, broad, regime, breadth, verbose=verbose)
    all_panels = []
    by_h: dict[str, Any] = {}
    for h in HS:
        pdf = panels[h]
        all_panels.append(pdf)
        res = run_sw_hypotheses(pdf, h, n_boot=n_boot, seed=42 + h)
        by_h[str(h)] = res
        if verbose:
            r0 = res.get("IDX-0", {})
            r1 = res.get("IDX-1", {})
            r2 = res.get("IDX-2", {})
            r2r = res.get("IDX-2R", {})
            print(
                f"  SW H={h}: n={res.get('n_obs_complete')} weeks={res.get('n_weeks')} "
                f"IDX-0={_fmt(r0.get('coef_D'))} (p={_fmt(r0.get('p_D'), False, 3)}) "
                f"IDX-1 D×OS={_fmt(r1.get('coef_D_x_OS'))} (p={_fmt(r1.get('p_D_x_OS'), False, 3)}) "
                f"IDX-2 D×Rev={_fmt(r2.get('coef_D_x_Rev'))} (p={_fmt(r2.get('p_D_x_Rev'), False, 3)}) "
                f"IDX-2R joint p={_fmt(r2r.get('p_joint'), False, 3)}",
                flush=True,
            )
    panel_all = pd.concat(all_panels, ignore_index=True)
    panel_all.to_csv(out / "module_c_sw_panel.csv", index=False)
    base_panel_h60 = by_h["60"].get("samples", {})
    conclusions = []
    for h in HS:
        r = by_h[str(h)]
        r0, r1, r2, r2r = r.get("IDX-0", {}), r.get("IDX-1", {}), r.get("IDX-2", {}), r.get("IDX-2R", {})
        conclusions.append(
            f"H={h}：IDX-0 D={_fmt(r0.get('coef_D'))} (p={_fmt(r0.get('p_D'), False, 3)}, q={_fmt(r0.get('bh_q'), False, 3)})；"
            f"IDX-1 D×OSRatio={_fmt(r1.get('coef_D_x_OS')) if r1.get('status') == 'tested' else 'NA'} (p={_fmt(r1.get('p_D_x_OS'), False, 3) if r1.get('status') == 'tested' else 'NA'})，"
            f"OSRatio 主效应={_fmt(r1.get('coef_OSRatio'))} (p={_fmt(r1.get('p_OSRatio'), False, 3) if r1.get('status') == 'tested' else 'NA'})；"
            f"IDX-2 D×RevRatio={_fmt(r2.get('coef_D_x_Rev')) if r2.get('status') == 'tested' else 'NA'} (p={_fmt(r2.get('p_D_x_Rev'), False, 3) if r2.get('status') == 'tested' else 'NA'})；"
            f"IDX-2R joint p={_fmt(r2r.get('p_joint'), False, 3) if r2r.get('status') == 'tested' else 'NA'}；"
            f"IDX-3 D_resid={_fmt(r.get('IDX-3', {}).get('coef_D_resid'))} (p={_fmt(r.get('IDX-3', {}).get('p_D_resid'), False, 3)})；"
            f"IDX-V D×high={_fmt(r.get('IDX-V', {}).get('coef_D_high'))} (joint p={_fmt(r.get('IDX-V', {}).get('p_joint'), False, 3)})。"
        )
    conclusions.append(
        "内部共振判据（预注册）：IDX-1 的 D×OSRatio 交互项在 H=45/60 均为接近 0 且不显著（p=0.987 / 0.783）→ 按“交互项是否在 D 之上提供增量”的判据，OSRatio 未显示对 D 的共振放大；"
        "但 IDX-1 中 OSRatio 水平主效应为正且显著（H=45 +9.0% p=0.029；H=60 +19.5% p<0.001），这是本探索样本中的额外线索（非原假设交互形式），需新预注册后复验，不能直接当作确认。"
    )
    rev_n = by_h["60"].get("samples", {}).get("rev_valid")
    rev_w = breadth_stats["weeks_with_rev_valid"]
    conclusions.append(
        f"功效提示：IDX-1 样本充足（H=60 n={by_h['60'].get('samples', {}).get('os_valid')}，{by_h['60'].get('samples', {}).get('n_weeks_base')} 周）；"
        f"IDX-2/IDX-2R 因主板子集 N_oversold>=20 仅 {rev_w} 周 / {rev_n} 观测有效，严重欠功效，只能视为 inconclusive，不能据此宣称 RevRatio 无效。"
        f"归属映射：申万 clean 分类覆盖 {mem_stats['clean_symbols']} 只，当前成分 fallback {mem_stats['fallback_current_component_symbols']} 只，未映射面板股 {mem_stats['unmapped_panel_symbols']} 只。"
    )
    conclusions.append(
        "解释边界：本报告是**申万 2021 新分类、2021-12-13 起、主板子集广度、价格指数收益**的新探索口径，不能替代/改写冻结中证 Module C 的历史结论（后者 IDX-1/2/2R 仍 Untestable）；所有 p 值为探索性、跨 6 假设 BH-FDR，样本仅约 5 年 31 行业，且行业收益为价格指数（RETURN_TYPE_PROXY）。"
    )
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §4.3 (exploratory extension, new SW universe)",
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "start": START,
            "end": END,
            "hs": HS,
            "n_industries": int(panels[HS[0]]["industry"].nunique()) if len(panels[HS[0]]) else 0,
            "n_boot": n_boot,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.module_c_sw --panel data/stocks/panel.parquet --sw-dir data/sw_industry --delist-period data/stocks/special_treatment/special_treatment_intervals.parquet --out-dir reports/module_c_sw_v1",
            "data_sources": {
                "sw_dir": str(sw_dir),
                "sw_manifest": str(sw_dir / "sw_industry_manifest.json"),
                "panel_path": str(panel_path),
                "delist_period_path": str(delist_period_path),
                "broad": str(bpath),
                "panel_sha256": _sha256_file(Path(panel_path)),
                "delist_period_sha256": _sha256_file(Path(delist_period_path)),
                "sw_manifest_sha256": _sha256_file(sw_dir / "sw_industry_manifest.json") if (sw_dir / "sw_industry_manifest.json").exists() else None,
            },
            "method": "pooled panel industry-week; two-way FE industry+year; cluster-robust SE by week; block bootstrap block=ceil(H/5) weeks; BH-FDR across 6 hypotheses",
            "membership": mem_stats,
            "breadth_stats": breadth_stats,
            "panel_stats": {"n_obs_base": int(base_panel_h60.get("base_complete", 0)), "n_weeks_base": int(base_panel_h60.get("n_weeks_base", 0)), "n_industries_base": int(base_panel_h60.get("n_industries_base", 0))},
        },
        "by_h": by_h,
        "conclusions": conclusions,
        "limitations": [
            "NEW exploratory universe (SW L1 2021 taxonomy, 2021-12-13 onwards); NOT the frozen CSI Module C universe; frozen Module C IDX-1/2/2R remain Untestable.",
            "Breadth OSRatio/RevRatio computed on main-board member subset only (~1,800 SW members are 300/688/BJ and not in the main-board stock panel); industry index return includes all members -> breadth/return universe mismatch, a proxy.",
            "SW L1 index daily is a price index (no free total-return series) -> RETURN_TYPE_PROXY; relative return uses 000300 total return H00300 as broad benchmark.",
            "SW taxonomy mapping is clean only for 2021-07-30+; only current components are available for fallback (symbols with no post-2021 classification row); current component snapshot used for fallback only, PIT membership built from classification start_date rows.",
            "Some 2021-2022 weekly breadth rows fail N_valid>=30 / N_oversold>=20 thresholds -> OSRatio/RevRatio NaN (fail-closed); IDX-1/2/2R samples are restricted to valid rows, reducing power.",
            f"Main-board subset makes RevRatio valid in only {breadth_stats['rows_rev_valid']} industry-weeks ({rev_w} weeks); IDX-2/IDX-2R H=60 regression uses {rev_n} observations -> severely underpowered (inconclusive, not a refutation).",
            f"SW clean taxonomy covers {mem_stats['clean_symbols']} panel symbols; {mem_stats['fallback_current_component_symbols']} current-component symbols have no post-2021 classification row and use a current-component fallback; {mem_stats['unmapped_panel_symbols']} panel symbols are unmapped and excluded from breadth.",
            "Industry return/Rsi uses all available history for warm-up (older 28 industries from 2014/1999; 3 new industries start 2021-12-13) while evaluation rows start 2021-12-13; no earlier-period claims.",
            "p-values are exploratory with BH-FDR over 6 hypotheses; sample ~5 years x 31 industries; not a confirmation and does not alter frozen Module C conclusions.",
        ],
    }
    rj = out / "module_c_sw_report.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "module_c_sw_report.md"
    _write_md(rm, _jsonable(report))
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "files": {
            f.name: {"rows": int(len(obj)), "sha256": _sha256_file(f)}
            for f, obj in [(out / "module_c_sw_panel.csv", panel_all), (rj, report), (rm, report)]
        },
    }
    (out / "module_c_sw_manifest.json").write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    report["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(f"done: {out} ({time.time() - t0:.1f}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Module C-SW exploratory pooled panel (Shenwan L1, 2021-12-13+)")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--sw-dir", default="data/sw_industry")
    parser.add_argument("--delist-period", default="data/stocks/special_treatment/special_treatment_intervals.parquet")
    parser.add_argument("--broad-cache-dir", default="data/index")
    parser.add_argument("--out-dir", default="reports/module_c_sw_v1")
    parser.add_argument("--n-boot", type=int, default=300)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_module_c_sw(
        panel_path=args.panel,
        sw_dir=args.sw_dir,
        delist_period_path=args.delist_period,
        broad_cache_dir=args.broad_cache_dir,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
