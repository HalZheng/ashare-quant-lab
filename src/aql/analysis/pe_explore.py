"""Exploratory test: does PIT PE(TTM) add robust information to frozen H3-MR-L and H2?

Exploratory only. Never modifies frozen panel, frozen reports, SPEC files or sealed prereg.
Reads `data/pe_em/` cache; writes ONLY under `reports/pe_explore_v1/`.

METHOD NOTE (transparently disclosed in report §3 & §5):
  An initial internal implementation (Setup A, preserved in
  `reports/pe_explore_v1/deprecated_v1_setup_results.json`) mistakenly passed PE bucket
  labels into `ols_overlap_hh`'s `industry` argument and chained sparse single-week
  bucket means for drawdown. On sparse cells (`cnt <= 5` zeroing of cross-bucket Sig and
  MA(W) overlap kernel over missing weeks), that produced a pathological H3-MR-L HH SE
  of 0.76% (p=4e-41 for 2 vs 5 signals), and nonoverlap MDD of -75% on buckets with +11%
  mean net return. Both were implementation errors caught in sanity checks BEFORE any
  deliverable or SPEC decision. Setup A results are retained verbatim in the JSON above,
  counted in cumulative trial accounting, and its 4 primary p-values are also included in
  a combined-8 conservative multiple-testing sensitivity alongside the valid tests below.

Valid setup (B) — pre-specified BEFORE first execution of Setup B:
  * Signals: frozen `module_a_eval` with `EvalParams()` and `special_treatment` overlay.
    Variants `H3-MR-L` and `H2`, H=60 (primary) and H=45 (confirmation). Signal-level
    (no capital cap), T+1 open entry, T+H close exit with limit-down deferral and fees
    (frozen口径A `net`, `E_main` = net - B_main equal-weight main-board benchmark).
  * PE timing / fail-closed: Eastmoney `PE(TTM)` on exact `signal_date` close (known after
    close on signal day; order executes next trading day open). Exact `(code, date)` merge,
    NO forward-fill across missing dates.
  * Positive-PE eligibility (applied on EXECUTED signals; exec-skipped signals reported
    separately with their own frozen skip statuses):
      signal_date < 2018-01-02 -> BEFORE_PE_START_2018 (era baseline shadow row);
      no EM rows for stock -> PE_MISSING_DELISTED_NO_EM (stock has out_date) or
      PE_MISSING_IN_MARKET_NO_EM (shadow rows);
      stock in EM but no row on signal_date -> PE_MISSING_NO_BAR_ON_SIGNAL_DATE;
      pe NaN/inf -> PE_NAN_OR_INF; pe < 0 -> PE_NEGATIVE (excluded from positive-PE
      quintile ranking, shadow row reported); pe == 0 -> PE_ZERO.
  * Quintile rule (all 5 reported, none hidden): on signal_date d, reference pool = all
    main-board stocks in frozen panel on exact date d with (after delist overlay) not ST,
    not delist_period, flags_ok, tradestatus==1, close>0 finite, float_mcap>0 finite,
    listed_days>=365, and positive finite EM PE(TTM). Inner edges q20,q40,q60,q80 linear
    quantiles; bucket = #{edges strictly below pe}. Also continuous `pe_pct` = empirical
    mid-rank percentile of pe within that day's reference positive-PE pool (0..1), and
    `cheap_pct = 1 - pe_pct` (0=most expensive among positive PE, 1=cheapest).
  * Secondary fixed-PE bands (pre-specified, never tuned):
      FB1_0_15: (0,15], FB2_15_25: (15,25], FB3_25_40: (25,40], FB4_40_80: (40,80], FB5_80p: >80.
  * PIT industry label for `ols_overlap_hh`:
      `data/sw_industry/classification.parquet` PIT rows `start_date <= signal_date` (merge_asof
      per stock, backward), `industry` = `industry_code[:2]` (verified 1-to-1 with 31 SW L1
      codes), `"UNK"` if missing. PIT at signal_date (no 2026 current-industry lookback).
  * Return / risk / drawdown metrics per bucket:
      Signal-level descriptive: mean_net, median_net, win_H (net>0), win_excess (E_main>0),
      mean_E_main, mean_E_size, payoff, PF, mae_mean (持仓期最深浮亏均值), mae_p05,
      cvar5_net (最差5%单笔均值), max_single_loss, st_during_hold_share, delisted_share,
      exit_deferred_share.
      Portfolio-level MDD (TRUE drawdown of 20万 account): frozen `simulate_portfolio`
      (initial C=20万, budget P=1万, max_positions=20, frozen fees & Shibor 1W cash interest,
      NAV_adj口径A) run on that bucket's signal set, max drawdown computed on exact
      post-2018-01-02..panel-end window (with pre-2018 end NAV as starting baseline).
      Reports `pf_mdd_nav_post2018`, `pf_cagr_nav_post2018`, `pf_n_trades`,
      `pf_u_post2018` and portfolio-level `pf_skip_reasons` (cash/max-position skips).
  * Main inference: `src/aql/analysis/panel_hac.py:ols_overlap_hh` (Hansen-Hodrick fixed
    overlap kernel W=ceil(H/5)). NEVER use naive one-way week-cluster p for conclusions
    (`se_cluster`/`p_cluster` shown only as contrast and sanity ratio).
      Panel unit = `(week_idx, industry)` (industry-week cell mean of `y` and features;
      ensures unique `(week_idx, industry)` for Sig residual covariance pivot and uses
      `industry` exactly as designed: cross-industry residual covariance).
      Model M1 (primary): `y` = `E_main`, `x_cols = ["cheap_pct", "ln_mcap"]`, `year` set to
      constant 2000 so `_design` adds 0 year dummies (E_main already benchmark-subtracted;
      avoids eating dof on sparse H3 weeks; industry FE from _design always included).
      Primary parameter per (variant, H): `cheap_pct` coefficient (positive = cheaper PE
      associated with higher subsequent excess return). Also report coef per 1 SD of cheap_pct.
      Sanity flags recorded: `se_ratio_hh_over_cluster = se_hh / se_cluster`,
      `sig_pairs_cnt_gt5_share`, `G_over_W_ratio`. `hh_unreliable_flag = True` if
      `n_weeks_regression < 30` or `se_hh < 0.3 * se_cluster` (pathological variance collapse).
  * Primary family = 4 tests: (H3-MR-L, H2) x (H60, H45) `cheap_pct` coef under M1.
      Corrections: BH-FDR, Holm, Bonferroni across 4; plus conservative combined-8 BH/Holm
      pooling deprecated Setup A's 4 primary p-values too.
  * Secondary family = 24 tests (all listed, BH-FDR & Holm across all 24):
      S1 (4): quintile contrast Q1_minus_Q5 (x_cols = w_PE_Q2..w_PE_Q5 + ln_mcap on industry-week
              cells, contrast = -beta["w_PE_Q5"]), y=E_main, M1. (positive = cheap beats expensive)
      S2 (4): joint Wald chi-square (df=4) of w_PE_Q2..w_PE_Q5 all zero, same S1 model.
      S3 (4): `cheap_pct` coef with `y = net` (absolute net return), M1.
      S4 (4): `cheap_pct` coef with `y = E_main` and REAL year FE (`use_year_fe=True`, M2).
      S5 (4): continuous `neg_ln_pe = -ln(pe_ttm)` coef (`x_cols=["neg_ln_pe","ln_mcap"]`), y=E_main, M1.
      S6 (4): fixed-band joint Wald (df=4) on `w_FB2..w_FB5` + ln_mcap, y=E_main, M1.
  * Descriptive sub-period Q1−Q5 sign check (NO p-values): 2018-2020, 2021-2023, 2024-2026.
  * Post-hoc data-quality sensitivity (NO p-values, does NOT change verdict):
      same descriptive Q1−Q5 mean E_main difference after excluding signals in share-regime
      transition window (`near_share_shift_20`).
  * Decision rule for "worth spending 5-9h to backfill 2010-2017 + delisted via baostock"
    (fixed in this file BEFORE first execution of Setup B; NOT relaxed after results):
      Robust incremental clue requires ALL for the same variant:
      (1) H60 `cheap_pct` coef > 0 and passes multiple-testing (p_holm_4 < 0.05 OR (q_bh_4 < 0.10 AND p_hh < 0.025));
      (2) H45 `cheap_pct` coef > 0 and passes (p_holm_4 < 0.05 OR q_bh_4 < 0.10);
      (3) G>=30 for both H60 & H45, `hh_unreliable_flag` False for both, and MDE80 per 1SD < 1.5x |coef_per_1sd| at H60;
      (4) Descriptive quintile Q1 mean E_main > Q5 mean E_main (monotone direction consistency);
          at least 2 of 3 subperiods have (mean E_main Q1 - mean E_main Q5) > 0;
          S3 absolute `net` cheap_pct coef > 0 at BOTH H60 and H45;
          and combined-8 Holm p for H60 < 0.05 (robust even when counting deprecated runs).
      Otherwise -> explicit "到此为止，不值得花 5-9 小时补历史" recommendation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.special_treatment import apply_delist_overlay, load_intervals
from . import module_a_eval as M
from .module_c import _bh_fdr, _design
from .panel_hac import hh_coef_summary, ols_overlap_hh

CODE_VERSION = "aql.pe_explore.v2.0.0"
ROOT = Path(__file__).resolve().parents[3]
EXPECTED_PANEL_SHA256 = "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db"
EXPECTED_PREREG_MANIFEST_SHA256 = "1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112"

VARIANTS = ("H3-MR-L", "H2")
HS = (60, 45)
PE_START = pd.Timestamp("2018-01-02")

QUINTILE_ORDER = ["PE_Q1", "PE_Q2", "PE_Q3", "PE_Q4", "PE_Q5"]
FIXED_BAND_ORDER = ["FB1_0_15", "FB2_15_25", "FB3_25_40", "FB4_40_80", "FB5_80p"]
QUINTILE_LABELS_CN = {
    "PE_Q1": "Q1 最便宜20%",
    "PE_Q2": "Q2 次便宜20%",
    "PE_Q3": "Q3 中间20%",
    "PE_Q4": "Q4 次贵20%",
    "PE_Q5": "Q5 最贵20%",
}
FIXED_LABELS_CN = {
    "FB1_0_15": "0–15倍",
    "FB2_15_25": "15–25倍",
    "FB3_25_40": "25–40倍",
    "FB4_40_80": "40–80倍",
    "FB5_80p": ">80倍",
}
SUBPERIOD_BOUNDS = [
    ("2018-2020", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
    ("2021-2023", pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
    ("2024-2026", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-31")),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------


def pe_skip_reason(
    signal_date: pd.Timestamp | str,
    has_em_code: bool,
    has_em_row_on_date: bool,
    pe_ttm: float | None,
    is_delisted_stock: bool,
) -> str | None:
    sd = pd.Timestamp(signal_date)
    if sd < PE_START:
        return "BEFORE_PE_START_2018"
    if not has_em_code:
        return "PE_MISSING_DELISTED_NO_EM" if is_delisted_stock else "PE_MISSING_IN_MARKET_NO_EM"
    if not has_em_row_on_date:
        return "PE_MISSING_NO_BAR_ON_SIGNAL_DATE"
    if pe_ttm is None or not math.isfinite(float(pe_ttm)):
        return "PE_NAN_OR_INF"
    v = float(pe_ttm)
    if v < 0:
        return "PE_NEGATIVE"
    if v == 0:
        return "PE_ZERO"
    return None


def assign_quintile_bucket(pe_ttm: float, q_inner_edges: list[float] | np.ndarray) -> str:
    v = float(pe_ttm)
    idx = int(np.sum(v > np.asarray(q_inner_edges, dtype=float)))
    return QUINTILE_ORDER[max(0, min(4, idx))]


def assign_fixed_band(pe_ttm: float) -> str:
    v = float(pe_ttm)
    if v <= 15.0:
        return "FB1_0_15"
    if v <= 25.0:
        return "FB2_15_25"
    if v <= 40.0:
        return "FB3_25_40"
    if v <= 80.0:
        return "FB4_40_80"
    return "FB5_80p"


def chi2_sf_int(x: float, k: int) -> float:
    """Exact chi-square survival function for positive integer df k (pure math, log-space)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not math.isfinite(x):
        return 0.0 if x > 0 else 1.0
    if x <= 0.0:
        return 1.0
    log_terms: list[float] = []
    if k % 2 == 0:
        cur = 1.0
        n_steps = k // 2 - 1
        log_terms.append(-x / 2.0)
    else:
        cur = 0.5
        n_steps = (k - 1) // 2
        z = math.sqrt(x / 2.0)
        p_base = math.erfc(z)
        if p_base > 0.0:
            log_terms.append(math.log(p_base))
        else:
            log_terms.append(-z * z - math.log(z * math.sqrt(math.pi)) + math.log(max(1.0 - 0.5 / (z * z), 1e-12)))
    for _ in range(n_steps):
        lt = cur * math.log(x / 2.0) - math.lgamma(cur + 1.0) - x / 2.0
        log_terms.append(lt)
        cur += 1.0
    m = max(log_terms)
    return min(1.0, float(math.exp(m) * sum(math.exp(v - m) for v in log_terms)))


def holm_adjust(pvals: list[float]) -> list[float]:
    arr = [float(p) for p in pvals]
    m = len(arr)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: arr[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * arr[idx])
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def negate_hh_summary(s: dict[str, Any]) -> dict[str, Any]:
    out = dict(s)
    if s.get("coef") is not None:
        out["coef"] = -float(s["coef"])
    ci = s.get("ci_hh")
    if ci is not None and len(ci) == 2 and all(x is not None and math.isfinite(x) for x in ci):
        out["ci_hh"] = [-float(ci[1]), -float(ci[0])]
    out["t_hh"] = -float(s["t_hh"]) if s.get("t_hh") is not None else None
    return out


def compute_share_transition_flags(pe_df: pd.DataFrame, adj_panel: pd.DataFrame) -> pd.DataFrame:
    """Dates within ±20 trading days of a >15% share-regime step (data-quality tag only)."""
    m = pe_df[["code", "date", "close_em", "total_mcap"]].merge(adj_panel, on=["code", "date"], how="inner").sort_values(["code", "date"]).reset_index(drop=True)
    m["code"] = m["code"].astype(str)
    m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]")
    m["shares_em"] = m["total_mcap"] / m["close_em"]
    m["s_log"] = np.log(m["shares_em"] / m["adj_factor"])
    g = m.groupby("code", sort=False)
    prev_med = g["s_log"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
    next_med = g["s_log"].transform(lambda s: s.iloc[::-1].shift(1).rolling(20, min_periods=10).median().iloc[::-1])
    m["share_step_day"] = ((m["s_log"] - prev_med).abs() > math.log(1.15)) | ((next_med - m["s_log"]).abs() > math.log(1.15))
    m["win_pos"] = m.groupby("code").cumcount()
    flags = pd.Series(False, index=m.index)
    for _c, grp in m.groupby("code", sort=False):
        w = grp["win_pos"].to_numpy()
        steps = grp.loc[grp["share_step_day"], "win_pos"].to_numpy()
        if len(steps):
            pos = np.searchsorted(steps, w)
            dmin = np.full(len(w), 10**9)
            for k in (pos - 1, pos):
                valid = (k >= 0) & (k < len(steps))
                d = np.where(valid, np.abs(w - steps[np.clip(k, 0, len(steps) - 1)]), 10**9)
                dmin = np.minimum(dmin, d)
            flags.loc[grp.index] = dmin <= 20
    return m[["code", "date"]].assign(near_share_shift_20=flags.to_numpy()).rename(columns={"date": "signal_date"})


# ---------------------------------------------------------------------------
# Descriptive stats & frozen portfolio MDD
# ---------------------------------------------------------------------------


def bucket_descriptive(df: pd.DataFrame, label: str, label_cn: str, group_key: str | None = None) -> dict[str, Any]:
    n = int(len(df))
    base: dict[str, Any] = {"bucket": label, "label_cn": label_cn, "group": group_key or label, "n_signals": n, "n_weeks": int(df["week_idx"].nunique()) if n else 0}
    if n == 0:
        return base
    net = df["net"].to_numpy(dtype=float)
    em = df["E_main"].to_numpy(dtype=float)
    mae = df["mae"].to_numpy(dtype=float)
    pe = df["pe_ttm"].to_numpy(dtype=float)
    k5 = max(1, int(math.ceil(0.05 * len(net))))
    worst5 = np.sort(net)[:k5]
    mae_v = mae[np.isfinite(mae)]
    pos_sum = float(np.sum(net[net > 0])) if (net > 0).any() else 0.0
    neg_abs = float(abs(np.sum(net[net < 0]))) if (net < 0).any() else 0.0
    base.update(
        {
            "pe_mean": float(np.nanmean(pe)) if np.isfinite(pe).any() else None,
            "pe_median": float(np.nanmedian(pe)) if np.isfinite(pe).any() else None,
            "mean_net": float(np.mean(net)),
            "median_net": float(np.median(net)),
            "win_H": float(np.mean(net > 0)),
            "win_excess": float(np.mean(em > 0)),
            "mean_E_main": float(np.mean(em)),
            "mean_E_size": float(df["E_size"].mean()) if "E_size" in df.columns and df["E_size"].notna().any() else None,
            "payoff": float(np.mean(net[net > 0]) / abs(np.mean(net[net < 0]))) if (net > 0).any() and (net < 0).any() and abs(np.mean(net[net < 0])) > 0 else None,
            "profit_factor": float(pos_sum / neg_abs) if neg_abs > 0 else None,
            "mae_mean": float(np.mean(mae_v)) if len(mae_v) else None,
            "mae_p05": float(np.quantile(mae_v, 0.05)) if len(mae_v) else None,
            "cvar5_net": float(np.mean(worst5)),
            "max_single_loss": float(np.min(net)),
            "st_during_hold_share": float(df["st_during_hold"].mean()) if "st_during_hold" in df.columns else None,
            "delisted_share": float(df["delisted"].mean()) if "delisted" in df.columns else None,
            "exit_deferred_share": float((df["exit_reason"] == "EXIT_DEFERRED").mean()) if "exit_reason" in df.columns else None,
        }
    )
    return base


def run_frozen_portfolio_stats(ctx: Any, sub: pd.DataFrame, h: int, p: Any) -> dict[str, Any]:
    """Run frozen simulate_portfolio on this bucket's signals and compute exact post-2018 MDD."""
    if sub is None or sub.empty:
        return {"pf_n_trades": 0, "pf_mdd_nav_post2018": None, "pf_cagr_nav_post2018": None, "pf_u_post2018": None, "pf_skip_reasons": {}, "pf_final_nav": None}
    sig_cols = ["code", "cal_idx", "signal_date", "float_mcap", "week_idx"]
    sl = sub[sig_cols].copy()
    sl["signal_date"] = sl["signal_date"].dt.strftime("%Y-%m-%d")
    signals_list = sl.to_dict("records")
    res = M.simulate_portfolio(
        ctx,
        signals_list,
        int(h),
        p,
        selection_skip=Counter(),
        variant="pe_bucket_explore",
        keep_nav=True,
    )
    nav_df = res["nav"].copy()
    nav_df["date"] = pd.to_datetime(nav_df["date"]).astype("datetime64[ns]")
    pre = nav_df[nav_df["date"] < PE_START]
    post = nav_df[nav_df["date"] >= PE_START]
    if len(post) == 0:
        mdd_post = None
        cagr_post = None
        u_post = None
        base_nav = float(p.initial_cash)
        end_nav = float(p.initial_cash)
    else:
        base_nav = float(pre.iloc[-1]["nav_adj"]) if len(pre) else float(p.initial_cash)
        navs_post = np.concatenate([[base_nav], post["nav_adj"].to_numpy(dtype=float)])
        mdd_post = float(M.max_drawdown(navs_post))
        n_days_post = max(1, len(post))
        end_nav = float(post.iloc[-1]["nav_adj"])
        cagr_post = float((end_nav / base_nav) ** (242.0 / n_days_post) - 1.0) if end_nav > 0 and base_nav > 0 else None
        u_post = float((post["invested"].to_numpy(dtype=float) / p.initial_cash).mean())
    return {
        "pf_n_trades": int(res["n_trades"]),
        "pf_mdd_nav_post2018": mdd_post,
        "pf_cagr_nav_post2018": cagr_post,
        "pf_u_post2018": u_post,
        "pf_final_nav": float(res["final_nav"]),
        "pf_skip_reasons": {str(k): int(v) for k, v in res["skip_reasons"].items() if int(v) > 0},
    }


# ---------------------------------------------------------------------------
# Industry-week panel + ols_overlap_hh (correct usage of `industry`)
# ---------------------------------------------------------------------------


def build_industry_week_frame(sub: pd.DataFrame, y_col: str, feat_cols: list[str], use_year_fe: bool) -> pd.DataFrame:
    cols = ["week_idx", "industry", "year", y_col] + feat_cols
    d = sub[cols].dropna(subset=[y_col] + feat_cols).copy()
    d["industry"] = d["industry"].astype(str)
    g = d.groupby(["week_idx", "industry"], as_index=False).agg({y_col: "mean", **{fc: "mean" for fc in feat_cols}})
    g = g.rename(columns={y_col: "y"})
    cnt = d.groupby(["week_idx", "industry"]).size().rename("n_stocks_cell").reset_index()
    g = g.merge(cnt, on=["week_idx", "industry"], how="left").sort_values(["week_idx", "industry"], ignore_index=True)
    wk_year = d.groupby("week_idx")["year"].first()
    g["year"] = g["week_idx"].map(wk_year).astype(int) if use_year_fe else 2000
    assert not g.duplicated(subset=["week_idx", "industry"]).any(), "duplicate (week_idx, industry)"
    return g


def _prepare_features(sub: pd.DataFrame, feature_mode: str) -> tuple[pd.DataFrame, list[str]]:
    d = sub.copy()
    if feature_mode == "cheap_pct":
        return d, ["cheap_pct", "ln_mcap"]
    if feature_mode == "neg_ln_pe":
        return d, ["neg_ln_pe", "ln_mcap"]
    if feature_mode == "quintile_dummies":
        for q in QUINTILE_ORDER[1:]:
            d[f"w_{q}"] = (d["pe_quintile"] == q).astype(float)
        return d, [f"w_{q}" for q in QUINTILE_ORDER[1:]] + ["ln_mcap"]
    if feature_mode == "fixed_band_dummies":
        for fb in FIXED_BAND_ORDER[1:]:
            d[f"w_{fb}"] = (d["pe_fixed_band"] == fb).astype(float)
        return d, [f"w_{fb}" for fb in FIXED_BAND_ORDER[1:]] + ["ln_mcap"]
    raise ValueError(feature_mode)


def _contrast_on_named_coef(fit: dict[str, Any], key: str, sign: float = 1.0) -> dict[str, Any] | None:
    if key not in fit["names"]:
        return None
    s = hh_coef_summary(fit, key)
    return negate_hh_summary(s) if sign < 0 else s


def _joint_wald_on_cols(fit: dict[str, Any], cols: list[str]) -> dict[str, Any]:
    names = list(fit["names"])
    present = [c for c in cols if c in names]
    k = len(present)
    if k < 1:
        return {"estimable": False, "p_hh": None, "wald_hh": None, "df": 0}
    idxs = [names.index(c) for c in present]
    b = np.asarray(fit["beta"], dtype=float)[idxs]
    V = np.asarray(fit["V_hh"], dtype=float)[np.ix_(idxs, idxs)]
    wstat = max(float(b @ np.linalg.pinv(V) @ b), 0.0)
    return {"estimable": True, "wald_hh": wstat, "df": int(k), "p_hh": float(chi2_sf_int(wstat, k))}


def run_industry_hh(sub: pd.DataFrame, h_days: int, y_col: str, feature_mode: str, use_year_fe: bool = False) -> dict[str, Any]:
    d, feat_cols = _prepare_features(sub, feature_mode)
    wdf = build_industry_week_frame(d, y_col, feat_cols, use_year_fe=use_year_fe)
    G_wks = int(wdf["week_idx"].nunique()) if len(wdf) else 0
    K_ind = int(wdf["industry"].nunique()) if len(wdf) else 0
    if len(wdf) < 15 or K_ind < 2 or G_wks < 5:
        return {
            "estimable": False, "reason": "insufficient industry-week cells or industries or weeks",
            "n_obs_cells": int(len(wdf)), "n_weeks_regression": G_wks, "K_industries": K_ind,
        }
    fit = ols_overlap_hh(wdf, feat_cols, "y", h_days=h_days)
    names = list(fit["names"])

    # Audit Sig sparsity (how many cross-industry pairs have cnt > 5 shared weeks)
    X, _ = _design(wdf, feat_cols)
    r = wdf["y"].to_numpy(dtype=float) - X @ fit["beta"]
    wk = wdf["week_idx"].to_numpy(dtype=int)
    uw = np.unique(wk)
    inds = sorted(wdf["industry"].unique().tolist())
    imap = {ind: i for i, ind in enumerate(inds)}
    piv = pd.DataFrame({"w": wk, "ind": [imap[v] for v in wdf["industry"].astype(str)], "r": r}).pivot(index="w", columns="ind", values="r").reindex(index=uw, columns=range(len(inds)))
    R = piv.to_numpy(dtype=float)
    valid = np.isfinite(R)
    cnt_mat = valid.astype(float).T @ valid.astype(float)
    off = cnt_mat[np.triu_indices(len(inds), k=1)]
    pairs_cnt_gt5 = float((off > 5).mean()) if len(off) else None
    med_wks_per_ind = float(np.median(valid.sum(axis=0))) if len(inds) else None

    # Extract target summary by feature mode
    target = None
    extra_targets: dict[str, Any] = {}
    if feature_mode in ("cheap_pct", "neg_ln_pe"):
        key = feature_mode
        target = _contrast_on_named_coef(fit, key, 1.0)
        sd_x = float(d[key].dropna().std()) if key in d else None
        if target is not None and sd_x is not None and math.isfinite(sd_x):
            target["coef_per_1sd"] = float(target["coef"]) * sd_x
            target["se_hh_per_1sd"] = float(target["se_hh"]) * sd_x
            target["x_sd"] = sd_x
            target["mde80_per_1sd_hh"] = float(target["mde80_hh"]) * sd_x if target.get("mde80_hh") is not None else None
    elif feature_mode == "quintile_dummies":
        # w_PE_Q5 is Q5 minus Q1 -> Q1_minus_Q5 = -beta["w_PE_Q5"]
        target = _contrast_on_named_coef(fit, "w_PE_Q5", -1.0)
        for q in QUINTILE_ORDER[1:]:
            extra_targets[f"{q}_minus_Q1"] = _contrast_on_named_coef(fit, f"w_{q}", 1.0)
    elif feature_mode == "fixed_band_dummies":
        for fb in FIXED_BAND_ORDER[1:]:
            extra_targets[f"{fb}_minus_FB1"] = _contrast_on_named_coef(fit, f"w_{fb}", 1.0)

    jw_cols = [c for c in feat_cols if c != "ln_mcap"]
    jw = _joint_wald_on_cols(fit, jw_cols)

    if target is not None and target.get("se_hh") is not None:
        if "mde80_hh" not in target or target.get("mde80_hh") is None:
            target["mde80_hh"] = 2.80 * float(target["se_hh"])
            if "se_hh_per_1sd" in target and target["se_hh_per_1sd"] is not None:
                target["mde80_per_1sd_hh"] = 2.80 * float(target["se_hh_per_1sd"])
        se_h = float(target["se_hh"])
        se_c = float(target["se_cluster"]) if target.get("se_cluster") is not None else float("nan")
    else:
        se_h, se_c = float("nan"), float("nan")
    se_ratio = (se_h / se_c) if (math.isfinite(se_h) and math.isfinite(se_c) and se_c > 0) else None

    W_ov = int(fit["W_overlap"])
    G = int(fit["n_clusters"])
    unreliable = bool(G < 30 or (se_ratio is not None and se_ratio < 0.3))
    caveat_parts = []
    if G < 30:
        caveat_parts.append(f"进入 HH 的独立周数 G={G} < 30（项目最小独立机会门槛），样本欠功效。")
    if G / max(W_ov, 1) < 5:
        caveat_parts.append(f"G/W={G/max(W_ov,1):.1f}（重叠核宽 W={W_ov} 周相对样本周数过大，HH 渐近近似不可靠）。")
    if se_ratio is not None and se_ratio < 0.3:
        caveat_parts.append(f"se_hh/se_cluster={se_ratio:.3f} 异常小于普通周聚类标准误（方差塌缩警报）。")
    if not unreliable:
        caveat_parts.append(
            f"G={G}≥30 且无标准误塌缩警报；注意 HH 有限样本校准在 G=104 周时 5% 名义水平实际拒绝率约 9.2%（panel_hac 文档），故仍须结合多重校正与跨期一致性作探索解读。"
        )
    if pairs_cnt_gt5 is not None and pairs_cnt_gt5 < 0.5:
        caveat_parts.append(f"仅 {_pct(pairs_cnt_gt5)} 的行业两两组合共享超过 5 个非空周，Sig 稀疏清零较多，协方差结构估计粗糙。")

    return {
        "estimable": bool(target is not None or jw.get("estimable")),
        "formula": f"y(~{y_col}) ~ {' + '.join(feat_cols)} + industry_FE" + (" + year_FE" if use_year_fe else " (year FE suppressed via constant year)"),
        "y_col": y_col, "feature_mode": feature_mode, "use_year_fe": use_year_fe,
        "n_obs_cells": int(fit["n"]), "n_weeks_regression": G, "K_industries": K_ind,
        "W_overlap_weeks": W_ov, "G_over_W_ratio": float(G / W_ov) if W_ov else None,
        "r2": float(fit["r2"]),
        "median_weeks_per_industry_in_panel": med_wks_per_ind,
        "sig_pairs_cnt_gt5_share": pairs_cnt_gt5,
        "target": target,
        "extra_targets": extra_targets,
        "joint_wald": jw,
        "hh_unreliable_flag": unreliable,
        "se_ratio_hh_over_cluster": se_ratio,
        "caveat": " ".join(caveat_parts),
    }


# ---------------------------------------------------------------------------
# Data prep: frozen signals + PE merge + industry PIT merge
# ---------------------------------------------------------------------------


def build_signal_dataset() -> tuple[pd.DataFrame, dict[str, Any], Any]:
    p = M.EvalParams()
    panel = M.load_panel_compact("data/stocks/panel.parquet")
    iv = load_intervals("data/stocks/special_treatment/special_treatment_intervals.parquet")
    panel, _ = apply_delist_overlay(panel, iv)
    ref_panel = panel[["code", "date", "close", "float_mcap", "ipo_date", "is_st", "delist_period", "flags_ok", "tradestatus"]].copy()
    ref_panel["date"] = pd.to_datetime(ref_panel["date"]).astype("datetime64[ns]")
    ctx = M.Context(panel, p, verbose=True, assume_sorted=True)
    del panel

    frozen_ev = pd.read_parquet("reports/module_a_datacare_v1/module_a_events.parquet")
    basic = pd.read_csv("data/stocks/stock_basic.csv", dtype=str)
    basic["code"] = basic["code"].astype(str)
    out_map = basic.set_index("code")["out_date"].fillna("").astype(str).str.strip().to_dict()

    rows: list[dict[str, Any]] = []
    meta = {"selection_skips": {}, "fidelity_vs_frozen_events": {}}
    for var in VARIANTS:
        for h in HS:
            if var == "H3-MR-L":
                r = M.run_h3_config(ctx, var, h, p, fast=False, light=False)
                sel_skip = dict(r["selection_skip"])
                sel_summary = {"n_h3mr_trigger_weeks": int(r["summary"].get("n_trigger_weeks", 0)), "selection_skips": sel_skip}
            else:
                sigs, sel_skip_c, n_raw = M.generate_full_signals(ctx, "H2", h, p)
                sel_skip = dict(sel_skip_c)
                sel_summary = {"n_raw_weekly_h2_conditions_met": int(n_raw), "selection_skips": sel_skip}
                r = M.run_full_variant(ctx, var, h, p, fast=False, light=False)
                assert len(sigs) == len(r["signals"])

            events_by_key = {(e["code"], e["signal_date"], e["cal_idx"]): e for e in r["events"]}
            for s in r["signals"]:
                res = ctx.trade(s["code"], s["cal_idx"], h)
                st = res.get("status", "UNKNOWN")
                rec: dict[str, Any] = {
                    "variant": var, "h": int(h), "code": str(s["code"]),
                    "signal_date": pd.Timestamp(s["signal_date"]),
                    "signal_date_str": str(s["signal_date"]),
                    "cal_idx": int(s["cal_idx"]), "week_idx": int(s["week_idx"]), "week_id": str(s["week_id"]),
                    "float_mcap": float(s["float_mcap"]),
                    "ln_mcap": float(math.log(s["float_mcap"])) if s["float_mcap"] and s["float_mcap"] > 0 else float("nan"),
                    "exec_status": st,
                    "is_delisted_stock": bool(out_map.get(s["code"], "")),
                    "out_date": out_map.get(s["code"], "") or None,
                    "year": int(pd.Timestamp(s["signal_date"]).year),
                }
                if st == "EXECUTED":
                    ev = events_by_key[(s["code"], s["signal_date"], s["cal_idx"])]
                    for k in ("net", "E_main", "E_size", "b_main", "b_size", "mae", "holding_days", "exit_reason", "entry_date", "exit_date", "delisted", "st_during_hold", "exit_deferred_days"):
                        rec[k] = ev.get(k)
                else:
                    for k in ("net", "E_main", "E_size", "mae", "holding_days"):
                        rec[k] = float("nan")
                    rec["exit_reason"] = st
                rows.append(rec)

            ev_df = pd.DataFrame(r["events"])
            fe = frozen_ev[(frozen_ev["variant"] == var) & (frozen_ev["h"] == h)]
            m = fe.merge(ev_df, on=["code", "signal_date"], suffixes=("_f", "_r"), how="inner") if len(ev_df) else pd.DataFrame()
            max_net_diff = float((m["net_f"] - m["net_r"]).abs().max()) if len(m) else (0.0 if len(fe) == 0 and len(ev_df) == 0 else float("nan"))
            meta["fidelity_vs_frozen_events"][f"{var}_H{h}"] = {
                "n_signals_dedup": int(len(r["signals"])),
                "n_events_replay": int(len(ev_df)), "n_events_frozen": int(len(fe)), "n_matched_inner": int(len(m)),
                "max_abs_net_diff_vs_frozen": max_net_diff,
                "pass_zero_diff": bool(len(ev_df) == len(fe) == len(m) and (max_net_diff == 0.0 or math.isnan(max_net_diff))),
            }
            sub_all_c = Counter(s["exec_status"] for s in rows if s["variant"] == var and s["h"] == h)
            sel_summary["n_dedup_or_selected_signals"] = int(len(r["signals"]))
            sel_summary["n_executed"] = int(sub_all_c["EXECUTED"])
            sel_summary["n_exec_skipped_total"] = int(len(r["signals"]) - sub_all_c["EXECUTED"])
            meta["selection_skips"][f"{var}_H{h}"] = sel_summary

    sig_df = pd.DataFrame(rows)
    sig_df["signal_date"] = pd.to_datetime(sig_df["signal_date"]).astype("datetime64[ns]")
    sig_df = sig_df.sort_values(["variant", "h", "signal_date", "code"], ignore_index=True)

    sig_dates_post18 = sorted(sig_df.loc[sig_df["signal_date"] >= PE_START, "signal_date"].unique().tolist())
    rp = ref_panel[ref_panel["date"].isin(sig_dates_post18)].copy()
    rp["listed_days"] = (rp["date"] - pd.to_datetime(rp["ipo_date"], errors="coerce").astype("datetime64[ns]")).dt.days
    rp["elig_no_pe"] = (
        ~rp["is_st"].fillna(False).astype(bool)
        & ~rp["delist_period"].fillna(False).astype(bool)
        & rp["flags_ok"].fillna(False).astype(bool)
        & (pd.to_numeric(rp["tradestatus"], errors="coerce").fillna(0) == 1)
        & (rp["close"] > 0) & np.isfinite(rp["close"])
        & (rp["float_mcap"] > 0) & np.isfinite(rp["float_mcap"])
        & (rp["listed_days"] >= 365)
    )
    meta["ref_panel_post18"] = rp[rp["elig_no_pe"]][["code", "date"]]
    return sig_df, meta, ctx


def attach_pit_industry(df: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    cls = pd.read_parquet("data/sw_industry/classification.parquet")
    cls = cls[cls["industry_code"].notna()].copy()
    cls["code"] = cls["symbol"].astype(str).str.zfill(6)
    cls["start_date"] = pd.to_datetime(cls["start_date"]).astype("datetime64[ns]")
    cls["ind_pre2"] = cls["industry_code"].astype(str).str[:2]
    cls = cls.sort_values(["start_date", "code"]).drop_duplicates(["code", "start_date"], keep="last")

    left = df[["code", "signal_date"]].reset_index().rename(columns={"index": "orig_idx"}).sort_values("signal_date")
    right = cls[["code", "start_date", "ind_pre2"]].sort_values("start_date").rename(columns={"start_date": "dkey"})
    m = pd.merge_asof(left.rename(columns={"signal_date": "dkey"}), right, on="dkey", by="code", direction="backward")
    m = m.sort_values("orig_idx")
    out_ind = m["ind_pre2"].fillna("UNK").astype(str).reset_index(drop=True)

    # Map pre2 -> L1 name via membership_mapped clean mapping (1-to-1 verified)
    mm = pd.read_parquet("data/sw_industry/membership_mapped.parquet")
    mm_c = mm[mm["l1_code"].notna()].copy()
    mm_c["pre2"] = mm_c["industry_code"].astype(str).str[:2]
    l1_list = pd.read_parquet("data/sw_industry/l1_list.parquet")
    l1_name_map = dict(zip(l1_list["l1_code"].astype(str), l1_list["l1_name"].astype(str)))
    pre2_to_name = {p: l1_name_map.get(str(l1), str(l1)) for p, l1 in mm_c.groupby("pre2")["l1_code"].agg(lambda s: s.mode().iloc[0]).items()}
    pre2_to_name["UNK"] = "未映射行业"
    return out_ind, pre2_to_name


def attach_pe_and_buckets(sig_df: pd.DataFrame, ctx_meta: dict[str, Any], pe_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    pe = pe_df.copy()
    pe["code"] = pe["code"].astype(str)
    pe["date"] = pd.to_datetime(pe["date"]).astype("datetime64[ns]")
    em_codes = set(pe["code"].unique().tolist())
    pe_by_key = pe.set_index(["code", "date"])["pe_ttm"].to_dict()

    # Reference cross-section per date (positive-PE pool): keep sorted arrays for quantiles & mid-rank pct
    ref = ctx_meta["ref_panel_post18"].copy()
    ref_m = ref.merge(pe[["code", "date", "pe_ttm"]], on=["code", "date"], how="inner")
    ref_pos = ref_m[np.isfinite(ref_m["pe_ttm"]) & (ref_m["pe_ttm"] > 0)]
    sorted_ref_by_date: dict[pd.Timestamp, np.ndarray] = {}
    q_edges_by_date: dict[pd.Timestamp, list[float]] = {}
    n_ref_all_by_date = ref.groupby("date").size().to_dict()
    for d, grp in ref_pos.groupby("date"):
        arr = np.sort(grp["pe_ttm"].to_numpy(dtype=float))
        sorted_ref_by_date[d] = arr
        q_edges_by_date[d] = np.quantile(arr, [0.2, 0.4, 0.6, 0.8], method="linear").tolist()

    out = sig_df.copy()
    ind_series, ind_names = attach_pit_industry(out)
    out["industry"] = ind_series.to_numpy()
    out["industry_name"] = [ind_names.get(v, v) for v in out["industry"]]

    has_c, has_r, pe_v, reasons, b_q, b_f, pe_p, ch_p, nln_pe = [], [], [], [], [], [], [], [], []
    for c, d, is_del in zip(out["code"].tolist(), out["signal_date"].tolist(), out["is_delisted_stock"].tolist()):
        hc = c in em_codes
        key = (c, d)
        has_row = key in pe_by_key
        raw_v = pe_by_key.get(key, float("nan"))
        pv = float(raw_v) if raw_v is not None else float("nan")
        reason = pe_skip_reason(d, hc, has_row, pv, bool(is_del))
        has_c.append(hc)
        has_r.append(has_row)
        pe_v.append(pv)
        arr = sorted_ref_by_date.get(d)
        if reason is None and arr is not None and len(arr) > 0:
            q_edges = q_edges_by_date[d]
            bq = assign_quintile_bucket(pv, q_edges)
            bf = assign_fixed_band(pv)
            left_i = int(np.searchsorted(arr, pv, side="left"))
            right_i = int(np.searchsorted(arr, pv, side="right"))
            pct_rank = ((left_i + right_i) / 2.0) / float(len(arr))  # mid-rank percentile in (0,1)
            reasons.append("OK_POSITIVE_PE")
            b_q.append(bq)
            b_f.append(bf)
            pe_p.append(pct_rank)
            ch_p.append(1.0 - pct_rank)
            nln_pe.append(-math.log(pv))
        else:
            reasons.append(reason if reason is not None else "PE_CROSS_SECTION_QUANTILE_UNAVAILABLE")
            b_q.append(None)
            b_f.append(None)
            pe_p.append(float("nan"))
            ch_p.append(float("nan"))
            nln_pe.append(float("nan"))

    out["pe_has_em_code"] = has_c
    out["pe_has_em_row_on_signal_date"] = has_r
    out["pe_ttm"] = pe_v
    out["pe_status_reason"] = reasons
    out["pe_quintile"] = b_q
    out["pe_fixed_band"] = b_f
    out["pe_pct"] = pe_p
    out["cheap_pct"] = ch_p
    out["neg_ln_pe"] = nln_pe

    adj_panel = pd.read_parquet(ROOT / "data" / "stocks" / "panel.parquet", columns=["code", "date", "adj_factor"])
    adj_panel["code"] = adj_panel["code"].astype(str)
    adj_panel["date"] = pd.to_datetime(adj_panel["date"]).astype("datetime64[ns]")
    flags_df = compute_share_transition_flags(pe, adj_panel)
    out = out.merge(flags_df, on=["code", "signal_date"], how="left")
    out["near_share_shift_20"] = out["near_share_shift_20"].fillna(False).astype(bool)

    n_ref_pos_by_date = {d: len(a) for d, a in sorted_ref_by_date.items()}
    cs_stats = {
        "n_signal_dates_post2018": len(n_ref_pos_by_date),
        "median_n_pit_eligible_stocks_per_signal_date": float(np.median(list(n_ref_all_by_date.values()))) if n_ref_all_by_date else None,
        "median_n_positive_pe_stocks_per_signal_date": float(np.median(list(n_ref_pos_by_date.values()))) if n_ref_pos_by_date else None,
        "min_n_positive_pe_stocks_per_signal_date": int(min(n_ref_pos_by_date.values())) if n_ref_pos_by_date else None,
        "median_positive_pe_coverage_of_pit_eligible": float(np.median([n_ref_pos_by_date[d] / n_ref_all_by_date[d] for d in n_ref_pos_by_date if n_ref_all_by_date.get(d, 0) > 0])) if n_ref_pos_by_date else None,
        "n_signals_unmapped_pit_industry_all_years": int((out["industry"] == "UNK").sum()),
        "n_signals_unmapped_pit_industry_post2018_exec": int(((out["industry"] == "UNK") & (out["signal_date"] >= PE_START) & (out["exec_status"] == "EXECUTED")).sum()),
    }
    return out, cs_stats


def shadow_group_label(r: pd.Series) -> str:
    if r["exec_status"] != "EXECUTED":
        return "SKIP_EXEC_FAILED"
    rsn = r["pe_status_reason"]
    if rsn == "BEFORE_PE_START_2018":
        return "SHADOW_PRE_2018_EXEC"
    if rsn == "PE_NEGATIVE":
        return "SHADOW_PE_NEGATIVE_LOSS"
    if rsn in ("PE_MISSING_DELISTED_NO_EM", "PE_MISSING_IN_MARKET_NO_EM", "PE_MISSING_NO_BAR_ON_SIGNAL_DATE", "PE_NAN_OR_INF", "PE_ZERO"):
        return "SHADOW_PE_MISSING_ALL"
    if rsn == "OK_POSITIVE_PE":
        return "POSITIVE_PE_ASSIGNED"
    return f"OTHER_{rsn}"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _pct(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, (int, float)) and not math.isfinite(float(x))):
        return "—"
    return f"{float(x) * 100:.{digits}f}%"


def _num(x: float | None, digits: int = 3) -> str:
    if x is None or (isinstance(x, (int, float)) and not math.isfinite(float(x))):
        return "—"
    return f"{float(x):.{digits}f}"


def _sci(x: float | None) -> str:
    if x is None or not math.isfinite(float(x)):
        return "—"
    return f"{float(x):.2e}"


def _pval(x: float | None) -> str:
    """Format p/q values without rounding tiny p-values to misleading 0.0000."""
    if x is None or not math.isfinite(float(x)):
        return "—"
    v = float(x)
    return f"{v:.2e}" if v < 0.0001 else f"{v:.4f}"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def run_analysis(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pe_path = ROOT / "data" / "pe_em" / "pe_ttm.parquet"
    manifest_path = ROOT / "data" / "pe_em" / "manifest.json"
    if not pe_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("data/pe_em cache or manifest missing; run python -m aql.data.fetch_pe_em first")

    panel_sha = sha256_file(ROOT / "data" / "stocks" / "panel.parquet")
    prereg_manifest_sha = sha256_file(ROOT / "reports" / "osratio_prereg" / "frozen_manifest.json")
    pe_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pe_df = pd.read_parquet(pe_path)

    # Load deprecated Setup A results (never overwrite its file)
    dep_path = out_dir / "deprecated_v1_setup_results.json"
    dep_data = json.loads(dep_path.read_text(encoding="utf-8")) if dep_path.exists() else None
    dep_primary_p: list[float] = []
    if dep_data is not None:
        for var in VARIANTS:
            for h in HS:
                t = next((x for x in dep_data.get("primary_tests", []) if x["variant"] == var and x["h"] == h), None)
                if t is not None and t.get("p_hh") is not None and math.isfinite(float(t["p_hh"])):
                    dep_primary_p.append(float(t["p_hh"]))

    pit_path = out_dir / "pit_spotcheck.json"
    pit_data = json.loads(pit_path.read_text(encoding="utf-8")) if pit_path.exists() else None

    p = M.EvalParams()
    sig_df, ctx_meta, ctx = build_signal_dataset()
    sig_all, cs_summary = attach_pe_and_buckets(sig_df, ctx_meta, pe_df)
    sig_all.to_parquet(out_dir / "pe_signal_assignments.parquet", index=False)

    panels: dict[str, Any] = {}
    primary_tests: list[dict[str, Any]] = []
    secondary_tests: list[dict[str, Any]] = []

    for var in VARIANTS:
        for h in HS:
            pkey = f"{var}|H{h}"
            sub_all = sig_all[(sig_all["variant"] == var) & (sig_all["h"] == h)].copy()
            exec_df = sub_all[sub_all["exec_status"] == "EXECUTED"].copy()
            post18_exec = exec_df[exec_df["signal_date"] >= PE_START].copy()
            post18_non_exec = sub_all[(sub_all["signal_date"] >= PE_START) & (sub_all["exec_status"] != "EXECUTED")]
            exec_non_exec_all = sub_all[sub_all["exec_status"] != "EXECUTED"]

            assigned_pos = exec_df[exec_df["pe_quintile"].notna()].copy()
            fb_assigned = exec_df[exec_df["pe_fixed_band"].notna()].copy()

            # A. Quintile descriptive + portfolio MDD via frozen simulate_portfolio
            quint_rows = []
            for q in QUINTILE_ORDER:
                d = assigned_pos[assigned_pos["pe_quintile"] == q]
                b = bucket_descriptive(d, q, QUINTILE_LABELS_CN[q])
                b.update(run_frozen_portfolio_stats(ctx, d, h, p))
                b["share_of_post18_executed"] = float(len(d) / len(post18_exec)) if len(post18_exec) else None
                b["share_of_positive_pe_assigned"] = float(len(d) / len(assigned_pos)) if len(assigned_pos) else None
                quint_rows.append(b)

            # B. Fixed-band descriptive + portfolio MDD
            fixed_rows = []
            for fb in FIXED_BAND_ORDER:
                d = fb_assigned[fb_assigned["pe_fixed_band"] == fb]
                b = bucket_descriptive(d, fb, FIXED_LABELS_CN[fb])
                b.update(run_frozen_portfolio_stats(ctx, d, h, p))
                fixed_rows.append(b)

            # C. Shadow groups (skipped samples' realized outcomes + portfolio stats where trades exist)
            exec_df["shadow_grp"] = exec_df.apply(shadow_group_label, axis=1)
            shadow_specs = [
                ("SHADOW_PRE_2018_EXEC", "2018年前可成交信号（无东财PE，时代基线对照）"),
                ("SHADOW_PE_NEGATIVE_LOSS", "被剔除的亏损股 PE<0（有真实收益，影子对照）"),
                ("SHADOW_PE_MISSING_ALL", "PE缺失被跳过合计（含退市股，影子对照）"),
            ]
            shadow_rows = []
            for key_s, cn in shadow_specs:
                d = exec_df[exec_df["shadow_grp"] == key_s]
                b = bucket_descriptive(d, key_s, cn, group_key=key_s)
                b["n_signals_post2018"] = int((d["signal_date"] >= PE_START).sum())
                b["share_of_post18_executed"] = float(b["n_signals_post2018"] / len(post18_exec)) if len(post18_exec) else None
                if key_s == "SHADOW_PRE_2018_EXEC":
                    b.update({"pf_n_trades": None, "pf_mdd_nav_post2018": None, "pf_cagr_nav_post2018": None, "pf_u_post2018": None, "pf_skip_reasons": {}})
                else:
                    b.update(run_frozen_portfolio_stats(ctx, d, h, p))
                shadow_rows.append(b)
            d_delmiss = exec_df[exec_df["pe_status_reason"] == "PE_MISSING_DELISTED_NO_EM"]
            shadow_delisted_only = bucket_descriptive(d_delmiss, "SHADOW_PE_MISSING_DELISTED", "其中：因退市导致东财无PE的信号（幸存者偏差缺口）", group_key="SHADOW_PE_MISSING_DELISTED")
            shadow_delisted_only["n_signals_post2018"] = int((d_delmiss["signal_date"] >= PE_START).sum())
            shadow_delisted_only.update(run_frozen_portfolio_stats(ctx, d_delmiss, h, p))

            # D. Post-hoc share-window sensitivity (descriptive only, no p-values)
            clean_assigned = assigned_pos[~assigned_pos["near_share_shift_20"]]
            q1_all = next(r["mean_E_main"] for r in quint_rows if r["bucket"] == "PE_Q1")
            q5_all = next(r["mean_E_main"] for r in quint_rows if r["bucket"] == "PE_Q5")
            q1_c = clean_assigned[clean_assigned["pe_quintile"] == "PE_Q1"]
            q5_c = clean_assigned[clean_assigned["pe_quintile"] == "PE_Q5"]
            q1_c_em = float(q1_c["E_main"].mean()) if len(q1_c) else None
            q5_c_em = float(q5_c["E_main"].mean()) if len(q5_c) else None
            share_window_sens = {
                "n_positive_pe_assigned_before": int(len(assigned_pos)),
                "n_excluded_near_share_shift_window": int(assigned_pos["near_share_shift_20"].sum()),
                "n_positive_pe_assigned_after": int(len(clean_assigned)),
                "q1_E_main_mean_all": q1_all, "q5_E_main_mean_all": q5_all,
                "q1_E_main_mean_excl_window": q1_c_em, "q5_E_main_mean_excl_window": q5_c_em,
                "raw_Q1_minus_Q5_E_main_all": (q1_all - q5_all) if (q1_all is not None and q5_all is not None) else None,
                "raw_Q1_minus_Q5_E_main_excl_share_window": (q1_c_em - q5_c_em) if (q1_c_em is not None and q5_c_em is not None) else None,
            }

            # Sub-period descriptive (Q1-Q5 and cheap_pct corr sign without p)
            subperiod_rows = []
            for pname, d0, d1 in SUBPERIOD_BOUNDS:
                sp = exec_df[(exec_df["signal_date"] >= d0) & (exec_df["signal_date"] <= d1)]
                q1 = sp[sp["pe_quintile"] == "PE_Q1"]
                q5 = sp[sp["pe_quintile"] == "PE_Q5"]
                q1_em = float(q1["E_main"].mean()) if len(q1) else None
                q5_em = float(q5["E_main"].mean()) if len(q5) else None
                q1_net = float(q1["net"].mean()) if len(q1) else None
                q5_net = float(q5["net"].mean()) if len(q5) else None
                subperiod_rows.append({
                    "subperiod": pname, "n_Q1": int(len(q1)), "n_Q5": int(len(q5)),
                    "mean_net_Q1": q1_net, "mean_net_Q5": q5_net,
                    "diff_net_Q1_minus_Q5": (q1_net - q5_net) if (q1_net is not None and q5_net is not None) else None,
                    "diff_E_main_Q1_minus_Q5": (q1_em - q5_em) if (q1_em is not None and q5_em is not None) else None,
                })

            # Formal HH models (Setup B, valid)
            m_cheap_em = run_industry_hh(assigned_pos, h, "E_main", "cheap_pct", use_year_fe=False)      # PRIMARY model M1
            m_cheap_net = run_industry_hh(assigned_pos, h, "net", "cheap_pct", use_year_fe=False)        # S3
            m_cheap_yr = run_industry_hh(assigned_pos, h, "E_main", "cheap_pct", use_year_fe=True)       # S4 (M2 year FE)
            m_qdum = run_industry_hh(assigned_pos, h, "E_main", "quintile_dummies", use_year_fe=False)   # S1 / S2
            m_nlnpe = run_industry_hh(assigned_pos, h, "E_main", "neg_ln_pe", use_year_fe=False)         # S5
            m_fbdum = run_industry_hh(fb_assigned, h, "E_main", "fixed_band_dummies", use_year_fe=False) # S6

            # Primary test record (cheap_pct coef, positive = cheaper better)
            tg = m_cheap_em.get("target") or {}
            primary_tests.append({
                "test_id": f"{pkey}|cheap_pct_E_main_M1", "variant": var, "h": h,
                "contrast": "cheap_pct 系数（便宜度分位 0~1，正数=越便宜后续超额越高）",
                "estimable": bool(m_cheap_em.get("estimable") and tg),
                "coef": tg.get("coef"), "se_hh": tg.get("se_hh"), "p_hh": tg.get("p_hh"), "ci_hh": tg.get("ci_hh"),
                "coef_per_1sd": tg.get("coef_per_1sd"), "mde80_per_1sd_hh": tg.get("mde80_per_1sd_hh"), "mde80_hh": tg.get("mde80_hh"),
                "se_cluster_ref_only": tg.get("se_cluster"), "p_cluster_ref_only": tg.get("p_cluster"),
                "se_ratio_hh_over_cluster": m_cheap_em.get("se_ratio_hh_over_cluster"),
                "hh_unreliable_flag": m_cheap_em.get("hh_unreliable_flag"),
                "caveat": m_cheap_em.get("caveat"),
                "n_obs_cells": m_cheap_em.get("n_obs_cells"), "n_weeks_regression": m_cheap_em.get("n_weeks_regression"),
                "W_overlap_weeks": m_cheap_em.get("W_overlap_weeks"), "sig_pairs_cnt_gt5_share": m_cheap_em.get("sig_pairs_cnt_gt5_share"),
            })

            def _sec(tag: str, cn: str, coef_v: Any, pval: Any, extra: dict | None = None) -> None:
                rec = {
                    "test_id": f"{pkey}|{tag}", "tag": tag, "label_cn": cn, "variant": var, "h": h,
                    "family": "secondary", "coef_or_stat": coef_v, "p_hh": pval,
                    "estimable": bool(pval is not None and math.isfinite(float(pval))),
                    "n_weeks_regression": None,
                }
                if extra:
                    rec.update(extra)
                secondary_tests.append(rec)

            t_s1 = (m_qdum.get("target") or {})
            _sec("S1_Q1_minus_Q5_E_main_quintiles", "五分位 Q1−Q5 差（正数=最便宜档比最贵档多赚）", t_s1.get("coef"), t_s1.get("p_hh"), {"n_weeks_regression": m_qdum.get("n_weeks_regression"), "se_hh": t_s1.get("se_hh")})
            _sec("S2_joint_wald_quintile_E_main", "五分位联合 Wald（任一档有差异，df=4）", (m_qdum.get("joint_wald") or {}).get("wald_hh"), (m_qdum.get("joint_wald") or {}).get("p_hh"), {"n_weeks_regression": m_qdum.get("n_weeks_regression")})
            t_s3 = (m_cheap_net.get("target") or {})
            _sec("S3_cheap_pct_net_M1", "便宜度分位 cheap_pct 系数，因变量=绝对净收益 net", t_s3.get("coef_per_1sd"), t_s3.get("p_hh"), {"note": "coef_or_stat 报告每 1 个标准差便宜度变化对应的收益变化", "n_weeks_regression": m_cheap_net.get("n_weeks_regression")})
            t_s4 = (m_cheap_yr.get("target") or {})
            _sec("S4_cheap_pct_E_main_yearFE", "便宜度分位 cheap_pct 系数，带真实年度固定效应（每 1SD）", t_s4.get("coef_per_1sd"), t_s4.get("p_hh"), {"n_weeks_regression": m_cheap_yr.get("n_weeks_regression")})
            t_s5 = (m_nlnpe.get("target") or {})
            _sec("S5_neg_ln_pe_E_main", "连续负对数PE(-ln PE) 系数（正数=PE越低越赚钱，每 1SD）", t_s5.get("coef_per_1sd"), t_s5.get("p_hh"), {"n_weeks_regression": m_nlnpe.get("n_weeks_regression")})
            _sec("S6_joint_wald_fixed_bands_E_main", "固定 PE 五档联合 Wald（df=4）", (m_fbdum.get("joint_wald") or {}).get("wald_hh"), (m_fbdum.get("joint_wald") or {}).get("p_hh"), {"n_weeks_regression": m_fbdum.get("n_weeks_regression")})

            # Portfolio skip reasons consolidated across the 5 quintiles (for reporting)
            pf_skips_quintiles: Counter = Counter()
            for r in quint_rows:
                pf_skips_quintiles.update(r.get("pf_skip_reasons") or {})
            if pf_skips_quintiles:
                pf_skips_note = "五档各自单独配一个 20 万账户模拟时合计发生的组合内跳过：" + "；".join(f"`{k}`={v} 次" for k, v in pf_skips_quintiles.most_common()) + "。其中 `MAX_POSITIONS` = 当时该账户已持满 20 只股票，按规则不再买第 21 只（不补位、不跨档调剂）。"
            else:
                pf_skips_note = "五档各自单独配 20 万账户模拟时均未触发资金/持仓上限跳过（各档信号稀疏或并发少，20 个仓位足够承接）。"

            panels[pkey] = {
                "variant": var, "h": h,
                "counts_overview": {
                    "n_dedup_signals_all_years": int(len(sub_all)),
                    "n_executed_all_years": int(len(exec_df)),
                    "n_exec_skipped_all_years": int(len(sub_all) - len(exec_df)),
                    "n_dedup_signals_post2018": int(len(sub_all[sub_all["signal_date"] >= PE_START])),
                    "n_executed_post2018": int(len(post18_exec)),
                    "n_exec_skipped_post2018": int(len(post18_non_exec)),
                    "n_positive_pe_assigned_quintiles": int(len(assigned_pos)),
                    "n_negative_pe_skipped_executed_post2018": int(((post18_exec["pe_status_reason"] == "PE_NEGATIVE")).sum()),
                    "n_delisted_missing_pe_post2018": int(((post18_exec["pe_status_reason"] == "PE_MISSING_DELISTED_NO_EM")).sum()),
                },
                "selection_skips_all_years": ctx_meta["selection_skips"][f"{var}_H{h}"],
                "exec_skip_reasons_all_years": {str(k): int(v) for k, v in exec_non_exec_all["exec_status"].value_counts().items()},
                "exec_skip_reasons_post2018": {str(k): int(v) for k, v in post18_non_exec["exec_status"].value_counts().items()},
                "pe_layer_reason_counts_on_executed_post2018": {str(k): int(v) for k, v in post18_exec["pe_status_reason"].value_counts().items()},
                "quintile_descriptive": quint_rows,
                "fixed_band_descriptive": fixed_rows,
                "shadow_groups": shadow_rows,
                "shadow_delisted_only": shadow_delisted_only,
                "portfolio_skip_note_five_separate_accounts": pf_skips_note,
                "share_shift_window_posthoc_sensitivity": share_window_sens,
                "subperiod_descriptive_Q1_minus_Q5": subperiod_rows,
                "hh_models": {
                    "primary_M1_cheap_pct_E_main": m_cheap_em,
                    "secondary_S3_cheap_pct_net": m_cheap_net,
                    "secondary_S4_cheap_pct_E_main_yearFE": m_cheap_yr,
                    "secondary_S1S2_quintile_dummies_E_main": m_qdum,
                    "secondary_S5_neg_ln_pe_E_main": m_nlnpe,
                    "secondary_S6_fixed_band_dummies_E_main": m_fbdum,
                },
            }

    # Multiplicity corrections
    p_prim_clean = [float(t["p_hh"]) if (t.get("p_hh") is not None and math.isfinite(float(t["p_hh"]))) else 1.0 for t in primary_tests]
    q_prim = _bh_fdr(p_prim_clean)
    h_prim = holm_adjust(p_prim_clean)
    # Combined-8 sensitivity with deprecated Setup A's 4 primary p-values
    comb_p = p_prim_clean + (dep_primary_p[:4] if len(dep_primary_p) == 4 else [])
    if len(comb_p) == 8:
        q_comb8 = _bh_fdr(comb_p)
        h_comb8 = holm_adjust(comb_p)
    else:
        q_comb8, h_comb8 = [None] * 4, [None] * 4
    for i, t in enumerate(primary_tests):
        t["q_bh_within_primary4"] = float(q_prim[i])
        t["p_holm_within_primary4"] = float(h_prim[i])
        t["p_bonferroni_within_primary4"] = float(min(1.0, 4.0 * p_prim_clean[i]))
        t["q_bh_within_combined8"] = float(q_comb8[i]) if q_comb8[i] is not None else None
        t["p_holm_within_combined8"] = float(h_comb8[i]) if h_comb8[i] is not None else None
        t["pass_holm_p_lt_0.05"] = bool(t["p_holm_within_primary4"] < 0.05)
        t["pass_bh_q_lt_0.10"] = bool(t["q_bh_within_primary4"] < 0.10)

    p_sec_clean = [float(t["p_hh"]) if (t.get("p_hh") is not None and math.isfinite(float(t["p_hh"]))) else 1.0 for t in secondary_tests]
    q_sec = _bh_fdr(p_sec_clean)
    h_sec = holm_adjust(p_sec_clean)
    for i, t in enumerate(secondary_tests):
        t["q_bh_within_secondary24"] = float(q_sec[i])
        t["p_holm_within_secondary24"] = float(h_sec[i])

    # Step-3 decision (strict pre-declared rule)
    decision_detail = {}
    robust_clue_variants = []
    for var in VARIANTS:
        p60 = next(t for t in primary_tests if t["variant"] == var and t["h"] == 60)
        p45 = next(t for t in primary_tests if t["variant"] == var and t["h"] == 45)
        s3_60 = next(t for t in secondary_tests if t["variant"] == var and t["h"] == 60 and t["tag"] == "S3_cheap_pct_net_M1")
        s3_45 = next(t for t in secondary_tests if t["variant"] == var and t["h"] == 45 and t["tag"] == "S3_cheap_pct_net_M1")
        pan60 = panels[f"{var}|H60"]
        subp = pan60["subperiod_descriptive_Q1_minus_Q5"]
        q1_em = next(r.get("mean_E_main") for r in pan60["quintile_descriptive"] if r["bucket"] == "PE_Q1")
        q5_em = next(r.get("mean_E_main") for r in pan60["quintile_descriptive"] if r["bucket"] == "PE_Q5")

        c1 = bool(
            p60["coef"] is not None and p60["coef"] > 0
            and (p60["p_holm_within_primary4"] < 0.05 or (p60["q_bh_within_primary4"] < 0.10 and (p60["p_hh"] or 1.0) < 0.025))
        )
        c2 = bool(
            p45["coef"] is not None and p45["coef"] > 0
            and (p45["p_holm_within_primary4"] < 0.05 or p45["q_bh_within_primary4"] < 0.10)
        )
        c3 = bool(
            (p60["n_weeks_regression"] or 0) >= 30 and (p45["n_weeks_regression"] or 0) >= 30
            and not p60["hh_unreliable_flag"] and not p45["hh_unreliable_flag"]
            and p60["mde80_per_1sd_hh"] is not None and p60["coef_per_1sd"] is not None
            and p60["mde80_per_1sd_hh"] < 1.5 * abs(p60["coef_per_1sd"])
        )
        n_subp_pos = sum(1 for s in subp if s["diff_E_main_Q1_minus_Q5"] is not None and s["diff_E_main_Q1_minus_Q5"] > 0)
        c4 = bool(
            (q1_em is not None and q5_em is not None and q1_em > q5_em)
            and n_subp_pos >= 2
            and (s3_60["coef_or_stat"] or 0) > 0 and (s3_45["coef_or_stat"] or 0) > 0
            and (p60["p_holm_within_combined8"] is not None and p60["p_holm_within_combined8"] < 0.05)
        )
        all_ok = bool(c1 and c2 and c3 and c4)
        decision_detail[var] = {
            "cond1_H60_cheap_coef_pos_and_mult_adj_sig": c1,
            "cond2_H45_cheap_coef_pos_and_mult_adj_sig": c2,
            "cond3_G_ge_30_and_no_variance_collapse_and_MDE_ok": c3,
            "cond4_quintile_subperiod_absnet_and_combined8_consistent": c4,
            "n_weeks_regression_H60": p60["n_weeks_regression"], "n_weeks_regression_H45": p45["n_weeks_regression"],
            "n_subperiods_Q1_beats_Q5_out_of_3": n_subp_pos,
            "hh_caveat_H60": p60.get("caveat"),
            "all_conditions_met_for_robust_clue": all_ok,
        }
        if all_ok:
            robust_clue_variants.append(var)

    worth_backfill = len(robust_clue_variants) > 0
    summary = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "setup_label": "Setup B (valid corrected setup: industry=PIT SW L1, industry-week cells, simulate_portfolio for MDD)",
        "spec_hierarchy": "SPEC-v1.6.md > SPEC-v1.5.md > SPEC-v1.4.md > SPEC-v1.3.md > SPEC-v1.2.md §2 > SPEC.md v1.1 (只读探索，不改 SPEC 与冻结结论)",
        "study_status": "EXPLORATORY_ONLY_NEW_DATA_DIMENSION (SPEC.md §1.4 原排除基本面；若未来进策略须用户批准新版本 SPEC 并重新预注册)",
        "integrity": {
            "panel_sha256_expected": EXPECTED_PANEL_SHA256, "panel_sha256_actual": panel_sha, "panel_sha256_ok": panel_sha == EXPECTED_PANEL_SHA256,
            "prereg_frozen_manifest_sha256_expected": EXPECTED_PREREG_MANIFEST_SHA256, "prereg_frozen_manifest_sha256_actual": prereg_manifest_sha, "prereg_frozen_manifest_sha256_ok": prereg_manifest_sha == EXPECTED_PREREG_MANIFEST_SHA256,
            "sealed_prereg_touched": False, "forward_2027_touched": False, "scheduled_tasks_created": False, "git_commit_or_push": False,
        },
        "pe_data_manifest_summary": {
            k: pe_manifest.get(k)
            for k in (
                "fetch_date", "generated_at", "elapsed_seconds", "concurrency_workers", "akshare_version",
                "date_min_actual", "date_max_actual", "n_panel_codes_total", "n_delisted_in_panel_excluded_from_fetch",
                "n_stock_basic_total_rows", "n_stock_basic_delisted_total", "n_target_in_market_codes",
                "n_codes_nonempty_ok_or_cached", "n_codes_returned_empty_no_exception", "n_codes_failed_after_retries",
                "total_rows_in_combined_parquet", "combined_parquet_sha256", "close_vs_panel_crosscheck",
            )
        },
        "pe_cross_section_summary": cs_summary,
        "fidelity_vs_frozen_events": ctx_meta["fidelity_vs_frozen_events"],
        "pit_spotcheck": pit_data,
        "deprecated_setup_audit": {
            "note": "Setup A 错误地把 PE 档标签传入 ols_overlap_hh 的 industry 参数（导致 cnt<=5 协方差清零 + 稀疏非平衡格子 MA(W) 理论核错配），并把稀疏单周均值串联算回撤。属于实现错误，在交付前自检发现作废。原结果完整保存在 reports/pe_explore_v1/deprecated_v1_setup_results.json，其 4 个主检验 p 值并入 combined-8 校正敏感性，累计试验次数如实计入 28 个。",
            "deprecated_primary_tests_summary": [
                {
                    "variant": t["variant"], "h": t["h"], "coef": t.get("coef"), "se_hh": t.get("se_hh"),
                    "p_hh": t.get("p_hh"), "n_weeks_regression": t.get("n_weeks_regression"),
                    "p_cluster_ref_only": t.get("p_cluster_ref_only"),
                }
                for t in (dep_data.get("primary_tests", []) if dep_data else [])
            ],
            "deprecated_setup_raw_Q1_minus_Q5_E_main_H3_H60": -0.0747960335455288,
        },
        "trial_accounting": {
            "n_current_valid_primary_tests": len(primary_tests),
            "n_current_valid_secondary_tests": len(secondary_tests),
            "n_current_valid_total_formal_tests": len(primary_tests) + len(secondary_tests),
            "n_deprecated_setup_formal_tests": 28 if dep_data is not None else 0,
            "n_cumulative_formal_tests_run_including_deprecated": (len(primary_tests) + len(secondary_tests)) + (28 if dep_data is not None else 0),
            "n_primary_non_estimable": int(sum(1 for t in primary_tests if not t["estimable"])),
            "n_secondary_non_estimable": int(sum(1 for t in secondary_tests if not t.get("estimable", False))),
            "n_primary_pass_uncorrected_p_0.05": int(sum(1 for t in primary_tests if (t["p_hh"] is not None and t["p_hh"] < 0.05))),
            "n_primary_pass_holm_0.05": int(sum(1 for t in primary_tests if t["pass_holm_p_lt_0.05"])),
            "n_primary_pass_holm_0.05_in_combined8": int(sum(1 for t in primary_tests if (t["p_holm_within_combined8"] is not None and t["p_holm_within_combined8"] < 0.05))),
            "n_secondary_pass_uncorrected_p_0.05": int(sum(1 for t in secondary_tests if (t["p_hh"] is not None and t["p_hh"] < 0.05))),
            "n_secondary_pass_bh_q_0.10_within_secondary": int(sum(1 for t in secondary_tests if t["q_bh_within_secondary24"] < 0.10)),
            "n_descriptive_bucket_cells_reported_quintile": int(sum(len(pan["quintile_descriptive"]) for pan in panels.values())),
            "n_descriptive_bucket_cells_reported_fixed": int(sum(len(pan["fixed_band_descriptive"]) for pan in panels.values())),
            "n_descriptive_shadow_rows_reported": int(sum(len(pan["shadow_groups"]) + 1 for pan in panels.values())),
            "n_descriptive_subperiod_rows": int(sum(len(pan["subperiod_descriptive_Q1_minus_Q5"]) for pan in panels.values())),
            "note": "有效推断基于当前 28 个正式检验（主族 4、次族 24，全部列出）。同时披露探索过程中因实现错误废弃的 28 个旧检验（留档 JSON），累计跑过的正式检验 56 个；主族额外给合并旧 4 个的 8 检验校正敏感性。描述性格子与子区间只报均值/胜率/回撤，不给未校正逐档 p 值。",
        },
        "primary_tests": primary_tests,
        "secondary_tests": secondary_tests,
        "step3_decision": {
            "overall_conclusion_label": "EXPLORATORY_CLUE_FOUND_NEEDS_PREREG_AND_BACKFILL" if worth_backfill else "NOT_SUPPORTED_OR_UNDERPOWERED_IN_2018_2026_NO_BACKFILL",
            "worth_spending_5_to_9h_backfill_2010_2017_and_delisted": worth_backfill,
            "robust_clue_variants": robust_clue_variants,
            "per_variant_rule_evaluation": decision_detail,
            "rule_text": "须同时满足：H60 便宜度分位系数>0 且主族校正显著(Holm p<0.05 或 BH q<0.10 且 p<0.025)；H45 同号且通过校正；G≥30 且无标准误塌缩警报、MDE80(每1SD)与效应相称；分档 Q1 平均超额>Q5、3 个子区间至少 2 个 Q1>Q5、绝对净收益 net 口径 H60/H45 系数均>0、且合并旧设定共 8 检验 Holm p 仍<0.05。规则在首次运行本有效模型前写死。",
        },
        "panels": panels,
        "reproduce_commands": {
            "fetch_pe": ".venv/Scripts/python.exe -m aql.data.fetch_pe_em --out-dir data/pe_em --workers 8",
            "pit_spotcheck": ".venv/Scripts/python.exe -m aql.analysis.pe_pit_spotcheck --out reports/pe_explore_v1/pit_spotcheck.json",
            "analyze_and_report": ".venv/Scripts/python.exe -m aql.analysis.pe_explore --out-dir reports/pe_explore_v1",
            "pytest": ".venv/Scripts/python.exe -m pytest",
            "sha256_check": ".venv/Scripts/python.exe -c \"import hashlib; [print(hashlib.sha256(open(p,'rb').read()).hexdigest(), p) for p in ['data/stocks/panel.parquet','reports/osratio_prereg/frozen_manifest.json']]\"",
        },
    }

    summary = _to_jsonable(summary)
    (out_dir / "pe_explore_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    report_md = build_markdown_report(summary)
    (out_dir / "pe_explore_report.md").write_text(report_md, encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Markdown report generator (结论先行 + 大白话 + 全部档位 + 跳过分布 + 试验次数 + 复现)
# ---------------------------------------------------------------------------


def build_markdown_report(s: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append

    dec = s["step3_decision"]
    prim = s["primary_tests"]
    worth = dec["worth_spending_5_to_9h_backfill_2010_2017_and_delisted"]
    ta = s["trial_accounting"]

    add("# PE（市盈率）对超跌反弹信号有没有增量信息？· 探索性调研报告 v1")
    add("")
    add(f"- 生成时间：{s['generated_at']}；代码版本：`{s['code_version']}`")
    add("- 性质：**只读探索性调研**。`SPEC.md §1.4` 原本排除基本面；本次不改任何 SPEC、不改冻结参数、不改任何既有回测结论、不碰冻结面板与封存件、不建定时任务、不运行 `forward_2027.py`。PE 若将来要进策略，必须由用户批准新版本 SPEC 并重新预注册。")
    add("- 规则优先级：`SPEC-v1.6.md` > `SPEC-v1.5.md` > `SPEC-v1.4.md` > `SPEC-v1.3.md` > `SPEC-v1.2.md §2` > `SPEC.md`。")
    add("")

    # ---------------- §0 一页纸结论 ----------------
    add("## 0. 一页纸结论（只看这一节也能做决定）")
    add("")
    if not worth:
        h2_s3_60 = next(t for t in s["secondary_tests"] if t["test_id"] == "H2|H60|S3_cheap_pct_net_M1")
        h2_s3_45 = next(t for t in s["secondary_tests"] if t["test_id"] == "H2|H45|S3_cheap_pct_net_M1")
        h2p60 = next(t for t in prim if t["variant"] == "H2" and t["h"] == 60)
        add(
            f"**一句话结论：对现有信号没有『稳健、值得为它补历史』的 PE 增量——建议到此为止，不值得花 5–9 小时去补 2010–2017 和退市股的历史 PE。**"
            f"更精确地说：主力可执行信号 **H3-MR-L 上所有 PE 分档/连续检验都不显著、且 2018 年后只有约 19 个独立触发周（功效不足）**；宽口径 **H2 在『超额收益（减同期大盘）』口径下确实出现了一个统计显著的反向现象（低 PE 股反弹偏弱、高 PE 股弹性更强，主检验 Holm p={_pval(h2p60['p_holm_within_primary4'])}），但换成『实际到手的绝对净收益』口径后不显著了（H60 p={_pval(h2_s3_60['p_hh'])}、H45 p={_pval(h2_s3_45['p_hh'])}）**，没过我们事先写死的『超额与绝对收益同向稳健』防假阳性条款。负结论也是成绩。"
        )
    else:
        add(f"**一句话结论：在 2018–2026 探索样本内出现了通过多重校正的 PE 增量线索（涉及 {', '.join(dec['robust_clue_variants'])}），但仍只是探索性线索、不能上线。是否按第 6 节补 2010–2017 与退市股历史，须用户拍板并先立新 SPEC 与预注册。**")
    add("")
    add("**关键数字的大白话解释：**")
    add("")
    for var in VARIANTS:
        pname_cn = "H3-MR-L（小盘超跌反弹主力信号）" if var == "H3-MR-L" else "H2（宽口径超跌拐头信号）"
        p60 = next(t for t in prim if t["variant"] == var and t["h"] == 60)
        p45 = next(t for t in prim if t["variant"] == var and t["h"] == 45)
        dv = dec["per_variant_rule_evaluation"][var]
        q_rows = s["panels"][f"{var}|H60"]["quintile_descriptive"]
        q1, q5 = q_rows[0], q_rows[-1]
        add(
            f"- **{pname_cn}（H60 主口径，超额 `E_main`）**：主检验用「便宜度分位」（在信号当天全市场盈利股里，PE 越低便宜度越接近 1、越高越接近 0）。"
            f"便宜度每提高 1 个标准差（相当于从市场里偏中游挪到偏便宜一截），后续 60 天相对全主板等权基准的超额收益平均变化 **{_pct(p60['coef_per_1sd'])}**（**正数=越便宜越赚钱；负数=越便宜超额越低、即低 PE 偏弱/高 PE 更强**）；"
            f"HH 重叠核检验 p = **{_pval(p60['p_hh'])}**，主族 4 个检验做多重校正后 Holm p = **{_pval(p60['p_holm_within_primary4'])}**"
            f"（把废弃的第一版 4 个 p 值也并进来算 8 个检验，Holm p = {_pval(p60['p_holm_within_combined8'])}）。"
        )
        add(
            f"  - H45 确认口径每 1 个标准差便宜度的超额变化为 **{_pct(p45['coef_per_1sd'])}**（HH p = {_pval(p45['p_hh'])}，Holm p = {_pval(p45['p_holm_within_primary4'])}）；"
            f"进入 HH 回归的独立信号周数：H60 = **{p60['n_weeks_regression']} 周**、H45 = **{p45['n_weeks_regression']} 周**"
            + (f"。**功效警告**：{p60['caveat']}" if p60.get("hh_unreliable_flag") else "。")
        )
        add(
            f"  - 直观档位对比（H60）：最便宜 20%（Q1，PE 中位数约 **{_num(q1.get('pe_median'), 1)} 倍**）共 {q1['n_signals']} 笔，平均单笔净赚 **{_pct(q1.get('mean_net'))}**、胜率 **{_pct(q1.get('win_H'))}**、平均超额 **{_pct(q1.get('mean_E_main'))}**；"
            f"正 PE 里最贵 20%（Q5，PE 中位数约 **{_num(q5.get('pe_median'), 1)} 倍**）共 {q5['n_signals']} 笔，平均单笔净赚 **{_pct(q5.get('mean_net'))}**、胜率 **{_pct(q5.get('win_H'))}**、平均超额 **{_pct(q5.get('mean_E_main'))}**。"
        )
        failed_names = []
        label_map = {
            "cond1_H60_cheap_coef_pos_and_mult_adj_sig": "H60 便宜度正向显著性（过校正）",
            "cond2_H45_cheap_coef_pos_and_mult_adj_sig": "H45 同方向显著性（过校正）",
            "cond3_G_ge_30_and_no_variance_collapse_and_MDE_ok": "独立周数 ≥30 / 方差稳定 / 检验功效",
            "cond4_quintile_subperiod_absnet_and_combined8_consistent": "分档方向 + 子区间 + 绝对收益 + 合并旧检验一致性",
        }
        for k, cn in label_map.items():
            if not dv[k]:
                failed_names.append(cn)
        add(f"  - 对照事先写死的「值得补历史」军令状，**未通过的关卡**：{'；'.join(failed_names) if failed_names else '全部通过（但仍需预注册与补历史交叉验证）'}。")
        mde_txt = _pct(p60.get("mde80_per_1sd_hh")) if p60.get("mde80_per_1sd_hh") is not None else "—"
        add(f"  - 检验功效翻译（MDE80）：以现有样本量和波动，便宜度每 1 个标准差带来的真实超额差要大于 **约 {mde_txt}**，才有约 80% 把握在 5% 显著性水平下辨认出来；比这更小的差别很容易被噪音盖住。")
        if var == "H2":
            s3_60 = next(t for t in s["secondary_tests"] if t["test_id"] == f"{var}|H60|S3_cheap_pct_net_M1")
            s3_45 = next(t for t in s["secondary_tests"] if t["test_id"] == f"{var}|H45|S3_cheap_pct_net_M1")
            q_all = s["panels"][f"{var}|H60"]["quintile_descriptive"]
            q_all_h45 = s["panels"][f"{var}|H45"]["quintile_descriptive"]
            add(
                f"  - **低 PE 档更准确的画像不是『差』，而是『防御有余、弹性不足』**：看真实 20 万组合最大回撤（H45），Q1（低 PE）最大回撤只有 **{_pct(q_all_h45[0].get('pf_mdd_nav_post2018'))}**，而 Q5（高 PE）达到 **{_pct(q_all_h45[-1].get('pf_mdd_nav_post2018'))}**——低 PE 像压舱石（跌得少），高 PE 像弹簧（弹得猛、但回撤也大一倍）。超跌反弹策略本就想要「弹性」，所以低 PE 拉低了弹性均值，但代价是高 PE 承担了更大回撤。"
            )
            add(
                f"  - **为什么不能因为 H2 主检验显著就追『高 PE』去补历史**：把因变量从「减掉大盘基准的超额」换成**投资者真正拿到手的绝对净收益 `net`** 后（次检验 S3），便宜度每 1SD 的效应在 H60 只剩 {_pct(s3_60['coef_or_stat'])}（HH p={_pval(s3_60['p_hh'])}）、H45 只剩 {_pct(s3_45['coef_or_stat'])}（HH p={_pval(s3_45['p_hh'])}）——都不显著。换句话说，超额口径的显著很大程度上来自**不同 PE 档信号触发在不同市场时点（高 PE 股扎堆在恐慌暴跌周触发，随后大盘整体反弹也猛）**，扣掉时点噪音后相对基准有差，但绝对赚钱本身并不稳。我们事先写死的军令状条件④明确要求『超额与绝对收益同向为正』，就是为了拦住这种只在一把尺子上好看的现象。"
            )

    # Shadow insights (H2 H60 and H3 H60)
    add("")
    add("- **两个跟直觉相反、必须知道的被剔除组表现（影子记录）**：")
    for var in VARIANTS:
        pan = s["panels"][f"{var}|H60"]
        neg = next(r for r in pan["shadow_groups"] if r["group"] == "SHADOW_PE_NEGATIVE_LOSS")
        dm = pan["shadow_delisted_only"]
        c = pan["counts_overview"]
        if neg.get("n_signals", 0) > 0:
            add(
                f"  - **{var} 被剔除的亏损股（PE<0，H60 共 {neg['n_signals']} 笔）**：后来平均单笔净收益竟是 **{_pct(neg.get('mean_net'))}**、胜率 **{_pct(neg.get('win_H'))}**、平均超额 **{_pct(neg.get('mean_E_main'))}**"
                f"（同期正 PE 五档里最好一档平均净收益约 {_pct(max(r.get('mean_net') or -9 for r in pan['quintile_descriptive']))}）。"
                "超跌信号里亏钱的公司经常靠「困境反转、重整预期、游资炒作」大涨——**不能想当然以为剔掉亏损股能提纯收益，也不能把负 PE 当「最便宜」混进 Q1**。"
            )
        if dm.get("n_signals", 0) > 0:
            add(
                f"  - **{var} 因后来退市而查不到东财 PE 的信号（2018 后可成交里漏掉 {c['n_delisted_missing_pe_post2018']} 笔）**：这些股票在退市前触发超跌信号后的真实平均净收益为 **{_pct(dm.get('mean_net'))}**、胜率 **{_pct(dm.get('win_H'))}**、平均超额 **{_pct(dm.get('mean_E_main'))}**。"
                f"加上正 PE 五档只占 2018 后可成交信号 {c['n_positive_pe_assigned_quintiles']}/{c['n_executed_post2018']}（{_pct(c['n_positive_pe_assigned_quintiles']/max(1,c['n_executed_post2018']),1)}），其余被负 PE 或缺失筛掉——所以任何「只挑正 PE 存活股」算出的好看数字都要先问一句：被筛掉的那些是不是更惨？"
            )
    add("")

    add("**术语一句话翻译（不懂金融术语看这张表就够）：**")
    add("")
    add("| 术语 | 大白话意思 |")
    add("|---|---|")
    add("| PE(TTM) 市盈率 | 股价 ÷ 最近 12 个月每股收益。10 倍大意是「按当前赚钱速度约 10 年利润抵回股价」；**亏损企业没有正 PE（PE 是负的）** |")
    add("| 便宜度分位 `cheap_pct` | 在当天所有盈利（正 PE）主板股里按 PE 从低到高排队，最便宜排最前（接近 1），最贵排最后（接近 0）；同一只股票便宜度越高越「便宜」 |")
    add("| PIT（当时可知） | 只用那一天收盘后市场上已经公开的信息，不许拿后来才公布的财报倒推过去 |")
    add("| 幸存者偏差 | 把后来退市倒掉的股票悄悄删掉、只挑活下来的算平均分——相当于考试只统计及格的人 |")
    add("| HH（Hansen-Hodrick）重叠核检验 | 持有 45–60 天的相邻交易收益重叠 80%–92%，不能当成独立事件数；HH 用理论重叠核给误差「消肿」，避免把巧合当规律 |")
    add("| 一维周聚类 p 值 | 只管同一周相关、不管相邻周重叠的旧算法；实测纯靠运气也有 40%–55% 概率报「显著」，本报告只展示、绝不拿它下结论 |")
    add("| 多重检验校正（Holm / BH） | 同时试很多个规则/档位，总会碰上一两个好看的；校正就是把及格线相应抬高，防止「猴子扔飞镖中了一次就宣称神射手」 |")
    add("| 预注册 | 先立军令状再考试：规则、分档、及格线提前写死，跑完按原判据判，不许考砸了改分数线 |")
    add("| 负结论也是成绩 | 证明「这条路加进去没用 / 现有样本说不清」同样是有价值的成果，省下的是真金白银和几小时补数时间 |")
    add("| 两种回撤 | `mae_mean` = 单笔买进去后、持有期间最惨时平均往下浮亏多少；`pf_mdd_nav_post2018` = 按真实 20 万账户（单笔 1 万、最多 20 仓、现金不足不买）连续盯市，从账户最高点跌到最低点最多亏多少 |")
    add("")

    # ---------------- §1 数据与 PIT ----------------
    add("## 1. 补数据与 PIT 抽检证据（只写新目录，旧文件 0 改动）")
    add("")
    m = s["pe_data_manifest_summary"]
    cc = m["close_vs_panel_crosscheck"] or {}
    add(f"- 缓存目录：`data/pe_em/`（逐只缓存 `data/pe_em/stocks/<code>.parquet` + 汇总 `data/pe_em/pe_ttm.parquet` + 清单 `data/pe_em/manifest.json`；`spotcheck_aux/` 存本次 PIT 抽检的辅助缓存）。")
    add(f"- 抓取日期：{m['fetch_date']}；数据起止：{m['date_min_actual']} 至 {m['date_max_actual']}（东财估值接口已含 2026-12-28 收盘，冻结面板最后交易日是 2026-12-25；信号只在面板日期上匹配，多出来的 2026-12-28 不会参与信号或收益计算）。")
    add(f"- 目标范围：冻结主板面板 3,423 只中**在市主板股票 {m['n_target_in_market_codes']} 只**（`stock_basic.out_date` 为空、代码 60/00 开头）；面板内退市股 {m['n_delisted_in_panel_excluded_from_fetch']} 只不抓（东财对退市股全部返回空）。")
    add(f"- 抓取结果：非空成功 **{m['n_codes_nonempty_ok_or_cached']} 只**、返回空表（无异常）{m['n_codes_returned_empty_no_exception']} 只、重试后失败 **{m['n_codes_failed_after_retries']} 只**；总行数 **{m['total_rows_in_combined_parquet']:,} 行**；耗时 **{m['elapsed_seconds']} 秒**（{m['concurrency_workers']} 线程；东财估值接口是纯 HTTP JSON，不涉及会崩进程的 py_mini_racer）。")
    add(f"- SHA-256 锚点：汇总 parquet `{m['combined_parquet_sha256']}`；冻结面板复核 **`{'一致（未改动）' if s['integrity']['panel_sha256_ok'] else '不一致！'}`**；封存清单 `frozen_manifest.json` 复核 **`{'一致（未改动）' if s['integrity']['prereg_frozen_manifest_sha256_ok'] else '不一致！'}`**。")
    add(f"- 收盘价全面板对拍（2018-01-02 后）：面板侧 2018 后共 {cc.get('panel_rows_since_2018', 0):,} 行，精确 `(code, date)` 匹配上 **{cc.get('matched_rows_inner_join', 0):,} 行**；未匹配上的 {cc.get('unmatched_panel_rows_since_2018', 0):,} 行**经逐行核验全部属于 230 只退市股**（3,193 只在市股票的行缺失数为 **0**，即东财对在市股票交易日全覆盖、一天不缺）。匹配行中收盘价相差 >0.001 元的有 **{cc.get('close_diff_gt_0.001_count', 0)} 行（占 0.0089%）**，主要是 2018 年部分 `600xxx` 股票相差 1–3 分钱（如 16.50 vs 16.49，最大差 {cc.get('max_abs_close_diff'):.2f} 元），面板自身 `close/preclose-1` 与其 `pct_chg` 完全一致，属当时面板的新浪源与东财源在极早期个别日期的收盘小差。本研究直接用东财自带 `PE(TTM)` 分档、用冻结面板复权价算收益，**不用东财价格算收益**，不受影响。")
    cs = s["pe_cross_section_summary"]
    add(f"- 截面分位参考池（信号日当天 PIT 合格主板池中的正 PE 股票）：中位 **{cs['median_n_positive_pe_stocks_per_signal_date']:.0f} 只** / 合格池 **{cs['median_n_pit_eligible_stocks_per_signal_date']:.0f} 只**（中位覆盖率 **{_pct(cs['median_positive_pe_coverage_of_pit_eligible'])}**，其余主要是亏损负 PE 股票）。信号行业标签采用 PIT 历史映射，未映射行业 `UNK` 的 2018 后可成交信号仅 **{cs['n_signals_unmapped_pit_industry_post2018_exec']} 笔**。")
    add("")
    add("**三个事先声明的硬局限：**")
    add("")
    add("1. **起点只有 2018-01-02**：覆盖不了项目 G3 要求的 2010–2020 检验段中的 **2010–2017 共 8 年**（2015 疯牛与杠杆股灾、2010–2014 慢熊与结构市完全不在内）。")
    add(f"2. **退市股全缺（幸存者偏差）**：面板内 **230/3,423 = 6.72%** 的股票后来退市，东财全部无 PE；`stock_basic.csv` 全表退市股为 **297/3,490 = 8.51%**（差的 67 只在 2010 年面板开始前已退市、不在面板内）。提示词中的 297/3490 与本报告 230/3423 是「全表口径」与「面板内口径」两个不同分母，均如实给出。")
    add("3. **亏损股 PE 为负**：负得越多只代表亏得越狠，不代表越便宜。事先规定负 PE 一律不进正 PE 五档排位、记跳过原因，并报告其影子收益。")
    add("")

    # 1.1 PIT audit
    add("### 1.1 PIT 抽检（5 只非 000001 新抽 + 000001 对照）——没偷看未来，但切换细节比前期报告精细")
    add("")
    pit = s.get("pit_spotcheck")
    if pit is None:
        add("- 未找到 `pit_spotcheck.json`。")
    else:
        ag = pit["aggregate_main5_non_000001"]
        add("**结论：东财 `PE(TTM)` 的利润分母不引用尚未公告的未来财报（PIT 干净），但真实切换规则有两点细节，本次实测修正了前期只看单一案例的简单概括，必须如实写出：**")
        add("")
        add(f"- **铁证 1（无公告的平静窗口，分母绝不偷跑）**：5 只新抽股票（茅台 `600519`、紫金 `601899`、比亚迪 `002594`、招行 `600036`、顺鑫 `000860`）在「前后 5 个自然日内无任何定期报告 `pubDate`、也无业绩快报公告日，且当天与前一日均非除权日」的平静交易日共 **{ag['total_calm_days']:,} 天**。若东财偷看未来财报，隐含每股收益（`股价 ÷ PE`）一定会在无公告日偷偷改变；实测这些天里隐含 EPS 变化 ≤0.01%（基本纹丝不动）的比例达 **{_pct(ag['weighted_calm_implied_eps_unchanged_within_0.01pct_share'], 2)}**。")
        add(f"- **铁证 2（利润分母跳变 100% 紧跟公开披露）**：5 只股票隐含净利润（`总市值 ÷ PE(TTM)`）单日跳变超过 1% 的日子共 **{ag['total_profit_jump_gt_1pct_days']} 天**，其中 **{ag['total_profit_jump_days_with_disclosure_within_7d']} 天（{_pct(ag['weighted_profit_jump_near_disclosure_share'], 1)}）**都在前 7 个自然日内的公开公告（正式季报/年报 `pubDate` 或业绩快报公告日）之后。")
        add("- **两个比前期报告更准确的细节（对前期简单概括的诚实补充）**：")
        add("  1. **公告落款日当天收盘就用新季报（若落款日是交易日）**：A 股公告落款日通常就是「前一晚挂网后的次日日期」，所以落款日 `pubDate` 当天收盘时市场早已知道新季报。实测 `pubDate` 恰好等于交易日当天时，茅台、紫金、招行、顺鑫以及平安银行的「当天已用新季报 `epsTTM`」吻合率全部是 **100.0%**（比亚迪 92.9%，差的几天在送转股本变动窗口）。前期报告测 `000001` 在 `2025-03-15`（**周六**）公告、`2025-03-17`（周一）才切，那是跨周末的自然结果，不是「落款日恒不生效」。对本项目「信号日收盘后评估、次一交易日开盘才下单」的时间线而言，两种口径下 PE 在下单时点都已 100% 公开可知，**均无未来函数**。")
        add("  2. **业绩快报会让东财 PE 提前 1–2 个月用上全年利润**：银行、部分公司会先发「业绩快报」（如平安银行 2018 年报快报公告日 `2019-01-04`、2022 年报快报公告日 `2023-01-17`，与 baostock `query_performance_express_report` 的 `performanceExpPubDate` 精确一致），东财 PE 在快报公开后**立即**切换，而 baostock `query_profit_data` 只含正式定期报告（正式年报 3 月才出 `pubDate`）。所以拿单张季报 `epsTTM` 去硬对 1–2 月或茅台 7 月初经营数据窗口，会看到合理差异——那是东财用了**更早公开的真实公告**，不是偷看未来。另排掉一个数据坑：东财 `ak.stock_yjkb_em` 的 `公告日期` 列实测存在整体错配到下一期的错误，**不可用作 PIT 日期**。")
        add("")
        add("| 代码 | 身份 | 平静日数 | 平静日隐含EPS不变(≤0.01%)比例 | 隐含利润跳变>1%天数(7日内有公告数) | `pubDate`当天已用新季报比例(±1%) | 全样本按`pubDate<=d`吻合率(±1%) | 收盘价与面板差异行数(>0.001元) |")
        add("|---|---|---:|---:|---|---:|---:|---:|")
        for r in pit["per_stock"]:
            cw = r["calm_window"]
            jp = r["implied_profit_jumps_gt_1pct"]
            add(
                f"| {r['code']} | {'前期对照' if r['is_reference_000001'] else '本次新抽'} | {cw['n_calm_non_exdiv_days']:,} | {_pct(cw['eps_implied_unchanged_within_0.01pct_share'], 2)} | "
                f"{jp['n_jump_days']}（{jp['n_with_disclosure_in_prior_7_calendar_days']}） | {_pct(r['on_pubDate_day_new_report_match_1pct_pubDate_le'], 1)} | {_pct(r['match_rate_within_1pct_pubDate_le'], 2)} | "
                f"{r['close_vs_panel']['diff_gt_0.001']} / {r['close_vs_panel']['matched_rows']} |"
            )
        add("")
        add(f"- 5 只新抽股票收盘价对拍合计 {ag['all_5_stocks_close_matched_total_rows']:,} 行匹配，仅 **{ag['all_5_stocks_close_diff_gt_0.001_total_rows']} 行**差异 >0.001 元（紫金矿业 `2018-06-25` 面板 3.74 vs 东财 3.73，差 1 分钱的早期源差异）。")

        # Boundary table from a weekday pubDate
        chosen_r, chosen_b = None, None
        for r in pit["per_stock"]:
            for b in r.get("boundary_tables_top_eps_steps") or []:
                pd_str = b["announcement_pubDate"]
                has_pre_days = sum(1 for x in b["rows"] if x["date"] < pd_str) >= 2
                if "2018-01-15" <= pd_str <= "2025-12-01" and pd.Timestamp(pd_str).day_of_week < 5 and has_pre_days and chosen_b is None:
                    chosen_r, chosen_b = r, b
        if chosen_b is None and pit["per_stock"][0].get("boundary_tables_top_eps_steps"):
            chosen_r = pit["per_stock"][0]
            chosen_b = chosen_r["boundary_tables_top_eps_steps"][0]
        if chosen_b is not None:
            add("")
            add(f"- **逐日切换实例（{chosen_r['code']}，公告落款日 `{chosen_b['announcement_pubDate']}`，新报告期 `{chosen_b['statDate']}`）**：新 `epsTTM = {chosen_b['new_epsTTM']:.6f}`、旧 `epsTTM = {chosen_b['prev_epsTTM']}`。")
            add("")
            add("| 交易日 | 收盘价(东财) | PE(TTM) | 隐含EPS | 按落款日`pubDate<=d`应对应`epsTTM` | 相对误差 |")
            add("|---|---:|---:|---:|---:|---:|")
            for row in chosen_b["rows"]:
                ei = f"{row['eps_implied']:.6f}" if row["eps_implied"] is not None else "—"
                ble = f"{row['epsTTM_if_pubDate_le']:.6f}" if row["epsTTM_if_pubDate_le"] is not None else "—"
                add(f"| {row['date']} | {row['close_em']:.2f} | {row['pe_ttm'] if row['pe_ttm'] is not None else 0:.4f} | {ei} | {ble} | {_pct(row['rel_err_pubDate_le'], 3) if row['rel_err_pubDate_le'] is not None else '—'} |")

        ex_r, ex_ex = None, None
        for r in pit["per_stock"]:
            if r["code"] == "600036" and r.get("express_report_example"):
                ex_r, ex_ex = r, r["express_report_example"]
        if ex_r is None:
            for r in pit["per_stock"]:
                if r.get("express_report_example"):
                    ex_r, ex_ex = r, r["express_report_example"]
                    break
        if ex_ex is not None:
            add("")
            add(f"- **业绩快报提前切换实证（{ex_r['code']}）**：快报公告日 `{ex_ex['ex_pub']}`（报告期 `{ex_ex['ex_stat']}`），同一报告期正式报告 `pubDate = {ex_ex['formal_pubDate_of_same_statDate']}`。快报公告后东财隐含 EPS 已跳到新水平，早于正式报告日：")
            add("")
            add("| 交易日 | 收盘价(东财) | PE(TTM) | 隐含EPS | 按正式季报`pubDate<=d`期望epsTTM | 与正式季报epsTTM差异 |")
            add("|---|---:|---:|---:|---:|---|")
            for row in ex_ex["rows"]:
                ei = f"{row['eps_implied']:.6f}" if row["eps_implied"] is not None else "—"
                ble = f"{row['epsTTM_if_pubDate_le']:.6f}" if row["epsTTM_if_pubDate_le"] is not None else "—"
                pe_s = f"{row['pe_ttm']:.4f}" if row["pe_ttm"] is not None else "—"
                add(f"| {row['date']} | {row['close_em']:.2f} | {pe_s} | {ei} | {ble} | {_pct(row['rel_err_pubDate_le'], 2) if row['rel_err_pubDate_le'] is not None else '—'} |")
        add("")
        add("- 机器可读逐日证据：`reports/pe_explore_v1/pit_spotcheck.json`（每股 3 个最大盈利跳变窗口 + 1 个快报窗口）。")
        add("")

        add("### 1.2 数据质量新发现：送转/股本变动前后「东财总股本字段错记」会扭曲 PE（已量化覆盖范围）")
        add("")
        dq = pit["data_quality_share_count_distortion"]
        byd = dq["byd_case"]
        mc = dq["market_continuity"]
        add(f"- **实锤案例（比亚迪 `002594`）**：{byd['summary']}")
        add("")
        add("| 日期 | 收盘价(元) | 东财PE(TTM) | 总市值(亿元) | 东财总股本(亿股) | 复权因子 | 是否除权日 |")
        add("|---|---:|---:|---:|---:|---:|---|")
        for row in byd["window_jump_up_2025_06_10"]:
            add(f"| {row['date']} | {row['close_em']:.2f} | {row['pe_ttm']:.2f} | {row['total_mcap']/1e8:,.1f} | {row['shares_em']/1e8:.2f} | {row['adj_factor']:.6f} | {'是' if row['ex_div'] else '否'} |")
        add("")
        add(f"- 2025-07-29 除权日又跳回正常（当天真实股价涨幅 +0.37%，PE 却从 41.30 倍掉到 22.65 倍，单日 -45%）。这说明**东财 PE 的『利润分母』虽然 PIT 干净，但『股本/总市值口径』在部分股票股本变动前后会出现持续数周的错记平台**，会人为把 PE 推高或压低。")
        add(f"- **全市场与信号影响量化**：非除权日 PE 变动与复权价变动偏离 >10% 的日子占 {_pct(mc['non_exdiv_pe_jump_gt10pct_vs_adjprice_share'], 2)}（其中多数是正常财报/快报利润切换）。定义事后诊断标记「股本剧变/错记过渡窗口」（复权因子归一后的总股本偏离前后 20 日中位数 >15% 的日子及前后各 20 个交易日，**仅作事后敏感性，不用于主分析剔除**）：该窗口覆盖全市场在市股票交易日的 **{_pct(mc['all_in_market_rows_near_share_shift_20_share'], 2)}**，在我们的正 PE 分档信号里仅覆盖 `H2 × H60` **{s['panels']['H2|H60']['share_shift_window_posthoc_sensitivity']['n_excluded_near_share_shift_window']} 笔（占分档信号 {_pct(s['panels']['H2|H60']['share_shift_window_posthoc_sensitivity']['n_excluded_near_share_shift_window']/max(1,s['panels']['H2|H60']['counts_overview']['n_positive_pe_assigned_quintiles']), 2)}）**、`H3-MR-L` **{s['panels']['H3-MR-L|H60']['share_shift_window_posthoc_sensitivity']['n_excluded_near_share_shift_window']} 笔**。剔除前后的描述性均值差见 §4 各表下方 F 行。")
        add("")

    # ---------------- §2 信号样本与冻结基线对拍 ----------------
    add("## 2. 信号样本与冻结基线对拍")
    add("")
    add("- 直接调用冻结 `module_a_eval`（`EvalParams()` + `special_treatment` 退市整理期 overlay）：信号周最后一个交易日收盘评估，次一交易日开盘买入，T+H 收盘卖出（收盘跌停顺延），扣冻结费用与滑点，信号级收益为口径 A（复权价 `net`，`E_main = net − 同期全主板等权基准 b_main`）。")
    add("- 与冻结文件 `reports/module_a_datacare_v1/module_a_events.parquet` 逐笔对拍：")
    add("")
    add("| 信号 × 持有期 | 去重后信号数 | 本次重放成交笔数 | 冻结文件笔数 | 逐笔 `net` 最大绝对差 | 对拍通过 |")
    add("|---|---:|---:|---:|---:|---|")
    for k, f in s["fidelity_vs_frozen_events"].items():
        add(f"| {k} | {f['n_signals_dedup']} | {f['n_events_replay']} | {f['n_events_frozen']} | {f['max_abs_net_diff_vs_frozen']} | {'✅ 是' if f['pass_zero_diff'] else '❌ 否'} |")
    add("")
    add("- 样本诚实声明：2018–2026 与项目已知开发样本（2021–2026）高度重叠，**不是独立样本外**。结论只能是探索性证据。")
    add("")

    # ---------------- §3 主推断 ----------------
    add("## 3. 主推断结果（Hansen-Hodrick 重叠核 + 多重检验校正）")
    add("")
    add("**模型与面板怎么搭的（为什么这样用 `ols_overlap_hh` 才正确）**：")
    add("- `ols_overlap_hh` 要求 `industry` 列代表真实的横截面相关组（它内部把残差透视为 `(week_idx, industry)` 矩阵估计跨行业残差协方差 `Sig`）。因此：")
    add("  - **`industry` 放真实的 PIT 申万一级行业**（由 `classification.parquet` 按 `start_date <= signal_date` 取当时 `industry_code` 前两位，一对一对应 31 个一级行业，未映射归 `UNK`）——既符合函数设计，又顺带**自动加入了 31 个行业固定效应**，控制了「低 PE 档全是银行煤炭、高 PE 档全是成长股」的行业混杂；")
    add("  - **面板单位 = `(交易周 week_idx, 申万一级行业)`**：把同一周同一行业里所有入选信号的超额收益 `E_main`、便宜度 `cheap_pct`、对数流通市值 `ln_mcap` 分别取格子均值（每周每行业至多一行，避免重复键报错，也避免同周同行业几十只股票把权重拉歪）；")
    add("  - 模型 M1：`E_main ~ cheap_pct + ln_mcap + 行业固定效应`（`year` 设为常数以抑制年份虚拟变量，避免在 H3-MR-L 仅有约 19 个信号周时把自由度吃光；因 `E_main` 已减去同窗口市场基准 `b_main`。带真实年度固定效应的版本在次检验 S4）。`cheap_pct` 取值 0–1，**越大越便宜**，所以系数 **>0 表示「越便宜后续超额越高」**。为便于直观看幅度，表中同时列出「便宜度每提高 1 个标准差（约 0.25–0.29 的分位幅度）对应的超额收益变化」。")
    add("- **重叠推断与多重校正**：调用 `src/aql/analysis/panel_hac.py:ols_overlap_hh`（Hansen-Hodrick 固定重叠核 `W = ceil(H/5)`，H60 时 W=12 周、H45 时 W=9 周），p 值用稳定的 `math.erfc` 计算（不会下溢成 0）。主族固定 **4 个检验**（2 个信号 × H60/H45），同时做 BH-FDR、Holm、Bonferroni 校正，并额外报告把废弃第一版的 4 个 p 值也合并进来（共 8 个）的 Holm/BH 校正结果。")
    add("")

    add("### 3.1 主族 4 个检验（有效模型 Setup B）")
    add("")
    add("| 信号 | 持有期 | 每1SD便宜度超额效应 | HH 标准误(SE) | HH 95% 置信区间(系数) | **HH p 值** | BH q(主族4) | Holm p(主族4) | Holm p(含旧8) | 进回归独立周数 G | SE_hh/SE_周聚类 | 方差异常警报? |")
    add("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for t in prim:
        ci = t["ci_hh"] or [None, None]
        ci_s = f"[{_num(ci[0], 4)}, {_num(ci[1], 4)}]" if ci[0] is not None else "—"
        add(
            f"| {t['variant']} | H{t['h']} | {_pct(t['coef_per_1sd'])} | {_num(t['se_hh'], 4)} | {ci_s} | **{_pval(t['p_hh'])}** | "
            f"{_pval(t['q_bh_within_primary4'])} | {_pval(t['p_holm_within_primary4'])} | {_pval(t['p_holm_within_combined8'])} | "
            f"{t['n_weeks_regression']} | {_num(t['se_ratio_hh_over_cluster'], 2)} | {'⚠️ 是（不可据 p 下结论）' if t['hh_unreliable_flag'] else '否'} |"
        )
    add("")
    for t in prim:
        add(f"- `{t['variant']} H{t['h']}` 模型说明：共 {t['n_obs_cells']} 个非空（周×行业）格子，协方差两两组合共现 >5 周的比例 {_pct(t['sig_pairs_cnt_gt5_share'], 1)}。{t['caveat']}")
    add("")
    add("> **关于 H3-MR-L 协方差矩阵的补充大白话**：上表 H3-MR-L 的「共现 >5 周比例 = 0.0%」意味着，19 个信号周分散到十几个行业里后，**任意两个行业同时出现信号的周数都不到 6 周**，触发 `ols_overlap_hh` 的 `cnt > 5` 规则，导致跨行业协方差 `Sig` 的非对角线被全部清零（只剩每个行业自己的方差，丢失了行业之间同涨同跌的共振信息）。叠加 G=19 < 30 的欠功效问题，**H3-MR-L 的所有 HH p 值在这里都只能看作形式列数，结论一律按『欠功效、无法确证』处理，不支持任何方向性判断**。")
    add("")

    add("### 3.2 对照：如果用错误的「一维周聚类 p 值」会不会假装显著？（只展示，不作依据）")
    add("")
    add("| 信号 | 持有期 | 便宜度每1SD效应 | HH p（正确重叠核） | 一维周聚类 p（已禁用，仅对比） | 误用旧方法会不会误判 p<0.05? |")
    add("|---|---:|---:|---:|---:|---|")
    for t in prim:
        pc = t.get("p_cluster_ref_only")
        mislead = "**会！p<0.05 是假阳性**" if (pc is not None and pc < 0.05 and (t["p_hh"] is None or t["p_hh"] >= 0.05)) else "两者未分歧（仍不能据此下结论）"
        add(f"| {t['variant']} | H{t['h']} | {_pct(t['coef_per_1sd'])} | {_pval(t['p_hh'])} | {_pval(pc) if pc is not None else '—'} | {mislead} |")
    add("")

    add("### 3.3 全部次检验（24 个，合并做 BH-FDR 与 Holm，一个不漏）")
    add("")
    add("注：S1 的估计值是「Q1 − Q5 平均超额差」（正数=便宜档赢），S2/S6 是联合 Wald 卡方统计量，S3/S4/S5 报告**每 1 个标准差**解释变量变化对应的收益变化。H3-MR-L 的 12 个次检验同样因 G=19 欠功效与协方差非对角清零而不可作结论依据，为履行「全部试验不隐藏」原则完整列出。")
    add("")
    add("| # | 信号 | H | 检验编号与含义 | 估计值/统计量 | HH p | BH q(次族24) | Holm p(次族24) |")
    add("|---:|---|---:|---|---:|---:|---:|---:|")
    for i, t in enumerate(s["secondary_tests"], 1):
        v = t["coef_or_stat"]
        vs = f"{_pct(v)}" if t["tag"].startswith(("S1", "S3", "S4", "S5")) else _num(v, 3)
        add(f"| {i} | {t['variant']} | H{t['h']} | `{t['tag']}`：{t['label_cn']} | {vs} | {_pval(t['p_hh'])} | {_pval(t['q_bh_within_secondary24'])} | {_pval(t['p_holm_within_secondary24'])} |")
    add("")

    # ---------------- §4 全部档位 + 影子 + 跳过分布 ----------------
    add("## 4. 全部档位明细（一档不删）+ 被跳过样本影子记录 + 跳过原因分布")
    add("")
    add("注：影子组中「2018 年前时代基线」组合回撤列留空（`—`），因为它全部是 2018 年前的交易，截 2018 后窗口只剩跨年头寸尾巴，不代表该组真实回撤；其余分档与影子组（负 PE、退市缺失）的信号均发生在 2018 年后，组合回撤干净对应其自身信号。")
    add("说明：信号级指标是「所有能成交的该档信号各自记一笔」（不设资金上限）；组合级指标（`组合回撤 MDD`）是用冻结 `simulate_portfolio` 给**每一档单独配一个 20 万元独立账户**（单笔 1 万、最多同时持 20 只、现金不足跳过、按 PIT Shibor 1W 给闲置现金计息、复权价 `NAV_adj` 口径 A）模拟出来的 **2018-01-02 至面板期末**真实最大回撤——注意这是给每个档位独立 20 万跑出来的对照，不是把 5 个档装进同一个 20 万账户。各档组合样本量小或机会少的年份钱闲着，所以也会列出组合实际成交笔数与平均资金利用率 `u` 帮助理解。")
    add("")

    idx_sec = 0
    for var in VARIANTS:
        for h in HS:
            idx_sec += 1
            pan = s["panels"][f"{var}|H{h}"]
            c = pan["counts_overview"]
            add(f"### 4.{idx_sec} `{var}` × `H{h}`")
            add("")
            add(
                f"**样本漏斗**：全历史去重信号 {c['n_dedup_signals_all_years']} 笔 → 执行成交 {c['n_executed_all_years']} 笔（买入失败跳过 {c['n_exec_skipped_all_years']} 笔）；"
                f"2018 后可成交 **{c['n_executed_post2018']} 笔**（另有买入失败 {c['n_exec_skipped_post2018']} 笔）→ 最终进正 PE 五档 **{c['n_positive_pe_assigned_quintiles']} 笔**"
                f"（亏损负 PE 剔除 {c['n_negative_pe_skipped_executed_post2018']} 笔、退市缺 PE 漏掉 {c['n_delisted_missing_pe_post2018']} 笔，其他原因见 D 表）。"
            )
            add("")
            add("**A. 正 PE 五分位（按信号日当天全市场 PIT 合格正 PE 池的截面分位）——全部 5 档**")
            add("")
            add("| 档位 | 笔数 | 独立周数 | 占2018后可成交比 | PE中位数 | 平均净收益 | 胜率(涨>0) | 超额胜率 | 平均超额E_main | 同市值档超额E_size | 平均浮亏mae | 最差5%均值CVaR5 | **组合回撤MDD(2018后,20万)** | 组合成交/资金利用率u |")
            add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in pan["quintile_descriptive"]:
                mdd_s = _pct(r.get("pf_mdd_nav_post2018"))
                pf_s = f"{r.get('pf_n_trades', 0)}笔 / u={_pct(r.get('pf_u_post2018'), 0)}" if r.get("pf_n_trades") is not None else "—"
                add(
                    f"| {r['label_cn']} | {r['n_signals']} | {r['n_weeks']} | {_pct(r.get('share_of_post18_executed'), 1)} | {_num(r.get('pe_median'), 1)} | "
                    f"{_pct(r.get('mean_net'))} | {_pct(r.get('win_H'))} | {_pct(r.get('win_excess'))} | {_pct(r.get('mean_E_main'))} | {_pct(r.get('mean_E_size'))} | "
                    f"{_pct(r.get('mae_mean'))} | {_pct(r.get('cvar5_net'))} | **{mdd_s}** | {pf_s} |"
                )
            add("")
            add("**B. 固定 PE 档位（绝对倍数区间，描述性对照）——全部 5 档**")
            add("")
            add("| 固定 PE 档 | 笔数 | 独立周数 | PE中位数 | 平均净收益 | 胜率 | 超额胜率 | 平均超额E_main | 平均浮亏mae | 组合回撤MDD(20万) | 组合成交笔数 |")
            add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in pan["fixed_band_descriptive"]:
                add(
                    f"| {r['label_cn']} | {r['n_signals']} | {r['n_weeks']} | {_num(r.get('pe_median'), 1)} | {_pct(r.get('mean_net'))} | {_pct(r.get('win_H'))} | {_pct(r.get('win_excess'))} | "
                    f"{_pct(r.get('mean_E_main'))} | {_pct(r.get('mae_mean'))} | {_pct(r.get('pf_mdd_nav_post2018'))} | {r.get('pf_n_trades', 0)} |"
                )
            add("")
            add("**C. 被跳过样本的影子记录（不进分档、不进主推断，但收益一笔不藏）**")
            add("")
            add("| 影子组别 | 全历史笔数 | 2018后笔数 | 平均净收益 | 胜率 | 平均超额E_main | 平均浮亏mae | 组合回撤MDD(20万独立跑) |")
            add("|---|---:|---:|---:|---:|---:|---:|---:|")
            for r in pan["shadow_groups"]:
                add(f"| {r['label_cn']} | {r['n_signals']} | {r.get('n_signals_post2018', 0)} | {_pct(r.get('mean_net'))} | {_pct(r.get('win_H'))} | {_pct(r.get('mean_E_main'))} | {_pct(r.get('mae_mean'))} | {_pct(r.get('pf_mdd_nav_post2018')) if r.get('n_signals') else '—'} |")
            sd = pan["shadow_delisted_only"]
            add(f"| {sd['label_cn']} | {sd['n_signals']} | {sd.get('n_signals_post2018', 0)} | {_pct(sd.get('mean_net'))} | {_pct(sd.get('win_H'))} | {_pct(sd.get('mean_E_main'))} | {_pct(sd.get('mae_mean'))} | {_pct(sd.get('pf_mdd_nav_post2018')) if sd.get('n_signals') else '—'} |")
            add(f"| 触发但买入失败（未成交、无持仓收益，仅计数） | {c['n_exec_skipped_all_years']} | {c['n_exec_skipped_post2018']} | — | — | — | — | 原因见 D 表执行跳过分布 |")
            add("")

            add("**D. 跳过原因分布（分三层完整交代，加总对得上账）**")
            add("")
            sel = pan["selection_skips_all_years"]
            sel_str = "；".join(f"`{k}`={v}" for k, v in sel["selection_skips"].items()) or "无"
            if var == "H2":
                add(f"1. **选股/去重阶段（全历史）**：{sel_str}。大白话：原始满足 H2 周频入场条件共 **{sel.get('n_raw_weekly_h2_conditions_met', 0):,} 次**；其中同一股票处于冷却窗口（`j_next >= j + H + 1`，H={h}）内的重复触发被去重跳过 **{sel['selection_skips'].get('SUPPRESSED_IN_POSITION', 0):,} 次**（`SUPPRESSED_IN_POSITION`），剩余去重后信号 **{sel['n_dedup_or_selected_signals']:,} 个**（加总核对：{sel.get('n_raw_weekly_h2_conditions_met', 0):,} − {sel['selection_skips'].get('SUPPRESSED_IN_POSITION', 0):,} = {sel['n_dedup_or_selected_signals']:,}，分毫不差）。")
            else:
                add(f"1. **选股/去重阶段（全历史）**：{sel_str}。大白话：H3-MR-L 全历史广度触发（超卖比例 ≥10% 且拐头比例 ≥40%）共 **{sel.get('n_h3mr_trigger_weeks', 0)} 周**；触发周内先剔除 ADV20 成交额最差 20% 的股票（流动性过滤），再按流通市值从小到大取前 3 只（未进前 3 的候选是本来就没被选中，不算已选信号被跳过）。已选信号中因同一股票处于持有窗口被跳过（`HOLDING_WINDOW`）**{sel['selection_skips'].get('HOLDING_WINDOW', 0)} 次**，最终去重后信号 **{sel['n_dedup_or_selected_signals']} 个**。")
            add(f"2. **执行阶段（冻结买入规则买不进去）**：2018 后去重信号共 {c['n_dedup_signals_post2018']} 笔 = 成交 {c['n_executed_post2018']} 笔 + 买入失败 {c['n_exec_skipped_post2018']} 笔。2018 后失败原因：{('；'.join(f'`{k}`={v}' for k, v in sorted(pan['exec_skip_reasons_post2018'].items(), key=lambda x: -x[1])) or '无（全部成交）')}。全历史失败原因：{('；'.join(f'`{k}`={v}' for k, v in sorted(pan['exec_skip_reasons_all_years'].items(), key=lambda x: -x[1])) or '无')}。翻译：`SUSPENDED_ENTRY` 买入日停牌、`ONE_WORD_BOARD` 开盘一字涨停、`LIMIT_UP_OPEN` 开盘涨停按保守规则不买、`OPEN_POSITION` 持有期未走完（信号太靠近面板末端 2026-12-25）、`ST_ENTRY`/`DELIST_PERIOD_ENTRY` 买入日变成 ST 或进入退市整理期。")
            pe_rs = pan["pe_layer_reason_counts_on_executed_post2018"]
            pe_cn = {
                "BEFORE_PE_START_2018": "信号日在 2018-01-02 前（东财无数据）",
                "PE_NEGATIVE": "亏损股 PE<0（事先规定不进正 PE 排序）",
                "PE_ZERO": "PE=0 异常",
                "PE_NAN_OR_INF": "PE 为 NaN/无穷",
                "PE_MISSING_DELISTED_NO_EM": "股票后来退市，东财无 PE（幸存者偏差缺口）",
                "PE_MISSING_IN_MARKET_NO_EM": "在市股但东财无数据（抓取失败）",
                "PE_MISSING_NO_BAR_ON_SIGNAL_DATE": "有东财数据但信号日当天无行（不跨日填充，跳过）",
                "OK_POSITIVE_PE": "正 PE 有效，进入五分位分档",
            }
            add(f"3. **PE 层原因（2018 后已成交信号 {c['n_executed_post2018']} 笔 = 下表之和）**：" + "；".join(f"{pe_cn.get(k, k)}=`{k}` **{v}** 笔（{_pct(v/max(1,c['n_executed_post2018']), 1)}）" for k, v in sorted(pe_rs.items(), key=lambda x: -x[1])) + "。")
            add(f"4. **组合级资金约束跳过**（信号级统计无资金上限；以下是每档单独跑 20 万真实账户时的资金/持仓约束跳过，与信号级统计不同）：{pan['portfolio_skip_note_five_separate_accounts']}")
            add("")

            add("**E. 子区间方向一致性（只报描述均值差，不报 p 值）**")
            add("")
            add("| 子区间 | Q1 笔数 | Q5 笔数 | Q1 平均净收益 | Q5 平均净收益 | 净收益差 Q1−Q5 | 超额差 Q1−Q5 |")
            add("|---|---:|---:|---:|---:|---:|---:|")
            for sp in pan["subperiod_descriptive_Q1_minus_Q5"]:
                add(f"| {sp['subperiod']} | {sp['n_Q1']} | {sp['n_Q5']} | {_pct(sp['mean_net_Q1'])} | {_pct(sp['mean_net_Q5'])} | {_pct(sp['diff_net_Q1_minus_Q5'])} | {_pct(sp['diff_E_main_Q1_minus_Q5'])} |")
            add("")
            sw = pan["share_shift_window_posthoc_sensitivity"]
            add(f"**F. 股本错记窗口事后敏感性（仅描述，无 p 值，不改主判定）**：剔除 {sw['n_excluded_near_share_shift_window']} 笔处于股本剧变窗口的信号后（剩 {sw['n_positive_pe_assigned_after']} 笔），Q1 平均超额从 {_pct(sw['q1_E_main_mean_all'])} 变为 {_pct(sw['q1_E_main_mean_excl_window'])}，Q5 从 {_pct(sw['q5_E_main_mean_all'])} 变为 {_pct(sw['q5_E_main_mean_excl_window'])}，未校正的描述性「Q1−Q5 平均超额差」从 {_pct(sw['raw_Q1_minus_Q5_E_main_all'])} 变为 **{_pct(sw['raw_Q1_minus_Q5_E_main_excl_share_window'])}**。")
            add("")

    # ---------------- §5 试验次数、方法学修正披露 ----------------
    add("## 5. 全部试验次数、方法学修正披露与「不调参救」声明")
    add("")
    add(f"- **当前有效正式检验 = {ta['n_current_valid_total_formal_tests']} 个**：主族 **{ta['n_current_valid_primary_tests']} 个**（做 BH-FDR / Holm / Bonferroni，另报合并废弃设定后共 8 个的 Holm/BH），次族 **{ta['n_current_valid_secondary_tests']} 个**（S1–S6 各 4 个，合并 24 个做 BH-FDR / Holm）。所有 28 个全部在上面 §3.1 / §3.3 逐行列出，没有任何隐藏。")
    add(f"- **计数总账**：当前 4 个主检验中，未校正 HH p<0.05 的有 **{ta['n_primary_pass_uncorrected_p_0.05']}** 个，过主族 Holm 5% 的有 **{ta['n_primary_pass_holm_0.05']}** 个，过合并旧设定 8 检验 Holm 5% 的有 **{ta['n_primary_pass_holm_0.05_in_combined8']}** 个（无法估计 {ta['n_primary_non_estimable']} 个）。24 个次检验中，未校正 p<0.05 的有 **{ta['n_secondary_pass_uncorrected_p_0.05']}** 个，次族内 BH q<0.10 的有 **{ta['n_secondary_pass_bh_q_0.10_within_secondary']}** 个（无法估计 {ta['n_secondary_non_estimable']} 个）。未校正计数只作披露，不作有效证据。")
    add(f"- 另报描述性格子（只给均值/胜率/回撤、不给 p 值）：五分位 {ta['n_descriptive_bucket_cells_reported_quintile']} 格、固定档 {ta['n_descriptive_bucket_cells_reported_fixed']} 格、影子组 {ta['n_descriptive_shadow_rows_reported']} 格（另附买入失败计数行）、子区间 {ta['n_descriptive_subperiod_rows']} 行、股本窗口敏感性 {len(s['panels'])} 组。")
    add("")
    add("### 5.1 诚实披露：探索过程中废弃过的第一版实现（Setup A），不当没发生过")
    add("")
    dep = s["deprecated_setup_audit"]
    add(f"- **发生了什么**：在内部试跑的第一版（Setup A）里，我误把「PE 五分位档标签」当成 `ols_overlap_hh` 的 `industry` 参数传入，并把「稀疏触发周的单周档位均值收益」直接串联算回撤。自检发现两处严重病态：① H3-MR-L 的 `Q1−Q5` 只有 2 笔对 5 笔信号，HH 却算出 **SE 仅 0.76%、p = 4.4e-41** 的荒谬结果（原因是把 PE 档当行业后，共现不足 `cnt > 5` 周的跨组协方差被清零，且 MA(W) 理论重叠核与非平衡稀疏缺失格子错配导致方差二次型病态截断）；② 把单周仅 1 只股票的收益当满仓串联，算出了与「胜率 72%、单笔均值 +11%」自相矛盾的 **-75% 组合回撤**。")
    add("- **怎么处理的**：交付前作废该设定，改为正确的 `industry = PIT 申万一级行业` + `(week_idx, industry)` 格子回归（本报告 §3 的 Setup B），回撤改为冻结 `simulate_portfolio` 的真实 20 万账户最大回撤，并给所有回归加上 `se_hh/se_cluster` 标准误塌缩警报。")
    add(f"- **不留黑箱**：Setup A 的完整汇总结果已原样保存在 `reports/pe_explore_v1/deprecated_v1_setup_results.json`；Setup A 跑过的 **28 个正式检验**（4 主 + 24 次）**计入本研究累计试验次数**：**累计正式检验运行 = {ta['n_cumulative_formal_tests_run_including_deprecated']} 个（其中有效 28 个、因实现错误废弃 28 个）**。并且把 Setup A 的 4 个主检验 p 值合并进 §3.1 的 `Holm p(含旧8)` 列——你可以看到，即使把废案也一起算进惩罚，结论标准也没有被放松。")
    if dep["deprecated_primary_tests_summary"]:
        add("")
        add("| Setup A（废弃留档）信号 | H | 旧模型 Q1−Q5 估计 | 旧病态 HH SE | 旧病态 HH p | 旧 G(周) | 同模型旧一维周聚类 p |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for t in dep["deprecated_primary_tests_summary"]:
            add(f"| {t['variant']} | H{t['h']} | {_pct(t['coef'])} | {_num(t['se_hh'], 5)} | {_sci(t['p_hh'])} | {t['n_weeks_regression']} | {_num(t['p_cluster_ref_only'], 4)} |")
    add("")
    add("### 5.2 「不调参救」声明")
    add("")
    add("- 信号参数、广度阈值、流通市值门槛、持有期（只用冻结的 H60 主、H45 确认，没拿 H20/H90 翻牌）、分档数量（五分位与事先固定的 5 个绝对 PE 档）均未因结果修改。")
    add("- 负 PE 没有混进正 PE 排序；也没有临时改去用其他估值指标（PB、PS、股息率）翻牌。")
    add("- 「值得补历史」的判定规则写死在 `src/aql/analysis/pe_explore.py` 文件头与 `run_analysis` 代码中（在首次运行有效模型 Setup B 之前写定），跑完由代码机械判定，不临场解释成通过。")
    add("")

    # ---------------- §6 Step 3 决策与补历史方案 ----------------
    add("## 6. 是否值得花 5–9 小时补 2010–2017 和退市股历史？")
    add("")
    if not worth:
        add("### 明确建议：到此为止，不值得花 5–9 小时补历史。")
        add("")
        add("| 信号 | ① H60 便宜度正向且过校正 | ② H45 同向且过校正 | ③ G≥30 且方差/功效正常 | ④ 分档/子区间/绝对收益/合并旧检验一致 | 综合判定 |")
        add("|---|---|---|---|---|---|")
        for var in VARIANTS:
            d = dec["per_variant_rule_evaluation"][var]
            mk = lambda b: "✅" if b else "❌"
            add(f"| {var} | {mk(d['cond1_H60_cheap_coef_pos_and_mult_adj_sig'])} | {mk(d['cond2_H45_cheap_coef_pos_and_mult_adj_sig'])} | {mk(d['cond3_G_ge_30_and_no_variance_collapse_and_MDE_ok'])} | {mk(d['cond4_quintile_subperiod_absnet_and_combined8_consistent'])} | {'通过线索门槛' if d['all_conditions_met_for_robust_clue'] else '**未通过**'} |")
        add("")
        add("为什么「宁可留着这个负结论，也不去赌补完 2010–2017 会翻盘」：")
        add("")
        h2_p60 = next(t for t in prim if t["variant"] == "H2" and t["h"] == 60)
        h2_s3_60 = next(t for t in s["secondary_tests"] if t["test_id"] == "H2|H60|S3_cheap_pct_net_M1")
        h2_s3_45 = next(t for t in s["secondary_tests"] if t["test_id"] == "H2|H45|S3_cheap_pct_net_M1")
        add(
            f"1. **H2 虽在超额口径冒出反向显著现象，但没扛过『绝对收益尺子』，且方向是事后看到的**：H2 有 {h2_p60['n_weeks_regression']} 个独立周进入回归，功效足够，主检验 `E_main` 呈显著负向（便宜度每 1SD 超额 {_pct(h2_p60['coef_per_1sd'])}，主族 Holm p = {_pval(h2_p60['p_holm_within_primary4'])}，即低 PE 超额更低）。**但同样事先写死的 S3 绝对净收益检验中，H60 p={_pval(h2_s3_60['p_hh'])}（每 1SD {_pct(h2_s3_60['coef_or_stat'])}）、H45 p={_pval(h2_s3_45['p_hh'])}（每 1SD {_pct(h2_s3_45['coef_or_stat'])}）均不显著**，直接触发事先写死的条件④失败。更何况『高 PE 更好』这个方向本身是看完 2018–2026 数据才发现的（在已看过的样本里它只能叫「事后方向线索」，不能自证）；要去验证这种事后方向，本该在未看过的独立段检验——但既然它在当前样本连绝对收益口径都不稳健，就没有足够理由花 5–9 小时去赌 2010–2017 帮它翻盘。")
        add(f"2. **主信号 H3-MR-L 的瓶颈是「独立触发机会天生太少」**：2018 后可成交仅 46 笔、分布在约 19 个独立触发周，进正 PE 分档只剩 {s['panels']['H3-MR-L|H60']['counts_overview']['n_positive_pe_assigned_quintiles']} 笔，Q1 甚至只有 2 笔。即便花 5–9 小时把 2010–2017 补上，H3-MR-L 全历史总共也只有 85 笔成交信号（2018 前 39 笔 + 2018 后 46 笔），拆成 5 个 PE 档后每档独立周依然极少——统计上很难把「分档差异」与「某一两次牛熊抄底碰巧踩中」分开。")
        add("3. **影子记录揭示了「剔除负 PE」本身不是免费午餐**：亏损股（PE<0）在超跌反弹里的历史收益反而往往更高（见 §0 与 §4.C），所以「只看正 PE 分档」看到的格局，换成包含全部信号的可执行策略时也不等于能简单赚到。")
        add("4. **H2 本身不可直接执行，方向也不可照抄**：H2 全信号同周并发可高达数百只，散户 20 万根本买不了（项目早期 SPEC 已指出并发曾达 579 只），它主要是候选池与对照基准。把「买高 PE」照搬到实盘的 H3-MR-L 上，目前只有 19 周数据支撑不了；而且在市场转熊/杀估值风格下，专挑高 PE 接飞刀本身风险更大。**结合第 3 条亏损股（PE<0）反弹反而更猛的事实，本项目超跌反弹赚的更像是「高波动困境反转/弹性修复」的钱，不是「低估值价值」的钱**——这与当前主线 `SPEC-v1.6`（在已达标 H3-MR-L 上做可回测的动态卖出）也不冲突，无需为 PE 改道开新预注册。负结论也是成绩。")
        add("")
        _append_backfill_plan(add, worth=False, clue_variants=[])
    else:
        add("### 出现了探索性稳健线索（仍须用户拍板、新 SPEC 与预注册，本次不执行补数）")
        add("")
        add("- 触发线索的信号：" + ", ".join(dec["robust_clue_variants"]))
        add("- 重要前提：本次含 2021–2026 已知开发样本，不是独立样本外；引入 PE 须由用户批准新版本 SPEC 并重新预注册。")
        add("")
        _append_backfill_plan(add, worth=True, clue_variants=dec["robust_clue_variants"])

    # ---------------- §7 局限与复现 ----------------
    add("")
    add("## 7. 局限与边界")
    add("")
    add("1. **窗口与股票池局限**：仅 2018–2026、仅市主板存活股；2010–2017 缺失，退市股全部缺失（H2 的 2018 后可成交信号里有 166 笔（H45 为 172 笔）属于后来退市的股票被漏掉），故存在幸存者偏差。本报告用影子记录量化了这些缺失组的表现方向。")
    add("2. **H3-MR-L 属于欠功效样本**：2018 后仅 19 个触发周进入回归，分档后各档周数更少（Q1 仅 2 笔）；对 H3-MR-L 的负结论准确含义是「**2018–2026 现有证据不支持，且样本太少无法确证**」，而不是「数学上证明了 PE 在 2010–2026 永远无效」。不建议为这个小样本单独翻历史赌显著，理由见 §6。")
    add("2b. **不宣称『H2 毫无任何统计迹象』**：H2 在 `E_main` 口径下的反向关系（低 PE 超额低）统计上很稳健（多模型校正后显著、3 个子区间同向），这也是探索的真实收获——它提示未来若有其他完全不同信号族或宽基择时研究，「高估值弹性 vs 低估值防御」可能是个值得在预注册中事先写明方向的假说。但就本项目「给现有可执行超跌信号找增量并决定要不要花 5–9 小时补历史」这个问题而言，它在绝对收益口径不稳健、不可直接执行且 H3-MR-L 未获支持，故结论仍为不值得补。")
    add("3. **收益口径说明**：分档与信号统计用冻结口径 A（复权价 `net` 扣交易费用），组合 MDD 用冻结 `NAV_adj`（闲置现金按 Shibor 1W 计息），**不是** SPEC-v1.6 §4.2 的 `NAV_account`（含现金分红账本、闲置按主仓 10%/年计息）成绩单，也不重判任何冻结 Gate 结论。本次看的是「不同 PE 档之间差多少、稳不稳」，不发布新的账户年化业绩。")
    add("4. **组合模拟只针对单档独立账户**：§4 的组合 MDD 是给每个 PE 档各自配一个 20 万账户跑出来的（互不争用资金），用来公平比较各档自身的回撤形态；不等于「只买 Q1、其余买 Q5」的实际组合表现。小盘信号若某档触发极集中（如 H3-MR-L 某档只有几周有交易），资金利用率 `u` 会极低（已列在表中），回撤自然显得小，不能把「常年空仓所以回撤小」当成「风险控制好」。")
    add("5. **推断与模型边界**：HH 在有限样本下零假设拒绝率略高于名义 5%（`panel_hac` 记录 G=104 周时约 9.2%）；格子均值回归 `industry-week` 对同格子内个股权重做了等权平均，和纯个股 OLS 略有差别（行业 FE 已控制行业均值差，但格子大小不等时给「1 只股票的格子」和「10 只股票的格子」同等权重——这是为了避免同行业大格子过度主导，属于事先设定的一部分）。行业只做了申万一级固定效应控制，没有做空细行业中性化。")
    add("6. **东财 PE(TTM) 数据质量边界**：PIT 分母干净（平静日不变率 99.84%、跳变 100% 在披露后 7 天内），但存在个别股票送转前后的总股本字段错记平台（信号覆盖约 0.6%，已做 §4.F 敏感性）以及财报重述保留方式未做全市场 3,193 只逐一验证的边界。")
    add("")

    add("## 8. 复现命令与文件清单（可直接复制）")
    add("")
    add("项目根目录 `D:/Code/WorkSpace/ashare-quant-lab` 下执行（Python 用 `.venv/Scripts/python.exe`）：")
    add("")
    rc = s["reproduce_commands"]
    add("```bash")
    add("# 1) 抓在市主板股票东财 PE(TTM)（只写新目录 data/pe_em/，默认断点续传；要全新重抓加 --no-resume）")
    add(rc["fetch_pe"])
    add("")
    add("# 2) PIT 抽检与股本失真审计（baostock 单线程顺序；已有抽检缓存则离线复用，加 --refresh 重新联网核对）")
    add(rc["pit_spotcheck"])
    add("")
    add("# 3) 跑 PE 分档探索性分析 + 冻结事件对拍 + 组合回撤模拟 + 生成 JSON 与本报告（纯离线）")
    add(rc["analyze_and_report"])
    add("")
    add("# 4) 收尾体检：全量测试、数据体检、黄金对拍与两个冻结 SHA 复核")
    add(rc["pytest"])
    add(".venv/Scripts/python.exe -m aql.data.health_check")
    add(".venv/Scripts/python.exe -m aql.analysis.golden_check")
    add(rc["sha256_check"])
    add("```")
    add("")
    add("**交付物与留档文件路径**：")
    add("- 主报告（本文件）：`reports/pe_explore_v1/pe_explore_report.md`")
    add("- 机器可读汇总：`reports/pe_explore_v1/pe_explore_summary.json`")
    add("- 废弃第一版（Setup A）完整留档：`reports/pe_explore_v1/deprecated_v1_setup_results.json`（仅供审计，不作有效证据）")
    add("- PIT 抽检与股本失真审计明细：`reports/pe_explore_v1/pit_spotcheck.json`")
    add("- 逐信号分档、行业、跳过原因明细表：`reports/pe_explore_v1/pe_signal_assignments.parquet`")
    add("- 新数据缓存与清单：`data/pe_em/pe_ttm.parquet`、`data/pe_em/stocks/`、`data/pe_em/manifest.json`、`data/pe_em/spotcheck_aux/`")
    add("- 新增脚本与测试：`src/aql/data/fetch_pe_em.py`、`src/aql/analysis/pe_pit_spotcheck.py`、`src/aql/analysis/pe_explore.py`、`tests/test_pe_explore.py`")
    add("- **git 说明**：`.gitignore` 原先的 `data/` 规则未锚定根目录，会把 `src/aql/data/` 下的源码（`fetch_pe_em.py`、`health_check.py`、`stock.py` 等）也一并忽略；该规则已按用户提交推送要求修正为 `/data/`（只忽略根目录数据缓存，源码正常纳入 git 跟踪）。")
    add("")
    return "\n".join(lines)


def _append_backfill_plan(add, worth: bool, clue_variants: list[str]) -> None:
    title = "### baostock 补 2010–2017 与退市股的具体方案" + ("（若用户日后批准探索线索时执行）" if worth else "（存档参考——本次结论为不值得补，除非用户明确要求否则不执行）")
    add(title)
    add("")
    if not worth:
        add("- 以下仅为**备查存档方案**，不代表本次建议启动。引入 PE 违背 `SPEC.md §1.4` 原边界，任何时候若要补数并用于策略，必须由用户批准新版本 SPEC 并重新预注册（先写死规则再跑数据）。")
    add("- **1. 抓取范围与耗时拆解**（落盘到全新独立目录 `data/pe_baostock_profit/`，不改动 `data/pe_em/` 与冻结面板）：")
    add("  - **最小补洞集（只补东财缺口）**：在市 3,193 只补 2010Q1–2017Q4（32 季）= 102,176 次调用；面板内 230 只退市股补 2010Q1–2026Q4 全期（上限 68 季）≈ 15,640 次。合计约 **11.8 万次** `baostock.query_profit_data`，按实测约 0.15 秒/次纯网络约 **4.9 小时**，含登录/落盘/重试约 **5.5–6.5 小时**单线程过夜跑。")
    add("  - **全量统一重抓集（口径最统一）**：3,423 只全部抓 2010Q1–2026Q4（68 季）= 232,764 次，纯网络约 9.7 小时（即前期报告估计的 9.3 小时量级），含开销约 **10–11 小时**。")
    add("- **2. 工程纪律**：baostock **严格单线程顺序**（不跨进程并发开多个 baostock 会话）；每次 `rs.next()` 必配 `rs.get_row_data()`；按 `code` 分片 parquet 断点续传；异常/`error_code != '0'` 指数退避（2s/4s/8s）重试最多 3 次，仍失败如实写入 manifest `failed_codes`，绝不瞎填。")
    add("- **3. 自建 PIT `PE(TTM)` 的口径选择（预注册二选一写死，不许两套都跑挑好看的）**：")
    add("  - **路线甲（推荐）：纯正式定期报告口径（不用业绩快报）**。对每个交易日 `d`，取 `pubDate <= d`（落款日收盘口径，与 §1.1 实测主规则一致；若要更保守选 `pubDate < d` 次交易日生效也可，预注册定一种）的最新一份定期报告（同 `pubDate` 多份取 `statDate` 最新；`pubDate` 空的一律丢弃），用 `epsTTM` 组装 PE。`epsTTM <= 0`（亏损）或缺失记 `NEG_EPS` / `MISSING_EPS` 跳过并保留影子记录。")
    add("  - **本次实测发现的三个硬坑（必须写进组装代码）**：")
    add("    - **① baostock `netProfit` 含少数股东损益，不是归母净利润**：本次实测茅台、紫金按 `netProfit` 拼的 TTM 与东财 PE 隐含利润差 5%–18%（而 `epsTTM` 是归母口径，茅台平静日 99.9% 吻合）。**严禁直接拿 `总市值 ÷ (netProfit 拼的 TTM)` 当 PE**；应以 `epsTTM` 为基准并校准股本。")
    add("    - **② `epsTTM` 每股股本基准在送转/增发除权后与当日股价不同步**：比亚迪送转窗口差出近 3 倍。**必须用历史总股本序列与除权因子把 `epsTTM` 折算到交易日 `d` 的实际股本口径**（即 `归母净利TTM ≈ epsTTM × 该报告实际总股本`，`PE = (close_raw[d] × 当日总股本) ÷ 归母净利TTM`，历史总股本用季报 `totalShare` 结合复权因子与增发记录逐日校验）。")
    add("    - **③ 路线甲与东财的两类天然差异**：东财随业绩快报提前切换（§1.1 已证），且部分股票有东财总股本错记段（§1.2 已证）——自建路线甲没有这两类，重叠期对拍须把这两段单独归类，不能混作噪声删掉。不推荐路线乙（混入 `query_performance_express_report` 模拟东财）：baostock 快报接口只给摊薄 EPS 和增速、无归母净利绝对值，且实测收录不全（平安 2018–2026 仅 4 条）。")
    add("- **4. 2018–2026 重叠期与东财交叉校验验收（补数后、正式回测前的独立关卡，不过不准进策略）**：")
    add("  - **A. 核心平静窗口吻合率**：剔除业绩快报窗口（快报公告日至正式报告生效日之间）、剔除股本剧变窗口（§1.2 规则 ±20 交易日）、剔除除权日后 10 个交易日后，比较自建 PE 与东财 `PE(TTM)`：要求 **≥98% 交易日相对误差 ≤1%**；且自建序列的所有 `epsTTM` 切换日 **100% 落在预注册选定的生效规则上（0 次提前偷看，`pubDate < d` 或选定的 `<=` 规则逐日断言 0 违规）**。")
    add("  - **B. 窗口外差异归因**：平静窗口之外的不一致日子须 100% 能归因到（i）东财业绩快报提前切换、（ii）东财总股本错记段、或（iii）财报重述差异；出现无法解释的大面积偏离则暂停验收。")
    add("  - **C. 退市股核验**：检查 230 只退市股 `epsTTM` 非空覆盖时段、退市前负 `epsTTM` 连续性；退市整理期已由项目 `special_treatment` overlay 统一剔除。")
    add("- **5. 财报重述风险处理（本次实测确认的高风险点）**：")
    add("  - **实测发现**：6 只抽检股 2017–2026 全季报中，**同一 `(code, statDate)` 在 baostock 只返回一行、对应多个不同 `pubDate` 的比例为 0%**。这意味着 baostock 很可能把后来重述后的新 `epsTTM` **覆盖写入原首次 `pubDate` 那一行**（「后值贴旧日期」）——若真如此，今天查 2010 年的数据可能已是 2013 年差错更正后的数字，构成**隐性未来函数（重述偏差）**。靠 `pubDate` 本身和多版本 `merge_asof` 都识别不了（历史旧版本行没返回）。")
    add("  - **重叠期定量识别重述污染**：在 2018–2026（东财是已验证的当时快照）中，筛出「自建 PE 从某报告生效第一天起就与东财隐含 EPS 不一致、且在整个报告存续期保持固定比例偏差（排除股本跳变与快报窗口）」的报告期——这是事后重述覆盖的典型指纹（区别于公告差几天的短期错位）。统计其占比与偏差分布，估计重述污染率。")
    add("  - **处理规则（看 2010–2017 策略收益前写进预注册）**：① 2018–2026 段优先直接用已验证 PIT 的东财值（避免重述覆盖）；② 2010–2017 段并列报告「全样本」与「剔除疑似重述报告期样本」（剔除规则提前写死，如相邻报告 `epsTTM` 非季节性异常跳变等保守规则，不许事后按收益正负挑）两套结果，**两套方向相反则判 `Inconclusive`**；③ 明确披露「2010–2017 段存在 baostock 重述覆盖的残余不可消除不确定性」。")
    add("- **6. 执行顺序与验收产物**：先抓 20 只样本（含 2 只退市股、2 只有大比例送转的股）跑通 schema、股本折算与重叠期口径预检（约 20–30 分钟）→ 全量过夜跑 → 生成 `data/pe_baostock_profit/manifest.json`（抓取日期、代码数、行数、季度覆盖、失败清单、耗时、重叠期对拍统计与 SHA）→ 用户批准并签署新 SPEC/预注册后，才允许跑 2010–2020 G3 检验段。")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run exploratory PE incremental-value analysis (offline, cached)")
    ap.add_argument("--out-dir", default="reports/pe_explore_v1")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    s = run_analysis(out_dir)
    print("overall_conclusion_label:", s["step3_decision"]["overall_conclusion_label"])
    print("worth_backfill:", s["step3_decision"]["worth_spending_5_to_9h_backfill_2010_2017_and_delisted"])
    for t in s["primary_tests"]:
        print(
            t["test_id"], "coef_per_1sd=", t["coef_per_1sd"], "se_hh=", t["se_hh"], "p_hh=", t["p_hh"],
            "p_holm4=", t["p_holm_within_primary4"], "p_holm8=", t["p_holm_within_combined8"],
            "G=", t["n_weeks_regression"], "se_ratio=", t["se_ratio_hh_over_cluster"], "unreliable=", t["hh_unreliable_flag"],
        )
    print("written to:", out_dir)


if __name__ == "__main__":
    main()
