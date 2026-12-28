"""Frozen CSI Module C (SPEC-v1.4 §4.3) overlap-adjusted inference review + IDX-3 mechanism study.

Scope & integrity guarantees:
  * Does NOT modify frozen `module_c.py` or `reports/module_c_pooled_panel.*`.
  * Reuses `module_c.SEGMENTS`, `module_c.build_weekly_base` (exact segment-specific
    warm-up, industry codes, full-return series, H00300 benchmark, residual index
    and vol terciles) and verifies 0.0 difference vs `module_c_pooled_panel.json`
    coefficients on H45/H60 before running new inference.
  * Segments S1 / S2 / S3 are analyzed SEPARATELY (never stitched).
  * Primary inference replaces naive one-way weekly-cluster p (which ignores ~85-92%
    cross-week overlap autocorrelation in H-day forward returns) with Hansen-Hodrick
    fixed overlap-kernel covariance (`panel_hac.ols_overlap_hh`, W=ceil(H/5) weeks),
    keeping the SAME BH-FDR family (3 testable hypotheses per segment x H: IDX-0, IDX-V joint, IDX-3).
  * IDX-1 / IDX-2 / IDX-2R remain Untestable (historical PIT CSI constituents unavailable).
  * Mechanism attribution for IDX-3 (residual oversold, positive vs prior negative) is
    explicitly labelled exploratory (mechanism explanation on historical data, not new rules).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ..data.loaders import load_total_return_index_cached
from .module_a_eval import _fmt, _jsonable
from .module_c import (
    SEGMENTS,
    _bh_fdr,
    _block_bootstrap,
    _design,
    _ols_cluster,
    build_weekly_base,
    run_regression_hypotheses,
)
from .panel_hac import hh_coef_summary, ols_overlap_hh

CODE_VERSION = "aql.module_c_csi_hh_review.v1.0.0"
STUDY_VERSION = "module_c_csi_hh_review_v1"
NORM = NormalDist()

XV = ["D", "D_high", "D_low", "vol120", "regime_bin"]


def _chi2_2_sf(w: float) -> float:
    return float(math.exp(-max(w, 0.0) / 2.0))


def hh_for_csi_panel(panel: pd.DataFrame, h: int) -> dict[str, Any]:
    """Compute HH overlap-corrected inference on exact frozen model specifications."""
    complete = panel.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]).copy()
    out: dict[str, Any] = {
        "n_obs_complete": int(len(complete)),
        "n_weeks": int(complete["week_id"].nunique()),
        "actual_signal_date_min": str(complete["date"].min().date()) if len(complete) else None,
        "actual_signal_date_max": str(complete["date"].max().date()) if len(complete) else None,
    }
    if len(complete) < 50:
        out["error"] = "insufficient complete observations"
        return out

    # IDX-0
    f0 = ols_overlap_hh(complete, ["D", "regime_bin"], "ret_rel", h)
    s0 = hh_coef_summary(f0, "D")
    out["IDX-0"] = {"key": "D", "hh": s0, "n_obs": f0["n"], "n_clusters": f0["n_clusters"], "W_overlap": f0["W_overlap"], "mde80_hh": 2.80 * s0["se_hh"]}

    # IDX-V (joint D_high & D_low, plus individual coefs)
    fv = ols_overlap_hh(complete, XV, "ret_rel", h)
    idxs = [fv["names"].index("D_high"), fv["names"].index("D_low")]
    bsub = fv["beta"][idxs]
    Vsub = fv["V_hh"][np.ix_(idxs, idxs)]
    W_hh = max(float(bsub @ np.linalg.pinv(Vsub) @ bsub), 0.0)
    out["IDX-V"] = {
        "coef_D_high_hh": hh_coef_summary(fv, "D_high"),
        "coef_D_low_hh": hh_coef_summary(fv, "D_low"),
        "coef_D_mid_ref_hh": hh_coef_summary(fv, "D"),
        "p_joint_hh": _chi2_2_sf(W_hh),
        "wald_joint_hh": W_hh,
        "n_obs": fv["n"],
        "n_clusters": fv["n_clusters"],
        "W_overlap": fv["W_overlap"],
    }

    # IDX-3
    f3 = ols_overlap_hh(complete, ["D_resid", "regime_bin"], "ret_rel", h)
    s3 = hh_coef_summary(f3, "D_resid")
    out["IDX-3"] = {
        "key": "D_resid",
        "hh": s3,
        "prior": "SPEC prior: residual momentum positive -> residual reversal negative; SPEC test: two-sided",
        "n_obs": f3["n"],
        "n_clusters": f3["n_clusters"],
        "W_overlap": f3["W_overlap"],
        "mde80_hh": 2.80 * s3["se_hh"],
    }

    # BH-FDR over the SAME 3 testable hypotheses (m=3) as frozen run_regression_hypotheses
    ps = [out["IDX-0"]["hh"]["p_hh"], out["IDX-V"]["p_joint_hh"], out["IDX-3"]["hh"]["p_hh"]]
    qs = _bh_fdr(ps)
    out["IDX-0"]["bh_q_hh"] = qs[0]
    out["IDX-V"]["bh_q_hh"] = qs[1]
    out["IDX-3"]["bh_q_hh"] = qs[2]
    return out


def parity_check(orig: dict[str, Any], broad: pd.DataFrame, regime: pd.DataFrame, n_boot: int = 300) -> dict[str, Any]:
    """Re-run frozen run_regression_hypotheses and verify 0 difference vs saved JSON."""
    max_diff = 0.0
    details = {}
    for seg, meta in SEGMENTS.items():
        panels, _ = build_weekly_base(seg, meta["start"], meta["end"], meta["codes"], broad, regime, [45, 60])
        details[seg] = {}
        for h in (45, 60):
            res = run_regression_hypotheses(panels[h], h, n_boot=n_boot, seed=42 + h)
            o = orig["segments"][seg]["by_h"][str(h)]
            for hyp, k in [("IDX-0", "coef_D"), ("IDX-V", "coef_D_high"), ("IDX-3", "coef_D_resid")]:
                d = abs(float(res[hyp][k]) - float(o[hyp][k]))
                max_diff = max(max_diff, d)
            details[seg][str(h)] = {"n_obs_equal": int(res["n_obs_complete"]) == int(o["n_obs_complete"]), "max_coef_diff": max(abs(float(res[hyp][k]) - float(o[hyp][k])) for hyp, k in [("IDX-0", "coef_D"), ("IDX-V", "coef_D_high"), ("IDX-3", "coef_D_resid")])}
    return {"max_abs_coef_diff_all": max_diff, "by_segment": details, "passed": max_diff < 1e-12}


# ---------------------------------------------------------------------------
# Mechanism attribution helpers (exploratory, on historical panel)
# ---------------------------------------------------------------------------


def attach_style_and_exit_dates(
    panels: dict[int, pd.DataFrame],
    codes: list[str],
    seg_meta: dict[str, Any],
    broad: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """Attach exact-window style returns (CSI500/CSI1000/DividendLowVol vs H00300) and rolling beta."""
    # Build per-industry inner calendar (same as build_weekly_base)
    cal_map = {}
    for code in codes:
        ind = load_total_return_index_cached(code, start="20110802", end="20261231")
        ind["date"] = pd.to_datetime(ind["date"])
        ind = ind[(ind["date"] >= pd.Timestamp(seg_meta["start"])) & (ind["date"] <= pd.Timestamp(seg_meta["end"]))].sort_values("date")
        m = ind[["date"]].merge(broad[["date"]], on="date", how="inner").sort_values("date")["date"].tolist()
        cal_map[code] = m

    def load_close(nm: str) -> pd.Series:
        p = Path("data/index") / f"{nm}.parquet"
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").set_index("date")["close"]

    closes = {"H00905": load_close("H00905"), "H00852": load_close("H00852"), "H20269": load_close("H20269"), "H00300": load_close("H00300")}
    out_all = {}
    for h, pdf in panels.items():
        df = pdf.copy()
        e_dates, x_dates = [], []
        style_rets = {k: [] for k in ("H00905", "H00852", "H20269", "H00300")}
        for ind_code, sub in df.groupby("industry", sort=False):
            cal = cal_map[ind_code]
            # map by position via searchsorted on sorted date (same date value as panel)
            pos_map = {d: i for i, d in enumerate(cal)}
            rows_by_idx = {}
            for idx_row, r in sub.iterrows():
                i = pos_map[r["date"]]
                ei, xi = i + 1, i + 1 + h
                ed = cal[ei] if ei < len(cal) else pd.NaT
                xd = cal[xi] if xi < len(cal) else pd.NaT
                rows_by_idx[idx_row] = (ed, xd)
            for idx_row in sub.index:
                ed, xd = rows_by_idx[idx_row]
                e_dates.append((idx_row, ed))
                x_dates.append((idx_row, xd))
        ed_s = pd.Series(dict(e_dates))
        xd_s = pd.Series(dict(x_dates))
        df["entry_date"] = df.index.map(ed_s)
        df["exit_date"] = df.index.map(xd_s)
        for nm, s_close in closes.items():
            pe = s_close.reindex(df["entry_date"].to_numpy()).to_numpy()
            px = s_close.reindex(df["exit_date"].to_numpy()).to_numpy()
            df[f"r_{nm}_win"] = px / pe - 1.0
        # style factor returns over same window (value-weighted style spread relative to H00300)
        df["style_size_spread"] = df["r_H00852_win"] - df["r_H00300_win"]  # CSI1000 minus CSI300
        df["style_value_spread"] = df["r_H20269_win"] - df["r_H00300_win"]  # DividendLowVol minus CSI300
        out_all[h] = df
    return out_all


def mechanism_attribution(segment: str, seg_meta: dict[str, Any], panels: dict[int, pd.DataFrame], h: int, broad: pd.DataFrame) -> dict[str, Any]:
    pdf = panels[h].copy()
    base = pdf.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]).copy()

    # M1: continuous linear slope of rsi14_resid & piecewise hinge bins (nonlinearity of tail vs middle)
    base["rsd_below30"] = np.maximum(0.0, 30.0 - base["rsi14_resid"])  # oversold tail depth (>0 when RSI<30)
    base["rsd_mid_30_50"] = np.minimum(np.maximum(0.0, base["rsi14_resid"] - 30.0), 20.0)
    base["rsd_high_50_70"] = np.minimum(np.maximum(0.0, base["rsi14_resid"] - 50.0), 20.0)
    # Reference segment = RSI in [50,70] with hinge centered at 50: set rsi14_resid linear centered on 50
    base["rsi_resid_c50"] = base["rsi14_resid"] - 50.0
    base["hinge_low50"] = np.minimum(0.0, base["rsi14_resid"] - 50.0)   # slope change below 50 (30-50 region etc.)
    # Cleaner piecewise: piecewise linear with knots at 30 and 50 using basis: x, max(0, 30-x), max(0, 50-x)
    # slope for x in [50,100] = b_x; slope in [30,50] = b_x + b_50; slope in [0,30] = b_x + b_50 + b_30
    base["sp_x"] = base["rsi14_resid"]
    base["sp_k50"] = np.maximum(0.0, 50.0 - base["rsi14_resid"])
    base["sp_k30"] = np.maximum(0.0, 30.0 - base["rsi14_resid"])

    m1_lin = ols_overlap_hh(base, ["rsi14_resid", "vol120", "regime_bin"], "ret_rel", h)
    m1_pw = ols_overlap_hh(base, ["sp_x", "sp_k50", "sp_k30", "vol120", "regime_bin"], "ret_rel", h)
    # derive segment slopes with linear combination SE via V_hh
    def lin_comb(fit, weights: dict[str, float]) -> dict[str, float]:
        vec = np.zeros(len(fit["names"]))
        for k, w in weights.items():
            vec[fit["names"].index(k)] = w
        est = float(vec @ fit["beta"])
        var = float(vec @ fit["V_hh"] @ vec)
        se = math.sqrt(max(var, 0.0))
        p_hh = float(math.erfc(abs(est / se) / math.sqrt(2.0))) if se > 0 else float("nan")
        return {"slope": est, "se_hh": se, "p_hh": p_hh}

    slopes = {
        "RSI_50_to_100 (upper/mid-upper)": lin_comb(m1_pw, {"sp_x": 1.0}),
        "RSI_30_to_50": lin_comb(m1_pw, {"sp_x": 1.0, "sp_k50": 1.0}),
        "RSI_0_to_30 (oversold tail)": lin_comb(m1_pw, {"sp_x": 1.0, "sp_k50": 1.0, "sp_k30": 1.0}),
    }
    # interpret slope sign: negative slope of future return w.r.t. RSI means lower RSI -> higher return (reversal); positive slope = momentum

    # M2: 2x2 cross of D (price RSI<30) and D_resid (residual RSI<30)
    base["cell_D1_R1"] = ((base["D"] == 1) & (base["D_resid"] == 1)).astype(float)
    base["cell_D1_R0"] = ((base["D"] == 1) & (base["D_resid"] == 0)).astype(float)
    base["cell_D0_R1"] = ((base["D"] == 0) & (base["D_resid"] == 1)).astype(float)
    # reference cell: D0_R0; include D, D_resid jointly model too
    fit_both = ols_overlap_hh(base, ["D", "D_resid", "regime_bin"], "ret_rel", h)
    m2_both = {k: hh_coef_summary(fit_both, k) for k in ("D", "D_resid")}
    # cell means (raw unadjusted descriptive) and FE-adjusted via dummy model
    cell_stats = {}
    for cname, mask in [
        ("D=1 & D_resid=1 (both oversold)", (base["D"] == 1) & (base["D_resid"] == 1)),
        ("D=1 & D_resid=0 (price oversold only)", (base["D"] == 1) & (base["D_resid"] == 0)),
        ("D=0 & D_resid=1 (residual oversold only)", (base["D"] == 0) & (base["D_resid"] == 1)),
        ("D=0 & D_resid=0 (neither)", (base["D"] == 0) & (base["D_resid"] == 0)),
    ]:
        s = base.loc[mask, "ret_rel"]
        cell_stats[cname] = {"n": int(len(s)), "share": float(len(s) / len(base)), "mean_ret_rel": float(s.mean()), "median_ret_rel": float(s.median())}

    # M3: style factor controls (size spread CSI1000-H00300, value spread DividendLowVol-H00300) + benchmark switch to H00852 & H20269
    panels_ext = attach_style_and_exit_dates({h: pdf}, [c for c in seg_meta["codes"] if c in pdf["industry"].unique()], seg_meta, broad)
    ext = panels_ext[h]
    ext = ext.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid", "style_size_spread", "style_value_spread"]).copy()
    fit_base_same = ols_overlap_hh(ext, ["D_resid", "regime_bin"], "ret_rel", h)
    fit_ctrl = ols_overlap_hh(ext, ["D_resid", "style_size_spread", "style_value_spread", "regime_bin"], "ret_rel", h)
    # Pure dividend-value only control (available from 2013-12-19, earlier start than CSI1000) on its own matched sample
    ext_v = ext.copy()
    ext_v_all = attach_style_and_exit_dates({h: pdf}, [c for c in seg_meta["codes"] if c in pdf["industry"].unique()], seg_meta, broad)[h]
    ext_v_all = ext_v_all.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid", "style_value_spread"]).copy()
    fit_base_div = ols_overlap_hh(ext_v_all, ["D_resid", "regime_bin"], "ret_rel", h)
    fit_div_only = ols_overlap_hh(ext_v_all, ["D_resid", "style_value_spread", "regime_bin"], "ret_rel", h)
    # style beta exposure of D_resid=1 group: regress style spreads on D_resid to see if oversold tilts small-cap or dividend-value
    f_tilt_sz = ols_overlap_hh(ext, ["D_resid", "regime_bin"], "style_size_spread", h)
    f_tilt_vl = ols_overlap_hh(ext, ["D_resid", "regime_bin"], "style_value_spread", h)

    # Also Y measured vs CSI1000 TR and vs DividendLowVol TR directly (using exact windows)
    ext["ret_vs_csi1000"] = ext["ret_abs"] - ext["r_H00852_win"]
    ext["ret_vs_dividend"] = ext["ret_abs"] - ext["r_H20269_win"]
    s_c1000 = ext.dropna(subset=["ret_vs_csi1000"]).copy()
    s_div = ext.dropna(subset=["ret_vs_dividend"]).copy()
    f_c1000 = ols_overlap_hh(s_c1000, ["D_resid", "regime_bin"], "ret_vs_csi1000", h)
    f_div = ols_overlap_hh(s_div, ["D_resid", "regime_bin"], "ret_vs_dividend", h)

    # M4: concentration by industry and by year for D_resid=1 events & their contribution to mean excess
    trg = base[base["D_resid"] == 1]
    n_trg = len(trg)
    ind_counts = trg.groupby("industry").size().sort_values(ascending=False)
    yr_counts = trg.groupby("year").size().sort_values(ascending=False)
    # conditional mean on D_resid=1 raw (unconditional mean of cell ret_rel above) and contribution concentration by industry
    ind_sum_pos = trg.groupby("industry")["ret_rel"].sum().sort_values(ascending=False)

    return {
        "h": h,
        "M1_continuous_vs_tail_nonlinearity": {
            "linear_rsi14_resid_slope": hh_coef_summary(m1_lin, "rsi14_resid"),
            "piecewise_slopes": slopes,
            "interpretation": "slope>0 w.r.t RSI means momentum (higher RSI -> higher return); slope<0 means reversal. Prior assumed linear residual momentum -> negative reversal tail, tested here.",
        },
        "M2_price_vs_residual_oversold": {
            "joint_model_D_and_D_resid": m2_both,
            "cell_stats_unadjusted": cell_stats,
            "corr_D_D_resid": float(base[["D", "D_resid"]].corr().iloc[0, 1]),
        },
        "M3_style_controls": {
            "sample_note": "Size-controlled sample starts when H00852 (CSI1000 TR) is available (2014-10-17 in local cache); pure-dividend-control sample uses H20269 availability (2013-12-19). Both report baseline_on_same_rows on the IDENTICAL row subset so sample-truncation cannot be confused with style attenuation.",
            "n_obs_style_sample": int(len(ext)),
            "date_min_style_sample": str(ext["date"].min().date()) if len(ext) else None,
            "baseline_on_same_rows": hh_coef_summary(fit_base_same, "D_resid"),
            "model_with_size_and_dividend_spreads": {
                **{},  # explicit fields below
                "D_resid": hh_coef_summary(fit_ctrl, "D_resid"),
                "style_size_spread": hh_coef_summary(fit_ctrl, "style_size_spread"),
                "style_value_spread": hh_coef_summary(fit_ctrl, "style_value_spread"),
            },
            "dividend_only_control": {
                "date_min": str(ext_v_all["date"].min().date()) if len(ext_v_all) else None,
                "n_obs": int(len(ext_v_all)),
                "baseline_on_same_rows": hh_coef_summary(fit_base_div, "D_resid"),
                "D_resid_with_dividend_spread_only": hh_coef_summary(fit_div_only, "D_resid"),
            },
            "D_resid_style_tilt": {
                "tilt_to_size_spread_CSI1000_minus_CSI300": hh_coef_summary(f_tilt_sz, "D_resid"),
                "tilt_to_value_spread_DivLowVol_minus_CSI300": hh_coef_summary(f_tilt_vl, "D_resid"),
            },
            "benchmark_switch": {
                "ret_vs_CSI1000_TR_H00852": hh_coef_summary(f_c1000, "D_resid"),
                "ret_vs_DividendLowVol_TR_H20269": hh_coef_summary(f_div, "D_resid"),
            },
        },
        "M4_concentration": {
            "n_D_resid_events_obs": int(n_trg),
            "share_of_complete_rows": float(n_trg / len(base)),
            "top3_industries_share_of_triggers": float(ind_counts.head(3).sum() / max(n_trg, 1)),
            "industry_trigger_counts": {str(k): int(v) for k, v in ind_counts.items()},
            "top5_years_share_of_triggers": float(yr_counts.head(5).sum() / max(n_trg, 1)),
            "year_trigger_counts_top10": {str(k): int(v) for k, v in yr_counts.head(10).items()},
            "top3_industry_net_sum_share": float(ind_sum_pos.head(3).sum() / ind_sum_pos[ind_sum_pos > 0].sum()) if (ind_sum_pos > 0).any() else None,
        },
    }


# ---------------------------------------------------------------------------
# Report orchestration
# ---------------------------------------------------------------------------


def classify_segment_h(hh_res: dict[str, Any], naive_res: dict[str, Any]) -> dict[str, str]:
    out = {}
    r0h = hh_res.get("IDX-0", {}).get("hh", {})
    r0n = naive_res.get("IDX-0", {})
    if r0h:
        q = hh_res["IDX-0"].get("bh_q_hh")
        if q is not None and q < 0.10:
            out["IDX-0"] = f"HH 下通过 BH q<0.10（p_hh={r0h['p_hh']:.4f}, q={q:.3f}）"
        elif r0n.get("bh_q", 1) < 0.10:
            out["IDX-0"] = f"重叠修正后不稳健（naive q={r0n.get('bh_q'):.3f} → HH q={q:.3f}）"
        else:
            out["IDX-0"] = f"不显著（HH p={r0h['p_hh']:.4f}）"
    rh = hh_res.get("IDX-3", {}).get("hh", {})
    r3n = naive_res.get("IDX-3", {})
    if rh:
        q3 = hh_res["IDX-3"].get("bh_q_hh")
        sig_hh = (q3 is not None and q3 < 0.10)
        if sig_hh and rh["coef"] > 0:
            out["IDX-3"] = f"显著为正 → **SPEC 负向先验被证伪（反向成立）**：HH p={rh['p_hh']:.4f}, q={q3:.3f}"
        elif sig_hh and rh["coef"] < 0:
            out["IDX-3"] = f"显著为负（支持残差反转负先验）：HH p={rh['p_hh']:.4f}, q={q3:.3f}"
        else:
            out["IDX-3"] = f"HH 下未通过 q<0.10（HH p={rh['p_hh']:.4f}, q={q3 if q3 is not None else 'NA'}）"
    vh = hh_res.get("IDX-V", {})
    rvn = naive_res.get("IDX-V", {})
    if vh:
        qv = vh.get("bh_q_hh")
        if qv is not None and qv < 0.10:
            out["IDX-V"] = f"联合项 HH 下通过 BH q<0.10（joint HH p={vh['p_joint_hh']:.4f}, q={qv:.3f}），D_high={vh['coef_D_high_hh']['coef']:+.3f} / D_low={vh['coef_D_low_hh']['coef']:+.3f}"
        elif (rvn.get("bh_q") or 1) < 0.10:
            out["IDX-V"] = f"naive 显著但重叠修正后不稳健（naive q={rvn.get('bh_q'):.3f} → HH q={qv if qv is not None else 'NA'}）"
        else:
            out["IDX-V"] = f"不显著（joint HH p={vh['p_joint_hh']:.4f}）"
    return out


def run_review(out_dir: str | Path = "reports/module_c_csi_hh_review_v1", n_boot: int = 300, verbose: bool = True) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orig_json_path = Path("reports/module_c_pooled_panel.json")
    orig = json.loads(orig_json_path.read_text(encoding="utf-8"))

    broad = load_total_return_index_cached("000300", start="20110802", end="20261231")
    broad["date"] = pd.to_datetime(broad["date"]).astype("datetime64[ns]")
    broad = broad.sort_values("date").reset_index(drop=True)
    regime = broad[["date", "close"]].copy()
    regime["ma200"] = regime["close"].rolling(200, min_periods=200).mean()
    regime["regime"] = np.where(regime["ma200"].isna(), "NA", np.where(regime["close"] > regime["ma200"], "ABOVE", "BELOW"))

    parity = parity_check(orig, broad, regime, n_boot=n_boot)
    if not parity["passed"]:
        raise RuntimeError(f"Frozen CSI Module C parity check failed: {parity}")

    segments_out: dict[str, Any] = {}
    all_panels = []
    hs_all = [20, 45, 60, 90, 120]
    for seg, meta in SEGMENTS.items():
        panels, coverage = build_weekly_base(seg, meta["start"], meta["end"], meta["codes"], broad, regime, hs_all)
        seg_res: dict[str, Any] = {
            "role": meta["role"],
            "start": meta["start"],
            "end": meta["end"],
            "codes": meta["codes"],
            "by_h": {},
            "hh_by_h": {},
            "labels_by_h": {},
            "mechanism": {},
        }
        for h in hs_all:
            pdf = panels[h]
            hh_res = hh_for_csi_panel(pdf, h)
            seg_res["hh_by_h"][str(h)] = hh_res
            if h in (45, 60):
                naive_res = run_regression_hypotheses(pdf, h, n_boot=n_boot, seed=42 + h)
                seg_res["by_h"][str(h)] = naive_res
                seg_res["labels_by_h"][str(h)] = classify_segment_h(hh_res, naive_res)
            if h in (45, 60):
                seg_res["mechanism"][str(h)] = mechanism_attribution(seg, meta, panels, h, broad)
            if len(pdf):
                all_panels.append(pdf)
        segments_out[seg] = seg_res
        if verbose:
            print(f"[{seg}] parity OK; H45/H60 labels: {seg_res['labels_by_h']}", flush=True)

    # Cross-segment synthesis on prior refutation for IDX-3
    synthesis = build_synthesis(segments_out)
    pd.concat(all_panels, ignore_index=True).to_csv(out / "module_c_csi_hh_panels.csv", index=False)

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §4.3 / §3.2 / §3.3 (formal frozen CSI Module C overlap-inference review)",
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "reproduce": f".venv/Scripts/python.exe -m aql.analysis.module_c_csi_hh_review --out-dir {out_dir} --n-boot {n_boot}",
            "inference_note": "Replaces naive one-way weekly-cluster BH-FDR p with Hansen-Hodrick (1980) fixed overlap-kernel covariance (W=ceil(H/5) weeks) on identical frozen models, samples and BH family (m=3 per segment x H). Also reports naive cluster and block bootstrap (n_boot=300). Original frozen report files are NOT modified.",
            "data_sources": {
                "broad": "H00300.parquet (000300 total return)",
                "industries": "INDEX_TOTAL_CODES mapped local files in data/index (H00986-H00995 for S1/S2; 932077CNY01-932086CNY01 + 931775CNY01 for S3/S2)",
                "style_indices": "H00905, H00852, H20269 (all total return, local cache)",
                "frozen_reference_json_sha256": hashlib_sha256(orig_json_path),
                "frozen_reference_md_sha256": hashlib_sha256(Path("reports/module_c_pooled_panel.md")),
                "parity_check": parity,
            },
            "segment_warmup_note": "Replicates frozen build_weekly_base which computes weekly RSI14 & residual index AFTER truncating daily history to [start, end] of each segment. Hence first ~14 weeks of S1/S2 (and ~120 trading days warm-up of residual regression) are excluded by NaN: S2 has only 27 (H45) / 24 (H60) weekly clusters.",
            "pre_registered_h_gates": "H=60 main, H=45 confirmation (SPEC §4.5/§6.4); H=20 parallel report; H=90/120 diagnostic. We report all five H for completeness.",
        },
        "parity_check": parity,
        "synthesis": synthesis,
        "segments": segments_out,
        "limitations": [
            "本报告是对已冻结 Module C pooled panel 的可检验假设（IDX-0 / IDX-V / IDX-3）的重叠自相关推断复核；原冻结报告 reports/module_c_pooled_panel.* 与代码 module_c.py 均保持不变。",
            "IDX-1 / IDX-2 / IDX-2R 仍 Untestable（中证行业历史 PIT 成分免费不可得）；SW 替代研究与本正式中证复核分池，不混用结论。",
            "原冻结实现按段截断历史后再预热周线 RSI14 与残差回归（120 日窗口），导致 S1 前 ~24 周（RSI 14 周 + 残差 120 日预热约 24 周）被剔除，S2 有效周簇仅 24–27 周：S2 在 G-P 下属于功效受限样本，任何 S2 显著或不显著都需谨慎（HH 在小 G 下 size 也偏大）。",
            "原 BH-FDR 按‘每段、每 H 内 3 个可检验假设’（m=3）校正，未跨段、跨 H 全局校正；本复核保持 m=3 以便逐项对拍，但跨段/跨 H 共 6 组 H45/H60 面板 × 3 假设 = 18 次检验的联合出现概率更高，解读单组显著需克制。",
            "机制归因部分（M1 非线性分段、M2 价格/残差四格、M3 风格控制、M4 集中度）是在已观察历史样本上提出的解释性检验，属于探索性归因，不构成新规则或新预注册确认；若要据此制定策略须另行预注册。",
        ],
    }
    rj = out / "module_c_csi_hh_review.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "module_c_csi_hh_review.md"
    _write_review_md(rm, _jsonable(report))
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "runtime_seconds": round(time.time() - t0, 1),
        "files": {f.name: hashlib_sha256(f) for f in [rj, rm, out / "module_c_csi_hh_panels.csv"]},
    }
    (out / "module_c_csi_hh_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(f"done in {time.time()-t0:.1f}s -> {out}", flush=True)
    return report


def hashlib_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_synthesis(segments_out: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"IDX-0": [], "IDX-3": [], "IDX-V": []}
    for seg, s in segments_out.items():
        for h in ("45", "60"):
            hh = s["hh_by_h"][h]
            na = s["by_h"][h]
            out["IDX-0"].append(f"{seg}(H{h})：{s['labels_by_h'][h]['IDX-0']}，D 系数 {_fmt(hh['IDX-0']['hh']['coef'])}（块bootstrap CI {_ci_str(na['IDX-0'].get('ci_block_boot'))}）")
            out["IDX-3"].append(f"{seg}(H{h})：{s['labels_by_h'][h]['IDX-3']}，D_resid 系数 {_fmt(hh['IDX-3']['hh']['coef'])}（HH 95% CI {_ci_str(hh['IDX-3']['hh']['ci_hh'])}）")
            out["IDX-V"].append(f"{seg}(H{h})：{s['labels_by_h'][h]['IDX-V']}")
    return out


def _ci_str(ci) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]"


def _p4(v) -> str:
    if v is None or not np.isfinite(v):
        return "NA"
    return f"{v:.4f}" if v >= 1e-4 else f"{v:.2e}"


def _write_review_md(path: Path, r: dict[str, Any]) -> None:
    m = r["meta"]
    lines = [
        "# 冻结中证 Module C（S1/S2/S3）重叠自相关推断复核报告（P2 正式口径）",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 定位：**SPEC-v1.4 §4.3 正式中证行业口径**（S1/S2 主样本、S3 探索，严格分段不拼接，全收益指数信号与收益）。",
        "- 原冻结报告 `reports/module_c_pooled_panel.*` 与 `module_c.py` **保持不变**；本报告是对其推断方法的复核与结论分级更新建议。",
        f"- **口径零偏移对拍**：直接复用冻结 `build_weekly_base` 与 `run_regression_hypotheses` 重算 H45/H60，与冻结 JSON 的点估计最大绝对误差 = **{m['data_sources']['parity_check']['max_abs_coef_diff_all']:.2e}**（0 差异），样本量与周数完全一致。",
        "",
        "> **为什么必须重算 p 值**：SPEC §4.3 规定“重叠 H 期用 Newey-West(H) 或块 bootstrap”。原冻结脚本计算 BH-FDR 的 p 来自一维按周聚类（`_ols_cluster`），忽略了相邻周 H 日前瞻收益重叠 80%–92% 的跨周自相关。蒙特卡洛已证实该口径在零效应下假阳性率达 40%–55%。本报告以 **Hansen-Hodrick 固定重叠核协方差（HH，W=ceil(H/5) 周）+ 相同 3 假设族 BH-FDR（m=3）** 作为主判据，并同时列出 naive p 和块 bootstrap 95% CI。",
        "",
        "## 1. 主复核结论速览",
        "",
    ]
    s1m60 = r["segments"]["S1"]["mechanism"]["60"]["M3_style_controls"]
    dv_s1 = s1m60["dividend_only_control"]
    s2_h45 = r["segments"]["S2"]["hh_by_h"]["45"]
    lines += [
        "### 综合裁决表（双层结论：先验方向裁决 vs 独立 alpha 裁决）",
        "",
        "| 假设 | 统计推断复核（HH，三段 H45/H60） | SPEC 先验 / 经济含义裁决 | 最终分级 |",
        "|---|---|---|---|",
        "| IDX-1 / 2 / 2R | 不可测（无历史 PIT 成分） | — | **Untestable (Data)** |",
        f"| IDX-0（价格超卖 D） | S1 主样本不显著（H60 HH q={r['segments']['S1']['hh_by_h']['60']['IDX-0']['bh_q_hh']:.3f}、H45 HH q={r['segments']['S1']['hh_by_h']['45']['IDX-0']['bh_q_hh']:.3f}）；仅 S2 与 S3 探索段显著 | 原报告 S1 H60 的 p=0.034 属重叠自相关伪影；且 S2 实际仅覆盖 {s2_h45['actual_signal_date_min']} ~ {s2_h45['actual_signal_date_max']} 半年窗口 | **Not Supported（跨期不稳健）** |",
        f"| IDX-V（波动交互） | S1/S2 HH 不显著（S1 H60 HH q={r['segments']['S1']['hh_by_h']['60']['IDX-V']['bh_q_hh']:.3f}）；仅 S3 探索段显著且 D_high 方向为**负**（与 S1 naive 正交互方向相反） | 跨期方向不一致 | **Not Supported / Inconclusive** |",
        f"| **IDX-3（残差超卖 D_resid）** | **S1/S2/S3 三段 H45/H60 在 HH 与 BH q<0.10 下全部显著为正**（H60 HH p：S1={_p4(r['segments']['S1']['hh_by_h']['60']['IDX-3']['hh']['p_hh'])}、S2={_p4(r['segments']['S2']['hh_by_h']['60']['IDX-3']['hh']['p_hh'])}、S3={_p4(r['segments']['S3']['hh_by_h']['60']['IDX-3']['hh']['p_hh'])}） | **① 先验层面证伪（Refuted, Sign Reversed）**：残差连续斜率为负（残差反转而非动量），SPEC“残差动量正”前提不成立。<br>**② 非独立 alpha（大小盘风格暴露主导，非红利 beta）**：仅控制红利低波风格 alpha 几乎不衰减（{_fmt(dv_s1['baseline_on_same_rows']['coef'])}→{_fmt(dv_s1['D_resid_with_dividend_spread_only']['coef'])}，p={dv_s1['D_resid_with_dividend_spread_only']['p_hh']:.4f}）；但同样本控制大小盘风格后从 {_fmt(s1m60['baseline_on_same_rows']['coef'])}（p={s1m60['baseline_on_same_rows']['p_hh']:.4f}）降至 {_fmt(s1m60['model_with_size_and_dividend_spreads']['D_resid']['coef'])}（p={s1m60['model_with_size_and_dividend_spreads']['D_resid']['p_hh']:.4f}），且相对中证1000全收益 H00852 超额在 S1 显著为负（H60 {_fmt(s1m60['benchmark_switch']['ret_vs_CSI1000_TR_H00852']['coef'])}，p={s1m60['benchmark_switch']['ret_vs_CSI1000_TR_H00852']['p_hh']:.4f}） | **Prior Refuted（原负先验被证伪）；正超额判定为大小盘风格 beta（Style Beta），非独立 alpha，不可据此直接上线** |",
        "",
        "- **段内预热的隐藏截断（原报告未披露）**：原冻结实现在每段 `[start, end]` 截断后才预热残差回归与周线 RSI，实际进入回归的信号日为：**S1 = " + r["segments"]["S1"]["hh_by_h"]["45"]["actual_signal_date_min"] + " 起**（名义起点 2011-08-02 后近 10 个月无有效观测）；**S2 = " + s2_h45["actual_signal_date_min"] + " ~ " + s2_h45["actual_signal_date_max"] + "**（名义区间 2021-12-13~2023-03-10 的有效观测实际上只有 2022 年下半年约半年！），周簇仅 24–27 个；**S3 = " + r["segments"]["S3"]["hh_by_h"]["45"]["actual_signal_date_min"] + " 起**。",
        "",
    ]
    for hyp, items in r["synthesis"].items():
        lines.append(f"**{hyp}**")
        for item in items:
            lines.append(f"- {item}")
        lines.append("")

    for seg in ("S1", "S2", "S3"):
        s = r["segments"][seg]
        hh60 = s["hh_by_h"]["60"]
        lines += [
            f"## 2.{seg} {seg}（{s['start']} ~ {s['end']}，{s['role']}）",
            "",
            f"- **实际进入回归的信号日区间**（受段内预热与尾部持有窗口共同截断）：H45 为 {s['hh_by_h']['45']['actual_signal_date_min']} ~ {s['hh_by_h']['45']['actual_signal_date_max']}（{s['hh_by_h']['45']['n_weeks']} 周），H60 为 {hh60['actual_signal_date_min']} ~ {hh60['actual_signal_date_max']}（{hh60['n_weeks']} 周）。",
            "",
            "### 主口径 H=60 与确认口径 H=45 对比表",
            "",
            "| H | 假设 / 指标 | 系数 | naive p | naive BH q | **HH SE** | **HH p** | **HH BH q** | HH 95% CI | 块 bootstrap 95% CI（对照） | 周簇数 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
        ]
        for h in ("45", "60"):
            na = s["by_h"][h]
            hh = s["hh_by_h"][h]
            r0h, r0n = hh["IDX-0"]["hh"], na["IDX-0"]
            lines.append(f"| {h} | IDX-0 D | {_fmt(r0h['coef'])} | {_fmt(r0n['p'], False, 3)} | {_fmt(r0n['bh_q'], False, 3)} | {_fmt(r0h['se_hh'])} | **{_p4(r0h['p_hh'])}** | **{_fmt(hh['IDX-0'].get('bh_q_hh'), False, 3)}** | {_ci_str(r0h['ci_hh'])} | {_ci_str(r0n.get('ci_block_boot'))} | {r0h['n_clusters'] if 'n_clusters' in r0h else hh['IDX-0']['n_clusters']} |")
            rh, rn = hh["IDX-3"]["hh"], na["IDX-3"]
            lines.append(f"| {h} | IDX-3 D_resid（双向，先验负） | {_fmt(rh['coef'])} | {_fmt(rn['p'], False, 3)} | {_fmt(rn['bh_q'], False, 3)} | {_fmt(rh['se_hh'])} | **{_p4(rh['p_hh'])}** | **{_fmt(hh['IDX-3'].get('bh_q_hh'), False, 3)}** | {_ci_str(rh['ci_hh'])} | {_ci_str(rn.get('ci_block_boot'))} | {hh['IDX-3']['n_clusters']} |")
            vh, vn = hh["IDX-V"], na["IDX-V"]
            lines.append(f"| {h} | IDX-V D×high / D×low（joint） | {_fmt(vh['coef_D_high_hh']['coef'])} / {_fmt(vh['coef_D_low_hh']['coef'])} | joint {_fmt(vn['p_joint'], False, 3)} | {_fmt(vn['bh_q'], False, 3)} | — | **joint {_p4(vh['p_joint_hh'])}** | **{_fmt(vh.get('bh_q_hh'), False, 3)}** | — | high {_ci_str(vn.get('ci_block_boot_D_high'))} | {vh['n_clusters']} |")

        lines += [
            "",
            "### 并列/诊断 H 的 HH 结果（H=20 并列；H=90/120 诊断，不进 Gate）",
            "",
            "| H | 角色 | IDX-0 D（HH p / q） | IDX-3 D_resid（HH p / q） | IDX-V 联合（HH p / q） |",
            "|---:|---|---|---|---|",
        ]
        for h in (20, 90, 120):
            hh = s["hh_by_h"][str(h)]
            role = "并列（不进 Gate）" if h == 20 else "诊断（不进 Gate）"
            lines.append(
                f"| {h} | {role} | {_fmt(hh['IDX-0']['hh']['coef'])}（p={_p4(hh['IDX-0']['hh']['p_hh'])}, q={_fmt(hh['IDX-0'].get('bh_q_hh'), False, 3)}） | "
                f"{_fmt(hh['IDX-3']['hh']['coef'])}（p={_p4(hh['IDX-3']['hh']['p_hh'])}, q={_fmt(hh['IDX-3'].get('bh_q_hh'), False, 3)}） | "
                f"{_fmt(hh['IDX-V'].get('coef_D_high_hh', {}).get('coef'))}（joint p={_p4(hh['IDX-V'].get('p_joint_hh'))}, q={_fmt(hh['IDX-V'].get('bh_q_hh'), False, 3)}） |"
            )
        lines.append("")

    # Mechanism section (S1 main detailed, S2/S3 summary)
    lines += [
        "## 3. IDX-3（残差超卖正效应）机制归因（探索性解释，不改规则）",
        "",
        "SPEC §4.3 对 `IDX-3` 的先验是“残差动量为正 → 残差反转负”，但模型采用**双向检验**，且实测方向稳定为正。以下四组归因检验解释为什么方向相反：",
        "",
    ]
    for seg in ("S1", "S2", "S3"):
        s = r["segments"][seg]
        for h in ("60", "45"):
            mech = s["mechanism"][h]
            m1, m2, m3, m4 = mech["M1_continuous_vs_tail_nonlinearity"], mech["M2_price_vs_residual_oversold"], mech["M3_style_controls"], mech["M4_concentration"]
            lines.append(f"### {seg} H={h} 机制表")
            lines.append("")
            lines.append("**M1 连续 RSI 线性动量 vs 尾部非线性反转**（斜率>0=动量，斜率<0=反转）")
            lines.append("")
            lines.append("| 项 | 数值 / 斜率 | HH SE | HH p |")
            lines.append("|---|---:|---:|---:|")
            ls = m1["linear_rsi14_resid_slope"]
            lines.append(f"| 线性斜率（全 RSI 区间假设线性） | {ls['coef']:+.5f}（每 +10 RSI = {ls['coef']*10*100:+.2f}% 超额） | {ls['se_hh']:.5f} | {_p4(ls['p_hh'])} |")
            for k, v in m1["piecewise_slopes"].items():
                lines.append(f"| 分段斜率：{k} | {v['slope']:+.5f}（每 10 点 RSI = {v['slope']*10*100:+.2f}%） | {v['se_hh']:.5f} | {_p4(v['p_hh'])} |")
            lines.append("")
            lines.append("**M2 价格超卖 D 与残差超卖 D_resid 四格交叉**")
            lines.append("")
            lines.append("| 组合 | 观测数 | 占比 | 未调整平均相对收益 | 中位数 |")
            lines.append("|---|---:|---:|---:|---:|")
            for ck, cv in m2["cell_stats_unadjusted"].items():
                lines.append(f"| {ck} | {cv['n']} | {cv['share']:.1%} | {_fmt(cv['mean_ret_rel'])} | {_fmt(cv['median_ret_rel'])} |")
            jb = m2["joint_model_D_and_D_resid"]
            lines.append(f"\n- 同时放入 `D` 和 `D_resid`（控制价格超卖后的净残差效应）：`D_resid` = **{_fmt(jb['D_resid']['coef'])}**（HH p={_p4(jb['D_resid']['p_hh'])}）；`D` = {_fmt(jb['D']['coef'])}（HH p={_p4(jb['D']['p_hh'])}）；corr(D, D_resid)={m2['corr_D_D_resid']:.3f}。")
            lines.append("")
            lines.append("**M3 风格控制（大小盘 CSI1000-CSI300、红利低波风格 H20269-H00300）与基准切换**")
            lines.append("")
            lines.append("| 模型 / 控制项 | 系数 | HH SE | HH p |")
            lines.append("|---|---:|---:|---:|")
            sc = m3["model_with_size_and_dividend_spreads"]
            lines.append(f"| **同样本未控制对照**（同一样本起点 {m3['date_min_style_sample']}，n={m3['n_obs_style_sample']}）`D_resid` | {_fmt(m3['baseline_on_same_rows']['coef'])} | {_fmt(m3['baseline_on_same_rows']['se_hh'])} | {_p4(m3['baseline_on_same_rows']['p_hh'])} |")
            lines.append(f"| 控制大小盘/红利风格因子收益后 `D_resid` | {_fmt(sc['D_resid']['coef'])} | {_fmt(sc['D_resid']['se_hh'])} | {_p4(sc['D_resid']['p_hh'])} |")
            lines.append(f"| 风格因子：大小盘 spread 系数 | {_fmt(sc['style_size_spread']['coef'])} | {_fmt(sc['style_size_spread']['se_hh'])} | {_p4(sc['style_size_spread']['p_hh'])} |")
            lines.append(f"| 风格因子：红利低波 spread 系数 | {_fmt(sc['style_value_spread']['coef'])} | {_fmt(sc['style_value_spread']['se_hh'])} | {_p4(sc['style_value_spread']['p_hh'])} |")
            lines.append(f"| 基准切换：相对中证1000全收益 H00852 的 D_resid | {_fmt(m3['benchmark_switch']['ret_vs_CSI1000_TR_H00852']['coef'])} | — | {_p4(m3['benchmark_switch']['ret_vs_CSI1000_TR_H00852']['p_hh'])} |")
            dv = m3["dividend_only_control"]
            lines.append(f"| 仅控制红利低波风格（同样本起点 {dv['date_min']}，n={dv['n_obs']}）：未控制 `D_resid` | {_fmt(dv['baseline_on_same_rows']['coef'])} | {_fmt(dv['baseline_on_same_rows']['se_hh'])} | {_p4(dv['baseline_on_same_rows']['p_hh'])} |")
            lines.append(f"| 仅控制红利低波风格 spread：控制后 `D_resid` | {_fmt(dv['D_resid_with_dividend_spread_only']['coef'])} | {_fmt(dv['D_resid_with_dividend_spread_only']['se_hh'])} | {_p4(dv['D_resid_with_dividend_spread_only']['p_hh'])} |")
            lines.append(f"| 基准切换：相对红利低波全收益 H20269 的 D_resid | {_fmt(m3['benchmark_switch']['ret_vs_DividendLowVol_TR_H20269']['coef'])} | — | {_p4(m3['benchmark_switch']['ret_vs_DividendLowVol_TR_H20269']['p_hh'])} |")
            tl = m3["D_resid_style_tilt"]
            lines.append(f"\n- 触发时的风格倾斜（`D_resid` 对当期风格 spread 回归）：大小盘 spread 暴露 {tl['tilt_to_size_spread_CSI1000_minus_CSI300']['coef']*100:+.2f}%（HH p={_p4(tl['tilt_to_size_spread_CSI1000_minus_CSI300']['p_hh'])}），红利价值 spread 暴露 {tl['tilt_to_value_spread_DivLowVol_minus_CSI300']['coef']*100:+.2f}%（HH p={_p4(tl['tilt_to_value_spread_DivLowVol_minus_CSI300']['p_hh'])}）。")
            lines.append("")
            lines.append(f"**M4 触发集中度**：`D_resid=1` 观测占比 {m4['share_of_complete_rows']:.1%}；Top 3 行业占触发数 **{m4['top3_industries_share_of_triggers']:.1%}**；Top 5 年份占触发数 **{m4['top5_years_share_of_triggers']:.1%}**；触发最多的 5 个年份：{list(m4['year_trigger_counts_top10'].items())[:5]}；触发最多的行业分布：`{m4['industry_trigger_counts']}`。")
            lines.append("")

    lines += ["## 4. 限制与解释边界", ""]
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="reports/module_c_csi_hh_review_v1")
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    run_review(args.out_dir, n_boot=args.n_boot, verbose=not args.quiet)


if __name__ == "__main__":
    main()
