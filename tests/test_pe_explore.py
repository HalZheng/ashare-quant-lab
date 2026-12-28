"""Offline unit tests for exploratory PE analysis helpers (no network, no frozen mutation)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from aql.analysis.pe_explore import (
    assign_fixed_band,
    assign_quintile_bucket,
    build_industry_week_frame,
    chi2_sf_int,
    compute_share_transition_flags,
    holm_adjust,
    negate_hh_summary,
    pe_skip_reason,
    run_industry_hh,
)


def test_pe_skip_reason_rules():
    d_pre = pd.Timestamp("2017-12-29")
    d_post = pd.Timestamp("2018-01-05")
    assert pe_skip_reason(d_pre, False, False, None, True) == "BEFORE_PE_START_2018"
    assert pe_skip_reason(d_post, False, False, None, True) == "PE_MISSING_DELISTED_NO_EM"
    assert pe_skip_reason(d_post, False, False, None, False) == "PE_MISSING_IN_MARKET_NO_EM"
    assert pe_skip_reason(d_post, True, False, None, False) == "PE_MISSING_NO_BAR_ON_SIGNAL_DATE"
    assert pe_skip_reason(d_post, True, True, float("nan"), False) == "PE_NAN_OR_INF"
    assert pe_skip_reason(d_post, True, True, float("inf"), False) == "PE_NAN_OR_INF"
    assert pe_skip_reason(d_post, True, True, -3.5, False) == "PE_NEGATIVE"
    assert pe_skip_reason(d_post, True, True, 0.0, False) == "PE_ZERO"
    assert pe_skip_reason(d_post, True, True, 0.01, False) is None
    assert pe_skip_reason(d_post, True, True, 25.0, False) is None


def test_bucket_assignments_boundaries():
    edges = [10.0, 20.0, 30.0, 40.0]
    assert assign_quintile_bucket(10.0, edges) == "PE_Q1"
    assert assign_quintile_bucket(10.01, edges) == "PE_Q2"
    assert assign_quintile_bucket(20.0, edges) == "PE_Q2"
    assert assign_quintile_bucket(30.5, edges) == "PE_Q4"
    assert assign_quintile_bucket(40.01, edges) == "PE_Q5"

    assert assign_fixed_band(0.5) == "FB1_0_15"
    assert assign_fixed_band(15.0) == "FB1_0_15"
    assert assign_fixed_band(15.1) == "FB2_15_25"
    assert assign_fixed_band(25.0) == "FB2_15_25"
    assert assign_fixed_band(40.0) == "FB3_25_40"
    assert assign_fixed_band(80.0) == "FB4_40_80"
    assert assign_fixed_band(80.1) == "FB5_80p"


def test_chi2_sf_int_known_critical_values():
    crit_5pct = {1: 3.841458820694124, 2: 5.991464547107979, 3: 7.814727903251179, 4: 9.487729036781154}
    crit_1pct = {1: 6.6348966010212145, 2: 9.210340371976184, 3: 11.344866730144885, 4: 13.276704135943343}
    for k, x in crit_5pct.items():
        assert abs(chi2_sf_int(x, k) - 0.05) < 1e-9
    for k, x in crit_1pct.items():
        assert abs(chi2_sf_int(x, k) - 0.01) < 1e-9
    assert chi2_sf_int(0.0, 4) == 1.0
    assert chi2_sf_int(-1.0, 4) == 1.0


def test_holm_adjust_and_negate_summary():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.002])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.008])
    s = {"coef": 0.05, "t_hh": 1.5, "ci_hh": [-0.01, 0.11], "p_hh": 0.13}
    ns = negate_hh_summary(s)
    assert abs(ns["coef"] - (-0.05)) < 1e-12
    assert ns["ci_hh"] == [-0.11, 0.01] or np.allclose(ns["ci_hh"], [-0.11, 0.01])
    assert abs(ns["t_hh"] - (-1.5)) < 1e-12
    assert ns["p_hh"] == 0.13  # two-sided p unchanged


def _synth_industry_panel(effect: float, n_weeks: int = 180, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    inds = [f"I{k:02d}" for k in range(15)]
    for w in range(n_weeks):
        common = rng.normal(0.0, 0.03)  # common weekly market shock -> cross-industry correlation
        year = 2018 + w // 26
        for ind in inds:
            # several stocks in each (week, industry) cell, subset present with varying cheap_pct
            n_in_cell = int(rng.integers(1, 5))
            for _ in range(n_in_cell):
                cheap = float(rng.uniform(0.1, 0.9))
                lnm = 21.0 + rng.normal(0.0, 0.4)
                y = effect * (cheap - 0.5) + common + 0.02 * (lnm - 21.0) + rng.normal(0.0, 0.03)
                rows.append(
                    {
                        "week_idx": w, "industry": ind, "year": year,
                        "cheap_pct": cheap, "neg_ln_pe": 3.0 + cheap, "ln_mcap": lnm,
                        "E_main": y, "net": y + 0.01, "pe_quintile": "PE_Q3", "pe_fixed_band": "FB3_25_40",
                    }
                )
    return pd.DataFrame(rows)


def test_industry_week_frame_unique_and_no_year_fe_when_const():
    df = _synth_industry_panel(0.05, n_weeks=30)
    wdf = build_industry_week_frame(df, "E_main", ["cheap_pct", "ln_mcap"], use_year_fe=False)
    assert not wdf.duplicated(subset=["week_idx", "industry"]).any()
    assert set(wdf["year"].unique().tolist()) == {2000}
    wdf_yr = build_industry_week_frame(df, "E_main", ["cheap_pct", "ln_mcap"], use_year_fe=True)
    assert len(wdf_yr["year"].unique()) > 1


def test_run_industry_hh_recovers_positive_cheapness_effect():
    df = _synth_industry_panel(effect=0.40, n_weeks=200, seed=9)  # strong positive cheapness effect
    res = run_industry_hh(df, h_days=60, y_col="E_main", feature_mode="cheap_pct", use_year_fe=False)
    assert res["estimable"]
    t = res["target"]
    assert t["coef"] > 0.25  # should recover positive slope (~0.4)
    assert t["se_hh"] > 0 and math.isfinite(t["se_hh"])
    assert t["p_hh"] < 0.01
    assert res["hh_unreliable_flag"] is False
    assert 0.05 < res["se_ratio_hh_over_cluster"] < 20.0
    # Under zero effect, should not be wildly significant
    df0 = _synth_industry_panel(effect=0.0, n_weeks=200, seed=21)
    res0 = run_industry_hh(df0, h_days=60, y_col="E_main", feature_mode="cheap_pct", use_year_fe=False)
    assert res0["target"]["p_hh"] > 0.05


def test_compute_share_transition_flags_catches_spike():
    # 80 trading days: isolated single-day share-count spike at index 30 (BYD-like bad share field)
    dates = pd.bdate_range("2020-01-01", periods=80)
    rows = []
    for i, d in enumerate(dates):
        sh = 200.0 if i == 30 else 100.0
        rows.append({"code": "000001", "date": d, "close_em": 10.0, "total_mcap": 10.0 * sh})
    pe_df = pd.DataFrame(rows)
    adj_panel = pd.DataFrame({"code": ["000001"] * 80, "date": dates, "adj_factor": [1.0] * 80})
    out = compute_share_transition_flags(pe_df, adj_panel)
    assert set(out.columns) == {"code", "signal_date", "near_share_shift_20"}
    assert len(out) == 80
    assert bool(out.loc[out["signal_date"] == dates[10], "near_share_shift_20"].iloc[0]) is True
    assert bool(out.loc[out["signal_date"] == dates[30], "near_share_shift_20"].iloc[0]) is True
    assert bool(out.loc[out["signal_date"] == dates[50], "near_share_shift_20"].iloc[0]) is True
    assert bool(out.loc[out["signal_date"] == dates[9], "near_share_shift_20"].iloc[0]) is False
    assert bool(out.loc[out["signal_date"] == dates[51], "near_share_shift_20"].iloc[0]) is False
