from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from aql.analysis.module_a_eval import (
    EvalParams,
    _breadth_arrays,
    _liquidity_filter,
    fast_bootstrap_diff,
    fast_bootstrap_mean,
    select_h3_signals,
    simulate_trade,
    stock_forward_net,
    tier_for,
)
from aql.fees import FeeModel
from aql.metrics import cluster_bootstrap_ci


def _arr(n=5, **over):
    cal = np.arange(n, dtype=np.int64)
    base = {
        "cal_idx": cal,
        "open": np.full(n, 10.0),
        "high": np.full(n, 10.2),
        "low": np.full(n, 9.8),
        "close": np.linspace(10.0, 11.0, n),
        "adj_open": np.full(n, 10.0),
        "adj_high": np.full(n, 10.2),
        "adj_low": np.full(n, 9.8),
        "adj_close": np.linspace(10.0, 11.0, n),
        "is_st": np.zeros(n, dtype=bool),
        "flags_ok": np.ones(n, dtype=bool),
        "tradestatus": np.ones(n, dtype=np.int8),
        "limit_up_open": np.zeros(n, dtype=bool),
        "one_word_board": np.zeros(n, dtype=bool),
        "limit_down_close": np.zeros(n, dtype=bool),
    }
    base.update({k: np.asarray(v) for k, v in over.items()})
    return base


def test_forward_net_matches_simulate_trade():
    cal_dates = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"], dtype="datetime64[ns]")
    arr = _arr()
    fee = FeeModel()
    net = stock_forward_net(arr, 2, fee, 10_000.0, cal_dates)
    res = simulate_trade("000001", 0, 2, arr, fee, 10_000.0, cal_dates)
    assert res["status"] == "EXECUTED"
    assert np.isclose(net[0], res["net"])
    assert res["entry_date"] == "2020-01-03"
    assert res["exit_date"] == "2020-01-06"


def test_entry_limit_up_and_one_word_board():
    cal_dates = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], dtype="datetime64[ns]")
    arr = _arr(n=4, limit_up_open=[False, True, False, False])
    fee = FeeModel()
    assert simulate_trade("000001", 0, 2, arr, fee, 10_000.0, cal_dates)["status"] == "LIMIT_UP_OPEN"
    assert np.isnan(stock_forward_net(arr, 2, fee, 10_000.0, cal_dates)[0])
    arr2 = _arr(n=4, limit_up_open=[False, True, False, False], one_word_board=[False, True, False, False])
    assert simulate_trade("000001", 0, 2, arr2, fee, 10_000.0, cal_dates)["status"] == "ONE_WORD_BOARD"


def test_limit_down_deferral():
    cal_dates = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"], dtype="datetime64[ns]")
    arr = _arr(n=5, limit_down_close=[False, False, True, False, False])
    fee = FeeModel()
    res = simulate_trade("000001", 0, 2, arr, fee, 10_000.0, cal_dates)
    assert res["status"] == "EXECUTED"
    assert res["exit_cal"] == 3
    assert res["exit_reason"] == "EXIT_DEFERRED"
    assert res["limit_down_defer_days"] == 1
    net = stock_forward_net(arr, 2, fee, 10_000.0, cal_dates)
    assert np.isclose(net[0], res["net"])


def test_delisted_exit():
    cal_dates = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09", "2020-01-10"], dtype="datetime64[ns]")
    arr = _arr(n=3)
    fee = FeeModel()
    res = simulate_trade("000001", 0, 5, arr, fee, 10_000.0, cal_dates, out_date=date(2020, 1, 8))
    assert res["status"] == "EXECUTED"
    assert res["exit_reason"] == "DELISTED_EXIT"
    assert res["exit_cal"] == 2
    net = stock_forward_net(arr, 5, fee, 10_000.0, cal_dates, out_date=date(2020, 1, 8))
    assert np.isclose(net[0], res["net"])


def test_delisted_limit_down_last_bar_no_infinite_loop():
    cal_dates = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"], dtype="datetime64[ns]")
    arr = _arr(n=3, limit_down_close=[False, False, True])
    fee = FeeModel()
    res = simulate_trade("000001", 0, 5, arr, fee, 10_000.0, cal_dates, out_date=date(2020, 1, 7))
    assert res["status"] == "EXECUTED"
    assert res["exit_reason"] == "DELISTED_EXIT"
    assert res["exit_cal"] == 2


def test_select_h3_no_backfill():
    # week0 cal 0, week1 cal 10; A is blocked in week1, D must not backfill
    codes = np.array(["A", "B", "C", "D", "A", "B", "C", "D"])
    mcap = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    cal = np.array([0, 0, 0, 0, 10, 10, 10, 10], dtype=np.int64)
    wp_adv20 = np.full(8, 1e8)
    ctx = SimpleNamespace(
        wp_code=codes,
        wp_mcap=mcap,
        wp_cal=cal,
        wp_adv20=wp_adv20,
        wp_vol60=np.full(8, 0.3),
        week_start=np.array([0, 4]),
        week_end=np.array([4, 8]),
        week_dates=pd.to_datetime(["2020-01-03", "2020-01-17"]),
        week_ids=["2020-W01", "2020-W03"],
    )
    h2 = np.ones(8, dtype=bool)
    trig = np.array([True, True])
    p = EvalParams(top_n=1)
    sigs, skip, n_trig = select_h3_signals(ctx, h2, trig, "H3-A", 60, p)
    # week0 selects A; week1 ranked A is blocked -> skip, no backfill to B
    assert n_trig == 2
    assert [s["code"] for s in sigs] == ["A"]
    assert skip["HOLDING_WINDOW"] == 1


def test_liquidity_filter_drops_bottom_20pct():
    adv = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, np.nan])
    codes = np.array([f"S{i}" for i in range(len(adv))])
    ctx = SimpleNamespace(wp_adv20=adv, wp_code=codes)
    cand = np.arange(len(adv))
    out, insuff = _liquidity_filter(ctx, cand, "exclude_bottom_20pct_adv20", EvalParams())
    assert insuff == 1
    assert len(out) == 8  # 10 valid - floor(0.2*10)=2
    assert adv[out].min() == 3.0


def test_tier_for_boundaries():
    assert tier_for(30, 0.15) == "Tier A"
    assert tier_for(30, 0.151) == "Tier B"
    assert tier_for(29, 0.15) == "Tier B"
    assert tier_for(10, 0.25) == "Tier B"
    assert tier_for(10, 0.251) == "Tier C"
    assert tier_for(9, 0.10) == "Tier C"


def test_fast_bootstrap_mean_matches_cluster_bootstrap():
    vals = np.array([0.1, 0.2, -0.05, 0.3, 0.15, -0.1, 0.05, 0.25])
    clusters = np.array(["w1", "w1", "w2", "w2", "w3", "w3", "w4", "w4"])
    m, lo, hi = fast_bootstrap_mean(vals, clusters, n_boot=2000, seed=7)
    m2, lo2, hi2 = cluster_bootstrap_ci(vals, clusters, n_boot=2000, seed=7)
    assert np.isclose(m, m2)
    assert abs(lo - lo2) < 0.02 and abs(hi - hi2) < 0.02


def test_fast_bootstrap_diff():
    vals = np.array([0.1, 0.2, 0.3, 0.0, 0.05, -0.1])
    groups = np.array([1, 1, 1, 0, 0, 0])
    clusters = np.array(["w1", "w1", "w2", "w3", "w3", "w4"])
    point, lo, hi = fast_bootstrap_diff(vals, groups, clusters, n_boot=500, seed=1)
    assert np.isclose(point, vals[groups == 1].mean() - vals[groups == 0].mean())
    assert lo <= point <= hi


def test_breadth_arrays_ratios():
    ctx = SimpleNamespace(
        n_weeks=2,
        wp_week=np.array([0, 0, 0, 1, 1, 1]),
    )
    elig = np.array([True, True, True, True, True, True])
    oversold = np.array([True, True, False, False, False, False])
    reversal = np.array([True, False, False, False, False, False])
    h2 = np.array([True, False, False, False, False, False])
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    assert ba["n_eligible"].tolist() == [3, 3]
    assert ba["n_oversold"].tolist() == [2, 0]
    assert np.isclose(ba["oversold_ratio"][0], 2 / 3)
    assert np.isclose(ba["reversal_ratio"][0], 1 / 2)
    assert np.isnan(ba["reversal_ratio"][1])
    assert np.isclose(ba["candidate_ratio"][0], 1 / 3)
