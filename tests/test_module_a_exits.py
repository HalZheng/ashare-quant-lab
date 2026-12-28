from __future__ import annotations

import numpy as np
import pandas as pd

from aql.analysis.module_a_eval import simulate_trade
from aql.analysis.module_a_exits import (
    BRANCH_BY_ID,
    cal_week_last_mask,
    check_trigger,
    prepare_exit_indicators,
    simulate_exit_trade,
)
from aql.fees import FeeModel


def _cal(n=8):
    return pd.bdate_range("2021-01-04", periods=n).to_numpy("datetime64[ns]")


def _arr(n=8, **over):
    base = {
        "cal_idx": np.arange(n, dtype=np.int64),
        "open": np.full(n, 10.0),
        "close": np.linspace(10.0, 11.0, n),
        "adj_open": np.full(n, 10.0),
        "adj_high": np.linspace(10.1, 11.1, n),
        "adj_low": np.linspace(9.9, 10.9, n),
        "adj_close": np.linspace(10.0, 11.0, n),
        "is_st": np.zeros(n, dtype=bool),
        "flags_ok": np.ones(n, dtype=bool),
        "tradestatus": np.ones(n, dtype=np.int8),
        "ex_div": np.zeros(n, dtype=bool),
        "limit_up_open": np.zeros(n, dtype=bool),
        "one_word_board": np.zeros(n, dtype=bool),
        "limit_down_close": np.zeros(n, dtype=bool),
        "delist_period": np.zeros(n, dtype=bool),
    }
    base.update({k: np.asarray(v) for k, v in over.items()})
    return base


def _ind(n=8, **over):
    base = {
        "atr20": np.full(n, 0.5),
        "ma60": np.full(n, np.nan),
        "weekly_rsi": np.full(n, np.nan),
        "week_last": np.zeros(n, dtype=bool),
        "limit_down_open": np.zeros(n, dtype=bool),
    }
    base.update({k: np.asarray(v) for k, v in over.items()})
    return base


def test_fixed_branch_equals_frozen_simulate_trade():
    cal = _cal(8)
    arr = _arr(8, adj_high=np.linspace(10.1, 11.2, 8), adj_low=np.linspace(9.8, 10.8, 8))
    fee = FeeModel()
    ref = simulate_trade("000001", 0, 4, arr, fee, 10_000.0, cal)
    got = simulate_exit_trade(arr, 0, 4, BRANCH_BY_ID["FIXED"], fee, 10_000.0, cal, indicators=_ind(8))
    for k in ("status", "entry_cal", "exit_cal", "entry_date", "exit_date", "shares", "notional", "buy_fee", "sell_fee", "gross", "net", "pnl", "holding_days", "exit_reason", "exit_deferred_days", "limit_down_defer_days", "delisted"):
        assert got[k] == ref[k], k


def test_stop_triggers_at_close_and_executes_next_open():
    cal = _cal(6)
    fee = FeeModel()
    # entry at cal1 open=10; close drops to 7 at cal2 -> stop (entry - 2*ATR=8) triggers, sell at cal3 open 6.5
    arr = _arr(
        6,
        open=[10, 10, 9, 6.5, 6.6, 6.7],
        close=[10, 10, 7, 6.4, 6.5, 6.6],
        adj_open=[10, 10, 9, 6.5, 6.6, 6.7],
        adj_high=[10.1, 10.1, 9.1, 6.6, 6.7, 6.8],
        adj_low=[9.9, 9.9, 6.9, 6.3, 6.4, 6.5],
        adj_close=[10, 10, 7, 6.4, 6.5, 6.6],
    )
    ind = _ind(6, atr20=np.full(6, 1.0))
    branch = BRANCH_BY_ID["STOP_2ATR"]
    res = simulate_exit_trade(arr, 0, 4, branch, fee, 10_000.0, cal, indicators=ind)
    assert res["status"] == "EXECUTED"
    assert res["exit_reason"] == "EXIT_STOP"
    assert res["exit_cal"] == 3
    assert res["entry_date"] == pd.Timestamp(cal[1]).date().isoformat()
    assert res["exit_date"] == pd.Timestamp(cal[3]).date().isoformat()
    assert np.isclose(res["exit_close_raw"], 6.5)
    assert res["exit_price_side"] == "open"
    # net identity
    pnl_check = res["shares"] * 6.5 - res["sell_fee"] - res["notional"] - res["buy_fee"]
    assert np.isclose(res["pnl"], pnl_check)


def test_stop_not_triggered_falls_back_to_fixed():
    cal = _cal(6)
    fee = FeeModel()
    arr = _arr(
        6,
        open=[10] * 6,
        close=[10, 10, 9.3, 9.3, 9.3, 9.3],
        adj_open=[10] * 6,
        adj_close=[10, 10, 9.3, 9.3, 9.3, 9.3],
        adj_high=[10.1, 10.1, 9.4, 9.4, 9.4, 9.4],
        adj_low=[9.9, 9.9, 9.2, 9.2, 9.2, 9.2],
    )
    ind = _ind(6, atr20=np.full(6, 0.4))  # stop level 9.2; close 9.3 does not trigger
    branch = BRANCH_BY_ID["STOP_2ATR"]
    res = simulate_exit_trade(arr, 0, 2, branch, fee, 10_000.0, cal, indicators=ind)
    ref = simulate_trade("", 0, 2, arr, fee, 10_000.0, cal)
    assert res["exit_reason"] == ref["exit_reason"] == "EXIT_FIXED"
    assert np.isclose(res["net"], ref["net"])
    assert check_trigger(branch, close_adj=9.0, entry_adj=10.0, running_max=10.0, atr20_signal=0.4, ma60_at=np.nan, weekly_rsi_at=np.nan, is_week_last=False) == "EXIT_STOP"
    assert check_trigger(branch, close_adj=9.3, entry_adj=10.0, running_max=10.0, atr20_signal=0.4, ma60_at=np.nan, weekly_rsi_at=np.nan, is_week_last=False) is None


def test_conditional_exit_deferred_on_limit_down_open_and_suspension():
    cal = _cal(7)
    fee = FeeModel()
    arr = _arr(
        7,
        open=[10, 10, 9, 6.0, 6.0, 6.2, 6.3],
        close=[10, 10, 7, 5.9, 6.0, 6.1, 6.2],
        adj_open=[10, 10, 9, 6.0, 6.0, 6.2, 6.3],
        adj_close=[10, 10, 7, 5.9, 6.0, 6.1, 6.2],
        adj_high=[10.1, 10.1, 9.1, 6.1, 6.1, 6.3, 6.4],
        adj_low=[9.9, 9.9, 6.9, 5.8, 5.9, 6.0, 6.1],
    )
    ind = _ind(7, atr20=np.full(7, 1.0), limit_down_open=[False, False, False, True, False, False, False])
    res = simulate_exit_trade(arr, 0, 5, BRANCH_BY_ID["STOP_2ATR"], fee, 10_000.0, cal, indicators=ind)
    assert res["exit_reason"] == "EXIT_STOP"
    assert res["exit_cal"] == 4  # cal3 blocked by limit-down open
    assert res["limit_down_defer_days"] == 1
    assert res["exit_deferred_days"] == 1
    assert np.isclose(res["exit_close_raw"], 6.0)  # open at cal4

    # suspension: no bar at next day (cal3 missing) -> first executable bar cal4
    arr2 = _arr(
        7,
        cal_idx=np.array([0, 1, 2, 4, 5, 6, 6]),
        open=[10, 10, 9, 6.0, 6.2, 6.3, 6.3],
        close=[10, 10, 7, 5.9, 6.0, 6.1, 6.1],
        adj_open=[10, 10, 9, 6.0, 6.2, 6.3, 6.3],
        adj_close=[10, 10, 7, 5.9, 6.0, 6.1, 6.1],
        adj_high=[10.1, 10.1, 9.1, 6.1, 6.3, 6.4, 6.4],
        adj_low=[9.9, 9.9, 6.9, 5.8, 5.9, 6.0, 6.0],
    )
    res2 = simulate_exit_trade(arr2, 0, 5, BRANCH_BY_ID["STOP_2ATR"], fee, 10_000.0, cal, indicators=_ind(7, atr20=np.full(7, 1.0)))
    assert res2["exit_reason"] == "EXIT_STOP"
    assert res2["exit_cal"] == 4
    assert res2["exit_deferred_days"] == 1
    assert res2["limit_down_defer_days"] == 0
    assert np.isclose(res2["exit_close_raw"], 6.0)


def test_tp_ma60_trail_resignal_triggers():
    cal = _cal(7)
    fee = FeeModel()
    base_arr = _arr(7, open=[10, 10, 10, 10.5, 10.5, 10.5, 10.5], close=[10, 10, 10, 11, 10.5, 10.5, 10.5],
                    adj_open=[10, 10, 10, 10.5, 10.5, 10.5, 10.5], adj_close=[10, 10, 10, 11, 10.5, 10.5, 10.5],
                    adj_high=[10.1, 10.1, 10.1, 11.1, 10.6, 10.6, 10.6], adj_low=[9.9, 9.9, 9.9, 10.4, 10.4, 10.4, 10.4])
    # TP +10%: close 11 at cal3 triggers, next open cal4 = 10.5
    res_tp = simulate_exit_trade(base_arr, 0, 5, BRANCH_BY_ID["TP_10"], fee, 10_000.0, cal, indicators=_ind(7))
    assert res_tp["exit_reason"] == "EXIT_TP" and res_tp["exit_cal"] == 4 and np.isclose(res_tp["exit_close_raw"], 10.5)
    # MA60: ma60=10.5 -> entry-day close 10 is below -> triggers at cal1, next open cal2
    res_ma = simulate_exit_trade(base_arr, 0, 5, BRANCH_BY_ID["MA60"], fee, 10_000.0, cal, indicators=_ind(7, ma60=np.full(7, 10.5)))
    assert res_ma["exit_reason"] == "EXIT_MA60" and res_ma["exit_cal"] == 2
    # TRAIL 8%: running max 11 at cal3; cal4 close 10.5 <= 11*0.92=10.12? no; use 10.0 in separate arr
    arr_t = _arr(7, open=[10, 10, 10, 10, 10, 9.5, 9.5], close=[10, 10, 11, 11.5, 10.5, 9.4, 9.3],
                 adj_open=[10, 10, 10, 10, 10, 9.5, 9.5], adj_close=[10, 10, 11, 11.5, 10.5, 9.4, 9.3],
                 adj_high=[10.1, 10.1, 11.1, 11.6, 10.6, 9.5, 9.4], adj_low=[9.9, 9.9, 10.9, 11.4, 10.4, 9.3, 9.2])
    res_tr = simulate_exit_trade(arr_t, 0, 6, BRANCH_BY_ID["TRAIL_8"], fee, 10_000.0, cal, indicators=_ind(7))
    # max 11.5 at cal3; cal4 close 10.5 > 10.58? 10.5 <= 10.58 -> trigger cal4, exit cal5 open 9.5
    assert res_tr["exit_reason"] == "EXIT_TRAIL" and res_tr["exit_cal"] == 5 and np.isclose(res_tr["exit_close_raw"], 9.5)
    # RESIGNAL: weekly RSI > 50 on a week-last bar (cal3 Wed? use mask at index3) -> exit cal4 open
    ind_r = _ind(7, weekly_rsi=np.array([20, 20, 20, 55, 55, 55, 55], dtype=float), week_last=np.array([False, False, False, True, False, False, False]))
    res_rs = simulate_exit_trade(base_arr, 0, 5, BRANCH_BY_ID["RESIGNAL_RSI50"], fee, 10_000.0, cal, indicators=ind_r)
    assert res_rs["exit_reason"] == "EXIT_RESIGNAL" and res_rs["exit_cal"] == 4


def test_conditional_trigger_at_target_close_precedes_fixed():
    cal = _cal(6)
    fee = FeeModel()
    # h=2: entry cal1, target cal2 close hits TP -> conditional exit at cal3 open (not fixed cal2 close)
    arr = _arr(6, open=[10, 10, 10, 12, 12, 12], close=[10, 10, 11.2, 12, 12, 12],
               adj_open=[10, 10, 10, 12, 12, 12], adj_close=[10, 10, 11.2, 12, 12, 12],
               adj_high=[10.1, 10.1, 11.3, 12.1, 12.1, 12.1], adj_low=[9.9, 9.9, 10.0, 11.9, 11.9, 11.9])
    res = simulate_exit_trade(arr, 0, 2, BRANCH_BY_ID["TP_10"], fee, 10_000.0, cal, indicators=_ind(6))
    assert res["exit_reason"] == "EXIT_TP"
    assert res["exit_cal"] == 3
    assert np.isclose(res["exit_close_raw"], 12.0)
    fixed = simulate_exit_trade(arr, 0, 2, BRANCH_BY_ID["FIXED"], fee, 10_000.0, cal, indicators=_ind(6))
    assert fixed["exit_reason"] == "EXIT_FIXED" and fixed["exit_cal"] == 2


def test_indicators_and_week_last_mask():
    dates = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08", "2021-01-11"])
    wl = cal_week_last_mask(dates.to_numpy("datetime64[ns]"))
    assert wl.tolist() == [False, False, False, False, True, True]
    n = 80
    cal = pd.bdate_range("2021-01-04", periods=n).to_numpy("datetime64[ns]")
    px = 10 + np.arange(n) * 0.01
    arr = _arr(
        n,
        cal_idx=np.arange(n),
        open=px,
        close=px,
        adj_open=px,
        adj_close=px,
        adj_high=px + 0.1,
        adj_low=px - 0.1,
    )
    ind = prepare_exit_indicators(arr, cal, cal_week_last_mask(cal))
    assert np.isfinite(ind["atr20"][20]) and not np.isfinite(ind["atr20"][18])
    assert np.isfinite(ind["ma60"][59]) and not np.isfinite(ind["ma60"][58])
    assert np.isfinite(ind["weekly_rsi"][ind["week_last"]]).any()
    # limit-down open detection (non-ST 10%); ex-div excluded
    arr2 = _arr(4, cal_idx=np.arange(4), open=[10, 10, 8.9, 10], close=[10, 10, 9.0, 10], adj_open=[10, 10, 8.9, 10], adj_close=[10, 10, 9.0, 10], adj_high=[10, 10, 9.1, 10], adj_low=[9.9, 9.9, 8.8, 10], ex_div=[False, False, True, False])
    ind2 = prepare_exit_indicators(arr2, cal[:4], cal_week_last_mask(cal[:4]))
    assert not bool(ind2["limit_down_open"][2])  # ex-div day excluded
    arr3 = _arr(4, cal_idx=np.arange(4), open=[10, 10, 8.9, 10], close=[10, 10, 9.1, 10], adj_open=[10, 10, 8.9, 10], adj_close=[10, 10, 9.1, 10], adj_high=[10, 10, 9.2, 10], adj_low=[9.9, 9.9, 8.8, 10], ex_div=[False, False, False, False])
    ind3 = prepare_exit_indicators(arr3, cal[:4], cal_week_last_mask(cal[:4]))
    assert bool(ind3["limit_down_open"][2]) is True  # open 8.9 <= 10*0.9 -> limit-down open
    assert bool(ind3["limit_down_open"][3]) is False
