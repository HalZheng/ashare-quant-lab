from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from aql.analysis.module_a_eval import (
    EvalParams,
    build_code_arrays,
    prepare_daily,
    simulate_trade,
    stock_forward_net,
)
from aql.data.special_treatment import _st_from_name, apply_delist_overlay
from aql.fees import FeeModel


def _cal(n=7):
    return pd.bdate_range("2021-01-04", periods=n).to_numpy("datetime64[ns]")


def _arr(n=6, **over):
    base = {
        "cal_idx": np.arange(n, dtype=np.int64),
        "open": np.full(n, 10.0),
        "close": np.linspace(10.0, 11.0, n),
        "adj_open": np.full(n, 10.0),
        "adj_low": np.full(n, 9.8),
        "adj_close": np.linspace(10.0, 11.0, n),
        "is_st": np.zeros(n, dtype=bool),
        "flags_ok": np.ones(n, dtype=bool),
        "tradestatus": np.ones(n, dtype=np.int8),
        "limit_up_open": np.zeros(n, dtype=bool),
        "one_word_board": np.zeros(n, dtype=bool),
        "limit_down_close": np.zeros(n, dtype=bool),
        "delist_period": np.zeros(n, dtype=bool),
    }
    base.update({k: np.asarray(v) for k, v in over.items()})
    return base


def test_st_from_name_patterns():
    assert _st_from_name("*ST国农") is True
    assert _st_from_name("ST国农") is True
    assert _st_from_name("G*ST国农") is True
    assert _st_from_name("S*ST前锋") is True
    assert _st_from_name("国华退") is False
    assert _st_from_name("退市昆机") is False
    assert _st_from_name("贵州茅台") is False


def test_apply_delist_overlay_flags_exact_window():
    dates = pd.bdate_range("2021-01-04", periods=10)
    panel = pd.concat(
        [pd.DataFrame({"code": c, "date": dates, "close": 1.0}) for c in ["000001", "600001"]],
        ignore_index=True,
    )
    iv = pd.DataFrame(
        [
            {"code": "000001", "start_date": pd.Timestamp(dates[3]), "end_date": pd.Timestamp(dates[5])},
            {"code": "600001", "start_date": pd.Timestamp(dates[8]), "end_date": pd.Timestamp(dates[9])},
        ]
    )
    out, stats = apply_delist_overlay(panel, iv)
    assert stats["n_codes_hit"] == 2
    assert stats["rows_flagged"] == 5
    m = out[(out["code"] == "000001")]["delist_period"].to_numpy()
    assert m.tolist() == [False, False, False, True, True, True, False, False, False, False]
    m2 = out[(out["code"] == "600001")]["delist_period"].to_numpy()
    assert m2.tolist() == [False] * 8 + [True, True]


def test_delist_period_blocks_entry_and_nets():
    cal = _cal(7)
    fee = FeeModel()
    arr = _arr(7, delist_period=[False, True, False, False, False, False, False])
    res = simulate_trade("000001", 0, 2, arr, fee, 10_000.0, cal)
    assert res["status"] == "DELIST_PERIOD_ENTRY"
    net = stock_forward_net(arr, 2, fee, 10_000.0, cal)
    assert np.isnan(net[0])
    # other signal days still tradable if entry not in delist period
    arr2 = _arr(7, delist_period=[False, False, True, False, False, False, False])
    res2 = simulate_trade("000001", 0, 2, arr2, fee, 10_000.0, cal)
    assert res2["status"] == "EXECUTED"
    assert res2["delist_period_during_hold"] is True
    arr3 = _arr(7, delist_period=[False] * 7)
    res3 = simulate_trade("000001", 0, 2, arr3, fee, 10_000.0, cal)
    assert res3["status"] == "EXECUTED" and res3["delist_period_during_hold"] is False


def test_prepare_daily_excludes_delist_period_from_eligibility():
    n_days = 150
    dates = pd.bdate_range("2020-01-06", periods=n_days)
    frames = []
    for j, code in enumerate(["000001", "000002"]):
        px = 10.0 + np.arange(n_days) * 0.01 + j
        frames.append(
            pd.DataFrame(
                {
                    "code": code,
                    "date": dates,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "adj_open": px,
                    "adj_high": px * 1.01,
                    "adj_low": px * 0.99,
                    "adj_close": px,
                    "volume": 1e6,
                    "amount": 1e7,
                    "float_shares": 1e8,
                    "float_mcap": 1e8 * px,
                    "ipo_date": pd.Timestamp("2015-01-01"),
                    "is_st": False,
                    "flags_ok": True,
                    "tradestatus": 1,
                    "limit_up_open": False,
                    "one_word_board": False,
                    "limit_down_close": False,
                    "delist_period": False,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    panel.loc[(panel["code"] == "000002") & (panel["date"] >= dates[-15]), "delist_period"] = True
    p = EvalParams(rsi_w=3, rsi_d=2, min_weekly_bars=5, min_daily_bars=3, min_listed_days=0, cap_threshold=1e12)
    daily, wp, cal, wk_last, _ = prepare_daily(panel.sort_values(["code", "date"]).reset_index(drop=True), p, assume_sorted=True)
    # eligible_base was dropped from wp after masks; check flags through funnel and daily arrays
    assert wp.attrs["funnel"]["excluded_delist_period"] > 0
    bc = build_code_arrays(daily)
    assert bc["000002"]["delist_period"][-1] is np.True_ or bool(bc["000002"]["delist_period"][-1])
    assert not bool(bc["000001"]["delist_period"][-1])
    # both codes should still have eligible weeks before the delist window; code 000002 weekly h2/oversold rows excluded during window
    # check the weekly wp row for the last week is not eligible by reconstructing masks from returned wp via eligibility on the eligible flag stored? wp drops eligible? check columns
    # eligible_base is dropped; verify via funnel + daily delist flag and lack of weekly bars flagged as oversold within window using stored weekly mask if present
    if "eligible_base" in wp.columns:
        last_rows = wp[wp["date"] >= dates[-15]]
        assert not last_rows[last_rows["code"] == "000002"]["eligible_base"].any()
        assert last_rows[last_rows["code"] == "000001"]["eligible_base"].any()
