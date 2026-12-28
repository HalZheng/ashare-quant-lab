from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aql.analysis import r1_explore as R


def _stock_df() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    return pd.DataFrame(
        {
            "open": [10.0, 10.0, 11.0, 12.0, 12.0, 12.0],
            "close": [10.0, 10.5, 11.2, 11.8, 12.0, 12.0],
            "volume": [100.0] * 6,
            "vol20": [100.0] * 6,
            "up_day": [0, 1, 1, 0, 0, 0],
            "vol_ratio": [1.0, 1.0, 1.5, 1.0, 1.0, 1.0],
        },
        index=dates,
    )


def test_s2_confirm_date_variants():
    df = _stock_df()
    t = df.index[0]
    assert R.s2_confirm_date(df, t, "S2-UP1") == df.index[1]
    assert R.s2_confirm_date(df, t, "S2-POS1") == df.index[1]
    # T+1 up day but volume ratio 1.0 < 1.2 -> not confirmed for volume variants
    assert R.s2_confirm_date(df, t, "S2-UP1-VOL") is None
    assert R.s2_confirm_date(df, t, "S2-UP2") == df.index[1]
    assert R.s2_confirm_date(df, t, "S2-UP2-VOL") == df.index[2]


def test_s2_confirm_date_no_up_day():
    df = _stock_df()
    df.loc[df.index[1], "up_day"] = 0
    df.loc[df.index[1], "close"] = 9.5
    df.loc[df.index[2], "up_day"] = 0
    df.loc[df.index[2], "vol_ratio"] = 2.0
    t = df.index[0]
    assert R.s2_confirm_date(df, t, "S2-UP1") is None
    assert R.s2_confirm_date(df, t, "S2-POS1") is None
    assert R.s2_confirm_date(df, t, "S2-UP2") is None
    assert R.s2_confirm_date(df, t, "S2-UP2-VOL") is None


def test_build_s2_signals():
    df = _stock_df()
    feats = df.reset_index().rename(columns={"index": "date"})
    feats["code"] = "000001"
    feats["date"] = pd.to_datetime(feats["date"]).astype("datetime64[ns]")
    events = pd.DataFrame(
        [
            {
                "code": "000001",
                "signal_date": "2020-01-01",
                "h": 60,
                "week_id": "2020-W01",
                "wp_id": 7,
                "float_mcap": 1.2e9,
                "b_main": 0.01,
            }
        ]
    )
    cal_dates = np.array(df.index, dtype="datetime64[ns]")
    sigs, counts = R.build_s2_signals(events, feats, cal_dates, "S2-UP1")
    assert len(sigs) == 1 and counts["CONFIRMED"] == 1
    assert sigs[0]["cal_idx"] == 1  # confirmation day = T+1 -> entry at T+2 open
    assert sigs[0]["signal_id"].startswith("S2-UP1|H60|2020-01-01|000001")

    sigs2, counts2 = R.build_s2_signals(events, feats, cal_dates, "S2-UP1-VOL")
    assert len(sigs2) == 0 and counts2["NOT_CONFIRMED"] == 1


def test_rescreen_frozen_grid():
    rs = R.rescreen_frozen_grid()
    assert rs["n_cells"] == 140
    assert rs["n_pass_both"] == 0
    assert rs["any_cagr_ge_10pct"] is False
    best = rs["best_mdd_ok"]
    assert best["variant"] == "H3-MR-L" and best["P"] == pytest.approx(50000.0) and best["h"] == 60
    assert best["cagr_nav"] == pytest.approx(0.0878525, abs=1e-4)
    assert best["mdd_nav"] == pytest.approx(-0.13204, abs=1e-4)
    assert len(rs["h3mrl_all_h_p"]) == 20


def test_clean_and_pct_helpers():
    assert R._pct(0.1234) == "12.3%"
    assert R._pct(None) == "—"
    assert R._clean({"a": float("nan"), "b": np.float64(1.5), "c": np.int64(2), "d": [np.nan]}) == {"a": None, "b": 1.5, "c": 2, "d": [None]}
