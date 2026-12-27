import numpy as np
import pandas as pd
import pytest

from aql.signals.module_a import (
    ModuleAParams,
    c1_distribution,
    compute_breadth,
    forward_return,
    h3_triggers,
    prepare,
    select_candidates,
)


def _synthetic_panel(n_stocks: int = 30, n_days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    frames = []
    for i in range(n_stocks):
        base = np.linspace(100.0, 80.0, n_days)
        base[-1] += 1.0  # small bounce on last day
        close = base + i * 0.01
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{600000 + i}",
                    "open": close - 0.1,
                    "high": close + 0.2,
                    "low": close - 0.2,
                    "close": close,
                    "adj_open": close - 0.1,
                    "adj_high": close + 0.2,
                    "adj_low": close - 0.2,
                    "adj_close": close,
                    "volume": 1e6,
                    "amount": 3e7 + i * 1e5,
                    "float_shares": 1e7,
                    "float_mcap": 1e7 * close,
                    "ipo_date": pd.Timestamp("2015-01-01"),
                    "is_st": False,
                    "tradestatus": 1,
                    "is_main_board": True,
                    "limit_up_open": False,
                    "one_word_board": False,
                    "limit_down_close": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_c1_distribution():
    d = c1_distribution([0.01, 0.02, 0.03, 0.04], k=2, n_draws=500, seed=42)
    assert d["n_pool"] == 4
    assert d["p05"] <= d["p50"] <= d["p95"]
    assert np.isfinite(d["mean"])


def test_h3_triggers():
    row = pd.Series(
        {
            "n_h2": 25,
            "candidate_ratio": 0.01,
            "oversold_ratio": 0.15,
            "reversal_ratio": 0.5,
        }
    )
    assert all(h3_triggers(row).values())
    low = pd.Series(
        {
            "n_h2": 2,
            "candidate_ratio": 0.001,
            "oversold_ratio": 0.02,
            "reversal_ratio": 0.1,
        }
    )
    assert not any(h3_triggers(low).values())


def test_prepare_and_breadth():
    panel = _synthetic_panel()
    prep = prepare(panel)
    b = compute_breadth(prep)
    assert len(b) > 0
    assert b["n_eligible"].iloc[-1] == 30
    assert (b["oversold_ratio"].dropna() >= 0).all()
    assert (b["oversold_ratio"].dropna() <= 1).all()
    assert "h2" in prep.columns and "weekly_rsi" in prep.columns


def test_select_candidates_and_h3_l():
    panel = _synthetic_panel(n_stocks=10, n_days=260)
    prep = prepare(panel)
    d = prep["date"].max()
    cand = select_candidates(prep, d, "H3-A")
    assert len(cand) <= 10
    liq = select_candidates(prep, d, "H3-L")
    assert len(liq) <= len(cand)
    if len(cand) > 1:
        assert float(liq["adv20"].min()) >= float(cand["adv20"].min())


def test_forward_return_and_limit_up():
    dates = pd.bdate_range("2024-01-01", periods=3)
    base = {
        "date": dates,
        "adj_open": [10.0, 10.0, 11.0],
        "adj_close": [10.0, 10.0, 11.0],
        "open": [10.0, 10.0, 11.0],
        "close": [10.0, 10.0, 11.0],
        "limit_up_open": [False, False, False],
        "one_word_board": [False, False, False],
        "limit_down_close": [False, False, False],
    }
    df = pd.DataFrame(base)
    r = forward_return(df, dates[0], h=2)
    assert r["status"] == "EXECUTED"
    assert r["gross"] == pytest.approx(0.10)
    assert r["net"] < r["gross"]

    df.loc[1, "limit_up_open"] = True
    assert forward_return(df, dates[0], h=2)["status"] == "LIMIT_UP_OPEN"
