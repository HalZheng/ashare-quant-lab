import numpy as np
import pandas as pd

from aql.analysis.power import build_events, rsi_wilder, weekly_close


def test_rsi_direction():
    up = pd.Series(np.linspace(100, 200, 80))
    down = pd.Series(np.linspace(200, 100, 80))
    assert rsi_wilder(up).iloc[-1] > 90
    assert rsi_wilder(down).iloc[-1] < 10


def test_weekly_close_takes_last_trading_day():
    dates = pd.bdate_range("2024-01-01", periods=10)  # Mon 2024-01-01 .. Fri 2024-01-12
    df = pd.DataFrame({"date": dates.date, "close": range(10)})
    w = weekly_close(df)
    assert w["date"].iloc[0].date().isoformat() == "2024-01-05"
    assert w["date"].iloc[1].date().isoformat() == "2024-01-12"


def test_build_events_on_synthetic_dip():
    dates = pd.bdate_range("2020-01-01", periods=420)
    close = np.full(len(dates), 100.0)
    close[300:320] = np.linspace(99.0, 80.0, 20)
    close[320:] = np.linspace(81.0, 100.0, len(dates) - 320)
    df = pd.DataFrame({"date": dates.date, "close": close})
    res = build_events(df, regime_daily=None, rsi_threshold=30, h=20, cooling=20)
    assert res["n_events"] >= 1
    assert res["n_clusters"] == res["n_events"]
    assert np.isfinite(res["mde"])
