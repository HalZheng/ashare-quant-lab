from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from aql.analysis import satellite_scorecard as S


def _events_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variant": ["H3-A"] * 4,
            "h": [60] * 4,
            "net": [0.10, -0.05, 0.20, 0.03],
            "E_main": [0.05, -0.02, 0.10, 0.01],
            "week_id": ["2010-W22", "2010-W22", "2011-W10", "2011-W10"],
            "holding_days": [60, 60, 61, 60],
            "signal_date": ["2010-05-28", "2010-05-28", "2011-03-11", "2011-03-11"],
        }
    )


def test_per_trade_stats_basic():
    df = _events_frame()
    st = S.per_trade_stats(df, n_boot=200, seed=42)
    assert st["n_events"] == 4
    assert st["n_clusters"] == 2
    assert st["win_H"] == pytest.approx(0.75)
    assert st["win_excess"] == pytest.approx(0.75)
    assert st["mean_net"] == pytest.approx(0.07)
    assert st["mean_excess"] == pytest.approx(0.035)
    assert st["payoff"] == pytest.approx(0.33 / 3 / 0.05)
    assert st["profit_factor"] == pytest.approx(0.33 / 0.05)
    assert st["cvar5"] == pytest.approx(-0.05)
    assert st["mean_holding_days"] == pytest.approx(60.25)
    assert st["span_years"] == 2
    assert st["trigger_weeks_per_year"] == pytest.approx(1.0)
    assert st["trades_per_year"] == pytest.approx(2.0)
    # CIs must bracket the point estimate
    assert st["win_H_ci"][0] <= st["win_H"] <= st["win_H_ci"][1]
    assert st["mean_net_ci"][0] <= st["mean_net"] <= st["mean_net_ci"][1]


def test_judge_per_trade_lines():
    stats = {
        "win_H": 0.647,
        "win_excess": 0.612,
        "payoff": 2.26,
        "profit_factor": 4.15,
        "mean_net": 0.130,
        "n_clusters": 35,
        "trigger_weeks_per_year": 2.06,
        "mean_holding_days": 60.0,
    }
    v = S.judge_per_trade(stats)
    assert v["n_items"] == 8
    assert v["pass_all"] is True
    assert v["failed"] == []
    assert v["not_satisfied"] == ["n_clusters"]
    assert v["n_sat"] == 7

    weak = dict(stats, win_H=0.52, mean_net=0.03, n_clusters=20)
    v2 = S.judge_per_trade(weak)
    assert v2["pass_all"] is False
    assert set(v2["failed"]) == {"win_H", "mean_net", "n_clusters"}


def test_satellite_trade_stats():
    tr = pd.DataFrame(
        {
            "entry_amount": [10000.0, 10000.0, 10000.0, 10000.0],
            "buy_fee": [5.0, 5.0, 5.0, 5.0],
            "pnl": [1000.0, -500.0, 2000.0, 100.0],
            "dividends_net": [0.0, 10.0, 0.0, 0.0],
        }
    )
    st = S.satellite_trade_stats(tr)
    assert st["n_trades"] == 4
    assert st["win_H"] == pytest.approx(0.75)
    assert st["mean_net"] == pytest.approx(np.mean([1000 / 10005, -500 / 10005, 2000 / 10005, 100 / 10005]))
    assert st["dividends_net_total"] == pytest.approx(10.0)
    assert st["max_loss"] == pytest.approx(-500 / 10005)


def test_recompute_nav_metrics_and_judge():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    nav = pd.DataFrame({"date": dates, "nav_account": [100.0, 110.0, 105.0, 120.0, 130.0], "u_row": [0.1, 0.2, 0.3, 0.2, 0.2]})
    m = S.recompute_nav_metrics(nav)
    assert m["n_days"] == 4
    assert m["mdd_nav"] == pytest.approx(105.0 / 110.0 - 1.0)
    assert m["u"] == pytest.approx(0.2)
    expected_cagr = (130.0 / 100.0) ** (242 / 4) - 1.0
    assert m["cagr_nav"] == pytest.approx(expected_cagr)

    v = S.judge_satellite({"mdd_nav": -0.097, "cagr_nav": 0.0765})
    assert v["pass_all"] is False
    assert v["failed"] == ["annual_vs_main10"]
    assert v["not_satisfied"] == ["annual_vs_main10"]
    v2 = S.judge_satellite({"mdd_nav": -0.16, "cagr_nav": 0.11})
    assert v2["pass_all"] is False
    assert v2["failed"] == ["mdd_nav"]
    v3 = S.judge_satellite({"mdd_nav": -0.09, "cagr_nav": 0.16})
    assert v3["pass_all"] is True
    assert v3["sat_all"] is True


def test_build_scorecard_on_frozen_artifacts(tmp_path):
    rep = S.build_scorecard(out_dir=tmp_path, n_boot=200)
    assert (tmp_path / "scorecard.json").exists()
    assert (tmp_path / "scorecard.md").exists()
    js = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert js["meta"]["spec"].startswith("SPEC-v1.5")

    row = next(r for r in rep["per_trade_scorecard"] if r["variant"] == "H3-MR-L" and r["h"] == 60)
    st = row["stats"]
    assert st["n_events"] == 85
    assert st["n_clusters"] == 35
    assert st["win_H"] == pytest.approx(0.6470588235294118)
    assert st["win_excess"] == pytest.approx(0.611764705882353)
    assert st["mean_net"] == pytest.approx(0.1303305389583689)
    assert st["payoff"] == pytest.approx(2.26, abs=0.02)
    assert st["profit_factor"] == pytest.approx(4.15, abs=0.05)
    assert row["verdict"]["pass_all"] is True
    assert row["verdict"]["failed"] == []

    sat = next(r for r in rep["satellite_scorecard"] if r["variant"] == "H3-MR-L" and r["h"] == 60 and abs(r["P"] - 30000.0) < 1e-6)
    assert sat["n_trades"] == 64
    assert sat["nav"]["cagr_nav"] == pytest.approx(0.07649712344290793)
    assert sat["nav"]["cagr_excess"] == pytest.approx(0.05059318145671776)
    assert sat["nav"]["mdd_nav"] == pytest.approx(-0.09701032569276624)
    assert sat["recompute_max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert sat["verdict"]["pass_all"] is False
    assert sat["verdict"]["failed"] == ["annual_vs_main10"]

    assert "H3-MR-L" in rep["summary"]["per_trade_H60_pass_all"]
    assert rep["summary"]["satellite_H60_P30000_pass_all"] == []
    bg = rep["summary"]["satellite_H60_best_gap"]
    assert bg["variant"] == "H3-MR-L" and bg["P"] == pytest.approx(50000.0)
    assert bg["gap_to_main10"] == pytest.approx(0.0879 - 0.10, abs=0.001)
    assert rep["summary"]["satellite_recompute_max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert rep["reference_clue"]["variant"] == "H3-MR-L"
    assert len(rep["reference_clue"]["per_year"]) >= 8
    md = (tmp_path / "scorecard.md").read_text(encoding="utf-8")
    assert "卫星仓成绩单" in md and "H3-MR-L" in md
