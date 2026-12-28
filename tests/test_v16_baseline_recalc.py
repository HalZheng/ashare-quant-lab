from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aql.analysis import v16_baseline_recalc as V


def test_reconstruct_flows_and_replay_exact():
    # 构造：已知现金流 + 已知旧利率 → 旧 NAV；反推的流 + 旧利率应精确复现；新利率应提高 NAV
    n = 200
    rng = np.random.default_rng(0)
    r_old = np.full(n, 0.026 / 242.0)
    flows = np.zeros(n)
    flows[10] = -50_000.0
    flows[80] = 55_000.0
    invested = np.zeros(n)
    invested[11:80] = 50_000.0
    nav_old = V.run_nav_with_rate(flows, invested, r_old)
    rec_flows = V.reconstruct_flows(nav_old, invested, r_old)
    assert np.max(np.abs(rec_flows - flows)) < 1e-6
    nav_rebuilt = V.run_nav_with_rate(rec_flows, invested, r_old)
    assert np.max(np.abs(nav_rebuilt - nav_old)) < 1e-8
    nav_new = V.run_nav_with_rate(rec_flows, invested, 0.10 / 242.0)
    assert nav_new[-1] > nav_old[-1]  # 闲置利息更高 → 期末更高


def test_add_hurdle_columns_and_summary():
    trades = pd.DataFrame({
        "code": ["000001", "000002"],
        "signal_date": ["2010-06-04", "2010-07-02"],
        "entry_date": ["2010-06-07", "2010-07-05"],
        "exit_date": ["2010-09-01", "2010-09-29"],
        "entry_amount": [10_000.0, 10_000.0],
        "buy_fee": [10.0, 10.0],
        "sell_fee": [20.0, 20.0],
        "pnl": [1_100.0, -500.0],
        "holding_days": [60, 45],
        "exit_reason": ["EXIT_FIXED", "EXIT_FIXED"],
        "dividends_net": [0.0, 0.0],
    })
    events = pd.DataFrame({
        "variant": ["H3-MR-L", "H3-MR-L"],
        "h": [60, 60],
        "code": ["000001", "000002"],
        "signal_date": ["2010-06-04", "2010-07-02"],
        "week_id": ["2010-W22", "2010-W26"],
    })
    tr = V.add_hurdle_columns(trades, events, "H3-MR-L", 60)
    assert tr["net_return"].iloc[0] == pytest.approx(1100.0 / 10_010.0)
    assert tr["hurdle"].iloc[0] == pytest.approx(0.10 * 60 / 360)
    assert tr["hurdle"].iloc[1] == pytest.approx(0.10 * 45 / 360)
    assert tr["E_hurdle"].iloc[0] == pytest.approx(1100.0 / 10_010.0 - 0.10 * 60 / 360)
    assert tr["week_id"].tolist() == ["2010-W22", "2010-W26"]
    st = V.summarize_cell_trades(tr, n_clusters_signal=2, span_years=2)
    assert st["n_trades"] == 2
    assert st["win_hurdle"] == pytest.approx(0.5)
    assert st["trades_per_year"] == pytest.approx(1.0)
    assert st["clusters_per_year"] == pytest.approx(1.0)
    assert st["n_clusters"] == 2


def test_judge_v16_lines():
    good = {
        "cagr_nav": 0.13, "mean_E_hurdle": 0.10, "win_hurdle": 0.65, "mdd_nav": -0.08,
        "trades_per_year": 5.0, "n_clusters_signal": 35, "payoff": 2.5, "profit_factor": 4.0,
    }
    v = V.judge_v16(good)
    assert v["n_items"] == 8
    assert v["pass_all"] is True
    bad = dict(good, cagr_nav=0.09, mdd_nav=-0.20, win_hurdle=0.50, n_clusters_signal=20)
    v2 = V.judge_v16(bad)
    assert v2["pass_all"] is False
    assert set(v2["failed"]) == {"cagr_nav", "mdd_nav", "win_hurdle", "n_clusters"}


def test_build_report_frozen_baseline(tmp_path):
    rep = V.build_report(out_dir=tmp_path)
    # 四档 P 全部通过 8 项底线
    for P in (10_000, 20_000, 30_000, 50_000):
        cell = rep["baseline_H3MR_L_H60"][f"H3-MR-L_H60_P{P}"]
        assert cell["verdict"]["pass_all"] is True
        assert cell["n_clusters_signal"] == 35
    # 资金流反推是精确置换
    assert rep["meta"]["max_recon_abs_diff"] < 1e-6
    # 与 SPEC §4.2 发布值对账差 ≤ 0.15pp
    for row in rep["reconciliation_vs_spec_v16_table"]:
        assert abs(row["diff_cagr_pp"]) < 0.15
        assert abs(row["diff_mdd_pp"]) < 0.15
        assert abs(row["diff_win_hurdle_pp"]) < 0.2
    # 输出文件与清单存在
    assert (tmp_path / "v16_baseline_recalc.json").exists()
    assert (tmp_path / "v16_baseline_recalc.md").exists()
    assert (tmp_path / "v16_baseline_manifest.json").exists()
    assert (tmp_path / "v16_trades_hurdle.parquet").exists()
    manifest = json.loads((tmp_path / "v16_baseline_manifest.json").read_text(encoding="utf-8"))
    assert "v16_baseline_recalc.json" in manifest["files"]
