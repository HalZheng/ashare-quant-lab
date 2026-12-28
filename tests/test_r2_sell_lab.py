from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aql.analysis import r2_dynamic_exit_decision as DEC
from aql.analysis import r2_sell_lab as LAB
from aql.fees import FeeModel


def _make_mats(n: int = 1, L: int = 10):
    mats: dict[str, np.ndarray] = {
        "has_bar": np.ones((n, L), dtype=bool),
        "limit_down_open": np.zeros((n, L), dtype=bool),
        "limit_down_close": np.zeros((n, L), dtype=bool),
        "week_last": np.zeros((n, L), dtype=bool),
        "open_raw": np.tile(np.arange(10.0, 10.0 + L), (n, 1)),
        "close_raw": np.tile(np.arange(10.5, 10.5 + L), (n, 1)),
    }
    cal = pd.date_range("2020-01-06", periods=40, freq="B").to_numpy().astype("datetime64[ns]")
    meta = {
        "entry_cal": np.full(n, 5, dtype=int),
        "shares": np.full(n, 1000.0),
        "notional": np.full(n, 10_000.0),
        "buy_fee": np.full(n, 10.0),
        "h_grid": np.arange(1, L + 1, dtype=float),
        "week_id": np.array(["2020-W02"] * n),
        "code": np.array(["000001"] * n),
        "signal_date": np.array(["2020-01-03"] * n),
        "year": np.full(n, 2020),
        "regime": np.array(["ABOVE"] * n),
        "signal_cal": np.full(n, 4, dtype=int),
    }
    return mats, meta, cal


def test_simulate_no_trigger_fixed_exit():
    mats, meta, cal = _make_mats()
    sim = LAB.simulate(mats, meta, None, 3, 5, "daily", False, cal, FeeModel(), {})
    assert sim["fired"].tolist() == [False]
    assert sim["x"].tolist() == [4]  # h_max-1 = k index
    assert sim["exit_reason"].tolist() == ["EXIT_FIXED"]
    assert sim["hd"].tolist() == [5.0]  # holding_days = x+1
    fee = FeeModel()
    sell_fee = fee.cost("SELL", 14_500.0, pd.Timestamp(cal[5 + 4]).date(), "stock").total
    expected_net = (14_500.0 - sell_fee - 10_000.0 - 10.0) / 10_010.0
    assert sim["net"][0] == pytest.approx(expected_net)
    assert sim["E"][0] == pytest.approx(expected_net - 0.10 * 5 / 360)


def test_simulate_rule_trigger_next_open():
    mats, meta, cal = _make_mats()
    trig = np.zeros((1, 10), dtype=bool)
    trig[0, 2] = True  # k=2 -> held day h=3 -> sells at open of bar k=3 -> hd=4
    sim = LAB.simulate(mats, meta, trig, 3, 5, "daily", False, cal, FeeModel(), {})
    assert sim["fired"].tolist() == [True]
    assert sim["trigger_h"].tolist() == [3]
    assert sim["x"].tolist() == [3]
    assert sim["exit_reason"].tolist() == ["EXIT_RULE"]
    assert sim["hd"].tolist() == [4.0]
    assert sim["defer_days"].tolist() == [0]


def test_simulate_trigger_before_hmin_ignored_unless_pre_hmin():
    mats, meta, cal = _make_mats()
    trig = np.zeros((1, 10), dtype=bool)
    trig[0, 0] = True  # k=0 -> h=1
    sim = LAB.simulate(mats, meta, trig, 3, 5, "daily", False, cal, FeeModel(), {})
    assert sim["fired"].tolist() == [False]
    sim2 = LAB.simulate(mats, meta, trig, 3, 5, "daily", True, cal, FeeModel(), {})
    assert sim2["fired"].tolist() == [True]
    assert sim2["x"].tolist() == [1]
    assert sim2["hd"].tolist() == [2.0]


def test_simulate_limit_down_open_defers():
    mats, meta, cal = _make_mats()
    mats["limit_down_open"][0, 1] = True
    trig = np.zeros((1, 10), dtype=bool)
    trig[0, 0] = True
    sim = LAB.simulate(mats, meta, trig, 3, 5, "daily", True, cal, FeeModel(), {})
    assert sim["fired"].tolist() == [True]
    assert sim["x"].tolist() == [2]  # 顺延到下一可卖日
    assert sim["defer_days"].tolist() == [1]
    assert sim["hd"].tolist() == [3.0]


def test_simulate_weekly_cadence_only_week_last():
    mats, meta, cal = _make_mats()
    mats["week_last"][0, 2] = True
    trig = np.zeros((1, 10), dtype=bool)
    trig[0, 1] = True
    trig[0, 2] = True
    sim = LAB.simulate(mats, meta, trig, 3, 5, "weekly", False, cal, FeeModel(), {})
    # k=1 (h=2) 不是周末日 → 忽略；k=2 (h=3) 是周末日 → 触发，次日开盘卖，hd=4
    assert sim["fired"].tolist() == [True]
    assert sim["trigger_h"].tolist() == [3]
    assert sim["hd"].tolist() == [4.0]


def test_timeout_exit_defer_on_limit_down_close():
    mats, meta, cal = _make_mats()
    mats["limit_down_close"][0, 4] = True
    x, reason = LAB.timeout_exit(mats, 5)
    assert x.tolist() == [5]
    assert reason.tolist() == ["EXIT_DEFERRED"]


def test_cluster_boot_constant():
    v = np.array([0.02] * 10)
    c = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    b = LAB.cluster_boot(v, c, n_boot=500, seed=1)
    assert b["mean"] == pytest.approx(0.02)
    assert b["ci95"][0] == pytest.approx(0.02)
    assert b["p_gt0"] == pytest.approx(1.0)
    assert b["n_clusters"] == 5


def test_nonoverlap_windows():
    assert LAB.nonoverlap_windows(np.array([0, 10, 20, 61, 62, 130]), 60) == 3


def test_round_level_tiers():
    assert LAB._round_level(4.3) == 5.0
    assert LAB._round_level(13.1) == 15.0
    assert LAB._round_level(59.0) == 60.0
    assert np.isnan(LAB._round_level(float("nan")))


def test_classify_factor_labels():
    base = {
        "delta": {"mean": 0.02, "ci95": [0.005, 0.04], "ci90": [0.008, 0.03], "p_gt0": 0.97},
        "regime": {"both_positive": True, "same_sign": True},
        "wide_replication": {"delta": {"mean": 0.01}},
        "n_fired": 10,
    }
    label, _ = LAB.classify_factor(base)
    assert label == "STRICT"
    no_repl = json.loads(json.dumps(base))
    no_repl["wide_replication"]["delta"]["mean"] = -0.01
    label2, _ = LAB.classify_factor(no_repl)
    assert label2 == "MAIN_ONLY_NO_REPL"
    weak = json.loads(json.dumps(base))
    weak["delta"] = {"mean": 0.02, "ci95": [-0.001, 0.04], "ci90": [-0.002, 0.03], "p_gt0": 0.85}
    weak["regime"]["both_positive"] = False
    label3, _ = LAB.classify_factor(weak)
    assert label3 == "WEAK"
    contra = json.loads(json.dumps(base))
    contra["delta"] = {"mean": -0.03, "ci95": [-0.05, -0.01], "ci90": [-0.05, -0.01], "p_gt0": 0.01}
    label4, _ = LAB.classify_factor(contra)
    assert label4 == "CONTRADICT"


def test_build_decision_outputs(tmp_path):
    lab_report = "reports/r2_sell_lab_v1/r2_sell_lab_report.json"
    dec = DEC.build_decision(lab_report, tmp_path / "r2_dynamic_exit_v1", tmp_path / "SPEC-prereg-draft.md")
    assert dec["decision"]["first_version_combination"] == []
    assert dec["research_parameters"]["h_min"] == 20
    assert dec["research_parameters"]["h_max"] == 75
    assert dec["research_parameters"]["cadence"] == "daily"
    memo = (tmp_path / "r2_dynamic_exit_v1" / "r2_dynamic_exit_decision.md").read_text(encoding="utf-8")
    assert "第一版动态卖出组合 = 空" in memo
    draft = (tmp_path / "SPEC-prereg-draft.md").read_text(encoding="utf-8")
    assert "DRAFT" in draft and "未封存" in draft
    assert (tmp_path / "r2_dynamic_exit_v1" / "prereg_config_v1_draft.json").exists()
    assert (tmp_path / "r2_dynamic_exit_v1" / "r2_dynamic_exit_manifest.json").exists()
