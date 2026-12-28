from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from aql.analysis import r3_engine as E
from aql.analysis import r3_mechanism as M
from aql.analysis import r3_stats as S
from aql.analysis.r2_sell_lab import cluster_boot
from aql.data.corporate_actions import apply_corporate_actions_to_trade
from aql.fees import FeeModel


# ---------------------------------------------------------------------------
# 合成路径工具
# ---------------------------------------------------------------------------


def _synth_path(L: int = 160, open_px: float = 10.0, close_px: float = 10.0, adj_close: float = 9.0):
    hb = np.ones(L, dtype=bool)
    ldo = np.zeros(L, dtype=bool)
    ldc = np.zeros(L, dtype=bool)
    open_raw = np.full(L, open_px, dtype=float)
    close_raw = np.full(L, close_px, dtype=float)
    adj = np.full(L, adj_close, dtype=float)
    return hb, open_raw, close_raw, adj, ldo, ldc


def _synth_cal(n: int = 200) -> np.ndarray:
    return pd.date_range("2020-01-01", periods=n, freq="B").to_numpy().astype("datetime64[ns]")


def _run_rule(rule, S0=1000, frac_adj=None, **overrides):
    hb, open_raw, close_raw, adj, ldo, ldc = _synth_path()
    if frac_adj is not None:
        adj[:] = frac_adj
    hb = overrides.get("hb", hb)
    ldo = overrides.get("ldo", ldo)
    ldc = overrides.get("ldc", ldc)
    # timeout at h_max=75 -> k=74；x_to 由调用者覆盖时直接传入
    x_to = overrides.get("x_to", 74)
    timeout_reason = overrides.get("timeout_reason", "EXIT_FIXED")
    sellable_row = overrides.get("sellable_row", E._next_true((hb & ~ldo)[None, :])[0])
    cal = _synth_cal()
    fee = FeeModel()
    entry_cal = 60
    p_high60 = overrides.get("p_high60", 10.0)
    shares_s0 = overrides.get("shares_s0", S0)
    entry_open = overrides.get("entry_open_raw", 10.0)
    buy_fee = overrides.get("buy_fee", 5.0)
    return E.simulate_rule_position(
        hb, open_raw, close_raw, adj, ldo, x_to, timeout_reason, sellable_row,
        entry_cal, entry_open, shares_s0, buy_fee, p_high60, rule, None, cal, fee, basis="adj",
    )


# ---------------------------------------------------------------------------
# 分批止盈：整手 / 余数股 / 只卖一次 / 跳过 / 顺延与合并
# ---------------------------------------------------------------------------


def test_partial_lot_and_remainder_assignment():
    # S0=1100, frac=1/3 -> S1=floor(1100/3/100)*100=300, S2=800（余数股归腿2）
    adj = np.full(160, 9.0)
    adj[30:] = 10.0  # k=30 触发（>=0.99*10）
    rule = {"type": "partial", "k": 0.99, "frac": 1.0 / 3.0}
    r = _run_rule(rule, S0=1100, frac_adj=adj)
    assert r["status"] == "OK" and r["triggered"] and r["partial_executed"]
    assert r["trigger_h"] == 31  # k=30 -> h=31
    assert r["partial_exec_cal"] == 31  # 次日开盘（k=31）
    leg1, leg2 = r["legs"]
    assert leg1["init_shares"] == 300
    assert leg2["init_shares"] == 800
    assert leg1["init_shares"] + leg2["init_shares"] == 1100
    assert leg1["exit_at_open"] is True and leg2["exit_at_open"] is False
    assert leg1["exit_k"] == 31 and leg2["exit_k"] == 74
    # 资金加权持有天数 = 300/1100*32 + 800/1100*75
    expected_hd = (300 / 1100) * 32 + (800 / 1100) * 75
    assert r["holding_days_weighted"] == pytest.approx(expected_hd)
    assert r["hurdle"] == pytest.approx(0.10 * expected_hd / 360)


def test_partial_only_once():
    adj = np.full(160, 9.0)
    adj[30:] = 10.0  # 从 k=30 起每天都满足条件
    rule = {"type": "partial", "k": 0.99, "frac": 0.50}
    r = _run_rule(rule, S0=1000, frac_adj=adj)
    assert r["triggered"] and r["partial_executed"]
    assert len(r["legs"]) == 2
    assert r["trigger_h"] == 31
    assert r["partial_exec_cal"] == 31
    assert r["legs"][0]["init_shares"] == 500
    assert r["legs"][1]["init_shares"] == 500


def test_partial_skipped_lot_zero_shares():
    # S0=200, frac=0.25 -> floor(200*0.25/100)*100 = 0 -> PARTIAL_SKIPPED_LOT
    adj = np.full(160, 9.0)
    adj[30:] = 10.0
    rule = {"type": "partial", "k": 0.99, "frac": 0.25}
    r = _run_rule(rule, S0=200, frac_adj=adj, buy_fee=5.0)
    assert r["triggered"] is True
    assert r["partial_skipped_lot"] is True
    assert r["partial_executed"] is False
    assert len(r["legs"]) == 1
    assert r["legs"][0]["init_shares"] == 200
    assert r["exit_reason"] == "EXIT_FIXED"
    # 整笔等价固定持有 75 天
    assert r["holding_days_weighted"] == pytest.approx(75.0)
    # 未部分卖出：费用只含一次卖出
    assert r["fees_total"] == pytest.approx(5.0 + r["legs"][0]["sell_fee"])


def test_partial_defer_on_limit_down_open():
    adj = np.full(160, 9.0)
    adj[30:] = 10.0
    ldo = np.zeros(160, dtype=bool)
    ldo[31] = True  # 触发次日跌停开盘 -> 顺延到 k=32
    rule = {"type": "partial", "k": 0.99, "frac": 0.50}
    r = _run_rule(rule, S0=1000, frac_adj=adj, ldo=ldo)
    assert r["partial_executed"] is True
    assert r["partial_exec_cal"] == 32
    assert r["legs"][0]["exit_k"] == 32
    assert r["legs"][1]["exit_k"] == 74


def test_partial_merged_into_timeout_no_oversell():
    # 触发后一路跌停开盘直到第 75 天（k=74）之后 -> 待卖单来不及成交，到期收盘一次卖光
    adj = np.full(160, 9.0)
    adj[30:] = 10.0
    ldo = np.zeros(160, dtype=bool)
    ldo[31:75] = True  # k=31..74 全部跌停开盘
    rule = {"type": "partial", "k": 0.99, "frac": 0.50}
    r = _run_rule(rule, S0=1000, frac_adj=adj, ldo=ldo)
    assert r["triggered"] is True
    assert r["partial_executed"] is False
    assert r["merged_into_timeout"] is True
    assert len(r["legs"]) == 1
    assert r["legs"][0]["init_shares"] == 1000
    assert r["legs"][0]["exit_k"] == 74
    assert r["legs"][0]["exit_at_open"] is False


def test_partial_same_day_as_timeout():
    # 触发次日跌停开盘，顺延到 k=74（恰好是到期日）：开盘卖腿1、收盘卖腿2，绝不超卖
    adj = np.full(160, 9.0)
    adj[30:] = 10.0
    ldo = np.zeros(160, dtype=bool)
    ldo[31:74] = True
    rule = {"type": "partial", "k": 0.99, "frac": 0.50}
    r = _run_rule(rule, S0=1000, frac_adj=adj, ldo=ldo)
    assert r["partial_executed"] is True
    assert r["partial_exec_cal"] == 74
    leg1, leg2 = r["legs"]
    assert leg1["exit_k"] == 74 and leg1["exit_at_open"] is True
    assert leg2["exit_k"] == 74 and leg2["exit_at_open"] is False
    assert leg1["init_shares"] + leg2["init_shares"] == 1000
    assert r["holding_days_weighted"] == pytest.approx(75.0)


def test_timeout_deferred_on_limit_down_close():
    hb, open_raw, close_raw, adj, ldo, ldc = _synth_path()
    ldc[74] = True  # 第 75 天收盘跌停 -> 顺延
    mats = {"has_bar": hb[None, :], "limit_down_close": ldc[None, :]}
    x, reason = E.timeout_exit(mats, 75)
    assert x.tolist() == [75]
    assert reason.tolist() == ["EXIT_DEFERRED"]
    # 固定持有 75 天路径：holding_days = 76
    r = _run_rule({"type": "fixed", "h": 75}, S0=1000, ldc=ldc, x_to=75, timeout_reason="EXIT_DEFERRED")
    assert r["holding_days_weighted"] == pytest.approx(76.0)
    assert r["exit_reason"] == "EXIT_DEFERRED"


def test_e_hurdle_time_hurdle_and_partial_additivity():
    adj = np.full(160, 9.0)
    adj[30:] = 10.0
    rule = {"type": "partial", "k": 0.99, "frac": 0.50}
    r = _run_rule(rule, S0=1000, frac_adj=adj, entry_open_raw=10.0, buy_fee=5.0)
    fee = FeeModel()
    cal = _synth_cal()
    # 手算两腿净收益与加权 E_hurdle
    cost = 1000 * 10.0 + 5.0
    leg1 = r["legs"][0]
    leg2 = r["legs"][1]
    exp_net1 = (leg1["proceeds"] - leg1["sell_fee"] - cost / 2) / (cost / 2)
    exp_net2 = (leg2["proceeds"] - leg2["sell_fee"] - cost / 2) / (cost / 2)
    assert r["leg1_net"] == pytest.approx(exp_net1)
    assert r["leg2_net"] == pytest.approx(exp_net2)
    assert r["net"] == pytest.approx(0.5 * exp_net1 + 0.5 * exp_net2)
    hd1, hd2 = 32.0, 75.0
    e_weighted = 0.5 * (exp_net1 - 0.10 * hd1 / 360) + 0.5 * (exp_net2 - 0.10 * hd2 / 360)
    assert r["E"] == pytest.approx(e_weighted)
    assert r["hurdle"] == pytest.approx(0.10 * (0.5 * hd1 + 0.5 * hd2) / 360)
    # 反事实腿：若不卖拿到第 75 天
    cf = r["counterfactual_leg1_hold_net"]
    assert cf is not None
    exp_cf = (500 * 10.0 - fee.cost("SELL", 500 * 10.0, pd.Timestamp(cal[60 + 74]).date(), "stock").total - cost / 2) / (cost / 2)
    assert cf == pytest.approx(exp_cf)


# ---------------------------------------------------------------------------
# 公司行动：leg_ca_plan 与 apply_corporate_actions_to_trade 等价
# ---------------------------------------------------------------------------


def test_leg_ca_plan_equals_apply_corporate_actions():
    acts = pd.DataFrame(
        {
            "code": ["000001", "000001", "000001"],
            "ex_date": pd.to_datetime(["2020-02-03", "2020-03-02", "2020-04-01"]),
            "record_date": pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"]),
            "bonus_list_date": pd.to_datetime([None, None, None]),
            "announce_date": pd.to_datetime([None, None, None]),
            "bonus_per_10": [0.0, 0.0, 0.0],
            "transfer_per_10": [5.0, 0.0, 0.0],
            "cash_per_10": [0.0, 1.0, 2.0],
            "cash_per_share": [0.0, 0.1, 0.2],
            "bonus_shares_per_share": [0.5, 0.0, 0.0],
            "share_factor": [1.5, 1.0, 1.0],
        }
    )
    entry, exit_ = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-05-06")
    ref = apply_corporate_actions_to_trade(acts, entry, exit_, 1000)
    plan = E.leg_ca_plan(acts, entry, exit_, 1000)
    assert plan["shares_final"] == ref["shares_final"]
    assert plan["gross"] == pytest.approx(ref["cash_dividends_gross"])
    assert plan["tax"] == pytest.approx(ref["dividend_tax"])
    assert plan["net"] == pytest.approx(ref["cash_dividends_net"])
    # 逐条计划：送转与分红按 ex_date 顺序累计
    assert len(plan["plan"]) == 3
    assert plan["plan"][0]["shares_after"] == 1500
    assert plan["plan"][1]["gross"] == pytest.approx(1500 * 0.1)
    # 短持有期腿（<=30 自然日）税率 20%
    leg_short = E.leg_ca_plan(acts, pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-20"), 500)
    assert leg_short["tax_rate"] == pytest.approx(0.20)
    # 2020-01-02 -> 2020-01-31 = 29 天 -> 20%
    leg_1m = E.leg_ca_plan(acts, entry, pd.Timestamp("2020-01-31"), 500)
    assert leg_1m["tax_rate"] == pytest.approx(0.20)


def test_leg_ca_plan_tax_brackets():
    acts = pd.DataFrame(
        {
            "code": ["000001"], "ex_date": pd.to_datetime(["2020-01-10"]), "record_date": pd.to_datetime(["2020-01-09"]),
            "bonus_list_date": pd.to_datetime([None]), "announce_date": pd.to_datetime([None]),
            "bonus_per_10": [0.0], "transfer_per_10": [0.0], "cash_per_10": [1.0],
            "cash_per_share": [0.1], "bonus_shares_per_share": [0.0], "share_factor": [1.0],
        }
    )
    short = E.leg_ca_plan(acts, pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-31"), 1000)  # 29 天
    assert short["tax_rate"] == pytest.approx(0.20)
    mid = E.leg_ca_plan(acts, pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-10"), 1000)  # 39 天
    assert mid["tax_rate"] == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# 统计工具与分级判据
# ---------------------------------------------------------------------------


def test_holm_and_bh_adjust():
    p = [0.01, 0.04, 0.03]
    assert S.holm_adjust(p).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert S.bh_adjust(p).tolist() == pytest.approx([0.03, 0.04, 0.04])
    assert S.holm_adjust([0.5, 0.6]).tolist() == pytest.approx([1.0, 1.0])


def test_boot_mean_matches_cluster_boot():
    rng = np.random.default_rng(0)
    v = rng.normal(0.01, 0.05, size=60)
    c = np.array([f"W{i // 3}" for i in range(60)])
    ref = cluster_boot(v, c, n_boot=2000, seed=42)
    mine = S.boot_mean(v, c, n_boot=2000, seed=42)
    assert mine["mean"] == pytest.approx(ref["mean"])
    assert mine["ci95"][0] == pytest.approx(ref["ci95"][0])
    assert mine["ci95"][1] == pytest.approx(ref["ci95"][1])
    assert mine["p_gt0"] == pytest.approx(ref["p_gt0"])
    # 全零序列：p_two 应为 1（不能因为 P(>0)=0 就判显著）
    z = S.boot_mean(np.zeros(20), np.array([f"W{i // 2}" for i in range(20)]), n_boot=500, seed=1)
    assert z["p_two"] == pytest.approx(1.0)


def test_boot_diff_groups_basic():
    v = np.array([1.0, 1.1, 0.9, 0.0, 0.1, -0.1])
    g = np.array(["A", "A", "A", "B", "B", "B"])
    c = np.array(["W1", "W1", "W1", "W2", "W2", "W2"])  # 每组 1 簇：每次重抽样均值恒定
    r = S.boot_diff_groups(v, g, c, "A", "B", n_boot=500, seed=42)
    assert r["diff"] == pytest.approx(1.0)
    assert r["n_a"] == 3 and r["n_b"] == 3
    assert r["n_clusters_a"] == 1 and r["n_clusters_b"] == 1
    assert r["ci95"] == pytest.approx([1.0, 1.0])
    assert r["p_two"] == pytest.approx(2.0 * (0.0 + 1.0 / 500))


def test_nonoverlap_week_selection():
    w = np.array([1, 5, 13, 14, 26, 27, 40])
    mask = S.nonoverlap_week_selection(w, step_weeks=12)
    assert sorted(set(w[mask].tolist())) == [1, 13, 26, 40]


def _acct_stub(cagr, mdd, n_pass=8, n_items=8):
    return {"cagr_nav": cagr, "mdd_nav": mdd, "n_pass": n_pass, "n_items": n_items}


def test_classify_r3a_labels():
    main = {
        "F050": {"estimate": 0.02, "p_holm_main": 0.01, "p_holm_all9": 0.05},
        "F033": {"estimate": 0.01, "p_holm_main": 0.2, "p_holm_all9": 0.4},
        "F025": {"estimate": 0.005, "p_holm_main": 0.3, "p_holm_all9": 0.5},
    }
    acct = {
        "B60": _acct_stub(0.130, -0.080),
        "B75": _acct_stub(0.131, -0.095),
        "F050": _acct_stub(0.133, -0.060),
        "F033": _acct_stub(0.128, -0.070),
        "F025": _acct_stub(0.126, -0.075),
    }
    r = S.classify_r3a(main, 0.008, 0.012, acct)
    assert r["label"] == "Clue-Strong"
    assert all(r["criteria"].values())
    # 统计没过 -> 若回撤改善 >=2pp 且年化降幅 <=0.5pp -> Risk-Buffer Clue
    main2 = {k: {**v} for k, v in main.items()}
    main2["F050"]["p_holm_main"] = 0.30
    acct2 = {**acct, "F050": _acct_stub(0.126, -0.055)}
    r2 = S.classify_r3a(main2, 0.008, 0.012, acct2)
    assert r2["label"] == "Risk-Buffer Clue"
    assert r2["risk_buffer_fracs"] == ["F050"]
    # 统计没过且无回撤缓冲 -> 方向为正 = Clue-Weak
    acct3 = {**acct, "F050": _acct_stub(0.126, -0.075), "F033": _acct_stub(0.126, -0.075), "F025": _acct_stub(0.126, -0.075)}
    r3 = S.classify_r3a(main2, 0.008, 0.012, acct3)
    assert r3["label"] == "Clue-Weak"
    # 主档方向为负 -> Not Supported
    main4 = {k: {**v} for k, v in main.items()}
    main4["F050"]["estimate"] = -0.01
    r4 = S.classify_r3a(main4, 0.008, 0.012, acct3)
    assert r4["label"] == "Not Supported"


def _b_test(diff, weeks_a=15, weeks_b=15, p_holm=0.01):
    return {"diff": diff, "weeks_a": weeks_a, "weeks_b": weeks_b, "p_holm": p_holm}


def test_classify_r3b_labels():
    tests = {
        "H3": {"H60": _b_test(-0.05), "H45": _b_test(-0.04)},
        "H2": {"H60": _b_test(-0.03), "H45": _b_test(-0.02)},
    }
    r = S.classify_r3b(tests, {"H3": True})
    assert r["label"] == "Regime-Clue"
    # 独立周不足 -> Underpowered
    t2 = json.loads(json.dumps(tests))
    t2["H3"]["H60"]["weeks_a"] = 3
    assert S.classify_r3b(t2, {"H3": True})["label"] == "Underpowered"
    # 方向不一致 -> Regime-Not Supported
    t3 = json.loads(json.dumps(tests))
    t3["H2"]["H60"]["diff"] = 0.03
    assert S.classify_r3b(t3, {"H3": True})["label"] == "Regime-Not Supported"
    # 校正后不显著 -> Regime-Not Supported
    t4 = json.loads(json.dumps(tests))
    t4["H3"]["H60"]["p_holm"] = 0.20
    assert S.classify_r3b(t4, {"H3": True})["label"] == "Regime-Not Supported"
    # ex-2024 反转 -> 不过
    assert S.classify_r3b(tests, {"H3": False})["label"] == "Regime-Not Supported"


def test_classify_r3c_labels():
    tests = {
        "H3": {"H60": {"diff": 0.18, "p_holm": 0.04}, "H45": {"diff": 0.15, "p_holm": 0.04}},
        "H2": {"H60": {"diff": 0.09, "p_holm": 0.04}, "H45": {"diff": 0.06, "p_holm": 0.04}},
    }
    assert S.classify_r3c(tests)["label"] == "Monotonic-Support"
    t2 = json.loads(json.dumps(tests))
    t2["H2"]["H60"]["p_holm"] = 0.20
    assert S.classify_r3c(t2)["label"] == "Not Confirmed"
    t3 = json.loads(json.dumps(tests))
    t3["H2"]["H45"]["diff"] = -0.01
    assert S.classify_r3c(t3)["label"] == "Not Confirmed"


# ---------------------------------------------------------------------------
# 协议 / 账本 / 基线锚点结构
# ---------------------------------------------------------------------------


def test_protocol_payload_and_25_tests(tmp_path):
    payload = M.build_protocol_payload("2026-12-28T00:00:00")
    specs = payload["planned_tests"]
    assert len(specs) == 25
    ids = [s["test_id"] for s in specs]
    assert len(set(ids)) == 25
    fam = pd.Series([s["family"] for s in specs]).value_counts().to_dict()
    assert fam == {"A_main": 3, "A_secA": 3, "A_secB": 3, "B": 12, "C": 4}
    assert payload["r3a"]["h_min"] == 20 and payload["r3a"]["h_max"] == 75
    assert payload["r3a"]["k_values"] == [0.99, 1.0]
    assert payload["r3a"]["fracs"] == {"F050": 0.5, "F033": pytest.approx(1.0 / 3.0), "F025": 0.25}

    dd = np.linspace(-0.6, -0.2, 85)
    prot = M.write_protocol_files(tmp_path, dd, "2026-12-28T00:00:00")
    spec_bytes = (tmp_path / "protocol_spec_before_run.json").read_bytes()
    snap_bytes = (tmp_path / "protocol_snapshot.json").read_bytes()
    assert hashlib.sha256(spec_bytes).hexdigest() == prot["spec_before_run_sha256"]
    assert hashlib.sha256(snap_bytes).hexdigest() == prot["snapshot_sha256"]
    snap = json.loads(snap_bytes)
    assert snap["protocol_spec_before_run_sha256"] == prot["spec_before_run_sha256"]
    assert snap["cutpoints_computed_after_spec_lock"] is True
    assert snap["dd60_cutpoints"]["low_33_3333pct"] == pytest.approx(np.percentile(dd, 33.3333))
    assert snap["dd60_cutpoints"]["high_66_6667pct"] == pytest.approx(np.percentile(dd, 66.6667))


def test_baseline_selfcheck_structure():
    ev = M.E.load_events("reports/module_a_datacare_v1/module_a_events.parquet")
    sc = M.baseline_selfcheck_events(ev)
    assert sc["pass"] is True
    assert sc["h3_mr_l_h60_n"] == 85 and sc["h3_mr_l_h60_weeks"] == 35 and sc["h2_h60_n"] == 4232
    an = M.baseline_selfcheck_anchors("reports/v16_baseline_recalc_v1/v16_baseline_recalc.json", "reports/p2_switch_v1/p2_switch_report.json")
    assert an["pass"] is True
    assert an["v16_anchors"]["P20000"]["json"]["n_trades"] == 77
    assert an["v16_anchors"]["P10000"]["json"]["n_trades"] == 85
    assert an["p2_crosscheck"]["pass"] is True


# ---------------------------------------------------------------------------
# 账户级引擎小样本（含部分止盈与拆腿法对拍）
# ---------------------------------------------------------------------------


def _synth_account_case(frac=0.50, L=160, n_cal=230, signal_cal=59, open_px=10.0):
    cal = pd.date_range("2020-01-01", periods=n_cal, freq="B").to_numpy().astype("datetime64[ns]")
    entry_cal = signal_cal + 1
    close = np.full(n_cal, open_px, dtype=float)
    adj_close = np.full(n_cal, open_px * 0.9, dtype=float)
    adj_high = np.full(n_cal, open_px, dtype=float)
    adj_close[entry_cal + 30:] = open_px  # k=30 触发（>= 0.99 * 10）
    code_arrays = {"000001": {"cal": np.arange(n_cal), "close": close, "adj_close": adj_close, "adj_open": adj_close}}
    df = pd.DataFrame(
        {
            "code": ["000001"], "signal_date": [pd.Timestamp(cal[signal_cal])], "week_id": ["2020-W03"], "week_idx": [3],
            "entry_cal": [entry_cal], "cal_idx": [signal_cal], "entry_open_raw": [open_px], "entry_open_adj": [open_px * 0.9],
            "float_mcap": [1e9],
        }
    )
    mats = {
        "has_bar": np.ones((1, L), dtype=bool),
        "limit_down_open": np.zeros((1, L), dtype=bool),
        "limit_down_close": np.zeros((1, L), dtype=bool),
        "open_raw": np.full((1, L), open_px, dtype=float),
        "close_raw": np.full((1, L), open_px * 1.05, dtype=float),
        "adj_close": np.zeros((1, L), dtype=float),
    }
    mats["open_raw"][0, 31:] = open_px * 1.05  # 触发后次日开盘卖腿1，价格 10.5
    # 让信号日之前 60 根 bar 的最高 adj_high 为 open_px
    code_arrays["000001"]["adj_high"] = adj_high
    code_arrays["000001"]["adj_close"] = adj_close
    # path 的 adj_close 与全局数组对齐：entry_cal + k
    mats["adj_close"][0, :] = adj_close[entry_cal : entry_cal + L]
    meta = {
        "entry_cal": np.array([entry_cal]), "signal_cal": np.array([signal_cal]), "code": np.array(["000001"]),
        "week_id": np.array(["2020-W03"]), "week_idx": np.array([3]), "signal_date": np.array([pd.Timestamp(cal[signal_cal])]),
        "year": np.array([2020]), "float_mcap": np.array([1e9]), "entry_open_raw": np.array([open_px]),
        "entry_open_adj": np.array([open_px * 0.9]),
    }
    rule = {"id": "P", "type": "partial", "k": 0.99, "frac": frac}
    return df, mats, meta, code_arrays, cal, rule


def test_account_engine_partial_matches_leg_split():
    df, mats, meta, code_arrays, cal, rule = _synth_account_case()
    fee = FeeModel()
    res = M.E.simulate_account_r3(df, mats, meta, code_arrays, cal, None, fee, 10_000.0, 20, rule, basis="account", ca_cached=set())
    s = res["summary"]
    assert s["n_trades"] == 1
    assert s["n_partial_executed"] == 1
    t = res["trades"][0]
    # 10000 / (10*100) = 10 手 = 1000 股 -> 卖一半 500
    assert t["shares_s0"] == 1000
    assert t["leg1_shares"] == 500 and t["leg2_shares"] == 500
    # 与单笔拆腿法结果逐分对拍
    outs, _ = M.E.simulate_pool_outcomes(df, mats, meta, code_arrays, cal, None, fee, 10_000.0, [rule], basis="account")
    o = outs["P"][0]
    exp_pnl = float(o["net"]) * (t["entry_amount"] + t["buy_fee"])
    assert t["pnl"] == pytest.approx(exp_pnl, abs=1e-6)
    assert t["E_hurdle"] == pytest.approx(o["E"], abs=1e-12)
    assert t["holding_days"] == pytest.approx(0.5 * 32 + 0.5 * 75)
    assert np.all(np.isfinite(res["nav"]))
    # 回撤与年化可计算且资金守恒（单笔盈利时 final_nav > initial_cash）
    assert s["final_nav"] > 200_000.0
    assert s["u"] > 0.0
