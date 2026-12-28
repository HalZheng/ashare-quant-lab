from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aql.analysis.forward_2027 import (
    ForwardContext,
    EvalParams,
    forward_trade_outcome,
    record_forward,
    simulate_forward_portfolio,
    verify_frozen_config,
    week_is_complete,
)
from aql.analysis.module_a_eval import simulate_trade
from aql.fees import FeeModel


REPO_ROOT = Path(__file__).resolve().parents[1]


def _arr(n=6, **over):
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


def _cal(n=8):
    return pd.bdate_range("2021-01-04", periods=n).to_numpy("datetime64[ns]")


def test_frozen_config_hash_verified_and_tamper_rejected(tmp_path):
    cfg_path = REPO_ROOT / "reports" / "module_a_frozen_config.json"
    cfg, p, recomputed = verify_frozen_config(cfg_path)
    assert recomputed == cfg["params_hash"]
    assert p.h_main == 60 and p.h_confirm == 45 and p.top_n == 3
    assert p.h3_count == 20 and p.budget == 10_000.0 and p.initial_cash == 200_000.0

    bad = json.loads(cfg_path.read_text(encoding="utf-8"))
    bad["params"]["h3_count"] = 19
    bad_path = tmp_path / "bad_config.json"
    bad_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="params_hash mismatch"):
        verify_frozen_config(bad_path)

    missing = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError):
        verify_frozen_config(missing)


def test_week_is_complete_conservative():
    fri = pd.Timestamp("2027-01-08")
    assert week_is_complete(fri, fri) is True
    assert week_is_complete(fri, fri + pd.Timedelta(days=5)) is True  # next week data exists
    # holiday-shortened week ending Thursday equals data_max -> deferred (conservative)
    thu = pd.Timestamp("2027-02-11")
    assert week_is_complete(thu, thu) is False
    assert week_is_complete(thu, pd.Timestamp("2027-02-15")) is True
    # incomplete current week (data ends Wednesday, week last bar = Wednesday) -> not complete
    wed = pd.Timestamp("2027-01-13")
    assert week_is_complete(wed, wed) is False
    assert week_is_complete(pd.Timestamp("2027-01-08"), wed) is True  # prior ISO week is complete
    assert week_is_complete(pd.Timestamp("2027-01-15"), wed) is False


def test_forward_trade_matches_frozen_simulate_trade_for_completed():
    cal = _cal(8)
    arr = _arr(8)
    fee = FeeModel()
    ref = simulate_trade("000001", 0, 4, arr, fee, 10_000.0, cal)
    got = forward_trade_outcome(arr, 0, 4, fee, 10_000.0, cal)
    assert ref["status"] == got["status"] == "EXECUTED"
    for k in ("entry_cal", "exit_cal", "entry_date", "exit_date", "shares", "notional", "buy_fee", "sell_fee", "gross", "net", "pnl", "holding_days", "exit_reason", "exit_deferred_days", "limit_down_defer_days", "delisted"):
        assert got[k] == ref[k], k
    assert np.isclose(got["mae"], ref["mae"], equal_nan=True)


def test_forward_trade_entry_skips_and_open_states():
    cal = _cal(6)
    fee = FeeModel()
    # limit up open / one word board
    arr = _arr(6, limit_up_open=[False, True, False, False, False, False])
    assert forward_trade_outcome(arr, 0, 2, fee, 10_000.0, cal)["status"] == "LIMIT_UP_OPEN"
    arr2 = _arr(6, limit_up_open=[False, True, False, False, False, False], one_word_board=[False, True, False, False, False, False])
    assert forward_trade_outcome(arr2, 0, 2, fee, 10_000.0, cal)["status"] == "ONE_WORD_BOARD"
    # suspended (tradestatus != 1 at entry)
    arr3 = _arr(6, tradestatus=[1, 0, 1, 1, 1, 1])
    assert forward_trade_outcome(arr3, 0, 2, fee, 10_000.0, cal)["status"] == "SUSPENDED_ENTRY"
    # missing entry bar in code series (cal_idx skips cal 1) -> suspended / no entry
    arr4 = _arr(5, cal_idx=np.array([0, 2, 3, 4, 5]))
    assert forward_trade_outcome(arr4, 0, 2, fee, 10_000.0, cal)["status"] == "SUSPENDED_ENTRY"
    # ST / unknown flags / lot too expensive
    assert forward_trade_outcome(_arr(6, is_st=[False, True, False, False, False, False]), 0, 2, fee, 10_000.0, cal)["status"] == "ST_ENTRY"
    assert forward_trade_outcome(_arr(6, flags_ok=[True, False, True, True, True, True]), 0, 2, fee, 10_000.0, cal)["status"] == "ST_UNKNOWN"
    assert forward_trade_outcome(_arr(6), 0, 2, fee, 500.0, cal)["status"] == "LOT_TOO_EXPENSIVE"


def test_forward_trade_limit_down_deferral_and_open_positions():
    cal = _cal(6)
    fee = FeeModel()
    # limit down at target cal 2 -> exit deferred to cal 3
    arr = _arr(6, limit_down_close=[False, False, True, False, False, False])
    got = forward_trade_outcome(arr, 0, 2, fee, 10_000.0, cal)
    assert got["status"] == "EXECUTED"
    assert got["exit_cal"] == 3 and got["exit_reason"] == "EXIT_DEFERRED"
    assert got["limit_down_defer_days"] == 1
    # data ends on signal day -> AWAIT_ENTRY (no lookahead)
    cal_short = cal[:1]
    assert forward_trade_outcome(_arr(1), 0, 2, fee, 10_000.0, cal_short) == {"status": "OPEN_POSITION", "stage": "AWAIT_ENTRY"}
    # entry done but exit not yet due -> IN_POSITION with entry details
    cal2 = cal[:3]  # cal 0,1,2 ; target = h=5 -> beyond data
    got2 = forward_trade_outcome(_arr(3), 0, 5, fee, 10_000.0, cal2)
    assert got2["status"] == "OPEN_POSITION" and got2["stage"] == "IN_POSITION"
    assert got2["shares"] > 0 and got2["entry_cal"] == 1
    # delisted exit when target beyond data and out_date known
    got3 = forward_trade_outcome(_arr(3), 0, 5, fee, 10_000.0, cal2, out_date=date(2021, 1, 6))
    assert got3["status"] == "EXECUTED" and got3["exit_reason"] == "DELISTED_EXIT"


def test_forward_trade_delisted_limit_down_matches_frozen_semantics():
    cal = _cal(6)
    fee = FeeModel()
    # stock stops trading at cal 2; target cal 5 is beyond its last bar, delisted at last bar (=cal 2)
    arr = _arr(3, limit_down_close=[False, False, True])
    out_date = pd.Timestamp(cal[2]).date()
    ref = simulate_trade("000001", 0, 5, arr, fee, 10_000.0, cal, out_date=out_date)
    got = forward_trade_outcome(arr, 0, 5, fee, 10_000.0, cal, out_date=out_date)
    assert ref["status"] == got["status"] == "EXECUTED"
    assert got["exit_reason"] == "DELISTED_EXIT"
    assert got["limit_down_defer_days"] == ref["limit_down_defer_days"] == 1
    assert got["exit_cal"] == ref["exit_cal"] == 2
    # target beyond calendar end: single delisted fallback without the deferral loop (frozen behaviour)
    cal_short = cal[:3]
    ref2 = simulate_trade("000001", 0, 5, arr, fee, 10_000.0, cal_short, out_date=out_date)
    got2 = forward_trade_outcome(arr, 0, 5, fee, 10_000.0, cal_short, out_date=out_date)
    assert got2["exit_reason"] == ref2["exit_reason"] == "DELISTED_EXIT"
    assert got2["limit_down_defer_days"] == ref2["limit_down_defer_days"] == 0


def _make_synthetic_panel(n_stocks=6, n_days=170):
    dates = pd.bdate_range("2020-01-06", periods=n_days)  # ends on Friday (34 full weeks)
    frames = []
    for j in range(n_stocks):
        code = f"60000{j + 1}"
        price = 10.0 + j * 0.5
        px = []
        for i in range(n_days):
            if i < 60:
                price *= 1.004
            elif i < 110:
                price *= 1.005 if (i - 60) % 3 == 0 else 0.985
            else:
                price *= 1.006
            px.append(price)
        px = np.asarray(px, dtype=float)
        open_ = np.r_[px[0], px[:-1]]
        high = np.maximum(open_, px) * 1.002
        low = np.minimum(open_, px) * 0.998
        fs = 1.0e7 * (j + 1)
        df = pd.DataFrame(
            {
                "code": code,
                "date": dates,
                "open": open_,
                "high": high,
                "low": low,
                "close": px,
                "adj_open": open_,
                "adj_high": high,
                "adj_low": low,
                "adj_close": px,
                "volume": 1.0e6,
                "amount": 1.0e7,
                "float_shares": fs,
                "float_mcap": fs * px,
                "ipo_date": pd.Timestamp("2015-01-01"),
                "is_st": False,
                "flags_ok": True,
                "tradestatus": 1,
                "limit_up_open": False,
                "one_word_board": False,
                "limit_down_close": False,
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _small_params(**over):
    base = EvalParams(
        rsi_w=3,
        rsi_w_threshold=30.0,
        rsi_d=2,
        cap_threshold=1e12,
        min_listed_days=0,
        min_weekly_bars=5,
        min_daily_bars=3,
        h_main=20,
        h_confirm=20,
        h_parallel=20,
        h_diag=(20,),
        h3_count=1,
        top_n=2,
        adv20_drop=0.2,
        budget=10_000.0,
        initial_cash=20_000.0,
        max_positions=20,
        n_boot=200,
        seed=42,
    )
    return replace(base, **over) if over else base


def _run_synthetic(panel=None, **kw):
    panel = _make_synthetic_panel() if panel is None else panel
    p = _small_params()
    return record_forward(
        panel,
        p,
        "synthetic_hash",
        start="2020-04-01",
        asof=kw.pop("asof", "2020-08-28"),
        out_dir=None,
        variants=["H3-A", "H3-L", "H2"],
        hs=[20],
        write=False,
        verbose=False,
        **kw,
    )


def test_forward_record_end_to_end_synthetic():
    res = _run_synthetic()
    rep = res["report"]
    tables = res["tables"]
    sig = tables["signal_log"]
    ev = tables["event_log"]
    nav = tables["nav_daily"]
    tl = tables["trade_ledger"]

    assert rep["status"]["implementation_status"] == "PASS"
    assert rep["status"]["statistical_status"] == "ACCUMULATING"
    assert len(sig) > 0 and len(ev) > 0 and len(nav) > 0
    # required spec columns
    for col in ("signal_id", "module", "underlying", "signal_date", "rule_id", "params_hash", "trigger", "H", "status", "cluster_week"):
        assert col in sig.columns
    for col in ("event_id", "module", "underlying", "signal_date", "entry_date", "exit_date", "H", "exit_reason", "return_net", "return_bench", "cluster_week"):
        assert col in ev.columns
    for col in ("trade_id", "signal_id", "code", "side", "date", "price", "shares", "amount", "commission", "stamp", "transfer", "slippage", "cash_flow"):
        assert col in tl.columns
    for col in ("date", "nav_adj", "nav_account", "cash", "invested", "exposure", "cum_return"):
        assert col in nav.columns
    assert nav["nav_account"].isna().all()  # CA_coverage=0% -> NAV_adj only

    # skip reasons + open positions are recorded, no silent drop
    h3a = sig[sig["variant"] == "H3-A"]
    assert set(h3a["status"]).issubset({"EXECUTED", "OPEN_POSITION", "HOLDING_WINDOW", "NO_CANDIDATE"})
    assert (h3a["status"] == "HOLDING_WINDOW").any()  # trigger within cooldown=H of last signal is blocked, no backfill
    assert (h3a["status"] == "EXECUTED").any()
    # portfolio has CASH_INSUFFICIENT (budget*2+fees > initial_cash)
    port = rep["portfolio_summary"]["H3-A|H20"]
    assert "CASH_INSUFFICIENT" in port["skip_reasons"]
    # E_main = net - bench for executed events
    sub = ev[ev["return_bench"].notna()]
    assert len(sub) > 0
    assert np.allclose(sub["E_main"], sub["return_net"] - sub["return_bench"], atol=1e-12)
    # no lookahead timeliness check
    checks = {c["check"]: c["status"] for c in rep["implementation_validation"]["checks"]}
    assert checks["timeliness_no_lookahead"] == "PASS"
    assert checks["nav_ledger_reconciliation"] == "PASS"
    assert checks["executed_signals_match_event_log"] == "PASS"
    assert checks["trade_arithmetic_identities"] == "PASS"


def test_forward_record_deterministic_and_skips_recorded():
    res1 = _run_synthetic()
    res2 = _run_synthetic()
    for k in ("signal_log", "event_log", "trade_ledger", "nav_daily", "breadth_log"):
        pd.testing.assert_frame_equal(res1["tables"][k], res2["tables"][k])

    # inject a missing isST flag on one executed entry day -> same signal becomes ST_UNKNOWN (fail-closed)
    panel = _make_synthetic_panel()
    probe = record_forward(
        panel,
        _small_params(),
        "synthetic_hash",
        start="2020-04-01",
        asof="2020-08-28",
        variants=["H3-A"],
        hs=[20],
        write=False,
        verbose=False,
    )
    first_exec = probe["tables"]["signal_log"].query("status == 'EXECUTED'").iloc[0]
    code = first_exec["underlying"]
    entry_date = pd.Timestamp(first_exec["entry_date"])
    panel2 = panel.copy()
    mask = (panel2["code"] == code) & (panel2["date"] == entry_date)
    assert mask.sum() == 1
    panel2.loc[mask, "flags_ok"] = False
    res3 = _run_synthetic(panel=panel2)
    sig3 = res3["tables"]["signal_log"]
    row3 = sig3[sig3["signal_id"] == first_exec["signal_id"]]
    assert len(row3) == 1
    assert row3.iloc[0]["status"] == "ST_UNKNOWN"
    assert row3.iloc[0]["skip_reason"] == "ST_UNKNOWN"
    checks = {c["check"]: c["status"] for c in res3["report"]["implementation_validation"]["checks"]}
    assert checks["signal_log_status_complete"] == "PASS"


def test_forward_record_pending_incomplete_week_conservative():
    # asof mid-week: the current partial week must not be evaluated
    dates = pd.bdate_range("2020-01-06", periods=170)
    wed = dates[-3]  # Wednesday of the last week
    res = _run_synthetic(asof=wed)
    rep = res["report"]
    fw = rep["forward_window"]
    assert fw["n_pending_incomplete_weeks"] >= 1
    sig = res["tables"]["signal_log"]
    if len(sig):
        assert pd.to_datetime(sig["signal_date"]).max() <= wed - pd.Timedelta(days=wed.weekday() + 1)  # previous week at latest
    # stale data => fail-closed implementation status
    res_stale = _run_synthetic(asof=wed + pd.Timedelta(days=45))
    assert res_stale["report"]["status"]["implementation_status"] == "FAIL"
    chk = {c["check"]: c["status"] for c in res_stale["report"]["implementation_validation"]["checks"]}
    assert chk["data_freshness"] == "FAIL"


def test_simulate_forward_portfolio_entry_exit_cash_interest_identity():
    panel = _make_synthetic_panel(n_stocks=3, n_days=60)
    p = _small_params(h_main=3, h_confirm=3, top_n=1, budget=10_000.0, initial_cash=20_000.0)
    ctx = ForwardContext(
        panel.sort_values(["code", "date"]).reset_index(drop=True),
        p,
        pd.Timestamp("2020-01-06"),
        pd.Timestamp("2020-03-27"),
    )
    # craft two signals: one completed, one still open at end
    cal = ctx.cal_dates
    rows = []
    outcomes = {}
    for i, (code, sig_cal) in enumerate([("600001", 0), ("600002", len(cal) - 2)]):
        oc = forward_trade_outcome(ctx.by_code[code], sig_cal, 3, ctx.fee, p.budget, cal, None)
        sid = f"S{i}"
        if oc["status"] == "OPEN_POSITION":
            row = {"signal_id": sid, "variant": "H3-A", "H": 3, "underlying": code, "status": "OPEN_POSITION", "exit_stage": oc["stage"], "float_mcap": 1.0, "entry_date": oc.get("entry_date")}
        else:
            row = {"signal_id": sid, "variant": "H3-A", "H": 3, "underlying": code, "status": "EXECUTED", "exit_stage": "CLOSED", "float_mcap": 1.0, "entry_date": oc["entry_date"]}
        rows.append(row)
        outcomes[sid] = oc
    res = simulate_forward_portfolio(ctx, "H3-A", 3, p, rows, outcomes, 0, ctx.cash_rate_daily)
    nav = res["nav_rows"]
    assert len(nav) == ctx.n_cal
    assert res["summary"]["n_closed_trades"] == 1
    assert res["summary"]["n_open_positions"] == 1
    last = nav[-1]
    assert np.isclose(last["nav_adj"], last["cash"] + last["invested"], atol=1e-9)
    # ledger cash identity: C + sum(cash_flow) + cum_interest == final cash
    cfs = sum(t["cash_flow"] for t in res["trades"])
    assert np.isclose(p.initial_cash + cfs + last["cash_interest_cum"], last["cash"], atol=1e-6)
    # BUY/SELL pair for closed trade
    sides = [t["side"] for t in res["trades"]]
    assert sides.count("BUY") == 2 and sides.count("SELL") == 1
