"""Unit tests for PIT constituent reconstruction guards, backward unwind, and forward simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aql.data.csi_cons_engine import (
    bijection_ok,
    build_boundary_options,
    compose_daily_membership,
    pit_option_consistent,
    unwind_all_boundaries,
)
from aql.data.csi_tdx_membership import (
    forward_simulate_daily,
    normalize_tdx_boundaries,
    unwind_tdx_chain,
)


def test_bijection_ok_four_conditions() -> None:
    # Backward unwind: cur is POST-basket. A(added at boundary) must be subset of cur, R(removed) disjoint from cur.
    cur = {"X", "Y"}
    ok, _ = bijection_ok(cur, {"X"}, {"Z"}, 2)
    assert ok
    # len(A) != len(R)
    ok, _ = bijection_ok(cur, {"X"}, set(), 2)
    assert not ok
    # A not subset of cur (missing_A)
    ok, info = bijection_ok(cur, {"Q"}, {"Z"}, 2)
    assert not ok and info["n_missing_A"] == 1
    # R intersects cur (R_in_cur)
    ok, info = bijection_ok(cur, {"X"}, {"Y"}, 2)
    assert not ok and info["n_R_in_cur"] == 1
    # wrong cur size
    ok, _ = bijection_ok({"X"}, {"X"}, {"Z"}, 2)
    assert not ok


def test_pit_option_consistent_guards_and_buffer_boundary() -> None:
    ipo = {"a_new": pd.Timestamp("2019-01-18"), "r_new": pd.Timestamp("2019-01-18"), "old": pd.Timestamp("2000-01-01")}
    out = {"a_del": pd.Timestamp("2018-12-28"), "r_del": pd.Timestamp("2018-12-28"), "old": pd.Timestamp("2020-01-01")}
    eff = "2019-01-18"
    # Add on exact IPO day OK
    ok, _ = pit_option_consistent({"a_new"}, set(), eff, ipo, out)
    assert ok
    # Add before IPO rejected
    ok, reason = pit_option_consistent({"a_new"}, set(), "2019-01-17", ipo, out)
    assert not ok and reason.startswith("ADD_BEFORE_IPO")
    # Remove before IPO rejected (REM_BEFORE_IPO)
    ok, reason = pit_option_consistent(set(), {"r_new"}, "2019-01-17", ipo, out)
    assert not ok and reason.startswith("REM_BEFORE_IPO")
    # Remove long after delist: 2018-12-28 -> 2019-01-12 is 15 days (passes at 15), 2019-01-13 is 16 days (fails at 15)
    ok, _ = pit_option_consistent(set(), {"r_del"}, "2019-01-12", ipo, out, max_delist_days=15)
    assert ok
    ok, reason = pit_option_consistent(set(), {"r_del"}, "2019-01-13", ipo, out, max_delist_days=15)
    assert not ok and reason.startswith("REM_LONG_AFTER_DELIST")
    # With 45-day buffer 2019-01-18 passes
    ok, _ = pit_option_consistent({"old"}, {"r_del"}, eff, ipo, out, max_delist_days=45)
    assert ok
    # Add after delist rejected
    ok, reason = pit_option_consistent({"a_del"}, set(), eff, ipo, out)
    assert not ok and reason.startswith("ADD_AFTER_DELIST")


def _mk_rec(idx: str, eff: str, add: list[str], rem: list[str], exp: int | None = None, src: str = "A:1:inline") -> dict:
    return {
        "src": src, "pub": "2019-01-01", "idx_key": idx, "title": "t",
        "add": add, "remove": rem, "add_names": [], "remove_names": [], "unk_codes": [],
        "ei": {"mode": "ON_DATE", "stated_date": eff}, "exp": exp, "txt": "", "unresolved_names": [],
        "eff_tday": eff, "eff_kind": "ON_DATE", "flags": [],
    }


def test_build_boundary_options_keeps_empty_boundaries_and_tiers() -> None:
    recs = [
        _mk_rec("hs300", "2020-06-15", [], [], exp=10, src="SKELETON:x"),
        _mk_rec("hs300", "2020-12-14", ["A"], ["B"], exp=1, src="A:2:inline"),
        # pure add-only + pure remove-only -> tier 2 candidate
        _mk_rec("hs300", "2020-06-15", ["C"], [], exp=10, src="A:3:inline"),
        _mk_rec("hs300", "2020-06-15", [], ["D"], exp=10, src="A:4:inline"),
    ]
    qa = {"hs300": [("2020-06-30", ["Q1"], ["Q2"], "qaQ"), ("2020-06-25", ["Q3"], ["Q4"], "qaQ"), ("2020-07-05", ["Q5"], ["Q6"], "qaQ")]}
    b, diag = build_boundary_options(recs, "2010-01-04", "2021-01-01", qa_trans=qa)
    h = b["hs300"]
    by_eff = {x["eff_tday"]: x for x in h}
    # SKELETON empty-option boundary preserved
    assert "2020-06-15" in by_eff
    assert diag["n_empty_option_boundaries"] == 0  # has tier 2 compose candidate from add_only+rem_only
    tags = {o["tag"]: o["tier"] for o in by_eff["2020-06-15"]["options"]}
    assert tags.get("compose_pure_add_pure_rem") == 2
    # QA allowed on 2020-06-15? has_fp False -> QA in same month admitted tier 3; next month QA NOT admitted
    assert tags.get("qa_trans_qaQ_2020-06-30") == 3
    assert tags.get("qa_trans_qaQ_2020-06-25") == 3
    assert "qa_trans_qaQ_2020-07-05" not in tags
    # boundary with direct full pair gets tier 1
    t1 = [o for o in by_eff["2020-12-14"]["options"] if o["tag"] == "direct_full_pair"]
    assert len(t1) == 1 and t1[0]["tier"] == 1


def test_unwind_tier1_ambiguity_halts_without_downgrading_to_tier2() -> None:
    # Two DIFFERENT tier-1 full pairs both pass bijection? Construct case where tier 1 has 0 valid and tier 2 has 1 valid -> must use tier 2;
    # and case where tier 1 has 2 valid -> must halt ambiguous (not pick tier 2).
    # Simplest: two different options that yield same cur? Can't both yield same cur unless A,R differ by stocks not in cur (forbidden) -> distinct valid options always exist for different (A,R)!
    # So construct two distinct tier-1 options both passing bijection on cur:
    # cur = {'a','b'} (post basket, size 2); option1: A={'a'}, R={'x'} -> pre={'b','x'}; option2: A={'a'}, R={'y'} -> pre={'b','y'} -> both bio_ok!
    b = [
        {
            "idx_key": "hs300", "eff_tday": "2020-01-10", "exp_counts": [], "flags": [], "unresolved_names": [], "sources": [], "pub_dates": [],
            "options": [
                {"add": ["a"], "remove": ["x"], "tag": "t1a", "tier": 1},
                {"add": ["a"], "remove": ["y"], "tag": "t1b", "tier": 1},
                {"add": ["b"], "remove": ["z"], "tag": "t2", "tier": 2},
            ],
        }
    ]
    ipo = {k: pd.Timestamp("2000-01-01") for k in ("a", "b", "x", "y", "z")}
    r = unwind_all_boundaries(b, {"a", "b"}, 2, "2020-02-01", "2019-01-01", ipo_map=ipo, out_map={})
    assert r["reached_start_cleanly"] is False
    assert r["first_failure"]["ambiguous_in_tier"] == 2


def test_compose_daily_membership_forward_direction_and_roundtrip(monkeypatch) -> None:
    # Small index toy test: monkeypatch load_stock_maps in csi_cons_engine? compose_daily_membership uses target sizes hardcoded 300/500 internally.
    # Instead test forward_simulate_daily from csi_tdx_membership which is parameterized and uses explicit (s - R) | A.
    cal = pd.bdate_range("2020-01-06", periods=10).strftime("%Y-%m-%d").tolist()
    t0 = cal[0]
    s300_anc = {f"s{i}" for i in range(300)}
    s500_anc = {f"z{i}" for i in range(500)}
    # One boundary at cal[2]: swap 's0' out, 'x0' in for hs300; and 'z0' out, 'y0' in for zz500
    d_ch = cal[2]
    ch300 = {
        "s_pre_t0": set(s300_anc), "s_t0_close": set(s300_anc), "t0_A": set(), "t0_R": set(),
        "unwound": {d_ch: ({"x0"}, {"s0"})}, "s_anchor_ref": (s300_anc - {"s0"}) | {"x0"},
    }
    ch500 = {
        "s_pre_t0": set(s500_anc), "s_t0_close": set(s500_anc), "t0_A": set(), "t0_R": set(),
        "unwound": {d_ch: ({"y0"}, {"z0"})}, "s_anchor_ref": (s500_anc - {"z0"}) | {"y0"},
    }
    df, st = forward_simulate_daily({"hs300": ch300, "zz500": ch500}, cal, t0)
    assert st["published"] is True and st["roundtrip_exact"] is True and st["size_violations_n"] == 0
    d_before = pd.Timestamp(cal[1])
    d_after = pd.Timestamp(cal[2])
    b_before = set(df[(df.date == d_before) & df.in_hs300].code)
    b_after = set(df[(df.date == d_after) & df.in_hs300].code)
    assert "s0" in b_before and "x0" not in b_before
    assert "s0" not in b_after and "x0" in b_after
    assert len(b_before) == 300 and len(b_after) == 300


def test_normalize_tdx_boundaries_and_unwind_chain_toy() -> None:
    rows = [
        ("000300", "2015-05-20", "601299", "O"),
        ("000300", "2015-05-21", "600832", "O"),
        ("000300", "2015-05-21", "000738", "I"),
        ("000300", "2015-05-21", "300003", "I"),
        ("000300", "2020-06-15", "600001", "I"),
        ("000300", "2020-06-15", "600002", "O"),
    ]
    df = pd.DataFrame(rows, columns=["stock", "date", "code", "direction"])
    ev = normalize_tdx_boundaries(df)
    assert "2015-05-20" not in ev["hs300"]
    assert set(ev["hs300"]["2015-05-21"]["add"]) == {"000738", "300003"}
    assert set(ev["hs300"]["2015-05-21"]["remove"]) == {"600832", "601299"}

    # Toy chain with tiny target_size=4: anchor at 2021-01-04 (post boundary) = {B,C,D,E}; 2020-06-15 adds E removes A -> s_t0_close = {A,B,C,D}
    ev_t = {"2020-06-15": {"add": ["E"], "remove": ["A"], "note": "t"}}
    ipo = {c: pd.Timestamp("2000-01-01") for c in "ABCDE"}
    r = unwind_tdx_chain("zz500", ev_t, {"B", "C", "D", "E"}, 4, "2010-01-04", "2021-01-04", ipo, {}, max_delist_days=45)
    assert r["reached_t0_cleanly"] and r["s_t0_close"] == {"A", "B", "C", "D"}
