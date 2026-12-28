from __future__ import annotations

from collections import Counter

from aql.analysis.module_a_econ_pgrid import _g10_conds_of, _g7_block_from_trades, _all_candidate_codes


def test_all_candidate_codes_dedup_and_sort():
    sigs = {
        ("H3-A", 60): [{"code": "600001"}, {"code": "000001"}, {"code": "600001"}],
        ("H3-L", 45): [{"code": "000001"}, {"code": "600002"}],
    }
    assert _all_candidate_codes(sigs) == ["000001", "600001", "600002"]


def test_g7_cvar5_tail_mean_and_low_utilization():
    trades = [{"pnl": 10.0 * i, "entry_amount": 1000.0, "buy_fee": 0.0} for i in range(-25, 76)]
    # returns from -25% to +75%; 5% tail of 101 points = bottom 6 values (-25%..-20%)
    s_adj = {"u": 0.08, "mdd_nav": -0.10, "mdd_strategy": -0.50, "trades": trades}
    g7 = _g7_block_from_trades(s_adj, s_adj, False)
    assert g7["g7_conds"]["mdd_nav<=20%"] is True
    assert g7["g7_conds"]["mdd_binding_ok"] is False  # MDD_strategy -50% < -40% binding when u<25%
    assert g7["g7_conds"]["cvar5>=-25%"] is True  # CVaR ~ -22.5% >= -25%


def test_g10_strict_conditions_all_six():
    good = {"cagr_nav": 0.06, "cagr_excess": 0.04, "cagr_excess_bcm": 0.005, "calmar": 0.55, "mdd_nav": -0.15, "u": 0.3, "roic_ann": 0.08}
    assert all(_g10_conds_of(good).values())
    bad_u_low_roic = dict(good, u=0.20, roic_ann=0.03)
    assert not _g10_conds_of(bad_u_low_roic)["roic>=5%_if_u<25%"]
