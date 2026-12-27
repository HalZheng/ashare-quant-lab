import math

import pytest

from aql.metrics import (
    cagr,
    cagr_cash,
    calmar,
    cluster_bootstrap_ci,
    cvar,
    max_drawdown,
    mde,
    payoff_ratio,
    profit_factor,
    required_edge_for_cagr,
    utilization,
)


def test_mde_matches_spec_example():
    # n=12, sigma=20% -> 2.80 * 0.20 / sqrt(12) ~= 16.2%
    assert mde(0.20, 12) == pytest.approx(0.1617, abs=1e-3)


def test_utilization_and_required_edge():
    assert utilization(8, 10_000, 60, 200_000) == pytest.approx(0.09917, abs=1e-4)
    assert required_edge_for_cagr(0.05, 200_000, 10_000, 8, 60, 0.015) == pytest.approx(0.0912, abs=1e-3)
    assert required_edge_for_cagr(0.05, 200_000, 30_000, 10, 60, 0.015) == pytest.approx(0.0270, abs=1e-3)
    # Module A: 3 stocks per event, 10k each, 8 events/year
    assert required_edge_for_cagr(0.05, 200_000, 10_000, 24, 60, 0.015) == pytest.approx(0.0329, abs=1e-3)


def test_cagr_and_cash():
    assert cagr(100.0, 121.0, 242) == pytest.approx(0.21)
    assert cagr_cash([0.0] * 242) == pytest.approx(0.0)
    assert cagr_cash([0.0001] * 242) == pytest.approx((1.0001**242) - 1.0)


def test_drawdown_and_calmar():
    assert max_drawdown([100, 120, 90, 110]) == pytest.approx(-0.25)
    assert calmar(0.10, -0.20) == pytest.approx(0.5)


def test_profit_factor_payoff_cvar():
    assert profit_factor([1.0, -1.0, 2.0, -0.5]) == pytest.approx(2.0)
    assert payoff_ratio([1.0, 2.0, -1.0]) == pytest.approx(1.5)
    assert cvar([-0.10, -0.05, 0.02, 0.03], q=0.5) == pytest.approx(-0.075)


def test_cluster_bootstrap_ci_contains_mean():
    mean, lo, hi = cluster_bootstrap_ci([1, 2, 3, 4], ["a", "a", "b", "b"], n_boot=200, seed=42)
    assert mean == pytest.approx(2.5)
    assert lo <= mean <= hi
    assert not math.isnan(lo) and not math.isnan(hi)
