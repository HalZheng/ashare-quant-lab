from datetime import date

import pytest

from aql.fees import FeeModel


def test_stock_round_trip_10k_2026():
    m = FeeModel()
    d = date(2026, 12, 25)
    buy = m.cost("BUY", 10_000, d, "stock")
    sell = m.cost("SELL", 10_000, d, "stock")
    assert buy.commission == pytest.approx(5.0)
    assert buy.stamp == 0.0
    assert buy.transfer == pytest.approx(0.1)
    assert buy.slippage == pytest.approx(5.0)
    assert buy.total == pytest.approx(10.1)
    assert sell.commission == pytest.approx(5.0)
    assert sell.stamp == pytest.approx(5.0)
    assert sell.transfer == pytest.approx(0.1)
    assert sell.slippage == pytest.approx(5.0)
    assert sell.total == pytest.approx(15.1)
    assert buy.total + sell.total == pytest.approx(25.2)
    assert m.round_trip_cost(10_000, d, "stock") / 10_000 == pytest.approx(0.00252)


def test_min_commission_binds_below_20k():
    m = FeeModel()
    d = date(2026, 12, 25)
    buy = m.cost("BUY", 5_000, d, "stock")
    assert buy.commission == pytest.approx(5.0)  # 0.025% * 5000 = 1.25 -> min 5
    assert buy.transfer == pytest.approx(0.05)
    assert buy.slippage == pytest.approx(2.5)
    assert buy.total == pytest.approx(7.55)


def test_stamp_duty_boundary_2023_08_28():
    m = FeeModel()
    before = m.cost("SELL", 10_000, date(2023, 8, 25), "stock").stamp
    after = m.cost("SELL", 10_000, date(2023, 8, 28), "stock").stamp
    assert before == pytest.approx(10.0)
    assert after == pytest.approx(5.0)


def test_transfer_fee_boundary_2022_04_29():
    m = FeeModel()
    before = m.cost("BUY", 10_000, date(2022, 4, 28), "stock").transfer
    after = m.cost("BUY", 10_000, date(2022, 4, 29), "stock").transfer
    assert before == pytest.approx(0.2)
    assert after == pytest.approx(0.1)


def test_etf_no_stamp_and_no_transfer_by_default():
    m = FeeModel()
    d = date(2026, 12, 25)
    buy = m.cost("BUY", 10_000, d, "etf")
    sell = m.cost("SELL", 10_000, d, "etf")
    assert buy.stamp == 0.0
    assert sell.stamp == 0.0
    assert buy.transfer == 0.0
    assert sell.transfer == 0.0
    assert buy.commission == pytest.approx(5.0)
    assert buy.slippage == pytest.approx(2.0)
    assert buy.total + sell.total == pytest.approx(14.0)
    assert m.round_trip_cost(10_000, d, "etf") / 10_000 == pytest.approx(0.0014)
