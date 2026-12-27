from datetime import date

import pytest

from aql.ledger import Ledger
from aql.nav import summarize_nav
from aql.types import NavPoint


def test_buy_mark_sell_no_dividend():
    led = Ledger(100_000)
    d0, d1, d2 = date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23)
    trade = led.buy("600000", d0, price=10.0, budget=10_000, adj_price=10.0)
    assert trade is not None and trade.shares == 1000
    assert led.cash_account == pytest.approx(100_000 - 10_000 - 10.1)

    p0 = led.mark(d0, {"600000": (10.0, 10.0)})
    assert p0.nav_account == pytest.approx(99_989.9)
    assert p0.nav_adj == pytest.approx(99_989.9)

    p1 = led.mark(d1, {"600000": (11.0, 11.0)})
    assert p1.nav_account == pytest.approx(100_989.9)
    assert p1.nav_adj == pytest.approx(100_989.9)

    sell = led.sell("600000", d2, price=11.0, adj_price=11.0)
    assert sell is not None
    assert led.positions == {}
    assert led.realized_pnl == pytest.approx(973.79)
    assert led.cash_account == pytest.approx(100_973.79)
    assert led.trading_pnl({}) == pytest.approx(973.79)


def test_dividend_nav_account_vs_nav_adj():
    led = Ledger(100_000)
    d0, d1, d2 = date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23)
    led.buy("600000", d0, price=10.0, budget=10_000, adj_price=10.0)
    net = led.apply_dividend("600000", cash_per_share=1.0, tax_rate=0.10)
    assert net == pytest.approx(900.0)
    assert led.dividend_tax_paid == pytest.approx(100.0)

    p = led.mark(d1, {"600000": (9.0, 10.0)})
    assert p.nav_adj == pytest.approx(99_989.9)
    assert p.nav_account == pytest.approx(99_889.9)
    assert p.nav_adj - p.nav_account == pytest.approx(100.0)

    led.sell("600000", d2, price=9.0, adj_price=10.0)
    assert led.cash_adj == pytest.approx(99_975.81)
    assert led.cash_account == pytest.approx(99_875.81)
    assert led.cash_adj - led.cash_account == pytest.approx(100.0)


def test_split_adjusts_shares_only_for_account_nav():
    led = Ledger(100_000)
    d0, d1 = date(2026, 12, 21), date(2026, 12, 22)
    # adj_price is already split-adjusted (5.0), raw price is 10.0
    led.buy("600000", d0, price=10.0, budget=10_000, adj_price=5.0)
    assert led.apply_split("600000", 1.0) == 2000
    p = led.mark(d1, {"600000": (5.0, 5.0)})
    assert p.nav_adj == pytest.approx(99_989.9)
    assert p.nav_account == pytest.approx(99_989.9)


def test_cash_interest():
    led = Ledger(100_000)
    led.accrue_cash_interest(0.0242, days=1)
    assert led.cash_account == pytest.approx(100_010.0)
    assert led.cash_adj == pytest.approx(100_010.0)


def test_lot_size_and_insufficient_cash():
    led = Ledger(100_000)
    t = led.buy("600000", date(2026, 12, 21), price=33.0, budget=10_000, adj_price=33.0)
    assert t is not None and t.shares == 300 and t.amount == pytest.approx(9_900.0)

    small = Ledger(1_000)
    assert small.buy("600000", date(2026, 12, 21), price=10.0, budget=10_000, adj_price=10.0) is None


def test_summarize_nav():
    points = [
        NavPoint(date(2026, 12, 21), 100.0, 100.0, 100.0, 0.0, 0.0),
        NavPoint(date(2026, 12, 22), 120.0, 120.0, 0.0, 120.0, 1.0),
        NavPoint(date(2026, 12, 23), 90.0, 90.0, 0.0, 90.0, 1.0),
        NavPoint(date(2026, 12, 24), 110.0, 110.0, 0.0, 110.0, 1.0),
    ]
    s = summarize_nav(points, initial_cash=100.0)
    assert s["final_nav"] == pytest.approx(110.0)
    assert s["total_return"] == pytest.approx(0.10)
    assert s["mdd_nav"] == pytest.approx(-0.25)
    assert s["avg_utilization"] == pytest.approx(0.75)
