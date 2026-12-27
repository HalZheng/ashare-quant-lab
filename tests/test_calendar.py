from datetime import date

import pytest

from aql.calendar import TradingCalendar

DATES = [
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
    date(2024, 1, 9),
    date(2024, 1, 10),
    date(2024, 1, 11),
    date(2024, 1, 12),
]


@pytest.fixture()
def cal():
    return TradingCalendar(DATES)


def test_next_prev_and_add(cal):
    assert cal.next_trading_day(date(2024, 1, 5)) == date(2024, 1, 8)
    assert cal.prev_trading_day(date(2024, 1, 8)) == date(2024, 1, 5)
    assert cal.add_trading_days(date(2024, 1, 2), 3) == date(2024, 1, 5)
    assert cal.add_trading_days(date(2024, 1, 8), -2) == date(2024, 1, 4)


def test_week_helpers(cal):
    assert cal.week_last_trading_day(date(2024, 1, 3)) == date(2024, 1, 5)
    assert cal.week_last_trading_day(date(2024, 1, 9)) == date(2024, 1, 12)
    assert cal.week_id(date(2024, 1, 3)) == "2024-W01"


def test_range_and_bounds(cal):
    assert cal.trading_days(date(2024, 1, 4), date(2024, 1, 9)) == [
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 8),
        date(2024, 1, 9),
    ]
    with pytest.raises(IndexError):
        cal.next_trading_day(date(2024, 1, 12))
