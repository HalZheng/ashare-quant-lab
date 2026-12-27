from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from typing import Iterable


class TradingCalendar:
    """Exchange trading calendar with T+H helpers.

    Semantics used by SPEC-v1.4:
      T      = signal day (last trading day of an ISO week)
      T+1    = entry day (next trading day open)
      T+H    = exit day  (H-th trading day after T, close)
    """

    def __init__(self, dates: Iterable[date]):
        self._dates = sorted(set(dates))
        if not self._dates:
            raise ValueError("empty trading calendar")
        self._set = set(self._dates)

    @property
    def dates(self) -> list[date]:
        return list(self._dates)

    def __len__(self) -> int:
        return len(self._dates)

    def __contains__(self, d: date) -> bool:
        return d in self._set

    def is_trading_day(self, d: date) -> bool:
        return d in self._set

    def next_trading_day(self, d: date, n: int = 1) -> date:
        """Strictly after d; n=1 gives T+1."""
        if n <= 0:
            raise ValueError("n must be positive")
        i = bisect_right(self._dates, d)
        j = i + n - 1
        if j >= len(self._dates):
            raise IndexError(f"no trading day after {d} for n={n}")
        return self._dates[j]

    def prev_trading_day(self, d: date, n: int = 1) -> date:
        """Strictly before d; n=1 gives T-1."""
        if n <= 0:
            raise ValueError("n must be positive")
        i = bisect_left(self._dates, d) - 1
        j = i - n + 1
        if j < 0:
            raise IndexError(f"no trading day before {d} for n={n}")
        return self._dates[j]

    def add_trading_days(self, d: date, n: int) -> date:
        if n == 0:
            return d
        if n > 0:
            return self.next_trading_day(d, n)
        return self.prev_trading_day(d, -n)

    def week_last_trading_day(self, d: date) -> date:
        """Last trading day in the ISO week containing d."""
        monday = d - timedelta(days=d.weekday())
        sunday = monday + timedelta(days=6)
        i = bisect_left(self._dates, monday)
        j = bisect_right(self._dates, sunday)
        if i >= j:
            raise IndexError(f"no trading day in ISO week of {d}")
        return self._dates[j - 1]

    def trading_days(self, start: date, end: date) -> list[date]:
        """Inclusive range [start, end]."""
        i = bisect_left(self._dates, start)
        j = bisect_right(self._dates, end)
        return self._dates[i:j]

    @staticmethod
    def week_id(d: date) -> str:
        iso = d.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"

    @classmethod
    def from_akshare(cls) -> "TradingCalendar":
        import akshare as ak  # lazy import

        df = ak.calendar_trade_date_hist_sina()
        dates = [d if isinstance(d, date) else date.fromisoformat(str(d)) for d in df["trade_date"]]
        return cls(dates)
