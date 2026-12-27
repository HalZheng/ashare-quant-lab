from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

AssetType = Literal["stock", "etf"]

STAMP_CUTOFF = date(2023, 8, 28)
TRANSFER_CUTOFF = date(2022, 4, 29)


@dataclass(frozen=True)
class FeeBreakdown:
    commission: float
    stamp: float
    transfer: float
    slippage: float

    @property
    def total(self) -> float:
        return self.commission + self.stamp + self.transfer + self.slippage


@dataclass(frozen=True)
class FeeModel:
    """Historical fee model for A-share stocks and on-exchange ETFs.

    Defaults follow SPEC-v1.4 section 3.5. Commission is per side with a
    5 CNY minimum. Stamp duty is sell-side only for stocks. Transfer fee is
    both sides for stocks; ETF transfer fee is configurable and defaults to 0
    until Phase 0 verifies the exchange rule.
    """

    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_before: float = 0.001
    stamp_after: float = 0.0005
    transfer_before: float = 0.00002
    transfer_after: float = 0.00001
    slippage_stock: float = 0.0005
    slippage_etf: float = 0.0002
    etf_stamp_rate: float = 0.0
    etf_transfer_rate: float = 0.0

    def commission(self, amount: float) -> float:
        if amount <= 0:
            return 0.0
        return max(self.min_commission, self.commission_rate * amount)

    def stamp(self, side: str, amount: float, trade_date: date, asset: AssetType) -> float:
        if amount <= 0 or side.upper() != "SELL":
            return 0.0
        if asset == "etf":
            return self.etf_stamp_rate * amount
        rate = self.stamp_before if trade_date < STAMP_CUTOFF else self.stamp_after
        return rate * amount

    def transfer(self, amount: float, trade_date: date, asset: AssetType) -> float:
        if amount <= 0:
            return 0.0
        if asset == "etf":
            return self.etf_transfer_rate * amount
        rate = self.transfer_before if trade_date < TRANSFER_CUTOFF else self.transfer_after
        return rate * amount

    def slippage(self, amount: float, asset: AssetType) -> float:
        if amount <= 0:
            return 0.0
        rate = self.slippage_stock if asset == "stock" else self.slippage_etf
        return rate * amount

    def cost(self, side: str, amount: float, trade_date: date, asset: AssetType = "stock") -> FeeBreakdown:
        return FeeBreakdown(
            commission=self.commission(amount),
            stamp=self.stamp(side, amount, trade_date, asset),
            transfer=self.transfer(amount, trade_date, asset),
            slippage=self.slippage(amount, asset),
        )

    def round_trip_cost(self, amount: float, trade_date: date, asset: AssetType = "stock") -> float:
        return (
            self.cost("BUY", amount, trade_date, asset).total
            + self.cost("SELL", amount, trade_date, asset).total
        )
