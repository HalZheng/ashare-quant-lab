from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from .fees import AssetType, FeeModel
from .types import NavPoint, Trade


@dataclass
class Position:
    code: str
    shares: int
    entry_date: date
    entry_raw_price: float
    entry_adj_price: float
    entry_amount: float
    entry_fees: float = 0.0
    asset: AssetType = "stock"
    signal_id: str = ""
    dividends_net: float = 0.0
    dividend_tax: float = 0.0
    split_factor: float = 1.0

    def adj_value(self, adj_close: float) -> float:
        return self.entry_amount * adj_close / self.entry_adj_price

    def raw_value(self, raw_close: float) -> float:
        return self.shares * raw_close


@dataclass
class Ledger:
    """Dual-NAV ledger.

    NAV_adj follows adjusted prices (total-return-like, no cash dividends).
    NAV_account follows raw prices plus after-tax cash dividends.
    Both share the same trade ledger and fee model.
    """

    initial_cash: float
    fee_model: FeeModel = field(default_factory=FeeModel)
    cash_adj: float = field(init=False)
    cash_account: float = field(init=False)
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    dividends_gross: float = 0.0
    dividends_net: float = 0.0
    dividend_tax_paid: float = 0.0
    cash_interest_adj: float = 0.0
    cash_interest_account: float = 0.0
    _trade_seq: int = 0

    def __post_init__(self) -> None:
        self.cash_adj = float(self.initial_cash)
        self.cash_account = float(self.initial_cash)

    def _next_trade_id(self) -> str:
        self._trade_seq += 1
        return f"T{self._trade_seq:06d}"

    def buy(
        self,
        code: str,
        trade_date: date,
        price: float,
        budget: float,
        adj_price: float,
        asset: AssetType = "stock",
        signal_id: str = "",
        lot: int = 100,
    ) -> Optional[Trade]:
        if price <= 0 or budget <= 0:
            return None
        shares = int(budget // (price * lot)) * lot
        available = min(self.cash_adj, self.cash_account)
        while shares > 0:
            amount = shares * price
            fees = self.fee_model.cost("BUY", amount, trade_date, asset)
            if amount + fees.total <= available + 1e-9:
                break
            shares -= lot
        if shares <= 0:
            return None

        amount = shares * price
        fees = self.fee_model.cost("BUY", amount, trade_date, asset)
        total = amount + fees.total
        self.cash_adj -= total
        self.cash_account -= total
        self.fees_paid += fees.total
        self.positions[code] = Position(
            code=code,
            shares=shares,
            entry_date=trade_date,
            entry_raw_price=price,
            entry_adj_price=adj_price,
            entry_amount=amount,
            entry_fees=fees.total,
            asset=asset,
            signal_id=signal_id,
        )
        trade = Trade(
            trade_id=self._next_trade_id(),
            signal_id=signal_id,
            code=code,
            side="BUY",
            trade_date=trade_date,
            price=price,
            shares=shares,
            amount=amount,
            commission=fees.commission,
            stamp=fees.stamp,
            transfer=fees.transfer,
            slippage=fees.slippage,
            cash_flow=-total,
        )
        self.trades.append(trade)
        return trade

    def sell(self, code: str, trade_date: date, price: float, adj_price: float) -> Optional[Trade]:
        pos = self.positions.pop(code, None)
        if pos is None:
            return None
        raw_proceeds = pos.shares * price
        adj_value = pos.adj_value(adj_price)
        fees = self.fee_model.cost("SELL", raw_proceeds, trade_date, pos.asset)
        self.cash_adj += adj_value - fees.total
        self.cash_account += raw_proceeds - fees.total
        self.fees_paid += fees.total
        self.realized_pnl += raw_proceeds - fees.total - pos.entry_amount - pos.entry_fees
        trade = Trade(
            trade_id=self._next_trade_id(),
            signal_id=pos.signal_id,
            code=code,
            side="SELL",
            trade_date=trade_date,
            price=price,
            shares=pos.shares,
            amount=raw_proceeds,
            commission=fees.commission,
            stamp=fees.stamp,
            transfer=fees.transfer,
            slippage=fees.slippage,
            cash_flow=raw_proceeds - fees.total,
        )
        self.trades.append(trade)
        return trade

    def apply_dividend(self, code: str, cash_per_share: float, tax_rate: float) -> float:
        pos = self.positions.get(code)
        if pos is None or cash_per_share <= 0:
            return 0.0
        gross = pos.shares * cash_per_share
        tax = gross * tax_rate
        net = gross - tax
        self.cash_account += net
        pos.dividends_net += net
        pos.dividend_tax += tax
        self.dividends_gross += gross
        self.dividends_net += net
        self.dividend_tax_paid += tax
        return net

    def apply_split(self, code: str, split_ratio: float) -> int:
        pos = self.positions.get(code)
        if pos is None or split_ratio <= 0:
            return 0
        factor = 1.0 + split_ratio
        pos.shares = int(round(pos.shares * factor))
        pos.split_factor *= factor
        return pos.shares

    def accrue_cash_interest(self, annual_rate: float, days: int = 1, a: int = 242) -> None:
        ia = self.cash_adj * annual_rate * days / a
        ib = self.cash_account * annual_rate * days / a
        self.cash_adj += ia
        self.cash_account += ib
        self.cash_interest_adj += ia
        self.cash_interest_account += ib

    def mark(self, trade_date: date, prices: dict[str, tuple[float, float]]) -> NavPoint:
        adj_value = 0.0
        raw_value = 0.0
        for code, pos in self.positions.items():
            raw_close, adj_close = prices[code]
            adj_value += pos.adj_value(adj_close)
            raw_value += pos.raw_value(raw_close)
        nav_adj = self.cash_adj + adj_value
        nav_account = self.cash_account + raw_value
        exposure = raw_value / nav_account if nav_account else 0.0
        return NavPoint(
            trade_date=trade_date,
            nav_adj=nav_adj,
            nav_account=nav_account,
            cash=self.cash_account,
            invested=raw_value,
            exposure=exposure,
        )

    def trading_pnl(self, prices: dict[str, tuple[float, float]]) -> float:
        """Account trading P&L: realized + unrealized + net dividends (no cash interest)."""
        unrealized = 0.0
        for code, pos in self.positions.items():
            raw_close, _ = prices[code]
            unrealized += pos.raw_value(raw_close) - pos.entry_amount - pos.entry_fees
        return self.realized_pnl + unrealized + self.dividends_net
