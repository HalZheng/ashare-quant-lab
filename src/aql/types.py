from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Signal:
    module: str
    underlying: str
    signal_date: date
    rule_id: str
    params_hash: str = ""
    trigger: str = ""


@dataclass
class Trade:
    trade_id: str
    signal_id: str
    code: str
    side: str  # BUY / SELL
    trade_date: date
    price: float
    shares: int
    amount: float
    commission: float = 0.0
    stamp: float = 0.0
    transfer: float = 0.0
    slippage: float = 0.0
    cash_flow: float = 0.0


@dataclass
class Event:
    event_id: str
    module: str
    underlying: str
    signal_date: date
    entry_date: date
    exit_date: date
    h: int
    exit_reason: str
    return_net: float
    return_bench: float = 0.0
    cluster_week: str = ""


@dataclass
class NavPoint:
    trade_date: date
    nav_adj: float
    nav_account: float
    cash: float
    invested: float
    exposure: float
