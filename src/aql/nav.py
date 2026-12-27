from __future__ import annotations

from typing import Sequence

import numpy as np

from .metrics import TRADING_DAYS, calmar, cagr, max_drawdown, sharpe
from .types import NavPoint


def summarize_nav(
    points: Sequence[NavPoint],
    initial_cash: float,
    a: int = TRADING_DAYS,
    cash_rate_annual: float = 0.0,
) -> dict:
    if len(points) < 2:
        raise ValueError("need at least two NAV points")
    navs = np.asarray([p.nav_account for p in points], dtype=float)
    navs_adj = np.asarray([p.nav_adj for p in points], dtype=float)
    n_days = len(points) - 1
    daily = np.diff(navs) / navs[:-1]

    util = np.asarray(
        [p.invested / p.nav_account if p.nav_account else 0.0 for p in points],
        dtype=float,
    )
    mdd = max_drawdown(navs)
    mdd_adj = max_drawdown(navs_adj)
    cagr_nav = cagr(navs[0], navs[-1], n_days, a)
    cagr_adj = cagr(navs_adj[0], navs_adj[-1], n_days, a)
    return {
        "n_days": n_days,
        "initial_cash": float(initial_cash),
        "final_nav": float(navs[-1]),
        "final_nav_adj": float(navs_adj[-1]),
        "total_return": float(navs[-1] / navs[0] - 1.0),
        "cagr_nav": float(cagr_nav),
        "cagr_adj": float(cagr_adj),
        "mdd_nav": float(mdd),
        "mdd_adj": float(mdd_adj),
        "calmar": float(calmar(cagr_nav, mdd)),
        "sharpe": float(sharpe(daily, cash_rate_annual, a)),
        "avg_utilization": float(util.mean()),
        "peak_utilization": float(util.max()),
    }
