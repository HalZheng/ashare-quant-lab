from __future__ import annotations

import math
from statistics import NormalDist
from typing import Hashable, Sequence

import numpy as np

TRADING_DAYS = 242


def mde(sigma: float, n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable effect for a two-sided mean test.

    MDE = (z_{1-alpha/2} + z_{power}) * sigma / sqrt(n)
    """
    if n <= 0 or sigma < 0:
        raise ValueError("n must be positive and sigma non-negative")
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return z * sigma / math.sqrt(n)


def cagr(nav_start: float, nav_end: float, n_days: int, a: int = TRADING_DAYS) -> float:
    if nav_start <= 0 or nav_end <= 0 or n_days <= 0:
        raise ValueError("nav values and n_days must be positive")
    return (nav_end / nav_start) ** (a / n_days) - 1.0


def cagr_cash(daily_rates: Sequence[float], a: int = TRADING_DAYS) -> float:
    rates = np.asarray(daily_rates, dtype=float)
    if len(rates) == 0:
        return float("nan")
    return float(np.prod(1.0 + rates) ** (a / len(rates)) - 1.0)


def utilization(n_events: int, p: float, h: int, c: float, a: int = TRADING_DAYS) -> float:
    """Average capital utilization for n non-overlapping H-day positions of size P."""
    if c <= 0:
        raise ValueError("c must be positive")
    return n_events * p * h / (a * c)


def required_edge_for_cagr(
    target: float,
    c: float,
    p: float,
    n_events: int,
    h: int,
    r_cash: float,
    a: int = TRADING_DAYS,
) -> float:
    """Per-position net return needed to reach target CAGR_NAV.

    Solves: n * P * e + (C - n * P * H / A) * r_cash = target * C
    """
    u = utilization(n_events, p, h, c, a)
    if u <= 0:
        raise ValueError("utilization must be positive")
    return (target - (1.0 - u) * r_cash) / (u * a / h)


def max_drawdown(nav: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown, returned as a negative number."""
    arr = np.asarray(nav, dtype=float)
    if len(arr) == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    dd = arr / peak - 1.0
    return float(dd.min())


def calmar(cagr_value: float, mdd: float) -> float:
    if mdd == 0:
        return float("inf")
    return cagr_value / abs(mdd)


def profit_factor(pnls: Sequence[float]) -> float:
    arr = np.asarray(pnls, dtype=float)
    gains = arr[arr > 0].sum()
    losses = -arr[arr < 0].sum()
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def payoff_ratio(pnls: Sequence[float]) -> float:
    arr = np.asarray(pnls, dtype=float)
    wins = arr[arr > 0]
    losses = -arr[arr < 0]
    if len(wins) == 0 or len(losses) == 0:
        return float("nan")
    return float(wins.mean() / losses.mean())


def cvar(values: Sequence[float], q: float = 0.05) -> float:
    """Mean of the worst q fraction (at least one observation)."""
    arr = np.sort(np.asarray(values, dtype=float))
    if len(arr) == 0:
        return float("nan")
    k = max(1, int(math.ceil(q * len(arr))))
    return float(arr[:k].mean())


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap CI for the mean. Returns (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    if len(v) != len(c):
        raise ValueError("values and clusters must have the same length")
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")

    uniq = np.unique(c)
    index_by_cluster = {k: np.flatnonzero(c == k) for k in uniq}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index_by_cluster[k] for k in draw])
        means[b] = v[idx].mean()
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(v.mean()), float(lo), float(hi)


def annualized_vol(daily_returns: Sequence[float], a: int = TRADING_DAYS) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(a))


def sharpe(daily_returns: Sequence[float], cash_rate_annual: float = 0.0, a: int = TRADING_DAYS) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if len(r) < 2:
        return float("nan")
    vol = r.std(ddof=1) * math.sqrt(a)
    if vol == 0:
        return float("nan")
    return float((r.mean() * a - cash_rate_annual) / vol)
