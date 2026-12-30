"""持仓期质量四件套（SPEC-v1.6.2 §2）：只看持仓时间的仓位净年化、同期基准、满仓持仓回撤与覆盖度。

纯函数模块：不修改任何既有源码、不联网、不读写冻结文件。
口径要点：
- 原账户账本为「开盘买入、收盘卖出」，当日纯股票净盈亏 = Δnav_account − Δ累计现金利息；
- 当日持仓资金基数 base_t = invested_{t-1} + 当日开盘买入成交额（Modified Dietz：开盘现金流权重 1、收盘卖出权重 0）；
- 仅保留 base_t > 0 的交易日，空仓日从时间轴直接删除、不计息也不占分母天数。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

TRADING_DAYS_PER_YEAR = 242
CAL_DAYS_PER_YEAR = 365.25


def _as_1d_float(x: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    return arr


def max_drawdown_of_curve(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    return float(np.min(arr / peak - 1.0))


def compressed_holding_series(
    nav: Sequence[float],
    invested: Sequence[float],
    buy_notional: Sequence[float],
    *,
    initial_cash: float = 200_000.0,
    cash_interest_cum: Sequence[float] | None = None,
    interest_daily: Sequence[float] | None = None,
) -> dict[str, Any]:
    """剥离现金利息并提取「有持仓交易日」的逐日收益率序列。"""
    nav_a = _as_1d_float(nav, "nav")
    inv_a = _as_1d_float(invested, "invested")
    buy_a = _as_1d_float(buy_notional, "buy_notional")
    n = len(nav_a)
    if len(inv_a) != n or len(buy_a) != n or n == 0:
        raise ValueError("nav, invested, buy_notional must be non-empty and equal length")
    if (nav_a <= 0).any():
        raise ValueError("nav must be positive")

    if cash_interest_cum is not None and interest_daily is not None:
        raise ValueError("pass either cash_interest_cum or interest_daily, not both")
    if cash_interest_cum is not None:
        cint = _as_1d_float(cash_interest_cum, "cash_interest_cum")
        if len(cint) != n:
            raise ValueError("cash_interest_cum length mismatch")
        interest = np.diff(np.concatenate([[0.0], cint]))
    elif interest_daily is not None:
        interest = _as_1d_float(interest_daily, "interest_daily")
        if len(interest) != n:
            raise ValueError("interest_daily length mismatch")
    else:
        interest = np.zeros(n, dtype=float)

    nav_prev = np.concatenate([[float(initial_cash)], nav_a[:-1]])
    inv_prev = np.concatenate([[0.0], inv_a[:-1]])
    p_stock = (nav_a - nav_prev) - interest

    base = inv_prev + buy_a
    active = base > 1e-6
    r_pos = np.zeros(n, dtype=float)
    r_pos[active] = p_stock[active] / base[active]

    return {
        "n": n,
        "active": active,
        "base": base,
        "p_stock": p_stock,
        "r_pos": r_pos,
        "interest": interest,
        "inv": inv_a,
    }


def holding_cagr_from_mask(
    p_stock: np.ndarray,
    base: np.ndarray,
    mask: np.ndarray,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float | int]:
    """在给定掩码日集合上计算时间压缩复利年化与压缩曲线最大回撤。"""
    m = np.asarray(mask, dtype=bool)
    ps = np.asarray(p_stock, dtype=float)[m]
    bs = np.asarray(base, dtype=float)[m]
    if m.sum() > 0 and (bs <= 0).any():
        raise ValueError("mask includes days with non-positive capital base")
    d_hold = int(m.sum())
    if d_hold == 0:
        return {"d_hold": 0, "mult": 1.0, "holding_cagr": 0.0, "holding_mdd": 0.0}
    rets = ps / bs
    mult = float(np.prod(1.0 + rets))
    if mult <= 0:
        return {"d_hold": d_hold, "mult": mult, "holding_cagr": -1.0, "holding_mdd": -1.0}
    cagr = mult ** (trading_days / d_hold) - 1.0
    curve = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    return {"d_hold": d_hold, "mult": mult, "holding_cagr": float(cagr), "holding_mdd": max_drawdown_of_curve(curve)}


def natural_days_in_active_spans(dates: Sequence[Any], active: np.ndarray) -> int:
    """各段连续 active 区间首日至末日的自然日跨度之和（排除段与段之间的空仓间隔）。"""
    ds = pd_to_datetime_array(dates)
    act = np.asarray(active, dtype=bool)
    total = 0
    start_idx: int | None = None
    for i in range(len(act)):
        if act[i] and start_idx is None:
            start_idx = i
        end_here = act[i] and (i + 1 == len(act) or not act[i + 1])
        if end_here and start_idx is not None:
            total += int((ds[i] - ds[start_idx]) / np.timedelta64(1, "D"))
            start_idx = None
    return total


def pd_to_datetime_array(dates: Sequence[Any]) -> np.ndarray:
    return np.asarray(dates, dtype="datetime64[D]")


def compute_holding_metrics(
    *,
    nav: Sequence[float],
    invested: Sequence[float],
    buy_notional: Sequence[float],
    dates: Sequence[Any],
    initial_cash: float = 200_000.0,
    cash_interest_cum: Sequence[float] | None = None,
    interest_daily: Sequence[float] | None = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    s = compressed_holding_series(
        nav, invested, buy_notional,
        initial_cash=initial_cash,
        cash_interest_cum=cash_interest_cum,
        interest_daily=interest_daily,
    )
    active = s["active"]
    base = s["base"]
    p_stock = s["p_stock"]
    h = holding_cagr_from_mask(p_stock, base, active, trading_days)
    n_cal = natural_days_in_active_spans(dates, active)
    mult = float(h["mult"])
    cagr_cal = mult ** (CAL_DAYS_PER_YEAR / n_cal) - 1.0 if n_cal > 0 and mult > 0 else 0.0
    n_days = int(s["n"])
    idle_mask = ~active
    max_idle_p = float(np.max(np.abs(p_stock[idle_mask]))) if idle_mask.any() else 0.0
    return {
        "holding_cagr_242": float(h["holding_cagr"]),
        "holding_cagr_cal365": float(cagr_cal),
        "holding_mdd": float(h["holding_mdd"]),
        "mult_total": mult,
        "d_hold": int(h["d_hold"]),
        "n_days": n_days,
        "n_cal_hold": int(n_cal),
        "time_in_market": float(h["d_hold"] / n_days) if n_days else 0.0,
        "u_invested_over_cash_init": float(s["inv"].mean() / initial_cash) if n_days else 0.0,
        "total_stock_pnl": float(p_stock.sum()),
        "max_idle_day_p_stock_abs": max_idle_p,
    }


def benchmark_cagr_on_mask(
    bench_daily_ret: Sequence[float],
    mask: np.ndarray,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float | int]:
    """只在给定持仓日上统计基准收益（要求传入的 bench_daily_ret 已对齐且掩码内无 NaN）。"""
    b = _as_1d_float(bench_daily_ret, "bench_daily_ret")
    m = np.asarray(mask, dtype=bool)
    if len(b) != len(m):
        raise ValueError("bench_daily_ret and mask length mismatch")
    vals = b[m]
    if len(vals) and not np.isfinite(vals).all():
        raise ValueError("bench_daily_ret contains non-finite values inside mask")
    n = int(m.sum())
    if n == 0:
        return {"d_bench": 0, "bench_cagr": 0.0}
    mult = float(np.prod(1.0 + vals))
    cagr = mult ** (trading_days / n) - 1.0 if mult > 0 else -1.0
    return {"d_bench": n, "bench_cagr": float(cagr)}


def roic_ann_from_arrays(
    pnl: Sequence[float],
    entry_amount: Sequence[float],
    holding_days: Sequence[float],
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """项目原单利资金占用年化公式：Σpnl / Σ(entry_amount × holding_days) × 242。"""
    p = _as_1d_float(pnl, "pnl")
    e = _as_1d_float(entry_amount, "entry_amount")
    d = _as_1d_float(holding_days, "holding_days")
    cap_days = float(np.sum(e * d))
    return float(np.sum(p) / cap_days * trading_days) if cap_days > 0 else 0.0


def classify_holding_quality(
    *,
    excess_cagr_300: float,
    excess_cagr_1000: float | None,
    d_hold: int,
    n_indep_weeks: int,
    account_cagr10: float,
    holding_cagr_242: float,
) -> str:
    """SPEC-v1.6.2 §3.3 持仓质量横向参考标签（描述性）。

    持仓赚钱既要跑赢同期基准，也必须跑赢主仓 10% 机会成本本身；否则即使略胜指数，
    只要账户账面年化高于持仓年化（靠闲置 10% 利息垫高），就归为闲钱利息托底。
    """
    b1 = (
        holding_cagr_242 > 0.10
        and excess_cagr_300 > 0.0
        and (excess_cagr_1000 is None or excess_cagr_1000 > 0.0)
    )
    b2 = n_indep_weeks >= 30 and d_hold >= 300
    if b1 and b2:
        return "Stock-Beats-Bench"
    if holding_cagr_242 <= 0.10 and account_cagr10 > holding_cagr_242:
        return "Interest-Carried"
    if b1 and not b2:
        return "Sparse-Hot"
    return "Below-Bench"
