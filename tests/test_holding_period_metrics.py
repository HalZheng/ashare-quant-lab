"""持仓期质量四件套单元测试（纯离线合成数据，不读全量面板）。"""

from __future__ import annotations

import numpy as np
import pytest

from aql.analysis.holding_period_metrics import (
    benchmark_cagr_on_mask,
    classify_holding_quality,
    compute_holding_metrics,
    max_drawdown_of_curve,
    natural_days_in_active_spans,
    roic_ann_from_arrays,
)


def _ramp(start: str, n: int) -> np.ndarray:
    start_d = np.datetime64(start, "D")
    return start_d + np.arange(n, dtype="timedelta64[D]")


def test_pure_stock_cagr_10pct_over_242_days():
    """买一次持有 242 个交易日，最后一日收盘清仓：持仓市值按日复利增长，持仓期净年化应精确为 10%。"""
    n = 242
    r_daily = 1.10 ** (1.0 / 242.0) - 1.0
    nav = np.zeros(n)
    inv = np.zeros(n)
    buy = np.zeros(n)
    nav_prev, inv_prev = 200_000.0, 0.0
    for t in range(n):
        b = 20_000.0 if t == 0 else 0.0
        buy[t] = b
        p_stock_t = (inv_prev + b) * r_daily
        nav[t] = nav_prev + p_stock_t
        inv[t] = 0.0 if t == n - 1 else (inv_prev + b) + p_stock_t
        nav_prev, inv_prev = nav[t], inv[t]

    m = compute_holding_metrics(
        nav=nav, invested=inv, buy_notional=buy, dates=_ramp("2020-01-01", n),
        initial_cash=200_000.0, interest_daily=np.zeros(n),
    )
    assert m["d_hold"] == n
    assert m["holding_cagr_242"] == pytest.approx(0.10, rel=1e-12)
    assert m["holding_mdd"] == pytest.approx(0.0, abs=1e-12)


def test_idle_days_skipped_and_excluded_from_d_hold():
    """两段各 121 个持仓日（合计 242 天），中间夹 258 天纯空仓：空仓日不占时间也不影响复利年化。"""
    r = 1.21 ** (1.0 / 242.0) - 1.0  # 每日精确收益 r，使 242 个持仓日总乘数恰为 1.21（+21%）
    n_total = 121 + 258 + 121  # 500 天
    nav = np.zeros(n_total)
    inv = np.zeros(n_total)
    buy = np.zeros(n_total)
    nav_prev, inv_prev = 200_000.0, 0.0
    for t in range(n_total):
        in_seg = (0 <= t < 121) or (379 <= t < 500)
        b = 20_000.0 if t in (0, 379) else 0.0
        buy[t] = b
        p_stock_t = (inv_prev + b) * r if in_seg else 0.0
        nav[t] = nav_prev + p_stock_t
        is_close_day = t in (120, 499)
        inv[t] = 0.0 if is_close_day else (inv_prev + b) + p_stock_t
        nav_prev, inv_prev = nav[t], inv[t]

    m = compute_holding_metrics(
        nav=nav, invested=inv, buy_notional=buy, dates=_ramp("2020-01-01", n_total),
        initial_cash=200_000.0, interest_daily=np.zeros(n_total),
    )
    assert m["d_hold"] == 242
    assert m["holding_cagr_242"] == pytest.approx(0.21, rel=1e-12)
    assert m["max_idle_day_p_stock_abs"] == 0.0
    assert m["time_in_market"] == pytest.approx(242 / n_total)


def test_interest_is_stripped_not_counted_as_stock_return():
    n = 242
    cash_interest_cum = np.cumsum(np.full(n, 200_000.0 * (0.10 / 242.0)))
    nav = 200_000.0 + cash_interest_cum
    m = compute_holding_metrics(
        nav=nav, invested=np.zeros(n), buy_notional=np.zeros(n),
        dates=_ramp("2020-01-01", n), initial_cash=200_000.0, cash_interest_cum=cash_interest_cum,
    )
    assert m["holding_cagr_242"] == pytest.approx(0.0, abs=1e-12)
    assert m["total_stock_pnl"] == pytest.approx(0.0, abs=1e-6)


def test_holding_mdd_known_drawdown():
    assert max_drawdown_of_curve(np.array([1.0, 1.1, 0.88, 1.0])) == pytest.approx(-0.2, rel=1e-12)


def test_benchmark_cagr_and_roic_formulas():
    b = np.full(242, 1.10 ** (1.0 / 242.0) - 1.0)
    res = benchmark_cagr_on_mask(b, np.ones(242, dtype=bool))
    assert res["bench_cagr"] == pytest.approx(0.10, rel=1e-9)
    roic = roic_ann_from_arrays(pnl=[1_000.0], entry_amount=[10_000.0], holding_days=[121.0])
    assert roic == pytest.approx(0.20, rel=1e-12)


def test_natural_day_span_excludes_idle_gap():
    dates = _ramp("2020-01-01", 60)
    active = np.zeros(60, dtype=bool)
    active[0:10] = True  # 1月1日~1月10日（跨度 9 天）
    active[40:50] = True  # 2月10日~2月19日（跨度 9 天）
    assert natural_days_in_active_spans(dates, active) == 18


def test_classify_holding_quality_labels():
    assert classify_holding_quality(
        excess_cagr_300=0.30, excess_cagr_1000=0.20, d_hold=1094, n_indep_weeks=35,
        account_cagr10=0.13, holding_cagr_242=0.69,
    ) == "Stock-Beats-Bench"
    # PEAD 实际形态：持仓净年化仅 4.47%（虽略高于沪深300持仓年化 1.6%，但远低于主仓 10%），账户 9.74% 靠利息垫高
    assert classify_holding_quality(
        excess_cagr_300=0.0287, excess_cagr_1000=None, d_hold=3858, n_indep_weeks=96,
        account_cagr10=0.0974, holding_cagr_242=0.0447,
    ) == "Interest-Carried"
    assert classify_holding_quality(
        excess_cagr_300=0.50, excess_cagr_1000=0.30, d_hold=60, n_indep_weeks=10,
        account_cagr10=0.11, holding_cagr_242=1.5,
    ) == "Sparse-Hot"
    assert classify_holding_quality(
        excess_cagr_300=-0.02, excess_cagr_1000=None, d_hold=500, n_indep_weeks=35,
        account_cagr10=0.03, holding_cagr_242=0.04,
    ) == "Below-Bench"
