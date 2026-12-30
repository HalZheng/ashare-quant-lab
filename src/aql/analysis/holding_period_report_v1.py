"""生成 SPEC-v1.6.2「持仓期质量四件套」基线与对照报告（只写新目录，不覆盖任何旧报告）。

复现：.venv/Scripts/python.exe -m aql.analysis.holding_period_report_v1
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import TRADING_DAYS, cagr, max_drawdown
from .holding_period_metrics import (
    benchmark_cagr_on_mask,
    classify_holding_quality,
    compressed_holding_series,
    holding_cagr_from_mask,
    natural_days_in_active_spans,
    roic_ann_from_arrays,
)
from .module_a_econ_pgrid import _reset_ctx_for_budget, build_context_and_signals
from .module_a_nav_account import simulate_account_portfolio
from .pead_backtest import load_ca

STUDY_VERSION = "aql.holding_period_report.v1.0.0"
OUT_DIR = Path("reports/holding_period_metrics_v1")
SPAN_YEARS = 17.0


def _load_index_daily_ret(path: str, dates: np.ndarray) -> np.ndarray:
    """加载指数收盘价对齐到交易日历，返回日收益率（未覆盖段填 0，另返回有效掩码）。"""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    s = df.set_index("date")["close"].sort_index().reindex(dates)
    valid = s.notna().to_numpy(dtype=bool).copy()
    filled = s.ffill().values
    ret = np.zeros(len(dates), dtype=float)
    ret[1:] = filled[1:] / filled[:-1] - 1.0
    valid[0] = False
    valid[1:] = valid[1:] & valid[:-1]
    return np.nan_to_num(ret, nan=0.0), valid


def _nav_with_main_interest(cash: np.ndarray, interest_orig: np.ndarray, inv: np.ndarray, initial_cash: float) -> np.ndarray:
    """把原账本现金利息替换为主仓 10%/242 日复利（与 v16_baseline_recalc 完全等价）。"""
    flow = (cash - interest_orig) - np.concatenate([[initial_cash], cash[:-1]])
    out = np.zeros(len(cash), dtype=float)
    cp = float(initial_cash)
    r = 0.10 / 242.0
    for i in range(len(cash)):
        cp = (cp + flow[i]) * (1.0 + r)
        out[i] = cp + inv[i]
    return out


def _eval_combo(
    *,
    nav: np.ndarray,
    invested: np.ndarray,
    buy_notional: np.ndarray,
    dates: np.ndarray,
    trades_summary: dict[str, Any],
    bench300: tuple[np.ndarray, np.ndarray],
    bench1000: tuple[np.ndarray, np.ndarray],
    cash_interest_cum: np.ndarray | None = None,
    interest_daily: np.ndarray | None = None,
    initial_cash: float = 200_000.0,
) -> dict[str, Any]:
    n = len(nav)
    cash = nav - invested
    if cash_interest_cum is not None:
        cint = np.asarray(cash_interest_cum, dtype=float)
        interest_orig = np.diff(np.concatenate([[0.0], cint]))
    else:
        assert interest_daily is not None
        interest_orig = np.asarray(interest_daily, dtype=float)

    nav10 = _nav_with_main_interest(cash, interest_orig, invested, initial_cash)
    cagr10 = float(cagr(nav10[0], nav10[-1], n - 1, TRADING_DAYS))
    mdd10 = float(max_drawdown(nav10))

    s = compressed_holding_series(nav, invested, buy_notional, initial_cash=initial_cash, interest_daily=interest_orig)
    active, base, p_stock = s["active"], s["base"], s["p_stock"]
    hc = holding_cagr_from_mask(p_stock, base, active, TRADING_DAYS)
    n_cal = natural_days_in_active_spans(dates, active)
    cagr_cal = hc["mult"] ** (365.25 / n_cal) - 1.0 if n_cal > 0 else 0.0

    # 沪深300全收益（2010 起全覆盖 active 区间）
    b300_r, b300_v = bench300
    assert b300_v[active].all(), "H00300 missing inside active days"
    bm300 = benchmark_cagr_on_mask(b300_r, active, TRADING_DAYS)
    exc300 = hc["holding_cagr"] - bm300["bench_cagr"]

    # 中证1000全收益（同交集口径：仅在双方均有报价的持仓日上重算策略与基准）
    b1000_r, b1000_v = bench1000
    m1000 = active & b1000_v
    h1000_win = holding_cagr_from_mask(p_stock, base, m1000, TRADING_DAYS) if m1000.sum() > 0 else None
    bm1000_win = benchmark_cagr_on_mask(b1000_r, m1000, TRADING_DAYS) if m1000.sum() > 0 else None
    exc1000 = (h1000_win["holding_cagr"] - bm1000_win["bench_cagr"]) if h1000_win is not None else None

    label_cls = classify_holding_quality(
        excess_cagr_300=exc300,
        excess_cagr_1000=exc1000,
        d_hold=int(hc["d_hold"]),
        n_indep_weeks=int(trades_summary["n_indep_weeks_signal"]),
        account_cagr10=cagr10,
        holding_cagr_242=float(hc["holding_cagr"]),
    )

    return {
        **trades_summary,
        "account": {
            "cagr_idle10": cagr10,
            "mdd_idle10": mdd10,
            "cagr_idle_shibor": float(cagr(nav[0], nav[-1], n - 1, TRADING_DAYS)),
            "mdd_idle_shibor": float(max_drawdown(nav)),
            "final_nav_idle10": float(nav10[-1]),
        },
        "holding_quality": {
            "holding_cagr_242": hc["holding_cagr"],
            "holding_cagr_cal365": cagr_cal,
            "holding_mdd": hc["holding_mdd"],
            "d_hold": int(hc["d_hold"]),
            "n_days": n,
            "time_in_market": float(hc["d_hold"] / n),
            "n_cal_hold": int(n_cal),
            "roic_ann": trades_summary.get("roic_ann"),
            "excess_cagr_300": exc300,
            "bench_cagr_300": bm300["bench_cagr"],
            "d_hold_1000_common": int(m1000.sum()),
            "holding_cagr_1000_win": h1000_win["holding_cagr"] if h1000_win else None,
            "bench_cagr_1000_win": bm1000_win["bench_cagr"] if bm1000_win else None,
            "excess_cagr_1000": exc1000,
        },
        "quality_label": label_cls,
        "selfcheck_pnl_err_abs": abs(float(p_stock.sum()) - float(trades_summary["sum_pnl"])),
    }


def run_report(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx, p_base, _, signals_by, _, _ = build_context_and_signals(
        "data/stocks/panel.parquet",
        "reports/module_a_datacare_v1/module_a_frozen_config.json",
        "data/stocks/special_treatment/special_treatment_intervals.parquet",
        verbose=False,
    )
    actions_by_code = load_ca()[0]
    dates = pd.to_datetime(ctx.cal_dates).astype("datetime64[ns]").values
    b300 = _load_index_daily_ret("data/index/H00300.parquet", dates)
    b1000 = _load_index_daily_ret("data/index/H00852.parquet", dates)

    ev = pd.read_parquet("reports/module_a_datacare_v1/module_a_events.parquet")
    ev = ev[ev["variant"] == "H3-MR-L"]
    weeks_by_h = {int(h): int(g["week_id"].nunique()) for h, g in ev.groupby("h")}

    v16_ref = json.loads(Path("reports/v16_baseline_recalc_v1/v16_baseline_recalc.json").read_text(encoding="utf-8"))["baseline_H3MR_L_H60"]
    v16_pgrid = json.loads(Path("reports/module_a_econ_pgrid_v1/module_a_econ_pgrid_report.json").read_text(encoding="utf-8"))["results"]

    combos: list[dict[str, Any]] = []
    selfcheck_max_err = 0.0
    pgrid_roic_err = 0.0
    h60_subperiods: dict[str, Any] = {}

    for P in (10_000.0, 20_000.0, 30_000.0, 50_000.0):
        p_cur = replace(p_base, budget=float(P), max_positions=max(1, int(p_base.initial_cash // P)))
        _reset_ctx_for_budget(ctx, p_cur)
        for h in (20, 45, 60, 90, 120):
            sigs = signals_by[("H3-MR-L", h)]
            outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
            res = simulate_account_portfolio(ctx, "H3-MR-L", h, sigs, outcomes, p_cur, Counter(), actions_by_code)
            nr, trs = res["nav_rows"], res["trades"]
            nav_s = np.array([r["nav_account"] for r in nr], dtype=float)
            inv = np.array([r["invested"] for r in nr], dtype=float)
            cint = np.array([r["cash_interest_cum"] for r in nr], dtype=float)

            buy_not = np.zeros(len(nr))
            dpos = {pd.Timestamp(r["date"]).normalize(): i for i, r in enumerate(nr)}
            for t in trs:
                buy_not[dpos[pd.Timestamp(t["entry_date"]).normalize()]] += float(t["entry_amount"])

            mean_net = float(np.mean([
                (t["proceeds"] - t["sell_fee"] + t["dividends_net"] - t["entry_amount"] - t["buy_fee"]) / t["entry_amount"]
                for t in trs
            ])) if trs else 0.0
            mean_hd = float(np.mean([t["holding_days"] for t in trs])) if trs else 0.0
            roic = roic_ann_from_arrays(
                [t["pnl"] for t in trs], [t["entry_amount"] for t in trs], [t["holding_days"] for t in trs], TRADING_DAYS
            )
            ref_roic = v16_pgrid[f"P{int(P)}"][f"H3-MR-L_H{h}"]["roic_ann_acct"]
            pgrid_roic_err = max(pgrid_roic_err, abs(roic - ref_roic))

            n_weeks_sig = weeks_by_h.get(h)
            if n_weeks_sig is None:
                n_weeks_sig = len({s.get("week_idx", s.get("week_id")) for s in sigs})
            tsum = {
                "P": float(P), "h": int(h), "n_trades": len(trs),
                "trades_per_year": len(trs) / SPAN_YEARS,
                "n_indep_weeks_signal": n_weeks_sig,
                "sum_pnl": float(sum(t["pnl"] for t in trs)),
                "mean_net": mean_net, "mean_holding_days": mean_hd, "roic_ann": roic,
                "u": float(np.mean(inv / p_cur.initial_cash)),
            }
            row = _eval_combo(
                nav=nav_s, invested=inv, buy_notional=buy_not, dates=dates, trades_summary=tsum,
                bench300=b300, bench1000=b1000, cash_interest_cum=cint,
            )

            if h == 60:
                ref = v16_ref[f"H3-MR-L_H60_P{int(P)}"]
                err_c = abs(row["account"]["cagr_idle10"] - ref["cagr_nav"])
                err_m = abs(row["account"]["mdd_idle10"] - ref["mdd_nav"])
                selfcheck_max_err = max(selfcheck_max_err, err_c, err_m)
                assert abs(row["trades_per_year"] - ref["trades_per_year"]) < 1e-12
                assert abs(row["u"] - ref["u"]) < 1e-12
                if P == 20_000.0:
                    p_stock_arr = np.diff(np.concatenate([[p_cur.initial_cash], nav_s])) - np.diff(np.concatenate([[0.0], cint]))
                    inv_prev = np.concatenate([[0.0], inv[:-1]])
                    base = inv_prev + buy_not
                    active = base > 1e-6
                    years = pd.DatetimeIndex(dates).year.values
                    for sname, mask_y in [
                        ("all_2010_2026", np.ones(len(dates), dtype=bool)),
                        ("2010_2018", years <= 2018),
                        ("2019_2026", years >= 2019),
                        ("ex_2017_2018", (years < 2017) | (years > 2018)),
                    ]:
                        m = active & mask_y
                        hs = holding_cagr_from_mask(p_stock_arr, base, m, TRADING_DAYS)
                        bm3 = benchmark_cagr_on_mask(b300[0], m & b300[1], TRADING_DAYS)
                        h60_subperiods[sname] = {
                            "d_hold": int(hs["d_hold"]),
                            "holding_cagr_242": hs["holding_cagr"],
                            "holding_mdd": hs["holding_mdd"],
                            "bench_cagr_300_same_days": bm3["bench_cagr"],
                        }
            combos.append(row)

    # PEAD 对照（只读现成文件，不改动原目录）
    pead_nav = pd.read_parquet("reports/pead_backtest_v1/pead_nav.parquet").sort_values("date").reset_index(drop=True)
    pead_tr = pd.read_parquet("reports/pead_backtest_v1/pead_trades.parquet")
    np_n = len(pead_nav)
    nav_p = pead_nav["nav"].values.astype(float)
    inv_p = pead_nav["invested"].values.astype(float)
    cash_p = pead_nav["cash"].values.astype(float)
    r_main = 0.10 / 242.0
    interest_p = cash_p * (r_main / (1.0 + r_main))
    buy_not_p = np.zeros(np_n)
    dpos_p = {pd.Timestamp(d).normalize(): i for i, d in enumerate(pead_nav["date"])}
    for _, t in pead_tr.iterrows():
        buy_not_p[dpos_p[pd.Timestamp(t["entry_date"]).normalize()]] += float(t["entry_amount"])
    dts_p = pd.to_datetime(pead_nav["date"]).astype("datetime64[ns]").values
    b300_p = _load_index_daily_ret("data/index/H00300.parquet", dts_p)
    b1000_p = _load_index_daily_ret("data/index/H00852.parquet", dts_p)
    weeks_p = int(pead_tr["week_id"].nunique()) if "week_id" in pead_tr.columns else int(len(pead_tr))
    pead_sum = {
        "P": 20_000.0, "h": 60, "n_trades": int(len(pead_tr)),
        "trades_per_year": float(len(pead_tr) / SPAN_YEARS),
        "n_indep_weeks_signal": weeks_p,
        "sum_pnl": float(pead_tr["pnl"].sum()),
        "mean_net": float(pead_tr["net_return"].mean()),
        "mean_holding_days": float(pead_tr["holding_days"].mean()),
        "roic_ann": roic_ann_from_arrays(pead_tr["pnl"], pead_tr["entry_amount"], pead_tr["holding_days"], TRADING_DAYS),
        "u": float(np.mean(inv_p / 200_000.0)),
    }
    pead_row = _eval_combo(
        nav=nav_p, invested=inv_p, buy_notional=buy_not_p, dates=dts_p, trades_summary=pead_sum,
        bench300=b300_p, bench1000=b1000_p, interest_daily=interest_p,
    )

    assert selfcheck_max_err < 1e-12, f"v16 baseline selfcheck failed: {selfcheck_max_err}"
    assert pgrid_roic_err < 1e-12, f"roic crosscheck failed: {pgrid_roic_err}"
    assert pead_row["selfcheck_pnl_err_abs"] < 1e-4, f"pead pnl reconciliation failed: {pead_row['selfcheck_pnl_err_abs']}"

    summary = {
        "study_version": STUDY_VERSION,
        "spec": "SPEC-v1.6.2.md",
        "elapsed_sec": round(time.time() - t0, 2),
        "selfcheck": {
            "v16_baseline_max_abs_err_cagr_mdd": selfcheck_max_err,
            "roic_vs_pgrid_max_abs_err": pgrid_roic_err,
            "baseline_h60_p2_pnl_reconciliation_abs_err": next(c["selfcheck_pnl_err_abs"] for c in combos if c["P"] == 20000.0 and c["h"] == 60),
            "pead_pnl_reconciliation_abs_err": pead_row["selfcheck_pnl_err_abs"],
        },
        "combos": combos,
        "h60_p2_subperiods": h60_subperiods,
        "pead_reference": pead_row,
        "reproduce": ".venv/Scripts/python.exe -m aql.analysis.holding_period_report_v1",
        "notes": [
            "只新增本目录，不改动任何冻结文件、SPEC 原文与旧报告；v1.4/v1.5/v1.6 已发布结论不追溯改判。",
            "持仓期净年化（holding_cagr_242）不含任何闲置现金利息，为时间压缩理想曲线增速，非真实 20 万账户年度收益。",
            "持仓期最大回撤（holding_mdd）为满仓在场压缩净值口径，账户低回撤主要来自低资金利用率（u）。",
            "中证1000全收益 H00852 自 2014-10-17 起，凡引用其年化均在同交集持仓日上重算策略持仓期净年化。",
        ],
    }

    (out_dir / "holding_period_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "holding_period_report.md").write_text(_render_md(summary), encoding="utf-8")
    return summary


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.2f}%"


def _render_md(s: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 持仓期净年化四件套：基线与对照报告（SPEC-v1.6.2）")
    lines.append("")
    lines.append(f"- 代码版本：`{s['study_version']}`；规则依据：`SPEC-v1.6.2.md`（双尺子增量规则）。")
    lines.append(f"- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.holding_period_report_v1`（本次耗时 {s['elapsed_sec']:.0f} 秒）。")
    lines.append("- 性质：**只新增评价口径报告，不改任何买卖规则，不追溯改判任何旧结论**。冻结规则文件与旧报告保持原样。")
    lines.append("")
    sc = s["selfcheck"]
    lines.append(
        f"- 自检对拍：还原旧口径（闲置 10%）与 v1.6 官方 JSON 最大差 `{sc['v16_baseline_max_abs_err_cagr_mdd']:.2e}`；"
        f"ROIC 与原 P 网格最大差 `{sc['roic_vs_pgrid_max_abs_err']:.2e}`；基线总股票盈亏对账差 `{sc['baseline_h60_p2_pnl_reconciliation_abs_err']:.2e}` 元；"
        f"PEAD 剥离利息盈亏对账差 `{sc['pead_pnl_reconciliation_abs_err']:.2e}` 元。"
    )
    lines.append("")

    base = next(c for c in s["combos"] if c["P"] == 20_000.0 and c["h"] == 60)
    hq = base["holding_quality"]
    lines.append("## 0. 一页纸结论（大白话）")
    lines.append("")
    lines.append(f"1. **你要的「仓位净年化」**：现行基线（P=2 万、持有 60 天）剪掉所有空仓日、不计一分钱闲置利息后，持仓期复利净年化 = **{_pct(hq['holding_cagr_242'])}**（自然日口径 {_pct(hq['holding_cagr_cal365'])}；单利资金占用口径 ROIC = {_pct(base['roic_ann'])}）。")
    lines.append(
        f"2. **是不是真本事**：在这批持仓日子里，沪深300全收益年化只有 **{_pct(hq['bench_cagr_300'])}**（超额 **+{hq['excess_cagr_300']*100:.2f} 个百分点**）；"
        f"中证1000全收益在同覆盖段（在场 {hq['d_hold_1000_common']} 个交易日）年化 **{_pct(hq['bench_cagr_1000_win'])}**，而策略同段持仓净年化 **{_pct(hq['holding_cagr_1000_win'])}**"
        f"（超额 **+{(hq['excess_cagr_1000'] or 0)*100:.2f} 个百分点**）→ 持仓赚钱主要是策略自己的本事，不是靠大盘普涨。标签：`{base['quality_label']}`。"
    )
    lines.append(
        f"3. **必须同时看的代价与覆盖**：满仓持仓口径最大回撤 = **{_pct(hq['holding_mdd'])}**（账户只亏 -8.01% 是因为平均只有约 12% 的资金在股票里）；"
        f"17 年里有持仓的交易日 = **{hq['d_hold']} 天（占 {hq['time_in_market']*100:.2f}%）**。"
    )
    lines.append(
        f"4. **账户收益对主仓 10% 的依赖**：同一批交易，闲置按主仓 10% 算账户年化 **{_pct(base['account']['cagr_idle10'])}**（回撤 {_pct(base['account']['mdd_idle10'])}）；"
        f"若闲置只按现金利率（Shibor）计息，账户年化 = **{_pct(base['account']['cagr_idle_shibor'])}**（回撤 {_pct(base['account']['mdd_idle_shibor'])}）"
        f"→ 账户最终落袋收益有一半以上取决于空仓资金在主仓能不能真赚到 10%。"
    )
    pe = s["pead_reference"]
    lines.append(
        f"5. **PEAD 对照（业绩预告）**：PEAD 有 **{pe['holding_quality']['time_in_market']*100:.1f}%** 的交易日手里都有股票，"
        f"但持仓期净年化只有 **{_pct(pe['holding_quality']['holding_cagr_242'])}**（同期沪深300全收益持仓年化 {_pct(pe['holding_quality']['bench_cagr_300'])}），"
        f"标签 `{pe['quality_label']}` → 新尺子一把照出它的股票仓位年化连主仓 10% 机会成本的一半都不到，账面年化主要靠闲置利息垫高。"
    )
    lines.append("")

    lines.append("## 1. 基线 H3-MR-L 全参数双口径总表（NAV_account，合并 CA 100%）")
    lines.append("")
    lines.append("| P(万) | H(交易日) | 成交笔数 | 信号独立周 | 一年笔数 | 账户年化(闲置10%) | 账户回撤(闲置10%) | 账户年化(闲置Shibor) | **持仓期净年化(242)** | 同期沪深300全收益年化 | 超额(沪深300) | 中证1000全收益超额(同交集) | **持仓期最大回撤** | 在场时间占比(天数) | 单笔均净收益 | 标签 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in s["combos"]:
        q = c["holding_quality"]
        ex1000 = f"{q['excess_cagr_1000']*100:+.2f}pp" if q["excess_cagr_1000"] is not None else "—"
        lines.append(
            f"| {c['P']/10000:.0f} | {c['h']} | {c['n_trades']} | {c['n_indep_weeks_signal']} | {c['trades_per_year']:.2f} | "
            f"{_pct(c['account']['cagr_idle10'])} | {_pct(c['account']['mdd_idle10'])} | {_pct(c['account']['cagr_idle_shibor'])} | "
            f"**{_pct(q['holding_cagr_242'])}** | {_pct(q['bench_cagr_300'])} | {q['excess_cagr_300']*100:+.2f}pp | {ex1000} | "
            f"**{_pct(q['holding_mdd'])}** | {q['time_in_market']*100:.2f}%({q['d_hold']}) | {_pct(c['mean_net'])} | `{c['quality_label']}` |"
        )
    lines.append("")
    lines.append("> 读法：① 「账户年化(闲置Shibor)」= 假设空仓的钱没有回主仓赚 10%、只按现金利率计息时的账户年化（原 pgrid 账本口径）；② 「中证1000全收益超额(同交集)」严格在两者都有报价的持仓日上重算策略与指数年化后相减，H00852 自 2014-10-17 起。")
    lines.append("")

    lines.append("## 2. 基线 H60 分时段持仓期净年化（P=2 万，防复利放大误读）")
    lines.append("")
    lines.append("| 时段 | 在场交易日数 | 持仓期净年化(242) | 同期沪深300全收益年化 | 持仓期最大回撤 | 说明 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    notes_map = {
        "all_2010_2026": "全样本拼接（17 年持仓日压缩到一年口径）",
        "2010_2018": "早期段：持仓期年化温和但超额稳定",
        "2019_2026": "近段：仅 339 个持仓日浓缩 2022/2024 极端反弹，复利放大剧烈，不可当未来常态预期",
        "ex_2017_2018": "剔除 2017–2018 消耗期后的参考（非交易建议）",
    }
    for k, v in s["h60_p2_subperiods"].items():
        lines.append(f"| {k} | {v['d_hold']} | {_pct(v['holding_cagr_242'])} | {_pct(v['bench_cagr_300_same_days'])} | {_pct(v['holding_mdd'])} | {notes_map[k]} |")
    lines.append("")

    lines.append("## 3. PEAD（业绩预告 top2）同口径对照")
    lines.append("")
    lines.append("| 策略 | 原结论 | 成交笔数 | 账户年化(闲置10%) | 账户回撤 | **持仓期净年化** | 同期沪深300全收益年化 | 持仓期最大回撤 | 在场时间占比(天数) | 标签 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    lines.append(
        f"| 基线 H3-MR-L × H60 × P=2万 | 已达标 8/8（不追溯改判） | {base['n_trades']} | {_pct(base['account']['cagr_idle10'])} | {_pct(base['account']['mdd_idle10'])} | **{_pct(hq['holding_cagr_242'])}** | {_pct(hq['bench_cagr_300'])} | {_pct(hq['holding_mdd'])} | {hq['time_in_market']*100:.2f}%({hq['d_hold']}) | `{base['quality_label']}` |"
    )
    pe_hq = pe["holding_quality"]
    lines.append(
        f"| PEAD 预告增幅 top2 × H60 × P=2万 | Fail（不改判） | {pe['n_trades']} | {_pct(pe['account']['cagr_idle10'])} | {_pct(pe['account']['mdd_idle10'])} | **{_pct(pe_hq['holding_cagr_242'])}** | {_pct(pe_hq['bench_cagr_300'])} | {_pct(pe_hq['holding_mdd'])} | {pe_hq['time_in_market']*100:.2f}%({pe_hq['d_hold']}) | `{pe['quality_label']}` |"
    )
    lines.append("")
    lines.append("## 4. 口径与限制说明")
    lines.append("")
    for n in s["notes"]:
        lines.append(f"- {n}")
    lines.append("- 计算定义（Modified Dietz，开盘买入权重 1、收盘卖出权重 0）：`p_stock_t = Δnav − 当日现金利息`；`base_t = invested_{t−1} + 当日开盘买入成交额`；仅在 `base_t > 0` 的持仓日连乘 `1 + p_stock_t/base_t`，按 `(倍数)^(242/在场交易日数) − 1` 得持仓期净年化。")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    run_report()
