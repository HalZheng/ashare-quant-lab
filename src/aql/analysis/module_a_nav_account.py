"""Module A NAV_account replay using the corporate-action (CA) ledger — CA v1.

SPEC v1.2 §2.2 / v1.4 §5.4: NAV_account = shares_t * raw_close_t; bonus/transfer
shares adjust share count; after-tax cash dividends enter cash; fees deducted.
G10 main metric uses NAV_account when CA_coverage >= 95% (90-95% limited
disclosure, <90% NAV_adj only).

This module replays the *frozen* H3-A / H3-L (H=60 main, H=45 confirm) portfolio
trades (same signal sets, same fixed-H outcomes, same capital/position rules) on
the repaired sample (special_treatment_v1) with corporate actions applied, and
compares NAV_account vs the frozen NAV_adj report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import (
    apply_corporate_actions_to_trade,
    dividend_tax_rate,
    load_actions,
)
from ..data.special_treatment import apply_delist_overlay, load_intervals
from ..fees import FeeModel
from ..metrics import TRADING_DAYS, cagr, cagr_cash, calmar, max_drawdown, sharpe
from .module_a_eval import (
    Context,
    EvalParams,
    _breadth_arrays,
    _jsonable,
    _trigger_from_arrays,
    breadth_masks,
    load_panel_compact,
    select_h3_signals,
)

CA_CODE_VERSION = "aql.module_a_nav_account.v1.0.0"
STUDY_VERSION = "ca_nav_account_v1"
VARIANTS = ["H3-A", "H3-L"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_frozen_config(config_path: Path) -> tuple[dict[str, Any], EvalParams, str]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    recorded = cfg.get("params_hash")
    body = {k: v for k, v in cfg.items() if k != "params_hash"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if not recorded or recorded != recomputed:
        raise ValueError(f"frozen config params_hash mismatch: recorded={recorded!r} recomputed={recomputed!r}")
    from dataclasses import fields as dc_fields

    valid = {f.name for f in dc_fields(EvalParams)}
    params_cfg = dict(cfg["params"])
    if "h_diag" in params_cfg:
        params_cfg["h_diag"] = tuple(params_cfg["h_diag"])
    p = EvalParams(**{k: v for k, v in params_cfg.items() if k in valid})
    return cfg, p, recomputed


def summarize_nav_account(
    nav_rows: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    p: EvalParams,
    ctx: Context,
    h: int,
    max_concurrent: int,
    total_fees: float,
    cum_interest: float,
) -> dict[str, Any]:
    if not nav_rows:
        return {"n_days": 0, "n_trades": 0}
    navs = np.asarray([r["nav_account"] for r in nav_rows], dtype=float)
    inv = np.asarray([r["invested"] for r in nav_rows], dtype=float)
    n_cal = len(ctx.cal_dates)
    n_days = n_cal - 1
    daily_ret = np.diff(navs) / navs[:-1]
    cagr_nav = float(cagr(navs[0], navs[-1], n_days, TRADING_DAYS))
    cash_daily = ctx.cash_rate_daily[1:]
    cagr_cash_v = float(cagr_cash(cash_daily, TRADING_DAYS))
    mdd = float(max_drawdown(navs))
    util = inv / p.initial_cash
    u = float(util.mean())
    u_peak = float(util.max())
    c_strategy = max_concurrent * p.budget if max_concurrent > 0 else p.budget
    pnl_arr = navs - p.initial_cash - np.asarray([r["cash_interest_cum"] for r in nav_rows], dtype=float)
    mdd_strategy = float(max_drawdown(c_strategy + pnl_arr))
    total_pnl = float(sum(t["pnl"] for t in trades))
    capital_days = float(sum(t["entry_amount"] * t["holding_days"] for t in trades))
    roic_ann = float(total_pnl / capital_days * TRADING_DAYS) if capital_days > 0 else float("nan")
    bm = ctx.get_b_main_daily(h)
    b_cash_matched = u * bm["cagr"] + (1.0 - u) * cagr_cash_v
    cagr_excess = cagr_nav - cagr_cash_v
    cagr_excess_bcm = cagr_nav - b_cash_matched
    calmar_v = float(calmar(cagr_nav, mdd))
    sharpe_v = float(sharpe(daily_ret, cagr_cash_v, TRADING_DAYS))
    conds = {
        "cagr_nav>=5%": bool(cagr_nav >= 0.05),
        "cagr_excess>=3.5%": bool(cagr_excess >= 0.035),
        "cagr_excess_bcm>0": bool(cagr_excess_bcm > 0),
        "calmar>=0.5": bool(calmar_v >= 0.5),
        "mdd_nav<=20%": bool(mdd <= 0.20),
        "roic_if_u<25%": True if u >= 0.25 else bool(roic_ann >= 0.05),
    }
    return {
        "n_days": int(n_days),
        "n_trades": int(len(trades)),
        "final_nav": float(navs[-1]),
        "total_return": float(navs[-1] / navs[0] - 1.0),
        "cagr_nav": cagr_nav,
        "cagr_cash": cagr_cash_v,
        "cagr_excess": cagr_excess,
        "b_main_cagr": float(bm["cagr"]),
        "b_cash_matched_cagr": float(b_cash_matched),
        "cagr_excess_bcm": cagr_excess_bcm,
        "mdd_nav": mdd,
        "mdd_strategy": mdd_strategy,
        "calmar": calmar_v,
        "sharpe": sharpe_v,
        "u": u,
        "u_peak": u_peak,
        "max_concurrent": int(max_concurrent),
        "roic_ann": roic_ann,
        "total_pnl": total_pnl,
        "total_fees": float(total_fees),
        "total_interest": float(cum_interest),
        "dividends_gross": float(sum(t["dividends_gross"] for t in trades)),
        "dividends_tax": float(sum(t["dividends_tax"] for t in trades)),
        "dividends_net": float(sum(t["dividends_net"] for t in trades)),
        "n_trades_with_dividend": int(sum(1 for t in trades if t["dividends_gross"] > 0)),
        "n_trades_with_split": int(sum(1 for t in trades if t["share_factor_cum"] != 1.0)),
        "g10_conds": conds,
        "g10_pass": bool(all(conds.values())),
    }


def simulate_account_portfolio(
    ctx: Context,
    variant: str,
    h: int,
    signals: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]],
    p: EvalParams,
    selection_skip: Counter,
    actions_by_code: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    n_cal = len(ctx.cal_dates)
    skip = Counter(selection_skip)
    by_entry: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for s in signals:
        res = outcomes[s["signal_id"]]
        entry_cal = int(s["cal_idx"]) + 1
        by_entry.setdefault(entry_cal, []).append((s, res))
    for d in by_entry:
        by_entry[d].sort(key=lambda x: (x[0]["float_mcap"], x[0]["code"]))

    cash = float(p.initial_cash)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = []
    cum_interest = 0.0
    total_fees = 0.0
    max_concurrent = 0
    date_list = pd.to_datetime(ctx.cal_dates).strftime("%Y-%m-%d").tolist()
    for d in range(n_cal):
        day_str = date_list[d]
        day_ts = pd.Timestamp(ctx.cal_dates[d]).normalize()
        # entries at open
        for s, res in by_entry.get(d, []):
            status = res.get("status", "UNKNOWN")
            if status != "EXECUTED":
                skip[status] += 1
                continue
            code = s["code"]
            if code in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if len(positions) >= int(p.max_positions):
                skip["MAX_POSITIONS"] += 1
                continue
            need = float(res["notional"]) + float(res["buy_fee"])
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            total_fees += float(res["buy_fee"])
            entry_ts = pd.Timestamp(res["entry_date"]).normalize()
            exit_ts = pd.Timestamp(res["exit_date"]).normalize()
            hold_days = int((exit_ts - entry_ts).days)
            tax_rate = dividend_tax_rate(exit_ts, hold_days)
            acts = actions_by_code.get(code)
            ca_plan = []
            if acts is not None and len(acts) > 0:
                rec = acts[(acts["record_date"] >= entry_ts) & (acts["record_date"] < exit_ts)].sort_values("ex_date")
                for _, a in rec.iterrows():
                    ca_plan.append(
                        {
                            "ex_date": pd.Timestamp(a["ex_date"]).normalize(),
                            "cash_per_share": float(a["cash_per_share"]),
                            "share_factor": float(a["share_factor"]),
                            "record_date": pd.Timestamp(a["record_date"]).normalize(),
                        }
                    )
            positions[code] = {
                "code": code,
                "signal_date": res["signal_date"],
                "entry_date": res["entry_date"],
                "exit_date": res["exit_date"],
                "entry_cal": int(res["entry_cal"]),
                "exit_cal": int(res["exit_cal"]),
                "exit_raw": float(res["exit_close_raw"]),
                "shares": int(res["shares"]),
                "original_shares": int(res["shares"]),
                "entry_amount": float(res["notional"]),
                "buy_fee": float(res["buy_fee"]),
                "last_raw": float(res["entry_open_raw"]),
                "holding_days": int(res["holding_days"]),
                "exit_reason": res["exit_reason"],
                "exit_deferred_days": int(res["exit_deferred_days"]),
                "limit_down_defer_days": int(res["limit_down_defer_days"]),
                "st_during_hold": bool(res["st_during_hold"]),
                "delisted": bool(res["delisted"]),
                "tax_rate": tax_rate,
                "ca_plan": ca_plan,
                "ca_idx": 0,
                "dividends_gross": 0.0,
                "dividends_net": 0.0,
                "dividends_tax": 0.0,
                "share_factor_cum": 1.0,
                "n_ca_events": 0,
                "ca_cash_today": 0.0,
            }
            max_concurrent = max(max_concurrent, len(positions))
        # corporate actions on ex-date (before close exit / mark)
        for code, pos in positions.items():
            while pos["ca_idx"] < len(pos["ca_plan"]) and pos["ca_plan"][pos["ca_idx"]]["ex_date"] <= day_ts:
                a = pos["ca_plan"][pos["ca_idx"]]
                pos["ca_idx"] += 1
                if a["ex_date"] < day_ts:
                    # action ex-date before entry? shouldn't happen; skip defensively
                    continue
                gross = pos["shares"] * a["cash_per_share"]
                net = gross * (1.0 - pos["tax_rate"])
                tax = gross - net
                if gross > 0:
                    cash += net
                    pos["dividends_gross"] += gross
                    pos["dividends_net"] += net
                    pos["dividends_tax"] += tax
                if a["share_factor"] != 1.0:
                    pos["shares"] = int(np.floor(pos["shares"] * a["share_factor"] + 1e-9))
                    pos["share_factor_cum"] *= a["share_factor"]
                pos["n_ca_events"] += 1
        # exits at close
        for code in list(positions.keys()):
            pos = positions[code]
            if d == pos["exit_cal"]:
                proceeds = pos["shares"] * pos["exit_raw"]
                sell_fee = ctx.fee.cost("SELL", proceeds, pd.Timestamp(pos["exit_date"]).date(), "stock").total
                cash += proceeds - sell_fee
                total_fees += sell_fee
                pnl = proceeds - sell_fee + pos["dividends_net"] - pos["entry_amount"] - pos["buy_fee"]
                trades.append(
                    {
                        "variant": variant,
                        "h": h,
                        "code": code,
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": pos["exit_date"],
                        "entry_amount": pos["entry_amount"],
                        "original_shares": pos["original_shares"],
                        "shares_exit": pos["shares"],
                        "buy_fee": pos["buy_fee"],
                        "sell_fee": float(sell_fee),
                        "proceeds": float(proceeds),
                        "pnl": float(pnl),
                        "holding_days": pos["holding_days"],
                        "exit_reason": pos["exit_reason"],
                        "exit_deferred_days": pos["exit_deferred_days"],
                        "limit_down_defer_days": pos["limit_down_defer_days"],
                        "st_during_hold": pos["st_during_hold"],
                        "delisted": pos["delisted"],
                        "dividends_gross": pos["dividends_gross"],
                        "dividends_tax": pos["dividends_tax"],
                        "dividends_net": pos["dividends_net"],
                        "share_factor_cum": pos["share_factor_cum"],
                        "n_ca_events": pos["n_ca_events"],
                        "tax_rate": pos["tax_rate"],
                    }
                )
                del positions[code]
        # mark remaining at raw close
        for code, pos in positions.items():
            arr = ctx.by_code.get(code)
            if arr is not None:
                c = arr["cal_idx"]
                k = int(np.searchsorted(c, d))
                if k < len(c) and int(c[k]) == d:
                    pos["last_raw"] = float(arr["close"][k])
        invested = sum(pos["shares"] * pos["last_raw"] for pos in positions.values())
        rate = float(ctx.cash_rate_daily[d])
        interest = cash * rate
        cash += interest
        cum_interest += interest
        nav = cash + invested
        nav_rows.append(
            {
                "date": day_str,
                "nav_account": nav,
                "cash": cash,
                "invested": invested,
                "n_positions": len(positions),
                "exposure": invested / nav if nav > 0 else 0.0,
                "cash_interest_cum": cum_interest,
                "cum_return": nav / p.initial_cash - 1.0,
                "cum_dividends_gross": sum(t["dividends_gross"] for t in trades) + sum(p["dividends_gross"] for p in positions.values()),
                "cum_dividends_net": sum(t["dividends_net"] for t in trades) + sum(p["dividends_net"] for p in positions.values()),
            }
        )
    summary = summarize_nav_account(nav_rows, trades, p, ctx, h, max_concurrent, total_fees, cum_interest)
    summary["variant"] = variant
    summary["h"] = h
    summary["skip_reasons"] = {str(k): int(v) for k, v in skip.items()}
    return {"summary": summary, "trades": trades, "nav_rows": nav_rows}


def _pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "NA"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(f):
        return "NA"
    return f"{f * 100:.{digits}f}%"


def write_report_md(path: Path, report: dict[str, Any]) -> None:
    meta = report["meta"]
    lines: list[str] = []
    lines.append("# Module A NAV_account 回放报告（CA 账本 v1）")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`")
    lines.append(f"- 复现命令：`{meta['reproduce']}`")
    lines.append(f"- 数据：`{meta['panel_path']}`（SHA-256 `{meta['panel_sha256']}`）；special_treatment overlay `{meta['data_fix']['sha256']}`")
    lines.append(f"- CA 数据：`{meta['ca']['actions_path']}`（sha256 `{meta['ca']['actions_sha256']}`；来源：{meta['ca']['source']}）")
    lines.append(f"- 冻结参数：params_hash `{meta['params_hash']}`（数据快照配置来自 `{meta['config_path']}`，未调参）")
    lines.append("")
    lines.append("## 1. 方法与口径")
    lines.append("")
    lines.append("- 沿用冻结 H3-A / H3-L（H=60 主、H=45 确认）信号与固定 H 交易结果；仅把持仓记账从 NAV_adj 改为 NAV_account。")
    lines.append("- NAV_account：持仓市值 = shares_t × raw_close_t；除权除息日按 送股+转增 调整份额（向下取整）；股权登记日在 [entry_date, exit_date) 内的现金分红按税后计入现金；费用/滑点/现金 PIT 计息同冻结引擎。")
    lines.append("- 红利税（SPEC §3.5）：持有期 ≤30 天 20%、31–365 天 10%、>365 天 0%（2015-09-08 起）；2013–2015-09-07 >1 年 5%；2013 前 10%。H=45/60 的实际税率为 10%。")
    lines.append("- CA_coverage = 有完整 CA 数据（抓取成功；无分红也算完整）的交易数 / 组合交易数；因此本次样本交易仅涉及 215 只 H3 股票。")
    lines.append("")
    lines.append("## 2. 数据覆盖与校验")
    lines.append("")
    ca = report["ca"]
    lines.append(f"- CA 抓取：请求 {ca['codes_requested']} 只，成功 {len(ca['codes_cached'])} 只，失败 {len(ca['codes_failed'])} 只；解析实施除权除息事件 {ca['action_rows']} 条。")
    lines.append(f"- CA_coverage（交易级）：{_pct(ca['ca_coverage'])}（{ca['trades_with_ca']} / {ca['trades_total']}）；门槛 ≥95% → {'可发布 NAV_account' if ca['ca_coverage'] >= 0.95 else '仅有限披露'}。")
    lines.append(f"- 冻结组合复现校验：{json.dumps(report['fidelity'], ensure_ascii=False)}")
    lines.append("")
    lines.append("## 3. NAV_adj vs NAV_account（同一组合与交易）")
    lines.append("")
    lines.append("| 变体 | H | 交易 | NAV_adj 期末 | NAV_acct 期末 | 差额 | CAGR_adj | CAGR_acct | CAGR_excess(acct) | Calmar(acct) | MDD_acct | u | 分红(税后)/千元 | 税/千元 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, s in report["comparison"].items():
        v = s["variant"]
        hh = s["h"]
        lines.append(
            f"| {v} | {hh} | {s['n_trades']} | {s['nav_adj_final']:.0f} | {s['nav_account_final']:.0f} | {s['final_nav_diff']:.0f} | {_pct(s['cagr_adj'])} | {_pct(s['cagr_account'])} | {_pct(s['cagr_excess_account'])} | {s['calmar_account']:.3f} | {_pct(s['mdd_account'])} | {_pct(s['u_account'])} | {s['dividends_net']/1000:.1f} | {s['dividends_tax']/1000:.1f} |"
        )
    lines.append("")
    lines.append("## 4. G10 条件（NAV_account 主口径）")
    lines.append("")
    lines.append("| 变体 | H | G10 条件 | 通过 |")
    lines.append("|---|---:|---|---|")
    for key, s in report["comparison"].items():
        if s["h"] != 60:
            continue
        conds = s["g10_conds"]
        lines.append(f"| {s['variant']} | {s['h']} | {json.dumps(conds, ensure_ascii=False)} | {s['g10_pass']} |")
    lines.append("")
    lines.append("## 5. 结论")
    lines.append("")
    for c in report.get("conclusions", []):
        lines.append(f"- {c}")
    lines.append("")
    lines.append("## 6. 限制与口径")
    lines.append("")
    for x in report["limitations"]:
        lines.append(f"- {x}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_nav_account_study(
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    actions_path: str | Path = "data/stocks/corporate_actions/corporate_actions.parquet",
    actions_manifest_path: str | Path = "data/stocks/corporate_actions/corporate_actions_manifest.json",
    out_dir: str | Path = "reports/module_a_ca_v1",
    reference_report_path: str | Path | None = "reports/module_a_full_datacare_v1.json",
    reference_dir: str | Path | None = "reports/module_a_datacare_v1",
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_path = Path(config_path)
    delist_period_path = Path(delist_period_path)
    actions_path = Path(actions_path)
    cfg, p, params_hash = _load_frozen_config(config_path)
    actions = load_actions(actions_path)
    actions_manifest = json.loads(Path(actions_manifest_path).read_text(encoding="utf-8")) if Path(actions_manifest_path).exists() else {}
    ca_cached = set(actions_manifest.get("codes_cached", []))
    ca_failed = set(actions_manifest.get("codes_failed", []))
    actions_by_code = {str(c): g for c, g in actions.groupby("code", sort=False)}

    panel = load_panel_compact(panel_path)
    panel_sha = _sha256_file(Path(panel_path))
    iv = load_intervals(delist_period_path)
    panel, overlay_stats = apply_delist_overlay(panel, iv)
    ctx = Context(panel, p, verbose=verbose, assume_sorted=True)
    del panel
    if verbose:
        print(f"context ready ({time.time() - t0:.1f}s)", flush=True)

    overview = {}
    if reference_report_path and Path(reference_report_path).exists():
        overview = json.loads(Path(reference_report_path).read_text(encoding="utf-8"))

    elig, oversold, reversal, h2 = breadth_masks(ctx)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    signals_by: dict[tuple[str, int], list[dict[str, Any]]] = {}
    sel_skip: dict[tuple[str, int], Counter] = {}
    for variant in VARIANTS:
        trig = _trigger_from_arrays(variant, ba, p)
        liq = "exclude_bottom_20pct_adv20" if variant == "H3-L" else "none"
        for h in (int(p.h_main), int(p.h_confirm)):
            sigs, skip, _ = select_h3_signals(ctx, h2, trig, variant, h, p, liquidity=liq)
            for s in sigs:
                s["signal_id"] = f"{variant}|H{h}|{s['signal_date']}|{s['code']}"
            signals_by[(variant, h)] = sigs
            sel_skip[(variant, h)] = skip

    comparison: dict[str, Any] = {}
    fidelity_checks: list[dict[str, Any]] = []
    trades_with_ca = 0
    trades_total = 0
    ca_trade_rows: list[dict[str, Any]] = []
    nav_frames: list[pd.DataFrame] = []
    ref_trades_all = None
    if reference_dir and (Path(reference_dir) / "module_a_portfolio_trades.parquet").exists():
        ref_trades_all = pd.read_parquet(Path(reference_dir) / "module_a_portfolio_trades.parquet")
    for variant in VARIANTS:
        for h in (int(p.h_main), int(p.h_confirm)):
            sigs = signals_by[(variant, h)]
            outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
            res = simulate_account_portfolio(ctx, variant, h, sigs, outcomes, p, sel_skip[(variant, h)], actions_by_code)
            key = f"{variant}_H{h}"
            s = res["summary"]
            trades = res["trades"]
            for t in trades:
                t["ca_covered"] = (t["code"] in ca_cached and t["code"] not in ca_failed)
                trades_total += 1
                trades_with_ca += int(t["ca_covered"])
                ca_trade_rows.append(t)
            # reference NAV_adj metrics (repaired frozen report)
            ref_pf = overview.get("portfolios", {}).get(key) if overview else None
            if ref_pf is not None:
                fidelity_checks.append(
                    {
                        "series": key,
                        "n_trades_diff": int(s["n_trades"]) - int(ref_pf["n_trades"]),
                        "skip_reasons_equal": s["skip_reasons"] == {str(k): int(v) for k, v in ref_pf.get("skip_reasons", {}).items()},
                    }
                )
            # reference trades match (set of signal dates + codes)
            if ref_trades_all is not None:
                rt = ref_trades_all[(ref_trades_all["variant"] == variant) & (ref_trades_all["h"] == h)]
                mine = pd.DataFrame(trades)
                matched = True
                if len(rt) == len(mine) and len(mine):
                    a = rt[["code", "signal_date", "entry_date", "exit_date"]].astype(str).sort_values(["signal_date", "code"]).reset_index(drop=True)
                    b = mine[["code", "signal_date", "entry_date", "exit_date"]].astype(str).sort_values(["signal_date", "code"]).reset_index(drop=True)
                    matched = bool((a.values == b.values).all())
                elif len(rt) != len(mine):
                    matched = False
                if fidelity_checks and fidelity_checks[-1]["series"] == key:
                    fidelity_checks[-1]["trades_identical_to_reference"] = matched
            comparison[key] = {
                "variant": variant,
                "h": h,
                "n_trades": s["n_trades"],
                "nav_adj_final": float(ref_pf["final_nav"]) if ref_pf is not None else None,
                "nav_account_final": s["final_nav"],
                "final_nav_diff": float(s["final_nav"] - ref_pf["final_nav"]) if ref_pf is not None else None,
                "cagr_adj": float(ref_pf["cagr_nav"]) if ref_pf is not None else None,
                "cagr_account": s["cagr_nav"],
                "cagr_excess_account": s["cagr_excess"],
                "cagr_excess_bcm_account": s["cagr_excess_bcm"],
                "calmar_account": s["calmar"],
                "mdd_account": s["mdd_nav"],
                "mdd_strategy_account": s["mdd_strategy"],
                "u_account": s["u"],
                "dividends_gross": s["dividends_gross"],
                "dividends_tax": s["dividends_tax"],
                "dividends_net": s["dividends_net"],
                "n_trades_with_dividend": s["n_trades_with_dividend"],
                "n_trades_with_split": s["n_trades_with_split"],
                "g10_conds": s["g10_conds"],
                "g10_pass": s["g10_pass"],
                "summary": s,
            }
            nav_df = pd.DataFrame(res["nav_rows"])
            nav_df.insert(0, "variant", variant)
            nav_df.insert(1, "h", h)
            # attach reference NAV_adj for comparison
            ref_nav_path = Path(reference_dir) / f"module_a_nav_{variant.replace('-', '')}_H{h}.csv" if reference_dir else None
            if ref_nav_path and ref_nav_path.exists():
                rn = pd.read_csv(ref_nav_path)[["date", "nav_adj"]]
                nav_df = nav_df.merge(rn, on="date", how="left")
            nav_frames.append(nav_df)
            nav_df.to_csv(out / f"nav_account_{variant.replace('-', '')}_H{h}.csv", index=False)
            if verbose:
                print(
                    f"{key}: trades={s['n_trades']} NAV_acct={s['final_nav']:.0f} (adj {comparison[key]['nav_adj_final']:.0f}) "
                    f"CAGR_acct={_pct(s['cagr_nav'])} div_net={s['dividends_net']:.0f}",
                    flush=True,
                )

    fidelity_ok = all(
        c["n_trades_diff"] == 0 and c.get("skip_reasons_equal", True) and c.get("trades_identical_to_reference", True)
        for c in fidelity_checks
    ) if fidelity_checks else None
    ca_coverage = (trades_with_ca / trades_total) if trades_total else 0.0
    ca_info = {
        "actions_path": str(actions_path),
        "actions_sha256": _sha256_file(actions_path),
        "manifest": actions_manifest,
        "source": actions_manifest.get("source", "Sina 分红配股详情"),
        "codes_requested": int(actions_manifest.get("codes_requested", len(ca_cached) + len(ca_failed))),
        "codes_cached": sorted(ca_cached),
        "codes_failed": sorted(ca_failed),
        "action_rows": int(len(actions)),
        "trades_total": int(trades_total),
        "trades_with_ca": int(trades_with_ca),
        "ca_coverage": ca_coverage,
        "ca_coverage_threshold_met": bool(ca_coverage >= 0.95),
        "ca_coverage_tier": ">=95% publish NAV_account" if ca_coverage >= 0.95 else ("90-95% limited disclosure" if ca_coverage >= 0.90 else "<90% NAV_adj only"),
    }
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §5.4 / SPEC-v1.2 §2.2",
            "study_version": STUDY_VERSION,
            "code_version": CA_CODE_VERSION,
            "params_hash": params_hash,
            "config_path": str(config_path),
            "panel_path": str(panel_path),
            "panel_sha256": panel_sha,
            "data_fix": {"name": "special_treatment_v1", "path": str(delist_period_path), "sha256": _sha256_file(delist_period_path), **overlay_stats},
            "ca": {"actions_path": str(actions_path), "actions_sha256": ca_info["actions_sha256"], "source": ca_info["source"]},
            "reproduce": (
                ".venv/Scripts/python.exe -m aql.analysis.module_a_nav_account "
                f"--panel {panel_path} --config {config_path} --delist-period {delist_period_path} "
                f"--actions {actions_path} --out-dir {out_dir} --reference {reference_report_path}"
            ),
            "runtime_seconds": None,
        },
        "ca": ca_info,
        "fidelity": {"checks": fidelity_checks, "ok": fidelity_ok},
        "comparison": comparison,
        "limitations": [
            "CA data from Sina 历史分红明细 (per-10-share units converted to per-share); splits/transfers applied at ex-date with floor shares; bonus-share listing date not separately modeled (credited at ex-date).",
            "Dividend tax computed from eventual holding calendar days at exit (SPEC §3.5); H=45/60 trades never fall in <=30 days, so effective rate is 10%.",
            "CA coverage is measured on the frozen H3-A/H3-L H=60/45 portfolio trades only (215 unique codes); non-H3 modules are out of scope.",
            "NAV_account uses raw prices and is not adjusted for rights issues / placements / cash mergers; such events are not in the Sina dividend table.",
            "Frozen baseline conclusion (all variants Inconclusive) unchanged; this report only re-evaluates G10 accounting basis (NAV_account vs NAV_adj).",
            "NAV_adj vs NAV_account difference: the frozen NAV_adj portfolio engine realizes exits at raw proceeds (original shares × raw close), which omits bonus/transfer share additions and cash dividends accumulated in the qfq-adjusted mark; NAV_account credits them (net dividends at ex-date, adjusted shares), hence NAV_adj is conservative relative to NAV_account.",
            "Corporate-action cash interest is accrued on end-of-day cash only, matching the frozen engine.",
        ],
    }
    # fixed conclusions summary
    con = []
    for key in ("H3-A_H60", "H3-L_H60"):
        c = comparison[key]
        failed = [k for k, ok in c["g10_conds"].items() if not ok]
        con.append(
            f"{c['variant']} H={c['h']}：NAV_account 期末 {c['nav_account_final']:.0f}（NAV_adj {c['nav_adj_final']:.0f}，差 {c['final_nav_diff']:+.0f}）；"
            f"CAGR_NAV {_pct(c['cagr_account'])}、CAGR_excess {_pct(c['cagr_excess_account'])}、Calmar {c['calmar_account']:.3f}；"
            f"G10 pass={c['g10_pass']}（未过项：{failed}）。"
        )
    for key in ("H3-A_H60", "H3-L_H60"):
        c = comparison[key]
        con.append(
            f"{c['variant']} H={c['h']} 差额构成：税后分红 {c['dividends_net']:,.0f} 元（含税 {c['dividends_gross']:,.0f} / 税 {c['dividends_tax']:,.0f}，"
            f"{c['n_trades_with_dividend']} 笔含分红、{c['n_trades_with_split']} 笔含送转）；其余差额主要来自送转新增股份按 raw close 卖出所得"
            f"（NAV_adj 退出时按原始股数×raw close 入账，未计入送转新增份额与现金分红；NAV_account 按调整后份额与税后分红记账，为 SPEC G10 主口径）。"
        )
    report["conclusions"] = con
    rj = out / "ca_report.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "ca_report.md"
    write_report_md(rm, _jsonable(report))
    # trades / ca ledger artifacts
    ca_trades_df = pd.DataFrame(ca_trade_rows)
    ca_trades_df.to_parquet(out / "ca_trades.parquet", index=False)
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CA_CODE_VERSION,
        "params_hash": params_hash,
        "panel_sha256": panel_sha,
        "data_fix": report["meta"]["data_fix"],
        "ca": report["meta"]["ca"],
        "ca_coverage": ca_coverage,
        "files": {
            f.name: {"rows": int(len(obj)), "sha256": _sha256_file(f)}
            for f, obj in [
                (out / "ca_trades.parquet", ca_trades_df),
                (rj, report),
                (rm, report),
            ]
        },
    }
    (out / "ca_manifest.json").write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    report["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    if verbose:
        print("conclusions:")
        for c in con:
            print(" ", c)
        print(f"done: {out} ({time.time() - t0:.1f}s)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Module A NAV_account replay with corporate-action ledger (CA v1)")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--config", default="reports/module_a_datacare_v1/module_a_frozen_config.json")
    parser.add_argument("--delist-period", default="data/stocks/special_treatment/special_treatment_intervals.parquet")
    parser.add_argument("--actions", default="data/stocks/corporate_actions/corporate_actions.parquet")
    parser.add_argument("--actions-manifest", default="data/stocks/corporate_actions/corporate_actions_manifest.json")
    parser.add_argument("--out-dir", default="reports/module_a_ca_v1")
    parser.add_argument("--reference", default="reports/module_a_full_datacare_v1.json")
    parser.add_argument("--reference-dir", default="reports/module_a_datacare_v1")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    rep = run_nav_account_study(
        panel_path=args.panel,
        config_path=args.config,
        delist_period_path=args.delist_period,
        actions_path=args.actions,
        actions_manifest_path=args.actions_manifest,
        out_dir=args.out_dir,
        reference_report_path=args.reference,
        reference_dir=args.reference_dir,
        verbose=not args.quiet,
    )
    if rep["fidelity"]["ok"] is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
