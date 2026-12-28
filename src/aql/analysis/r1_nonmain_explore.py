"""R1 Option 2: exploratory oversold-rebound rules on the NON-MAIN board
(创业板 30xxxx / 科创板 688xxx, data/stocks_nonmain/panel.parquet, 2,079 codes).

Data-quality caveats (documented in the report, never silently ignored):
  * non-main panel has NO PIT ST flags (flags_ok is all False, is_st all False);
    we force flags_ok=True in memory so the rule engine can run, meaning ST/*ST
    stocks CANNOT be excluded. Results are exploratory only.
  * 48 codes have no float_shares (rows excluded by the existing fail-closed
    eligibility filter).
  * no corporate-action cache for these codes -> NAV_adj (qfq, total-return-like)
    is the only account view; NAV_account is NOT published.
  * special_treatment_v1 overlay applied (no-op for non-main codes).

Read-only on data/; writes to reports/r1_nonmain_v1/.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.health_check import sha256_file
from ..data.special_treatment import apply_delist_overlay, load_intervals
from . import module_a_eval as M
from .module_a_econ_pgrid import _reset_ctx_for_budget
from .r1_explore import DELIST, ROOT, _clean, _num, _pct
from .satellite_scorecard import ScorecardLines, judge_per_trade, judge_satellite, per_trade_stats

CODE_VERSION = "aql.r1_nonmain_explore.v1.0.0"
NONMAIN_PANEL = ROOT / "data" / "stocks_nonmain" / "panel.parquet"
NONMAIN_BASIC = ROOT / "data" / "stocks_nonmain" / "stock_basic.csv"
DEFAULT_OUT = ROOT / "reports" / "r1_nonmain_v1"

CONFIGS = [
    ("H3-MR-L-topN3", 3, 0.10, 0.40, 60),
    ("H3-MR-L-topN5", 5, 0.10, 0.40, 60),
    ("H3-MR-L-topN3", 3, 0.10, 0.40, 45),
    ("H3-MR-L-topN5", 5, 0.10, 0.40, 45),
]
PS = [30_000.0, 50_000.0]


def _evaluate_nonmain(
    ctx: M.Context,
    label: str,
    h: int,
    sigs: list[dict[str, Any]],
    p_cur: M.EvalParams,
    bm: np.ndarray,
    lines: ScorecardLines,
    n_boot: int,
) -> dict[str, Any]:
    _reset_ctx_for_budget(ctx, p_cur)
    outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
    status_counts = Counter(outcomes[s["signal_id"]].get("status", "UNKNOWN") for s in sigs)
    ev_rows = []
    for s in sigs:
        r = outcomes[s["signal_id"]]
        if r.get("status") != "EXECUTED":
            continue
        b = float(bm[int(s["week_idx"])]) if int(s["week_idx"]) < len(bm) else float("nan")
        ev_rows.append(
            {
                "signal_date": s["signal_date"],
                "week_id": s["week_id"],
                "net": float(r["net"]),
                "E_main": float(r["net"] - b) if np.isfinite(b) else float("nan"),
                "holding_days": float(r["holding_days"]),
            }
        )
    df = pd.DataFrame(ev_rows)
    if len(df) == 0:
        stats = {"n_events": 0, "n_clusters": 0}
        pv = {"n_items": 0, "n_pass": 0, "n_sat": 0, "pass_all": False, "sat_all": False, "failed": ["no_events"], "not_satisfied": ["no_events"]}
    else:
        stats = per_trade_stats(df, n_boot=n_boot)
        pv = judge_per_trade(stats, lines)

    adj = M.simulate_portfolio(ctx, sigs, h, p_cur, selection_skip=None, variant=label, keep_nav=False)
    nav = {
        "cagr_nav": float(adj["cagr_nav"]),
        "cagr_cash": float(adj["cagr_cash"]),
        "cagr_excess": float(adj["cagr_excess"]),
        "mdd_nav": float(adj["mdd_nav"]),
        "u": float(adj["u"]),
        "roic_ann": float(adj.get("roic_ann", float("nan"))),
        "calmar": float(adj.get("calmar", float("nan"))),
        "n_trades": int(adj.get("n_trades", 0)),
        "gap_to_main_portfolio_10pct": float(adj["cagr_nav"]) - lines.main_portfolio_cagr,
        "skip_reasons": adj.get("skip_reasons"),
    }
    sv = judge_satellite(nav, lines)
    return {
        "label": label,
        "h": int(h),
        "P": float(p_cur.budget),
        "max_positions": int(p_cur.max_positions),
        "n_signals_input": len(sigs),
        "n_executed": int(status_counts.get("EXECUTED", 0)),
        "signal_status": dict(status_counts),
        "stats": stats,
        "per_trade_verdict": pv,
        "satellite_nav_adj": nav,
        "satellite_verdict": sv,
        "pass_both": bool(pv.get("pass_all") and sv.get("pass_all")),
    }


def build_report(
    out_dir: Path = DEFAULT_OUT,
    n_boot: int = 10_000,
    verbose: bool = False,
    lines: ScorecardLines = ScorecardLines(),
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    panel = M.load_panel_compact(NONMAIN_PANEL)
    # Documented caveat: non-main panel has no PIT ST/flag data (flags_ok all False).
    panel["flags_ok"] = True
    panel["is_st"] = False
    iv = load_intervals(DELIST)
    panel, overlay = apply_delist_overlay(panel, iv)
    p_base = M.EvalParams()
    ctx = M.Context(panel, p_base, basic_path=NONMAIN_BASIC, verbose=verbose, assume_sorted=True)
    del panel

    dq = {
        "panel_sha256": sha256_file(NONMAIN_PANEL),
        "rows": int(ctx.n_rows),
        "codes": int(len(ctx.by_code)),
        "eligible_week_rows": int(ctx.wp_eligible.sum()),
        "eligible_codes": int(len(set(ctx.wp_code[ctx.wp_eligible].astype(str)))),
        "funnel": ctx.eligibility_funnel,
        "overlay": overlay,
        "caveats": [
            "flags_ok was all False in the non-main panel (no PIT ST flags); forced True in memory => ST/*ST stocks cannot be excluded.",
            "48 codes lack float_shares; their rows are excluded fail-closed by eligibility.",
            "No corporate-action cache for non-main codes => only NAV_adj (qfq, total-return-like) is computed; NAV_account is NOT published.",
            "Benchmark B_main here is the equal-weight non-main eligible universe, not the main-board benchmark.",
        ],
    }

    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    bm_cache = {60: ctx.get_b_main(60).copy(), 45: ctx.get_b_main(45).copy()}

    rows: list[dict[str, Any]] = []
    for name, top_n, os_ratio, rr_ratio, h in CONFIGS:
        p_cfg = replace(p_base, top_n=top_n, h3_oversold_ratio=os_ratio, h3_reversal_ratio=rr_ratio)
        trig = M._trigger_from_arrays("H3-MR-L", ba, p_cfg)
        sigs, sel_skip, n_trig = M.select_h3_signals(ctx, h2, trig, "H3-MR-L", h, p_cfg, liquidity="exclude_bottom_20pct_adv20")
        for s in sigs:
            s["signal_id"] = f"NM|{name}|H{h}|{s['signal_date']}|{s['code']}"
        for P in PS:
            p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
            res = _evaluate_nonmain(ctx, name, h, sigs, p_cur, bm_cache[h], lines, n_boot)
            res.update({"config": name, "top_n": top_n, "oversold_ratio": os_ratio, "reversal_ratio": rr_ratio, "n_trigger_weeks": int(n_trig), "selection_skip": dict(sel_skip)})
            rows.append(res)

    pass_both = [r for r in rows if r["pass_both"]]
    h60 = [r for r in rows if r["h"] == 60]
    best = max(h60, key=lambda r: r["satellite_nav_adj"]["cagr_nav"]) if h60 else None
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §7.2 (R1 Option 2 exploratory; non-main board)",
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r1_nonmain_explore",
            "runtime_seconds": round(time.time() - t0, 1),
            "note": "EXPLORATORY ONLY; no PIT ST flags, no CA cache; NAV_adj only.",
        },
        "data_quality": dq,
        "constraints": {"main_portfolio_cagr": lines.main_portfolio_cagr, "mdd_floor": lines.mdd_pass, "signals_per_year_cap": lines.opps_per_year_hi, "lines": asdict(lines)},
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_pass_both": len(pass_both),
            "best_h60": (
                {
                    "config": best["config"],
                    "P": best["P"],
                    "cagr_nav_adj": best["satellite_nav_adj"]["cagr_nav"],
                    "gap_to_main10": best["satellite_nav_adj"]["gap_to_main_portfolio_10pct"],
                    "mdd_nav_adj": best["satellite_nav_adj"]["mdd_nav"],
                    "clusters": best["stats"].get("n_clusters"),
                }
                if best
                else None
            ),
        },
    }
    report = _clean(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    meta, dq, s = report["meta"], report["data_quality"], report["summary"]
    lines: list[str] = []
    add = lines.append
    add("# R1 方案2：非主板（创业板/科创板）超跌反弹探索（探索性）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`；耗时 {meta['runtime_seconds']}s")
    add(f"- 复现命令：`{meta['reproduce']}`")
    add(f"- 数据：非主板面板 SHA `{dq['panel_sha256'][:16]}…`，{dq['rows']:,} 行 / {dq['codes']} 只股票，合格周行 {dq['eligible_week_rows']:,}。")
    add("- **定位：探索性，不称 Supported。** 非主板无 PIT ST 标记、无分红缓存，数据质量明显弱于主板。")
    add("")
    add("## 数据质量缺口（必须先读）")
    add("")
    for c in dq["caveats"]:
        add(f"- {c}")
    add("")
    add("## 结果（NAV_adj 口径；无 NAV_account）")
    add("")
    add("| 配置 | H | P | 触发周 | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(adj) | 差主仓 10% | 最大回撤(adj) | 利用率 | 每笔/卫星仓 过项 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in report["rows"]:
        st, nv = r["stats"], r["satellite_nav_adj"]
        add(
            f"| {r['config']} | {r['h']} | {int(r['P'])} | {r['n_trigger_weeks']} | {r['n_executed']} | {st.get('n_clusters', '—')} | {_pct(st.get('win_H'))} | "
            f"{_pct(st.get('win_excess'))} | {_num(st.get('payoff'))} | {_pct(st.get('mean_net'))} | {_pct(nv['cagr_nav'])} | {_pct(nv['gap_to_main_portfolio_10pct'])} | "
            f"{_pct(nv['mdd_nav'])} | {_pct(nv['u'])} | {r['per_trade_verdict']['n_pass']}/{r['per_trade_verdict']['n_items']} · {r['satellite_verdict']['n_pass']}/{r['satellite_verdict']['n_items']} |"
        )
    add("")
    b = s["best_h60"]
    add("## 结论")
    add("")
    if b:
        add(f"- H=60 最好的一格：{b['config']} × P={int(b['P'])}：年化(adj) **{_pct(b['cagr_nav_adj'])}**、差主仓 **{_pct(b['gap_to_main10'])}**、最大回撤 **{_pct(b['mdd_nav_adj'])}**、独立机会 {b['clusters']}。")
    add(f"- 同时过“每笔及格线 + 卫星仓及格线”的格子：**{s['n_pass_both']} 个**。")
    add("- 数据质量缺口（ST 无法排除、分红账本缺失）使得该结果只能用于判断是否值得进一步补数据，不能直接当可执行候选。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="R1 方案2：非主板超跌反弹探索")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rep = build_report(out_dir=Path(args.out_dir), n_boot=args.n_boot, verbose=args.verbose)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'report.json'} and report.md")


if __name__ == "__main__":
    main()
