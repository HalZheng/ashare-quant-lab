"""R1 Option 1: re-check G1-topN5 after filling the 7 missing dividend caches.

G1-topN5 (H3-MR-L with topN=5) at P=5万 had CA coverage 87.5% (7 codes missing
from the 254-code CA cache). Those 7 codes were fetched into a NEW cache dir
`data/stocks/corporate_actions_g1_extra/` (the original `corporate_actions_all/`
is untouched). This script merges the two caches and re-runs G1-topN5 at
H in {60, 45} x P in {3万, 4万, 4.5万, 5万}, then compares with the prior
incomplete-CA numbers.

Exploratory only; writes to reports/r1_g1_ca_recheck_v1/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import load_actions
from ..data.health_check import sha256_file
from ..data.special_treatment import apply_delist_overlay, load_intervals
from . import module_a_eval as M
from .module_a_econ_pgrid import _reset_ctx_for_budget
from .r1_explore import (
    CA_DIR,
    DELIST,
    ECON_JSON,
    EVENTS,
    PANEL,
    ROOT,
    _clean,
    _num,
    _pct,
    evaluate_candidate,
)
from .satellite_scorecard import ScorecardLines

CODE_VERSION = "aql.r1_g1_ca_recheck.v1.0.0"
EXTRA_CA_DIR = ROOT / "data" / "stocks" / "corporate_actions_g1_extra"
DEFAULT_OUT = ROOT / "reports" / "r1_g1_ca_recheck_v1"
PRIOR_REPORT = ROOT / "reports" / "r1_explore_v1" / "explore_report.json"
PS = [30_000.0, 40_000.0, 45_000.0, 50_000.0]
HS = [60, 45]
G1_TOP_N = 5
G1_OS = 0.10
G1_RR = 0.40


def load_combined_actions(base_dir: Path = CA_DIR, extra_dir: Path = EXTRA_CA_DIR) -> tuple[dict[str, pd.DataFrame], set[str], dict[str, Any]]:
    """Merge base CA cache with the extra 7-code cache (read-only on both dirs)."""
    actions = []
    cached: set[str] = set()
    meta: dict[str, Any] = {}
    for name, d in (("base", Path(base_dir)), ("extra", Path(extra_dir))):
        mp = d / "corporate_actions_manifest.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        cached |= set(m.get("codes_cached", []))
        ap = d / "corporate_actions.parquet"
        if ap.exists():
            df = load_actions(ap)
            if len(df):
                actions.append(df)
        meta[name] = {"dir": str(d), "codes_cached": len(m.get("codes_cached", [])), "action_rows": int(m.get("action_rows", 0))}
    if actions:
        all_actions = pd.concat(actions, ignore_index=True).drop_duplicates(subset=["code", "ex_date", "record_date"], keep="first")
    else:
        all_actions = pd.DataFrame(columns=["code", "ex_date", "record_date"])
    actions_by_code = {str(c): g for c, g in all_actions.groupby("code", sort=False)}
    meta["combined_codes_cached"] = len(cached)
    meta["combined_action_rows"] = int(len(all_actions))
    return actions_by_code, cached, meta


def build_report(
    out_dir: Path = DEFAULT_OUT,
    n_boot: int = 10_000,
    verbose: bool = False,
    lines: ScorecardLines = ScorecardLines(),
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    actions_by_code, ca_cached, ca_meta = load_combined_actions()

    panel = M.load_panel_compact(PANEL)
    iv = load_intervals(DELIST)
    panel, _ = apply_delist_overlay(panel, iv)
    p_base = M.EvalParams()
    ctx = M.Context(panel, p_base, verbose=verbose, assume_sorted=True)
    del panel
    bm = {60: ctx.get_b_main(60).copy(), 45: ctx.get_b_main(45).copy()}

    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    p_cfg = replace(p_base, top_n=G1_TOP_N, h3_oversold_ratio=G1_OS, h3_reversal_ratio=G1_RR)
    trig = M._trigger_from_arrays("H3-MR-L", ba, p_cfg)

    rows: list[dict[str, Any]] = []
    for h in HS:
        sigs, sel_skip, n_trig = M.select_h3_signals(ctx, h2, trig, "H3-MR-L", h, p_cfg, liquidity="exclude_bottom_20pct_adv20")
        for s in sigs:
            s["signal_id"] = f"G1-CA|H{h}|{s['signal_date']}|{s['code']}"
            s["b_main"] = float(bm[h][int(s["week_idx"])]) if int(s["week_idx"]) < len(bm[h]) else float("nan")
        for P in PS:
            p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
            res = evaluate_candidate(ctx, f"G1-topN5|H{h}", h, sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=n_boot)
            res.update({"config": "G1-topN5", "top_n": G1_TOP_N, "oversold_ratio": G1_OS, "reversal_ratio": G1_RR, "n_trigger_weeks": int(n_trig)})
            rows.append(res)

    # compare with prior (incomplete-CA) numbers
    prior_rows: dict[tuple[int, int], dict[str, Any]] = {}
    if PRIOR_REPORT.exists():
        pr = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
        for c in pr.get("grid_scan", []) + pr.get("post_hoc_supplement", []):
            if c.get("config") == "G1-topN5":
                prior_rows[(int(c["h"]), int(round(c["P"])))] = c
    for r in rows:
        p = prior_rows.get((int(r["h"]), int(round(r["P"]))))
        if p:
            r["prior"] = {
                "cagr_nav": p["satellite"]["cagr_nav"],
                "mdd_nav": p["satellite"]["mdd_nav"],
                "cagr_nav_adj": p["satellite_nav_adj"]["cagr_nav"],
                "ca_coverage": p.get("ca_coverage"),
            }
            r["delta_vs_prior_cagr"] = r["satellite"]["cagr_nav"] - p["satellite"]["cagr_nav"]

    best = max((r for r in rows if r["h"] == 60), key=lambda r: r["satellite"]["cagr_nav"])
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §7.2 (R1 Option 1 re-check; exploratory)",
            "code_version": CODE_VERSION,
            "panel_sha256": sha256_file(PANEL),
            "ca_meta": ca_meta,
            "extra_ca_dir": str(EXTRA_CA_DIR),
            "n_boot": int(n_boot),
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r1_g1_ca_recheck",
            "runtime_seconds": round(time.time() - t0, 1),
            "note": "EXPLORATORY ONLY; the 7 extra codes were fetched into a NEW cache dir; corporate_actions_all untouched.",
        },
        "constraints": {
            "main_portfolio_cagr": lines.main_portfolio_cagr,
            "mdd_floor": lines.mdd_pass,
            "signals_per_year_cap": lines.opps_per_year_hi,
            "lines": asdict(lines),
        },
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "best_h60": {
                "P": best["P"],
                "cagr_nav": best["satellite"]["cagr_nav"],
                "gap_to_main10": best["satellite"]["gap_to_main_portfolio_10pct"],
                "mdd_nav": best["satellite"]["mdd_nav"],
                "cagr_nav_adj": best["satellite_nav_adj"]["cagr_nav"],
                "mdd_nav_adj": best["satellite_nav_adj"]["mdd_nav"],
                "ca_coverage": best["ca_coverage"],
                "pass_both": best["pass_both"],
            },
            "any_pass_both": any(r["pass_both"] for r in rows),
        },
    }
    report = _clean(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    lines: list[str] = []
    add = lines.append
    add("# R1 方案1：补齐 7 只分红缓存后复核 G1-topN5（探索性）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`；耗时 {meta['runtime_seconds']}s")
    add(f"- 复现命令：`{meta['reproduce']}`")
    add(f"- 新缓存目录：`{meta['extra_ca_dir']}`（7 只股票；原 `corporate_actions_all/` 未动）；合并后覆盖 {meta['ca_meta'].get('combined_codes_cached')} 只、{meta['ca_meta'].get('combined_action_rows')} 条行动记录。")
    add("- 定位：探索性；不构成 Supported。")
    add("")
    add("## 结果（G1-topN5 = H3-MR-L 选 5 只，H=60/45，P=3/4/4.5/5 万）")
    add("")
    add("| H | P | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(账户) | NAV_adj年化 | 差主仓 10% | 最大回撤(账户) | 最大回撤(adj) | CA覆盖 | 每笔/卫星仓 过项 | 相对旧值 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in report["rows"]:
        st, sat, adj = r["stats"], r["satellite"], r["satellite_nav_adj"]
        d = r.get("delta_vs_prior_cagr")
        add(
            f"| {r['h']} | {int(r['P'])} | {r['n_executed']} | {st.get('n_clusters', '—')} | {_pct(st.get('win_H'))} | {_pct(st.get('win_excess'))} | {_num(st.get('payoff'))} | "
            f"{_pct(st.get('mean_net'))} | {_pct(sat['cagr_nav'])} | {_pct(adj['cagr_nav'])} | {_pct(sat['gap_to_main_portfolio_10pct'])} | {_pct(sat['mdd_nav'])} | {_pct(adj['mdd_nav'])} | "
            f"{_pct(r.get('ca_coverage'))} | {r['per_trade_verdict']['n_pass']}/{r['per_trade_verdict']['n_items']} · {r['satellite_verdict']['n_pass']}/{r['satellite_verdict']['n_items']} | {'—' if d is None else f'{d*100:+.2f}pp'} |"
        )
    add("")
    b = s["best_h60"]
    add("## 结论")
    add("")
    add(f"- 补齐分红后，H=60 最好的一格：P={int(b['P'])}：年化 **{_pct(b['cagr_nav'])}**、差主仓 **{_pct(b['gap_to_main10'])}**、回撤 **{_pct(b['mdd_nav'])}**（账户口径）/ {_pct(b['mdd_nav_adj'])}（NAV_adj）、CA 覆盖 {_pct(b['ca_coverage'])}。")
    add(f"- 是否同时过“年化 ≥10% 且 回撤 ≤15%”：**{'是' if s['any_pass_both'] else '否'}**。")
    add("- 对照旧值：见“相对旧值”列（旧值 CA 覆盖不全，年化略被低估）。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="R1 方案1：补齐 CA 后复核 G1-topN5")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rep = build_report(out_dir=Path(args.out_dir), n_boot=args.n_boot, verbose=args.verbose)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'report.json'} and report.md")


if __name__ == "__main__":
    main()
