"""R1 Option 3: sensitivity of conclusions to relaxing the satellite lines.

Uses the already-computed candidate results (no new signal families):
  * reports/r1_explore_v1/explore_report.json       (43 cells: S2 + grid + sizing + post-hoc)
  * reports/r1_g1_ca_recheck_v1/report.json         (8 cells, full CA coverage)
  * reports/r1_nonmain_v1/report.json               (8 cells, NAV_adj only)
  * reports/module_a_econ_pgrid_v1/...report.json   (140 frozen grid cells, satellite lines only)
  * plus P=6.67万 / 10万 sizing extrapolation for H3-MR-L H60 (recomputed here)

Line combinations evaluated (per-trade lines always unchanged):
  A 当前硬线:  年化 ≥10%（主仓基准）  且 回撤 ≤15%
  B 放宽回撤:  年化 ≥10%（主仓基准）  且 回撤 ≤20%
  C 放宽基准:  相对现金超额 ≥5%      且 回撤 ≤15%
  D 同时放宽:  相对现金超额 ≥5%      且 回撤 ≤20%

Uses NAV_account when CA coverage >=95%, else NAV_adj (flagged). For G1-topN5
we also show the metric sensitivity: account MDD -14.5% vs NAV_adj -19.2%.

Writes reports/r1_relaxation_v1/report.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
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
from .module_a_nav_account import simulate_account_portfolio
from .r1_explore import CA_DIR, DELIST, ECON_JSON, EVENTS, PANEL, ROOT, _clean, _pct, evaluate_candidate
from .r1_g1_ca_recheck import load_combined_actions
from .satellite_scorecard import ScorecardLines

CODE_VERSION = "aql.r1_relaxation.v1.0.0"
DEFAULT_OUT = ROOT / "reports" / "r1_relaxation_v1"
R1_JSON = ROOT / "reports" / "r1_explore_v1" / "explore_report.json"
G1_JSON = ROOT / "reports" / "r1_g1_ca_recheck_v1" / "report.json"
NM_JSON = ROOT / "reports" / "r1_nonmain_v1" / "report.json"

CASH_EXCESS_PASS = 0.05  # "比钱闲着多赚 ≥5%" (pre-O-0 draft line)
MDD_RELAXED = 0.20


def _add(recs: list[dict[str, Any]], **kw: Any) -> None:
    recs.append(kw)


def compute_sizing_extrapolation(lines: ScorecardLines = ScorecardLines()) -> list[dict[str, Any]]:
    """P=6.67万 / 10万 for H3-MR-L H60 (ad-hoc cell from earlier, made reproducible)."""
    panel = M.load_panel_compact(PANEL)
    iv = load_intervals(DELIST)
    panel, _ = apply_delist_overlay(panel, iv)
    p_base = M.EvalParams()
    ctx = M.Context(panel, p_base, verbose=False, assume_sorted=True)
    del panel
    ca_manifest = json.loads((CA_DIR / "corporate_actions_manifest.json").read_text(encoding="utf-8"))
    ca_cached = set(ca_manifest.get("codes_cached", []))
    actions = load_actions(CA_DIR / "corporate_actions.parquet")
    actions_by_code = {str(c): g for c, g in actions.groupby("code", sort=False)}
    ev = pd.read_parquet(EVENTS)
    base60 = ev[(ev["variant"] == "H3-MR-L") & (ev["h"] == 60)].copy()
    sigs = [
        {
            "signal_id": f"EXTRAP|H60|{e['signal_date']}|{e['code']}",
            "variant": "H3-MR-L",
            "code": str(e["code"]),
            "cal_idx": int(e["cal_idx"]),
            "signal_date": str(e["signal_date"]),
            "week_id": e["week_id"],
            "wp_id": int(e["wp_id"]),
            "float_mcap": float(e["float_mcap"]),
            "b_main": float(e["b_main"]),
        }
        for _, e in base60.iterrows()
    ]
    out: list[dict[str, Any]] = []
    for P in (66_667.0, 100_000.0):
        p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
        res = evaluate_candidate(ctx, "H3-MR-L-extrap|H60", 60, sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=2000)
        sat = res["satellite"]
        out.append(
            {
                "source": "sizing_extrapolation",
                "label": f"H3-MR-L-base × P={int(P)} × H60",
                "h": 60,
                "P": P,
                "cagr": sat["cagr_nav"],
                "mdd": sat["mdd_nav"],
                "cagr_excess": sat["cagr_excess"],
                "cagr_cash": sat["cagr_cash"],
                "ca_coverage": res["ca_coverage"],
                "metric_used": "NAV_account" if (res["ca_coverage"] or 0) >= 0.95 else "NAV_adj",
                "n_clusters": res["stats"].get("n_clusters"),
                "per_trade_pass_all": res["per_trade_verdict"]["pass_all"],
                "detail": f"max_positions={res['max_positions']}, n_trades={sat['n_trades']}",
            }
        )
    return out


def load_records(lines: ScorecardLines = ScorecardLines()) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []

    # 1. frozen econ grid (satellite lines only, no per-trade verdict)
    d = json.loads(ECON_JSON.read_text(encoding="utf-8"))
    for _, by_key in d["results"].items():
        for key, r in by_key.items():
            na = r["nav_account"]
            _add(
                recs,
                source="frozen_grid",
                label=f"frozen:{r['variant']} × P={int(r['P'])} × H{r['h']}",
                h=int(r["h"]),
                P=float(r["P"]),
                cagr=float(na["cagr_nav"]),
                mdd=float(na["mdd_nav"]),
                cagr_excess=float(na["cagr_excess"]),
                cagr_cash=float(na["cagr_cash"]),
                ca_coverage=float(r.get("ca_coverage") or 1.0),
                metric_used="NAV_account",
                n_clusters=None,
                per_trade_pass_all=None,
                detail="frozen grid; per-trade lines not re-judged",
            )

    # 2. R1 explore (43 cells)
    if R1_JSON.exists():
        pr = json.loads(R1_JSON.read_text(encoding="utf-8"))
        for group in ("s2_variants", "grid_scan", "sizing", "post_hoc_supplement"):
            for c in pr.get(group, []):
                sat, adj = c["satellite"], c.get("satellite_nav_adj") or {}
                ca = c.get("ca_coverage")
                use_acct = ca is not None and ca >= 0.95
                _add(
                    recs,
                    source=f"r1_explore:{group}",
                    label=f"{c['label']} × P={int(c['P'])}",
                    h=int(c["h"]),
                    P=float(c["P"]),
                    cagr=float(sat["cagr_nav"]) if use_acct else float(adj.get("cagr_nav", sat["cagr_nav"])),
                    mdd=float(sat["mdd_nav"]) if use_acct else float(adj.get("mdd_nav", sat["mdd_nav"])),
                    cagr_excess=float(sat["cagr_excess"]) if use_acct else float(adj.get("cagr_nav", sat["cagr_nav"]) - sat["cagr_cash"]),
                    cagr_cash=float(sat["cagr_cash"]),
                    ca_coverage=ca,
                    metric_used="NAV_account" if use_acct else "NAV_adj",
                    n_clusters=c["stats"].get("n_clusters"),
                    per_trade_pass_all=bool(c["per_trade_verdict"]["pass_all"]),
                    detail=f"clusters={c['stats'].get('n_clusters')}, CA={_pct(ca)}",
                )

    # 3. G1 CA recheck (8 cells, full CA coverage)
    if G1_JSON.exists():
        pr = json.loads(G1_JSON.read_text(encoding="utf-8"))
        for c in pr.get("rows", []):
            sat = c["satellite"]
            _add(
                recs,
                source="g1_ca_recheck",
                label=f"G1-topN5(fullCA) × P={int(c['P'])} × H{c['h']}",
                h=int(c["h"]),
                P=float(c["P"]),
                cagr=float(sat["cagr_nav"]),
                mdd=float(sat["mdd_nav"]),
                cagr_excess=float(sat["cagr_excess"]),
                cagr_cash=float(sat["cagr_cash"]),
                ca_coverage=float(c["ca_coverage"]),
                metric_used="NAV_account",
                n_clusters=c["stats"].get("n_clusters"),
                per_trade_pass_all=bool(c["per_trade_verdict"]["pass_all"]),
                detail=f"clusters={c['stats'].get('n_clusters')}, CA=100%",
            )

    # 4. non-main exploration (8 cells, NAV_adj only)
    if NM_JSON.exists():
        pr = json.loads(NM_JSON.read_text(encoding="utf-8"))
        for c in pr.get("rows", []):
            nv = c["satellite_nav_adj"]
            _add(
                recs,
                source="nonmain_explore",
                label=f"nonmain:{c['config']} × P={int(c['P'])} × H{c['h']}",
                h=int(c["h"]),
                P=float(c["P"]),
                cagr=float(nv["cagr_nav"]),
                mdd=float(nv["mdd_nav"]),
                cagr_excess=float(nv["cagr_excess"]),
                cagr_cash=float(nv["cagr_cash"]),
                ca_coverage=0.0,
                metric_used="NAV_adj",
                n_clusters=c["stats"].get("n_clusters"),
                per_trade_pass_all=bool(c["per_trade_verdict"]["pass_all"]),
                detail="no ST flags / no CA cache",
            )

    recs.extend(compute_sizing_extrapolation(lines))
    return recs


def _sat_ok(r: dict[str, Any], benchmark: str, mdd_floor: float, main_cagr: float) -> bool:
    ret_ok = (r["cagr"] >= main_cagr) if benchmark == "main10" else (r["cagr_excess"] >= CASH_EXCESS_PASS)
    return ret_ok and abs(r["mdd"]) <= mdd_floor


def build_report(out_dir: Path = DEFAULT_OUT, lines: ScorecardLines = ScorecardLines()) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    recs = load_records(lines)
    combos = [
        ("A 当前硬线", "main10", 0.15),
        ("B 放宽回撤至 20%", "main10", MDD_RELAXED),
        ("C 基准改为现金（超额 ≥5%）", "cash", 0.15),
        ("D 同时放宽（现金 + 20%）", "cash", MDD_RELAXED),
    ]
    results = []
    for name, benchmark, mdd_floor in combos:
        sat_ok = [r for r in recs if _sat_ok(r, benchmark, mdd_floor, lines.main_portfolio_cagr)]
        all_ok = [r for r in sat_ok if r["per_trade_pass_all"] is True]
        ranked = sorted(sat_ok, key=lambda r: -r["cagr"])[:8]
        results.append(
            {
                "name": name,
                "benchmark": benchmark,
                "mdd_floor": mdd_floor,
                "n_sat_pass": len(sat_ok),
                "n_all_pass": len(all_ok),
                "top_passing": [
                    {"label": r["label"], "cagr": r["cagr"], "mdd": r["mdd"], "cagr_excess": r["cagr_excess"], "metric_used": r["metric_used"], "per_trade_pass_all": r["per_trade_pass_all"]}
                    for r in ranked
                ],
            }
        )
    max_cagr = max(recs, key=lambda r: r["cagr"])
    g1 = next((r for r in recs if r["source"] == "g1_ca_recheck" and r["h"] == 60 and abs(r["P"] - 50000.0) < 1), None)
    g1_adj = next((r for r in recs if r["source"] == "r1_explore:grid_scan" and r["label"].startswith("G1-topN5|H60") and abs(r["P"] - 50000.0) < 1), None)

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §7.2 (R1 Option 3 relaxation sensitivity)",
            "code_version": CODE_VERSION,
            "panel_sha256": sha256_file(PANEL),
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r1_relaxation_sensitivity",
            "runtime_seconds": round(time.time() - t0, 1),
            "note": "Sensitivity of the satellite lines only; per-trade lines unchanged. Exploratory.",
        },
        "lines": {
            "main_portfolio_cagr": lines.main_portfolio_cagr,
            "cash_excess_pass": CASH_EXCESS_PASS,
            "mdd_floor_now": lines.mdd_pass,
            "mdd_floor_relaxed": MDD_RELAXED,
            "metric_rule": "NAV_account if CA_coverage>=95% else NAV_adj",
        },
        "n_records": len(recs),
        "max_cagr_record": {k: max_cagr[k] for k in ("label", "source", "cagr", "mdd", "cagr_excess", "metric_used", "detail")},
        "metric_sensitivity_g1": {
            "account": ({k: g1[k] for k in ("cagr", "mdd", "cagr_excess", "ca_coverage")} if g1 else None),
            "nav_adj": ({k: g1_adj[k] for k in ("cagr", "mdd", "cagr_excess", "ca_coverage")} if g1_adj else None),
        },
        "combos": results,
    }
    report = _clean(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines: list[str] = []
    add = lines.append
    add("# R1 方案3：放宽底线的敏感性分析（探索性）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`；耗时 {meta['runtime_seconds']}s")
    add(f"- 复现命令：`{meta['reproduce']}`")
    add(f"- 纳入 {report['n_records']} 个已测格子（冻结 140 格 + R1 43 格 + G1 补数 8 格 + 非主板 8 格 + 单笔外推 2 格）；口径：CA 覆盖 ≥95% 用 NAV_account，否则 NAV_adj。")
    add("- 每笔及格线不动，只放宽卫星仓的年化基准与回撤底线。")
    add("")
    add("## 1. 四组底线对比")
    add("")
    add("| 底线组合 | 卫星仓项通过数 | 同时过每笔+卫星仓 | 通过格里年化最高 |")
    add("|---|---:|---:|---|")
    for c in report["combos"]:
        top = c["top_passing"][0] if c["top_passing"] else None
        top_s = f"{top['label']}（{_pct(top['cagr'])} / 回撤 {_pct(top['mdd'])}）" if top else "—"
        add(f"| {c['name']} | {c['n_sat_pass']} | {c['n_all_pass']} | {top_s} |")
    add("")
    for c in report["combos"]:
        add(f"### {c['name']}：前 8 个通过格")
        add("")
        add("| 候选 | 年化 | 相对现金超额 | 最大回撤 | 口径 | 每笔全过 |")
        add("|---|---:|---:|---:|---|---|")
        for r in c["top_passing"]:
            add(f"| {r['label']} | {_pct(r['cagr'])} | {_pct(r['cagr_excess'])} | {_pct(r['mdd'])} | {r['metric_used']} | {'是' if r['per_trade_pass_all'] else ('—' if r['per_trade_pass_all'] is None else '否')} |")
        add("")
    mx = report["max_cagr_record"]
    add("## 2. 关键结论")
    add("")
    add(f"- 所有已测格子里年化最高的是 **{mx['label']}**：{_pct(mx['cagr'])}、回撤 {_pct(mx['mdd'])}（{mx['metric_used']}）——**连 10% 都没摸到**。")
    add("- 所以**单靠把回撤底线从 15% 放宽到 20%，一格都救不活**：瓶颈不在回撤，而在年化到不了 10%。")
    add("- 只有把基准从“主仓 10%”换成“现金（超额 ≥5%）”，才有一批格子通过（如 H3-MR-L × P=5万 × H60：8.79% / 回撤 -13.2% / 超现金 6.19%）。但这等于把机会成本当成 0，与“剩下的钱放主仓拿 10%”不一致。")
    ms = report["metric_sensitivity_g1"]
    if ms["account"] and ms["nav_adj"]:
        add(f"- 口径敏感性提醒：`G1-topN5 × P=5万 × H60` 账户口径年化 {_pct(ms['account']['cagr'])} / 回撤 {_pct(ms['account']['mdd'])}（CA 100%），但复权价口径回撤 {_pct(ms['nav_adj']['mdd'])}——两种口径对回撤的结论不同，不能只看账户口径。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="R1 方案3：放宽底线敏感性")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    rep = build_report(out_dir=Path(args.out_dir))
    print(json.dumps([{"name": c["name"], "n_sat_pass": c["n_sat_pass"], "n_all_pass": c["n_all_pass"]} for c in rep["combos"]], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'report.json'} and report.md")


if __name__ == "__main__":
    main()
