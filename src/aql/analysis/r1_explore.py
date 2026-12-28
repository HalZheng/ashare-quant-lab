"""R1 exploratory algorithm research (SPEC-v1.5 §7.2, Phase R1-E).

EXPLORATORY ONLY — not a preregistered confirmatory test. Any candidate found
here is a "线索" (clue) and must go through a new preregistration + independent
validation before it can be called Supported or used with real money.

What this script does (one pass, all cells reported):
  1. Re-screen the frozen econ-grid (7 H3 variants x 5 H x 4 P, NAV_account)
     against the confirmed v1.5 lines (O-0 benchmark = main portfolio 10%/yr,
     O-1 max drawdown floor = 15%, O-2 <= 10 signals/yr).
  2. S2 right-side confirmation on the frozen H3-MR-L signal set:
     5 pre-specified confirmation definitions x H in {60,45} x P in {3万,5万}.
  3. Pre-registered parameter-grid scan on H3-MR-L (SPEC-v1.4 §4.1 grid values):
     8 configs x P in {3万,5万}, H=60.
  4. Sizing extrapolation: H3-MR-L H=60 P=4万 (5 slots).

Frozen panel + special_treatment overlay + CA cache are read-only; outputs go
to reports/r1_explore_v1/.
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
from .module_a_nav_account import simulate_account_portfolio
from .satellite_scorecard import (
    MAIN_PORTFOLIO_CAGR_REF,
    ScorecardLines,
    judge_per_trade,
    judge_satellite,
    per_trade_stats,
)

CODE_VERSION = "aql.r1_explore.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "data" / "stocks" / "panel.parquet"
DELIST = ROOT / "data" / "stocks" / "special_treatment" / "special_treatment_intervals.parquet"
EVENTS = ROOT / "reports" / "module_a_datacare_v1" / "module_a_events.parquet"
ECON_JSON = ROOT / "reports" / "module_a_econ_pgrid_v1" / "module_a_econ_pgrid_report.json"
CA_DIR = ROOT / "data" / "stocks" / "corporate_actions_all"
DEFAULT_OUT = ROOT / "reports" / "r1_explore_v1"

S2_VARIANTS = ["S2-UP1", "S2-POS1", "S2-UP1-VOL", "S2-UP2", "S2-UP2-VOL"]
S2_VOL_MULT = 1.2

GRID_CONFIGS = [
    ("G0-base", 3, 0.10, 0.40),
    ("G1-topN5", 5, 0.10, 0.40),
    ("G2-os15", 3, 0.15, 0.40),
    ("G3-os20", 3, 0.20, 0.40),
    ("G4-rr50", 3, 0.10, 0.50),
    ("G5-rr60", 3, 0.10, 0.60),
    ("G6-loose-os5-rr30", 3, 0.05, 0.30),
    ("G7-topN5-os15-rr50", 5, 0.15, 0.50),
]


def _pct(v: float | None, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _num(v: float | None, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Baseline re-screen of frozen econ grid (no rerun)
# ---------------------------------------------------------------------------


def rescreen_frozen_grid(econ_json: Path = ECON_JSON, lines: ScorecardLines = ScorecardLines()) -> dict[str, Any]:
    d = json.loads(Path(econ_json).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for p_key, by_key in d["results"].items():
        for key, r in by_key.items():
            na = r["nav_account"]
            cagr_nav = float(na["cagr_nav"])
            mdd = float(na["mdd_nav"])
            gap = cagr_nav - lines.main_portfolio_cagr
            rows.append(
                {
                    "P": float(r["P"]),
                    "variant": r["variant"],
                    "h": int(r["h"]),
                    "n_trades": int(r["n_trades_acct"]),
                    "cagr_nav": cagr_nav,
                    "gap_to_main10": gap,
                    "mdd_nav": mdd,
                    "u": float(na["u"]),
                    "roic_ann": float(na["roic_ann"]),
                    "mdd_ok": abs(mdd) <= lines.mdd_pass,
                    "cagr_ok": gap >= lines.annual_gap_pass,
                    "pass_both": (abs(mdd) <= lines.mdd_pass) and (gap >= lines.annual_gap_pass),
                }
            )
    rows.sort(key=lambda x: -x["cagr_nav"])
    mdd_ok = [r for r in rows if r["mdd_ok"]]
    mdd_ok.sort(key=lambda x: -x["cagr_nav"])
    best = mdd_ok[0] if mdd_ok else None
    h3mrl = sorted([r for r in rows if r["variant"] == "H3-MR-L"], key=lambda x: (x["h"], x["P"]))
    return {
        "n_cells": len(rows),
        "n_pass_both": sum(1 for r in rows if r["pass_both"]),
        "best_mdd_ok": best,
        "top_with_mdd_ok": mdd_ok[:10],
        "h3mrl_all_h_p": h3mrl,
        "any_cagr_ge_10pct": any(r["cagr_nav"] >= lines.main_portfolio_cagr for r in rows),
    }


# ---------------------------------------------------------------------------
# S2 right-side confirmation helpers
# ---------------------------------------------------------------------------


def load_price_features(panel_path: Path, codes: set[str]) -> pd.DataFrame:
    p = pd.read_parquet(panel_path, columns=["code", "date", "open", "close", "volume"])
    p = p[p["code"].isin(codes)].copy()
    p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
    p = p.sort_values(["code", "date"]).reset_index(drop=True)
    p["vol20"] = p.groupby("code")["volume"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    p["up_day"] = (p["close"] > p["open"]).astype(int)
    p["vol_ratio"] = p["volume"] / p["vol20"]
    return p


def s2_confirm_date(stock_df: pd.DataFrame, signal_date: pd.Timestamp, variant: str) -> pd.Timestamp | None:
    """Return the confirmation day (its next open is the entry) or None if not confirmed."""
    g = stock_df
    try:
        pos = int(g.index.get_loc(signal_date))
    except KeyError:
        return None
    if pos + 1 >= len(g):
        return None
    nxt = g.iloc[pos + 1 : pos + 3]
    r1 = nxt.iloc[0]
    if variant == "S2-UP1":
        return r1.name if int(r1["up_day"]) == 1 else None
    if variant == "S2-POS1":
        return r1.name if float(r1["close"]) > float(g.iloc[pos]["close"]) else None
    if variant == "S2-UP1-VOL":
        vr = r1["vol_ratio"]
        return r1.name if int(r1["up_day"]) == 1 and np.isfinite(vr) and float(vr) >= S2_VOL_MULT else None
    if variant == "S2-UP2":
        for d, r in nxt.iterrows():
            if int(r["up_day"]) == 1:
                return d
        return None
    if variant == "S2-UP2-VOL":
        for d, r in nxt.iterrows():
            vr = r["vol_ratio"]
            if int(r["up_day"]) == 1 and np.isfinite(vr) and float(vr) >= S2_VOL_MULT:
                return d
        return None
    raise ValueError(variant)


def build_s2_signals(
    events_h: pd.DataFrame,
    price_features: pd.DataFrame,
    cal_dates: np.ndarray,
    variant: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Map frozen H3-MR-L events to confirmation-shifted signals (or skip)."""
    sigs: list[dict[str, Any]] = []
    counts = Counter()
    by_code = {str(c): g.set_index("date").sort_index() for c, g in price_features.groupby("code", sort=False)}
    for _, e in events_h.iterrows():
        code = str(e["code"])
        sd = pd.Timestamp(e["signal_date"])
        g = by_code.get(code)
        if g is None:
            counts["NO_FEATURE"] += 1
            continue
        conf = s2_confirm_date(g, sd, variant)
        if conf is None:
            counts["NOT_CONFIRMED"] += 1
            continue
        conf_cal = int(np.searchsorted(cal_dates, np.datetime64(conf, "ns")))
        if conf_cal >= len(cal_dates) or cal_dates[conf_cal] != np.datetime64(conf, "ns"):
            counts["CAL_MISS"] += 1
            continue
        sigs.append(
            {
                "signal_id": f"{variant}|H{e['h']}|{sd.date().isoformat()}|{code}",
                "variant": "H3-MR-L",
                "code": code,
                "cal_idx": conf_cal,
                "signal_date": sd.date().isoformat(),
                "week_id": e["week_id"],
                "wp_id": int(e["wp_id"]),
                "float_mcap": float(e["float_mcap"]),
                "b_main": float(e["b_main"]),
            }
        )
        counts["CONFIRMED"] += 1
    return sigs, dict(counts)


# ---------------------------------------------------------------------------
# Candidate evaluation (event stats + satellite NAV_account)
# ---------------------------------------------------------------------------


def evaluate_candidate(
    ctx: M.Context,
    label: str,
    h: int,
    sigs: list[dict[str, Any]],
    p_cur: M.EvalParams,
    actions_by_code: dict[str, pd.DataFrame],
    ca_cached: set[str],
    lines: ScorecardLines,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    _reset_ctx_for_budget(ctx, p_cur)
    outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
    status_counts = Counter(outcomes[s["signal_id"]].get("status", "UNKNOWN") for s in sigs)
    ev_rows = []
    for s in sigs:
        r = outcomes[s["signal_id"]]
        if r.get("status") != "EXECUTED":
            continue
        ev_rows.append(
            {
                "signal_date": s["signal_date"],
                "week_id": s["week_id"],
                "net": float(r["net"]),
                "E_main": float(r["net"] - s["b_main"]) if s.get("b_main") is not None and np.isfinite(s["b_main"]) else float("nan"),
                "holding_days": float(r["holding_days"]),
            }
        )
    df = pd.DataFrame(ev_rows)
    if len(df) == 0:
        stats: dict[str, Any] = {"n_events": 0, "n_clusters": 0}
        pv = {"n_items": 0, "n_pass": 0, "n_sat": 0, "pass_all": False, "sat_all": False, "failed": ["no_events"], "not_satisfied": ["no_events"]}
    else:
        stats = per_trade_stats(df, n_boot=n_boot)
        pv = judge_per_trade(stats, lines)

    acct = simulate_account_portfolio(ctx, label, h, sigs, outcomes, p_cur, Counter(), actions_by_code)
    s = acct["summary"]
    n_tr = len(acct["trades"])
    missing_ca = sorted({t["code"] for t in acct["trades"] if t["code"] not in ca_cached})
    ca_cov = ((n_tr - sum(1 for t in acct["trades"] if t["code"] not in ca_cached)) / n_tr) if n_tr else None
    adj = M.simulate_portfolio(ctx, sigs, h, p_cur, selection_skip=None, variant=label, keep_nav=False)
    nav = {
        "cagr_nav": float(s["cagr_nav"]),
        "cagr_excess": float(s["cagr_excess"]),
        "cagr_cash": float(s.get("cagr_cash", float("nan"))),
        "mdd_nav": float(s["mdd_nav"]),
        "u": float(s["u"]),
        "roic_ann": float(s.get("roic_ann", float("nan"))),
        "calmar": float(s.get("calmar", float("nan"))),
        "final_nav": float(s.get("final_nav", float("nan"))),
        "n_trades": int(s.get("n_trades", 0)),
        "gap_to_main_portfolio_10pct": float(s["cagr_nav"]) - lines.main_portfolio_cagr,
        "skip_reasons": s.get("skip_reasons"),
    }
    nav_adj = {
        "cagr_nav": float(adj.get("cagr_nav", float("nan"))),
        "mdd_nav": float(adj.get("mdd_nav", float("nan"))),
        "n_trades": int(adj.get("n_trades", 0)),
        "gap_to_main_portfolio_10pct": float(adj.get("cagr_nav", float("nan"))) - lines.main_portfolio_cagr,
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
        "satellite": nav,
        "satellite_nav_adj": nav_adj,
        "satellite_verdict": sv,
        "ca_coverage": ca_cov,
        "ca_missing_codes": missing_ca[:30],
        "ca_missing_n_codes": len(missing_ca),
        "pass_both": bool(pv.get("pass_all") and sv.get("pass_all")),
    }


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def build_report(
    out_dir: Path = DEFAULT_OUT,
    n_boot: int = 10_000,
    verbose: bool = False,
    lines: ScorecardLines = ScorecardLines(),
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    events = pd.read_parquet(EVENTS)
    base60 = events[(events["variant"] == "H3-MR-L") & (events["h"] == 60)].copy().reset_index(drop=True)
    base45 = events[(events["variant"] == "H3-MR-L") & (events["h"] == 45)].copy().reset_index(drop=True)

    # --- frozen grid re-screen (no rerun) ---
    rescreen = rescreen_frozen_grid(lines=lines)

    # --- context ---
    panel = M.load_panel_compact(PANEL)
    iv = load_intervals(DELIST)
    panel, _ = apply_delist_overlay(panel, iv)
    p_base = M.EvalParams()
    ctx = M.Context(panel, p_base, verbose=verbose, assume_sorted=True)
    del panel

    # baseline reproduction check (H3-MR-L H60, P=1万 frozen budget)
    _reset_ctx_for_budget(ctx, p_base)
    base_diffs = []
    for _, e in base60.iterrows():
        r = ctx.trade(str(e["code"]), int(e["cal_idx"]), 60)
        base_diffs.append(abs(float(r["net"]) - float(e["net"])) if r.get("status") == "EXECUTED" else float("nan"))
    base_max_diff = float(np.nanmax(base_diffs)) if base_diffs else None

    # frozen b_main arrays (computed at p_base budget=1万, before any budget reset)
    bm60 = ctx.get_b_main(60).copy()
    bm45 = ctx.get_b_main(45).copy()

    # --- CA cache ---
    ca_manifest = json.loads((CA_DIR / "corporate_actions_manifest.json").read_text(encoding="utf-8"))
    ca_cached = set(ca_manifest.get("codes_cached", []))
    actions = load_actions(CA_DIR / "corporate_actions.parquet")
    actions_by_code = {str(c): g for c, g in actions.groupby("code", sort=False)}

    # --- S2 variants ---
    price_features = load_price_features(PANEL, set(base60["code"].astype(str)))
    s2_results: list[dict[str, Any]] = []
    for variant in S2_VARIANTS:
        for h, ev_h in ((60, base60), (45, base45)):
            sigs, conf_counts = build_s2_signals(ev_h, price_features, ctx.cal_dates, variant)
            for P in (30_000.0, 50_000.0):
                p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
                res = evaluate_candidate(ctx, f"{variant}|H{h}", h, sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=n_boot)
                res["variant"] = variant
                res["confirmation_counts"] = conf_counts
                s2_results.append(res)

    # --- pre-registered grid scan (H3-MR-L, H=60) ---
    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    grid_results: list[dict[str, Any]] = []
    for name, top_n, os_ratio, rr_ratio in GRID_CONFIGS:
        p_cfg = replace(p_base, top_n=top_n, h3_oversold_ratio=os_ratio, h3_reversal_ratio=rr_ratio)
        trig = M._trigger_from_arrays("H3-MR-L", ba, p_cfg)
        sigs, sel_skip, n_trig = M.select_h3_signals(ctx, h2, trig, "H3-MR-L", 60, p_cfg, liquidity="exclude_bottom_20pct_adv20")
        for s in sigs:
            s["signal_id"] = f"{name}|H60|{s['signal_date']}|{s['code']}"
            s["b_main"] = float(bm60[int(s["week_idx"])]) if int(s["week_idx"]) < len(bm60) else float("nan")
        for P in (30_000.0, 50_000.0):
            p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
            res = evaluate_candidate(ctx, f"{name}|H60", 60, sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=n_boot)
            res.update({"config": name, "top_n": top_n, "oversold_ratio": os_ratio, "reversal_ratio": rr_ratio, "n_trigger_weeks": int(n_trig), "selection_skip": dict(sel_skip)})
            grid_results.append(res)

    # --- sizing extrapolation: H3-MR-L H60 P=4万 ---
    sizing_results: list[dict[str, Any]] = []
    base_sigs = []
    for _, e in base60.iterrows():
        base_sigs.append(
            {
                "signal_id": f"BASE|H60|{e['signal_date']}|{e['code']}",
                "variant": "H3-MR-L",
                "code": str(e["code"]),
                "cal_idx": int(e["cal_idx"]),
                "signal_date": str(e["signal_date"]),
                "week_id": e["week_id"],
                "wp_id": int(e["wp_id"]),
                "float_mcap": float(e["float_mcap"]),
                "b_main": float(e["b_main"]),
            }
        )
    for P in (40_000.0,):
        p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
        res = evaluate_candidate(ctx, "BASE|H60", 60, base_sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=n_boot)
        sizing_results.append(res)

    # --- post-hoc supplement (clearly labeled): G1-topN5 neighbors, run after seeing G1 ---
    supplement: list[dict[str, Any]] = []
    name, top_n, os_ratio, rr_ratio = GRID_CONFIGS[1]  # G1-topN5
    p_cfg = replace(p_base, top_n=top_n, h3_oversold_ratio=os_ratio, h3_reversal_ratio=rr_ratio)
    trig = M._trigger_from_arrays("H3-MR-L", ba, p_cfg)
    for h in (60, 45):
        bm = bm60 if h == 60 else bm45
        sigs, sel_skip, n_trig = M.select_h3_signals(ctx, h2, trig, "H3-MR-L", h, p_cfg, liquidity="exclude_bottom_20pct_adv20")
        for s in sigs:
            s["signal_id"] = f"POSTHOC-G1|H{h}|{s['signal_date']}|{s['code']}"
            s["b_main"] = float(bm[int(s["week_idx"])]) if int(s["week_idx"]) < len(bm) else float("nan")
        for P in (40_000.0, 45_000.0, 50_000.0):
            p_cur = replace(p_base, budget=P, max_positions=max(1, int(p_base.initial_cash // P)))
            res = evaluate_candidate(ctx, f"POSTHOC-G1|H{h}", h, sigs, p_cur, actions_by_code, ca_cached, lines, n_boot=n_boot)
            res.update(
                {
                    "config": "G1-topN5",
                    "top_n": top_n,
                    "oversold_ratio": os_ratio,
                    "reversal_ratio": rr_ratio,
                    "n_trigger_weeks": int(n_trig),
                    "note": "post-hoc supplement (run after seeing G1 result); NOT part of the 37-cell plan",
                }
            )
            supplement.append(res)

    # --- summary ---
    planned = s2_results + grid_results + sizing_results
    all_candidates = planned + supplement
    pass_both = [c for c in all_candidates if c["pass_both"]]
    # "closest" by satellite gap among candidates with MDD <= floor
    mdd_ok = [c for c in all_candidates if abs(c["satellite"]["mdd_nav"]) <= lines.mdd_pass]
    best_gap = max(mdd_ok, key=lambda c: c["satellite"]["gap_to_main_portfolio_10pct"]) if mdd_ok else None
    summary = {
        "n_candidates_tested_planned": len(planned),
        "n_candidates_tested_posthoc": len(supplement),
        "n_candidates_tested": len(all_candidates),
        "n_candidates_pass_both": len(pass_both),
        "pass_both_labels": [f"{c['label']}@P{int(c['P'])}" for c in pass_both],
        "best_gap_candidate": (
            {
                "label": best_gap["label"],
                "P": best_gap["P"],
                "cagr_nav": best_gap["satellite"]["cagr_nav"],
                "cagr_nav_adj": best_gap["satellite_nav_adj"]["cagr_nav"],
                "gap_to_main10": best_gap["satellite"]["gap_to_main_portfolio_10pct"],
                "mdd_nav": best_gap["satellite"]["mdd_nav"],
                "ca_coverage": best_gap.get("ca_coverage"),
                "ca_missing_n_codes": best_gap.get("ca_missing_n_codes"),
            }
            if best_gap
            else None
        ),
        "baseline_reproduction_max_abs_diff": base_max_diff,
    }

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §7.2 (Phase R1-E exploratory)",
            "code_version": CODE_VERSION,
            "panel_sha256": sha256_file(PANEL),
            "events_sha256": sha256_file(EVENTS),
            "econ_report_sha256": sha256_file(ECON_JSON),
            "n_boot": int(n_boot),
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r1_explore",
            "runtime_seconds": round(time.time() - t0, 1),
            "note": "EXPLORATORY ONLY; not a preregistered confirmatory test; no candidate may be called Supported.",
        },
        "constraints": {
            "main_portfolio_cagr": lines.main_portfolio_cagr,
            "mdd_floor": lines.mdd_pass,
            "signals_per_year_cap": lines.opps_per_year_hi,
            "lines": asdict(lines),
        },
        "baseline_rescreen": rescreen,
        "s2_variants": s2_results,
        "grid_scan": grid_results,
        "sizing": sizing_results,
        "post_hoc_supplement": supplement,
        "summary": summary,
    }
    report = _clean(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explore_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "explore_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _cand_row(c: dict[str, Any]) -> str:
    st, sat, pv, sv = c["stats"], c["satellite"], c["per_trade_verdict"], c["satellite_verdict"]
    adj = c.get("satellite_nav_adj") or {}
    return (
        f"| {c['label']} | {int(c['P'])} | {c['n_executed']} | {st.get('n_clusters', '—')} | {_pct(st.get('win_H'))} | {_pct(st.get('win_excess'))} | "
        f"{_num(st.get('payoff'))} | {_pct(st.get('mean_net'))} | {_pct(sat['cagr_nav'])} | {_pct(adj.get('cagr_nav'))} | {_pct(sat['gap_to_main_portfolio_10pct'])} | "
        f"{_pct(sat['mdd_nav'])} | {_pct(sat['u'])} | {_pct(c.get('ca_coverage'))} | {pv['n_pass']}/{pv['n_items']} · {sv['n_pass']}/{sv['n_items']} |"
    )


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    rs = report["baseline_rescreen"]
    lines: list[str] = []
    add = lines.append

    add("# R1 探索性算法调研 v1（SPEC-v1.5 §7.2，Phase R1-E）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`；耗时 {meta['runtime_seconds']}s")
    add(f"- 复现命令：`{meta['reproduce']}`")
    add("- **定位：探索性（exploratory），不是预注册确认；本轮任何结果都只是“线索”，不称 Supported、不进实盘。**")
    add("- 约束（用户 2026-12-28 拍板）：基准 = 主仓 10%/年；回撤底线 ≤15%；一年 ≤10 次信号；持有期可调（20–120 交易日）。")
    add(f"- 数据：主板面板 SHA `{meta['panel_sha256'][:16]}…`；冻结事件 SHA `{meta['events_sha256'][:16]}…`；基线复现最大差异 {s['baseline_reproduction_max_abs_diff']:.3g}。")
    add("")

    add("## 1. 现状重筛（冻结经济性网格，不重跑）")
    add("")
    add(f"- 冻结网格共 {rs['n_cells']} 个格子（7 变体 × 5 H × 4 P，NAV_account）：同时满足“年化 ≥10% 且 回撤 ≤15%”的格子 **{rs['n_pass_both']} 个**；有年化 ≥10% 的格子？**{'有' if rs['any_cagr_ge_10pct'] else '没有'}**。")
    if rs.get("best_mdd_ok"):
        b = rs["best_mdd_ok"]
        add(f"- 回撤 ≤15% 的格子里最好的一格：**{b['variant']} × P={int(b['P'])} × H={b['h']}**：年化 {_pct(b['cagr_nav'])}、差主仓 {_pct(b['gap_to_main10'])}、最大回撤 {_pct(b['mdd_nav'])}、利用率 {_pct(b['u'])}。")
    add("")
    add("| 变体 | P | H | 成交笔数 | 年化 | 差主仓 10% | 最大回撤 | 利用率 | 回撤 ≤15% |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rs["top_with_mdd_ok"]:
        add(f"| {r['variant']} | {int(r['P'])} | {r['h']} | {r['n_trades']} | {_pct(r['cagr_nav'])} | {_pct(r['gap_to_main10'])} | {_pct(r['mdd_nav'])} | {_pct(r['u'])} | {'✅' if r['mdd_ok'] else '❌'} |")
    add("")

    add("## 2. H1 右侧确认（S2）：5 种定义 × H60/45 × P3万/5万")
    add("")
    add("| 候选 | P | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(账户) | NAV_adj年化 | 差主仓 10% | 最大回撤 | 利用率 | CA覆盖 | 每笔/卫星仓 过项 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in report["s2_variants"]:
        add(_cand_row(c))
    add("")
    add("> 说明：S2 的“超额胜率/平均超额”用原信号周的全主板基准近似（入场推迟 1–2 天，基准差异很小）。`NAV_adj` 是价格连续口径（复权价，含分红再投的近似），`年化(账户)` 是真实分红账本口径（NAV_account，需 CA 覆盖 ≥95% 才有效）。")
    add("")

    add("## 3. H2 预注册参数网格扫描（H3-MR-L，H=60）")
    add("")
    add("| 配置 | topN | Oversold | Reversal | P | 触发周 | 成交 | 独立机会 | 胜率 | 超额胜率 | 单笔均净赚 | 年化(账户) | NAV_adj年化 | 差主仓 10% | 最大回撤 | CA覆盖 | 每笔/卫星仓 过项 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in report["grid_scan"]:
        st, sat = c["stats"], c["satellite"]
        adj = c.get("satellite_nav_adj") or {}
        add(
            f"| {c['config']} | {c['top_n']} | {_pct(c['oversold_ratio'], 0)} | {_pct(c['reversal_ratio'], 0)} | {int(c['P'])} | {c['n_trigger_weeks']} | {c['n_executed']} | "
            f"{st.get('n_clusters', '—')} | {_pct(st.get('win_H'))} | {_pct(st.get('win_excess'))} | {_pct(st.get('mean_net'))} | {_pct(sat['cagr_nav'])} | {_pct(adj.get('cagr_nav'))} | "
            f"{_pct(sat['gap_to_main_portfolio_10pct'])} | {_pct(sat['mdd_nav'])} | {_pct(c.get('ca_coverage'))} | {c['per_trade_verdict']['n_pass']}/{c['per_trade_verdict']['n_items']} · {c['satellite_verdict']['n_pass']}/{c['satellite_verdict']['n_items']} |"
        )
    add("")
    add("> 说明：CA 覆盖 <95% 的格子，`年化(账户)` 缺部分分红、只能参考；`NAV_adj年化` 不依赖分红缓存，可作为交叉参照。")
    add("")

    add("## 4. H3 单笔金额外推（H3-MR-L × H60）")
    add("")
    add("| 候选 | P | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(账户) | NAV_adj年化 | 差主仓 10% | 最大回撤 | 利用率 | CA覆盖 | 每笔/卫星仓 过项 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in report["sizing"]:
        add(_cand_row(c))
    add("")

    add("## 4b. 事后补充（明确标注：看到 G1-topN5 之后追加，不计入原 37 格计划）")
    add("")
    add("| 候选 | P | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(账户) | NAV_adj年化 | 差主仓 10% | 最大回撤 | 利用率 | CA覆盖 | 每笔/卫星仓 过项 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in report.get("post_hoc_supplement", []):
        add(_cand_row(c))
    add("")

    add("## 5. 结论")
    add("")
    add(f"- 计划内测试 **{s['n_candidates_tested_planned']}** 个格子 + 事后补充 **{s['n_candidates_tested_posthoc']}** 个格子 = 共 **{s['n_candidates_tested']}** 个（全部列出，未隐藏失败格子）；同时过“每笔及格线 + 卫星仓及格线”的候选：**{s['n_candidates_pass_both']} 个**。")
    bg = s.get("best_gap_candidate")
    if bg:
        add(f"- 回撤 ≤15% 的候选里离主仓 10% 最近的：{bg['label']} × P={int(bg['P'])}：年化 {_pct(bg['cagr_nav'])}（NAV_adj {_pct(bg.get('cagr_nav_adj'))}）、差主仓 {_pct(bg['gap_to_main10'])}、最大回撤 {_pct(bg['mdd_nav'])}、CA 覆盖 {_pct(bg.get('ca_coverage'))}。")
        if bg.get("ca_coverage") is not None and bg["ca_coverage"] < 0.95:
            add(f"- ⚠️ 该格子 CA 覆盖 <95%（缺 {bg.get('ca_missing_n_codes')} 只股票的分红缓存），`NAV_account` 只作参考；要作为候选继续，需先把缺的分红数据补齐（新缓存目录）再复核。")
    add("- 本轮结论只用于判断“值不值得写下一份预注册”，不构成 Supported，也不改变任何冻结结论。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="R1 探索性算法调研（SPEC-v1.5 §7.2）")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rep = build_report(out_dir=Path(args.out_dir), n_boot=args.n_boot, verbose=args.verbose)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'explore_report.json'} and explore_report.md")


if __name__ == "__main__":
    main()
