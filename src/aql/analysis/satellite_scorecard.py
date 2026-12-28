"""卫星仓成绩单（SPEC-v1.5 §5.2 / §6.1）.

Reads the frozen Module A artifacts (no re-run of the backtest, no network):
  * reports/module_a_datacare_v1/module_a_events.parquet   (signal-level events, 11 variants x H45/H60)
  * reports/module_a_econ_pgrid_v1/module_a_econ_pgrid_report.json
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_trades.parquet
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_nav_account.parquet

Outputs a new directory (never touches frozen files):
  * reports/satellite_scorecard_v1/scorecard.json
  * reports/satellite_scorecard_v1/scorecard.md

Two views, per SPEC-v1.5:
  1. 每笔交易成绩单 (per-trade scorecard, primary): win rate, excess win rate,
     payoff, profit factor, mean net return, independent clusters, frequency,
     holding days, cluster-bootstrap CIs, per-year table.
  2. 卫星仓资金曲线 (satellite sleeve view, secondary): NAV_account annualized
     return, excess over cash, gap to main-portfolio 10% (reference only,
     O-0 pending), max drawdown, utilization u (reported only, never a penalty).

Each row is compared item-by-item with the v1.5 及格/满意 lines. The scorecard
is a comparison table, not an automatic promotion: frozen v1.4 conclusions are
NOT re-judged (SPEC-v1.5 §6.4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import TRADING_DAYS, cvar, max_drawdown, payoff_ratio, profit_factor
from .module_a_eval import fast_bootstrap_mean

CODE_VERSION = "aql.satellite_scorecard.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVENTS = ROOT / "reports" / "module_a_datacare_v1" / "module_a_events.parquet"
DEFAULT_PGRID_DIR = ROOT / "reports" / "module_a_econ_pgrid_v1"
DEFAULT_OUT_DIR = ROOT / "reports" / "satellite_scorecard_v1"

H3_VARIANTS = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
HS = [60, 45]
MAIN_PORTFOLIO_CAGR_REF = 0.10  # user's main asset-allocation sleeve, reference only (O-0 pending)


@dataclass(frozen=True)
class ScorecardLines:
    """SPEC-v1.5 §6.1 target lines (及格 / 满意)."""

    win_h_pass: float = 0.55
    win_h_sat: float = 0.60
    win_excess_pass: float = 0.55
    win_excess_sat: float = 0.60
    payoff_pass: float = 1.30
    payoff_sat: float = 1.50
    profit_factor_pass: float = 1.30
    profit_factor_sat: float = 1.50
    mean_net_pass: float = 0.05
    mean_net_sat: float = 0.08
    clusters_pass: int = 30
    clusters_sat: int = 50
    opps_per_year_lo: float = 2.0
    opps_per_year_hi: float = 10.0
    opps_per_year_sat_hi: float = 6.0
    hold_days_lo: float = 20.0
    hold_days_hi: float = 120.0
    mdd_pass: float = 0.15
    mdd_sat: float = 0.10
    main_portfolio_cagr: float = 0.10
    annual_gap_pass: float = 0.0
    annual_gap_sat: float = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(obj: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats to JSON-safe values."""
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
    if isinstance(obj, (np.ndarray,)):
        return _clean(obj.tolist())
    return obj


def _pct(v: float | None, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _num(v: float | None, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def _item(
    key: str,
    label: str,
    value: float | int | None,
    pass_ok: bool,
    sat_ok: bool,
    pass_line: str,
    sat_line: str,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "value": value,
        "pass_line": pass_line,
        "sat_line": sat_line,
        "pass": bool(pass_ok),
        "satisfied": bool(sat_ok),
    }


def _verdict(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    n_pass = sum(1 for it in items if it["pass"])
    n_sat = sum(1 for it in items if it["satisfied"])
    return {
        "n_items": n,
        "n_pass": n_pass,
        "n_sat": n_sat,
        "pass_all": n_pass == n,
        "sat_all": n_sat == n,
        "failed": [it["key"] for it in items if not it["pass"]],
        "not_satisfied": [it["key"] for it in items if not it["satisfied"]],
    }


# ---------------------------------------------------------------------------
# Per-trade scorecard (signal level, all executed events)
# ---------------------------------------------------------------------------


def per_trade_stats(df: pd.DataFrame, n_boot: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Compute per-trade stats from an events frame (columns: net, E_main, week_id, holding_days, signal_date)."""
    net = df["net"].to_numpy(dtype=float)
    e_main = df["E_main"].to_numpy(dtype=float)
    clusters = df["week_id"].to_numpy()
    n_events = int(len(df))
    n_clusters = int(pd.Series(clusters).nunique())
    years = pd.to_datetime(df["signal_date"]).dt.year
    year_min, year_max = int(years.min()), int(years.max())
    span_years = year_max - year_min + 1

    wins = net[net > 0]
    losses = net[net < 0]
    mean_net, net_lo, net_hi = fast_bootstrap_mean(net, clusters, n_boot, seed)
    mean_e, e_lo, e_hi = fast_bootstrap_mean(e_main, clusters, n_boot, seed + 1)
    win_h = float((net > 0).mean())
    win_ex = float((e_main > 0).mean())
    _, win_h_lo, win_h_hi = fast_bootstrap_mean((net > 0).astype(float), clusters, n_boot, seed + 2)
    _, win_ex_lo, win_ex_hi = fast_bootstrap_mean((e_main > 0).astype(float), clusters, n_boot, seed + 3)

    hold = df["holding_days"].to_numpy(dtype=float) if "holding_days" in df.columns else np.array([np.nan])
    return {
        "n_events": n_events,
        "n_clusters": n_clusters,
        "year_min": year_min,
        "year_max": year_max,
        "span_years": span_years,
        "trigger_weeks_per_year": n_clusters / span_years,
        "trades_per_year": n_events / span_years,
        "win_H": win_h,
        "win_H_ci": [win_h_lo, win_h_hi],
        "win_excess": win_ex,
        "win_excess_ci": [win_ex_lo, win_ex_hi],
        "payoff": float(payoff_ratio(net)) if len(wins) and len(losses) else float("nan"),
        "profit_factor": float(profit_factor(net)) if len(losses) else float("inf"),
        "mean_net": float(mean_net),
        "mean_net_ci": [net_lo, net_hi],
        "median_net": float(np.median(net)),
        "mean_excess": float(mean_e),
        "mean_excess_ci": [e_lo, e_hi],
        "cvar5": float(cvar(net, 0.05)),
        "max_loss": float(net.min()),
        "max_gain": float(net.max()),
        "mean_holding_days": float(np.nanmean(hold)) if len(hold) else float("nan"),
    }


def judge_per_trade(stats: dict[str, Any], lines: ScorecardLines = ScorecardLines()) -> dict[str, Any]:
    items = [
        _item("win_H", "涨了算赢", stats["win_H"], stats["win_H"] >= lines.win_h_pass, stats["win_H"] >= lines.win_h_sat, f"≥{lines.win_h_pass:.0%}", f"≥{lines.win_h_sat:.0%}"),
        _item("win_excess", "跑赢同期市场", stats["win_excess"], stats["win_excess"] >= lines.win_excess_pass, stats["win_excess"] >= lines.win_excess_sat, f"≥{lines.win_excess_pass:.0%}", f"≥{lines.win_excess_sat:.0%}"),
        _item("payoff", "赢的均赚 ÷ 亏的均亏", stats["payoff"], stats["payoff"] >= lines.payoff_pass, stats["payoff"] >= lines.payoff_sat, f"≥{lines.payoff_pass:.1f}", f"≥{lines.payoff_sat:.1f}"),
        _item("profit_factor", "利润因子", stats["profit_factor"], stats["profit_factor"] >= lines.profit_factor_pass, stats["profit_factor"] >= lines.profit_factor_sat, f"≥{lines.profit_factor_pass:.1f}", f"≥{lines.profit_factor_sat:.1f}"),
        _item("mean_net", "单笔均净赚", stats["mean_net"], stats["mean_net"] >= lines.mean_net_pass, stats["mean_net"] >= lines.mean_net_sat, f"≥{lines.mean_net_pass:.0%}", f"≥{lines.mean_net_sat:.0%}"),
        _item("n_clusters", "独立机会数", stats["n_clusters"], stats["n_clusters"] >= lines.clusters_pass, stats["n_clusters"] >= lines.clusters_sat, f"≥{lines.clusters_pass}", f"≥{lines.clusters_sat}"),
        _item("opps_per_year", "一年几次机会（触发周/年）", stats["trigger_weeks_per_year"], stats["trigger_weeks_per_year"] <= lines.opps_per_year_hi, stats["trigger_weeks_per_year"] <= lines.opps_per_year_sat_hi, f"≤{lines.opps_per_year_hi:g} 次", f"≤{lines.opps_per_year_sat_hi:g} 次"),
        _item("holding_days", "每次持有（交易日）", stats["mean_holding_days"], lines.hold_days_lo <= stats["mean_holding_days"] <= lines.hold_days_hi, lines.hold_days_lo <= stats["mean_holding_days"] <= lines.hold_days_hi, f"{lines.hold_days_lo:g}–{lines.hold_days_hi:g}", f"{lines.hold_days_lo:g}–{lines.hold_days_hi:g}"),
    ]
    return {"items": items, **_verdict(items)}


def per_year_table(df: pd.DataFrame) -> list[dict[str, Any]]:
    d = df.copy()
    d["year"] = pd.to_datetime(d["signal_date"]).dt.year
    rows: list[dict[str, Any]] = []
    for year, g in d.groupby("year"):
        net = g["net"].to_numpy(dtype=float)
        e_main = g["E_main"].to_numpy(dtype=float)
        wins, losses = net[net > 0], net[net < 0]
        rows.append(
            {
                "year": int(year),
                "n_events": int(len(g)),
                "n_clusters": int(g["week_id"].nunique()),
                "mean_net": float(net.mean()),
                "win_H": float((net > 0).mean()),
                "mean_excess": float(e_main.mean()),
                "win_excess": float((e_main > 0).mean()),
                "payoff": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else None,
                "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else None,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Satellite sleeve view (NAV_account, P grid)
# ---------------------------------------------------------------------------


def satellite_trade_stats(trades: pd.DataFrame) -> dict[str, Any]:
    """Executed-trade stats for a satellite sleeve (NAV_account ledger)."""
    if len(trades) == 0:
        return {"n_trades": 0}
    ret = trades["pnl"].to_numpy(dtype=float) / (trades["entry_amount"].to_numpy(dtype=float) + trades["buy_fee"].to_numpy(dtype=float))
    wins, losses = ret[ret > 0], ret[ret < 0]
    return {
        "n_trades": int(len(trades)),
        "win_H": float((ret > 0).mean()),
        "payoff": float(payoff_ratio(ret)) if len(wins) and len(losses) else float("nan"),
        "profit_factor": float(profit_factor(ret)) if len(losses) else float("inf"),
        "mean_net": float(ret.mean()),
        "median_net": float(np.median(ret)),
        "cvar5": float(cvar(ret, 0.05)),
        "max_loss": float(ret.min()),
        "max_gain": float(ret.max()),
        "dividends_net_total": float(trades["dividends_net"].sum()) if "dividends_net" in trades.columns else 0.0,
    }


def recompute_nav_metrics(nav_series: pd.DataFrame) -> dict[str, Any]:
    """Recompute CAGR / MDD / mean utilization from the frozen NAV_account parquet."""
    g = nav_series.sort_values("date")
    navs = g["nav_account"].to_numpy(dtype=float)
    n_days = len(navs) - 1
    if n_days <= 0:
        return {"n_days": 0}
    cagr_nav = float((navs[-1] / navs[0]) ** (TRADING_DAYS / n_days) - 1.0)
    return {
        "n_days": int(n_days),
        "cagr_nav": cagr_nav,
        "mdd_nav": float(max_drawdown(navs)),
        "u": float(g["u_row"].to_numpy(dtype=float).mean()),
        "first_nav": float(navs[0]),
        "last_nav": float(navs[-1]),
    }


def judge_satellite(nav: dict[str, Any], lines: ScorecardLines = ScorecardLines()) -> dict[str, Any]:
    """v1.5 lines after O-0/O-1 (2026-12-28): benchmark = main portfolio 10%, MDD floor = 15%."""
    gap = nav["cagr_nav"] - lines.main_portfolio_cagr
    items = [
        _item("mdd_nav", "卫星仓最大回撤", nav["mdd_nav"], abs(nav["mdd_nav"]) <= lines.mdd_pass, abs(nav["mdd_nav"]) <= lines.mdd_sat, f"≤{lines.mdd_pass:.0%}", f"≤{lines.mdd_sat:.0%}"),
        _item("annual_vs_main10", "卫星仓年化 vs 主仓 10%", nav["cagr_nav"], gap >= lines.annual_gap_pass, gap >= lines.annual_gap_sat, f"≥{lines.main_portfolio_cagr + lines.annual_gap_pass:.0%}", f"≥{lines.main_portfolio_cagr + lines.annual_gap_sat:.0%}"),
    ]
    return {"items": items, **_verdict(items)}


# ---------------------------------------------------------------------------
# Build report
# ---------------------------------------------------------------------------


def build_scorecard(
    events_path: Path = DEFAULT_EVENTS,
    pgrid_dir: Path = DEFAULT_PGRID_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_boot: int = 10_000,
    lines: ScorecardLines = ScorecardLines(),
) -> dict[str, Any]:
    t0 = time.time()
    events_path = Path(events_path)
    pgrid_dir = Path(pgrid_dir)
    out_dir = Path(out_dir)

    events = pd.read_parquet(events_path)
    report_json_path = pgrid_dir / "module_a_econ_pgrid_report.json"
    trades_path = pgrid_dir / "module_a_pgrid_trades.parquet"
    nav_path = pgrid_dir / "module_a_pgrid_nav_account.parquet"
    pgrid = json.loads(report_json_path.read_text(encoding="utf-8"))
    trades = pd.read_parquet(trades_path)
    nav = pd.read_parquet(nav_path)

    # --- 1. per-trade scorecard (signal level, all executed events) ---
    per_trade_rows: list[dict[str, Any]] = []
    for h in HS:
        for var in H3_VARIANTS:
            sub = events[(events["variant"] == var) & (events["h"] == h)]
            if len(sub) == 0:
                continue
            stats = per_trade_stats(sub, n_boot=n_boot)
            per_trade_rows.append(
                {
                    "variant": var,
                    "h": int(h),
                    "stats": stats,
                    "verdict": judge_per_trade(stats, lines),
                }
            )

    # --- 2. satellite sleeve view (NAV_account, P grid) ---
    satellite_rows: list[dict[str, Any]] = []
    max_recompute_diff = 0.0
    for p_key, by_key in pgrid["results"].items():
        for key, res in by_key.items():
            var = res["variant"]
            if var not in H3_VARIANTS:
                continue
            h = int(res["h"])
            P = float(res["P"])
            tr = trades[(trades["variant"] == var) & (trades["h"] == h) & (trades["P"] == P) & (trades["ledger"] == "NAV_account")]
            nav_json = res["nav_account"]
            if h in (45, 60):
                nav_s = nav[(nav["variant"] == var) & (nav["h"] == h) & (nav["P"] == P)]
                recomputed = recompute_nav_metrics(nav_s)
                diffs = [
                    abs(recomputed.get("cagr_nav", 0.0) - nav_json["cagr_nav"]),
                    abs(recomputed.get("mdd_nav", 0.0) - nav_json["mdd_nav"]),
                    abs(recomputed.get("u", 0.0) - nav_json["u"]),
                ]
                diff = float(max(diffs))
                max_recompute_diff = max(max_recompute_diff, diff)
            else:
                # NAV parquet is only persisted for H=45/60 (module_a_econ_pgrid.py); H=20/90/120 stay JSON-only.
                recomputed = None
                diff = None
            trade_stats = satellite_trade_stats(tr)
            nav_view = {
                "final_nav": nav_json["final_nav"],
                "cagr_nav": nav_json["cagr_nav"],
                "cagr_cash": nav_json["cagr_cash"],
                "cagr_excess": nav_json["cagr_excess"],
                "cagr_excess_bcm": nav_json.get("cagr_excess_bcm"),
                "mdd_nav": nav_json["mdd_nav"],
                "mdd_strategy": nav_json.get("mdd_strategy"),
                "calmar": nav_json.get("calmar"),
                "u": nav_json["u"],
                "roic_ann": nav_json.get("roic_ann"),
                "total_pnl": nav_json.get("total_pnl"),
                "total_fees": nav_json.get("total_fees"),
                "dividends_net": nav_json.get("dividends_net"),
                "gap_to_main_portfolio_10pct": nav_json["cagr_nav"] - MAIN_PORTFOLIO_CAGR_REF,
            }
            satellite_rows.append(
                {
                    "variant": var,
                    "h": h,
                    "P": P,
                    "max_positions_cap": res.get("max_positions_cap"),
                    "n_signal_candidates": res.get("n_signal_candidates"),
                    "n_trades": trade_stats.get("n_trades", 0),
                    "ca_coverage": res.get("ca_coverage"),
                    "trade_stats": trade_stats,
                    "nav": nav_view,
                    "recompute": recomputed,
                    "recompute_max_abs_diff": diff,
                    "skips": res.get("concurrency_cash_skips"),
                    "skip_reasons_combined": res.get("skip_reasons_combined_for_ref"),
                    "verdict": judge_satellite(nav_view, lines),
                }
            )

    # --- 3. reference clue: H3-MR-L H=60 ---
    ref_sub = events[(events["variant"] == "H3-MR-L") & (events["h"] == 60)]
    ref_stats = per_trade_stats(ref_sub, n_boot=n_boot)
    ref_p30000 = next(
        (r for r in satellite_rows if r["variant"] == "H3-MR-L" and r["h"] == 60 and abs(r["P"] - 30_000.0) < 1e-6),
        None,
    )
    reference_clue = {
        "variant": "H3-MR-L",
        "h": 60,
        "status": "Clue（线索）— 已记录 / 未获独立验证 / 不执行",
        "signal_level": ref_stats,
        "signal_verdict": judge_per_trade(ref_stats, lines),
        "per_year": per_year_table(ref_sub),
        "satellite_p30000": ref_p30000,
        "note": "H3-MR-L 是 7 个 H3 变体里按旧尺子最接近达标的一个，属于 56 格经济网格里唯一双过的格子；v1.5 下只作第一号对照线索，不晋升、不进实盘（SPEC-v1.5 §6.3/§6.4）。",
    }

    # --- 4. summary ---
    h60_rows = [r for r in per_trade_rows if r["h"] == 60]
    h45_rows = [r for r in per_trade_rows if r["h"] == 45]
    sat_h60_p30 = [r for r in satellite_rows if r["h"] == 60 and abs(r["P"] - 30_000.0) < 1e-6]
    sat_h60 = [r for r in satellite_rows if r["h"] == 60]
    best_gap = max(sat_h60, key=lambda r: r["nav"]["gap_to_main_portfolio_10pct"]) if sat_h60 else None
    summary = {
        "per_trade_H60_pass_all": [r["variant"] for r in h60_rows if r["verdict"]["pass_all"]],
        "per_trade_H60_sat_all": [r["variant"] for r in h60_rows if r["verdict"]["sat_all"]],
        "per_trade_H45_pass_all": [r["variant"] for r in h45_rows if r["verdict"]["pass_all"]],
        "satellite_H60_P30000_pass_all": [r["variant"] for r in sat_h60_p30 if r["verdict"]["pass_all"]],
        "satellite_H60_any_P_pass_all": [
            f"{r['variant']}@P{int(r['P'])}" for r in sat_h60 if r["verdict"]["pass_all"]
        ],
        "satellite_H60_best_gap": (
            {
                "variant": best_gap["variant"],
                "P": best_gap["P"],
                "cagr_nav": best_gap["nav"]["cagr_nav"],
                "gap_to_main10": best_gap["nav"]["gap_to_main_portfolio_10pct"],
                "mdd_nav": best_gap["nav"]["mdd_nav"],
            }
            if best_gap
            else None
        ),
        "satellite_recompute_max_abs_diff": max_recompute_diff,
    }

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §5.2 / §6.1",
            "code_version": CODE_VERSION,
            "events_path": str(events_path),
            "events_sha256": sha256_file(events_path),
            "pgrid_report_sha256": sha256_file(report_json_path),
            "pgrid_trades_sha256": sha256_file(trades_path),
            "pgrid_nav_sha256": sha256_file(nav_path),
            "n_boot": int(n_boot),
            "lines": asdict(lines),
            "main_portfolio_cagr_ref": MAIN_PORTFOLIO_CAGR_REF,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.satellite_scorecard",
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "target_lines": [
            {"key": "win_H", "label": "涨了算赢的比例", "pass": "≥55%", "satisfactory": "≥60%"},
            {"key": "win_excess", "label": "跑赢同期市场的比例", "pass": "≥55%", "satisfactory": "≥60%"},
            {"key": "payoff", "label": "赢的均赚 ÷ 亏的均亏", "pass": "≥1.3", "satisfactory": "≥1.5"},
            {"key": "profit_factor", "label": "利润因子", "pass": "≥1.3", "satisfactory": "≥1.5"},
            {"key": "mean_net", "label": "单笔均净赚（扣费）", "pass": "≥5%", "satisfactory": "≥8%"},
            {"key": "opps_per_year", "label": "一年几次机会（触发周/年）", "pass": "≤10 次", "satisfactory": "≤6 次"},
            {"key": "holding_days", "label": "每次持有（交易日，可调）", "pass": "20–120", "satisfactory": "20–120"},
            {"key": "n_clusters", "label": "独立机会数", "pass": "≥30", "satisfactory": "≥50"},
            {"key": "mdd_nav", "label": "卫星仓最大回撤（用户底线）", "pass": "≤15%", "satisfactory": "≤10%"},
            {"key": "annual_vs_main10", "label": "卫星仓年化 vs 主仓 10%", "pass": "≥10%", "satisfactory": "≥15%"},
        ],
        "per_trade_scorecard": per_trade_rows,
        "satellite_scorecard": satellite_rows,
        "reference_clue": reference_clue,
        "summary": summary,
    }
    report = _clean(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _verdict_short(verdict: dict[str, Any]) -> str:
    return f"及格 {verdict['n_pass']}/{verdict['n_items']} · 满意 {verdict['n_sat']}/{verdict['n_items']}"


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    ref = report["reference_clue"]
    lines: list[str] = []
    add = lines.append

    add("# 卫星仓成绩单 v1（SPEC-v1.5 §5.2 / §6.1）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`")
    add("- 口径：20 万元卫星仓；低频、少量交易、持有 1–3 个月；**闲置现金不是缺点**（`u` 只报告，不扣分）。")
    add(f"- 复现命令：`{meta['reproduce']}`")
    add("- 输入：`reports/module_a_datacare_v1/module_a_events.parquet` + `reports/module_a_econ_pgrid_v1/`（全部为冻结产物，未重跑回测、未改冻结文件）。")
    add("")
    add("> 本成绩单是对照表，不是自动判定；**不追溯改判** v1.4 冻结结论。H3-MR-L 仍是“线索”，不是已证明的策略。")
    add("")

    add("## 1. 一页结论")
    add("")
    add(f"- H=60 主口径、每笔成绩单**全部过及格线**的 H3 变体：{('、'.join(s['per_trade_H60_pass_all']) or '无')}")
    add(f"- H=60 主口径、每笔成绩单**全部过满意线**的 H3 变体：{('、'.join(s['per_trade_H60_sat_all']) or '无')}")
    add(f"- H=45 确认口径、每笔成绩单全部过及格线：{('、'.join(s['per_trade_H45_pass_all']) or '无')}")
    add(f"- 卫星仓视图（H=60，P=3 万）**全部过及格线**（最大回撤 ≤15% 且 年化 ≥ 主仓 10%）：{('、'.join(s['satellite_H60_P30000_pass_all']) or '无')}")
    add(f"- 卫星仓视图（H=60，全部 P）**全部过及格线**的格子：{('、'.join(s['satellite_H60_any_P_pass_all']) or '无')}")
    bg = s.get("satellite_H60_best_gap")
    if bg:
        add(
            f"- 离主仓 10% 最近的一格：{bg['variant']} × P={int(bg['P'])}：年化 {_pct(bg['cagr_nav'])}、"
            f"差主仓 {_pct(bg['gap_to_main10'])}、最大回撤 {_pct(bg['mdd_nav'])}。"
        )
    add(f"- 卫星仓 NAV 由 parquet 独立重算与冻结 JSON 的最大差异：{s['satellite_recompute_max_abs_diff']:.3g}（应为 0）")
    add("")

    add("## 2. 目标线（SPEC-v1.5 §6.1）")
    add("")
    add("| 看什么 | 及格线 | 满意线 |")
    add("|---|---:|---:|")
    for it in report["target_lines"]:
        add(f"| {it['label']} | {it['pass']} | {it['satisfactory']} |")
    add("")

    add("## 3. 每笔交易成绩单（信号级，全部执行事件）")
    add("")
    for h, title in ((60, "3.1 H=60 主口径"), (45, "3.2 H=45 确认口径")):
        add(f"### {title}")
        add("")
        add("| 变体 | 事件 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 利润因子 | 单笔均净赚 | 平均超额 | 年均机会 | 平均持有 | 及格/满意 | 未过项 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for r in report["per_trade_scorecard"]:
            if r["h"] != h:
                continue
            st, v = r["stats"], r["verdict"]
            failed = "、".join(v["failed"]) or "—"
            add(
                f"| {r['variant']} | {st['n_events']} | {st['n_clusters']} | {_pct(st['win_H'])} | {_pct(st['win_excess'])} | "
                f"{_num(st['payoff'])} | {_num(st['profit_factor'])} | {_pct(st['mean_net'])} | {_pct(st['mean_excess'])} | "
                f"{_num(st['trigger_weeks_per_year'])} | {_num(st['mean_holding_days'], 0)} | {_verdict_short(v)} | {failed} |"
            )
        add("")

    add("## 4. 卫星仓资金曲线视图（NAV_account，CA=100%）")
    add("")
    add("### 4.1 H=60，P=3 万（7 个 H3 变体）")
    add("")
    add("| 变体 | 成交笔数 | 实际每笔胜率 | 实际每笔均净赚 | 年化 | 年化 vs 主仓 10%（差） | 相对现金超额（参考） | 最大回撤 | 利用率（仅报告） | 跳过 MAX_POSITIONS | 及格/满意 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in report["satellite_scorecard"]:
        if r["h"] != 60 or abs(r["P"] - 30_000.0) > 1e-6:
            continue
        ts, nv, v = r["trade_stats"], r["nav"], r["verdict"]
        skips = (r["skips"] or {}).get("MAX_POSITIONS", 0)
        add(
            f"| {r['variant']} | {r['n_trades']} | {_pct(ts.get('win_H'))} | {_pct(ts.get('mean_net'))} | {_pct(nv['cagr_nav'])} | "
            f"{_pct(nv['gap_to_main_portfolio_10pct'])} | {_pct(nv['cagr_excess'])} | {_pct(nv['mdd_nav'])} | {_pct(nv['u'])} | {skips} | {_verdict_short(v)} |"
        )
    add("")

    add("### 4.2 H3-MR-L 全 P 网格（H=60 / H=45）")
    add("")
    add("| H | P | 成交笔数 | 实际每笔胜率 | 实际每笔均净赚 | 年化 | 年化 vs 主仓 10%（差） | 相对现金超额（参考） | 最大回撤 | 利用率（仅报告） | 及格/满意 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in report["satellite_scorecard"]:
        if r["variant"] != "H3-MR-L" or r["h"] not in (60, 45):
            continue
        ts, nv, v = r["trade_stats"], r["nav"], r["verdict"]
        add(
            f"| {r['h']} | {int(r['P'])} | {r['n_trades']} | {_pct(ts.get('win_H'))} | {_pct(ts.get('mean_net'))} | {_pct(nv['cagr_nav'])} | "
            f"{_pct(nv['gap_to_main_portfolio_10pct'])} | {_pct(nv['cagr_excess'])} | {_pct(nv['mdd_nav'])} | {_pct(nv['u'])} | {_verdict_short(v)} |"
        )
    add("")

    add("## 5. 第一号对照线索：H3-MR-L（H=60）")
    add("")
    st = ref["signal_level"]
    add(f"- 定位：**{ref['status']}**")
    add(
        f"- 信号级（85 笔全部执行事件）：胜率 {_pct(st['win_H'])}（95% CI {_pct(st['win_H_ci'][0])}–{_pct(st['win_H_ci'][1])}），"
        f"超额胜率 {_pct(st['win_excess'])}（CI {_pct(st['win_excess_ci'][0])}–{_pct(st['win_excess_ci'][1])}），"
        f"盈亏比 {_num(st['payoff'])}，利润因子 {_num(st['profit_factor'])}，单笔均净赚 {_pct(st['mean_net'])}，"
        f"平均超额 {_pct(st['mean_excess'])}，独立机会 {st['n_clusters']} 个。"
    )
    sp = ref.get("satellite_p30000")
    if sp:
        ts, nv = sp["trade_stats"], sp["nav"]
        add(
            f"- 卫星仓 P=3 万实际成交：{sp['n_trades']} 笔，胜率 {_pct(ts.get('win_H'))}，单笔均净赚 {_pct(ts.get('mean_net'))}，"
            f"年化 {_pct(nv['cagr_nav'])}，相对现金超额 {_pct(nv['cagr_excess'])}，最大回撤 {_pct(nv['mdd_nav'])}，"
            f"利用率 {_pct(nv['u'])}（仅报告）。"
        )
    add("")
    add("### 5.1 分年（信号级）")
    add("")
    add("| 年份 | 事件 | 独立机会 | 平均净赚 | 胜率 | 平均超额 | 超额胜率 | 盈亏比 | 利润因子 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in ref["per_year"]:
        add(
            f"| {row['year']} | {row['n_events']} | {row['n_clusters']} | {_pct(row['mean_net'])} | {_pct(row['win_H'])} | "
            f"{_pct(row['mean_excess'])} | {_pct(row['win_excess'])} | {_num(row['payoff'])} | {_num(row['profit_factor'])} |"
        )
    add("")
    if sp and sp.get("skips"):
        add("### 5.2 卫星仓跳过原因（H3-MR-L，H=60，P=3 万）")
        add("")
        add("| 原因 | 次数 |")
        add("|---|---:|")
        for k, v in sp["skips"].items():
            add(f"| {k} | {v} |")
        add("")

    add("## 6. 口径与校验")
    add("")
    add(f"- 事件表 SHA-256：`{meta['events_sha256']}`")
    add(f"- 经济性网格报告 SHA-256：`{meta['pgrid_report_sha256']}`")
    add(f"- 交易表 SHA-256：`{meta['pgrid_trades_sha256']}`")
    add(f"- 净值表 SHA-256：`{meta['pgrid_nav_sha256']}`")
    add("- 卫星仓视图的 `CAGR_NAV` / `MDD_NAV` / `u` 已用 `module_a_pgrid_nav_account.parquet` 独立重算并与冻结 JSON 对拍，差异见 §1。")
    add("- O-0/O-1/O-2 已定（2026-12-28）：基准 = 主仓 10%/年；回撤底线 = 15%；一年 ≤10 次信号；持有期可调（20–120 交易日）。相对现金超额仅参考。")
    add("- 旧 v1.4 的 70% 绝对胜率线、5% 账户年化线仅作为历史记录，不再作为 v1.5 主判据；旧报告不重判。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="卫星仓成绩单（SPEC-v1.5 §6.1）")
    ap.add_argument("--events", default=str(DEFAULT_EVENTS))
    ap.add_argument("--pgrid-dir", default=str(DEFAULT_PGRID_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    report = build_scorecard(
        events_path=Path(args.events),
        pgrid_dir=Path(args.pgrid_dir),
        out_dir=Path(args.out_dir),
        n_boot=args.n_boot,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'scorecard.json'} and scorecard.md")


if __name__ == "__main__":
    main()
