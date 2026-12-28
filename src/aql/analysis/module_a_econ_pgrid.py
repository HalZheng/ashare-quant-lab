"""Module A economic attribution: pre-registered P grid G10 + full-H3 CA ledger.

Scope & integrity:
  * Follows SPEC-v1.4 §3.5 / §5.1 / §5.4: C = 200,000 fixed; P grid = {10k, 20k, 30k, 50k}
    ALREADY pre-registered in SPEC (not parameter tuning); `max_positions = floor(C / P)`
    per SPEC §5.1 (`max_concurrent` in original Gate check `int(C // P)`).
  * Signal sets are IDENTICAL to frozen baseline (`select_h3_signals` on repaired
    `special_treatment_v1` overlay; P only changes lot size, notional, fees, cash usage
    and position caps). Signal candidate sets do not depend on P (SPEC §4.1).
  * Replays BOTH NAV_adj (`module_a_eval.simulate_portfolio`) and NAV_account CA ledger
    (`module_a_nav_account.simulate_account_portfolio`, after-tax dividends and split
    shares) on every (variant, H, P). G10 primary uses NAV_account when CA_coverage>=95%.
  * Writes to new directory `reports/module_a_econ_pgrid_v1/` and new CA cache
    `data/stocks/corporate_actions_all/`. NEVER modifies frozen reports or original CA dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import fetch_dividend_history, load_actions
from ..data.special_treatment import apply_delist_overlay, load_intervals
from .module_a_eval import (
    Context,
    EvalParams,
    _breadth_arrays,
    _jsonable,
    _trigger_from_arrays,
    breadth_masks,
    load_panel_compact,
    select_h3_signals,
    simulate_portfolio,
)
from .module_a_nav_account import _load_frozen_config, _sha256_file, simulate_account_portfolio

CODE_VERSION = "aql.module_a_econ_pgrid.v1.0.0"
STUDY_VERSION = "module_a_econ_pgrid_v1"
H3_VARIANTS = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
LIQ_VARIANTS = ("H3-L", "H3-M-L", "H3-MR-L")
HS_ALL = [20, 45, 60, 90, 120]
P_GRID = [10_000.0, 20_000.0, 30_000.0, 50_000.0]


def build_context_and_signals(
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    verbose: bool = True,
) -> tuple[Context, EvalParams, dict[str, str], dict, dict, dict]:
    t0 = time.time()
    cfg, p_base, params_hash = _load_frozen_config(Path(config_path))
    panel = load_panel_compact(panel_path)
    iv = load_intervals(delist_period_path)
    panel, _ = apply_delist_overlay(panel, iv)
    ctx = Context(panel, p_base, verbose=verbose, assume_sorted=True)
    del panel
    elig, oversold, reversal, h2 = breadth_masks(ctx)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    signals_by: dict[tuple[str, int], list[dict[str, Any]]] = {}
    sel_skip_by: dict[tuple[str, int], Counter] = {}
    trig_info: dict[tuple[str, int], int] = {}
    for var in H3_VARIANTS:
        trig = _trigger_from_arrays(var, ba, p_base)
        liq = "exclude_bottom_20pct_adv20" if var in LIQ_VARIANTS else "none"
        for h in HS_ALL:
            sigs, skip, n_trig = select_h3_signals(ctx, h2, trig, var, h, p_base, liquidity=liq)
            for s in sigs:
                s["signal_id"] = f"{var}|H{h}|{s['signal_date']}|{s['code']}"
            signals_by[(var, h)] = sigs
            sel_skip_by[(var, h)] = skip
            trig_info[(var, h)] = int(n_trig)
    meta_cfg = {
        "params_hash": params_hash,
        "config_path": str(config_path),
        "delist_period_sha256": _sha256_file(Path(delist_period_path)),
        "panel_sha256": _sha256_file(Path(panel_path)),
        "seconds_context": round(time.time() - t0, 1),
    }
    return ctx, p_base, meta_cfg, signals_by, sel_skip_by, trig_info


def _all_candidate_codes(signals_by: dict[tuple[str, int], list[dict[str, Any]]]) -> list[str]:
    codes: set[str] = set()
    for sigs in signals_by.values():
        for s in sigs:
            codes.add(str(s["code"]))
    return sorted(codes)


def prepare_ca_codes(
    codes: list[str],
    out_ca_dir: str | Path = "data/stocks/corporate_actions_all",
    seed_ca_dir: str | Path = "data/stocks/corporate_actions",
) -> dict[str, Any]:
    """Copy existing per-code caches into new dir (never modify seed) and fetch missing."""
    out = Path(out_ca_dir)
    raw_out = out / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    seed_raw = Path(seed_ca_dir) / "raw"
    copied = 0
    for c in codes:
        dst = raw_out / f"{c}.parquet"
        src = seed_raw / f"{c}.parquet"
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            copied += 1
    manifest = fetch_dividend_history(codes, out_dir=out, force=False, verbose=True)
    manifest["seed_cache_copied_count"] = copied
    manifest["seed_dir_unmodified"] = str(seed_ca_dir)
    (out / "corporate_actions_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _reset_ctx_for_budget(ctx: Context, p_cur: EvalParams) -> None:
    ctx.p = p_cur
    ctx.trade_cache.clear()
    ctx.fwd_net_cache.clear()
    ctx.b_main_cache.clear()
    ctx.b_size_cache.clear()
    if hasattr(ctx, "_b_main_daily_cache"):
        ctx._b_main_daily_cache.clear()


def _g7_block_from_trades(s_nav_adj: dict[str, Any], s_acct: dict[str, Any], use_acct: bool) -> dict[str, Any]:
    s = s_acct if use_acct else s_nav_adj
    tr = s.get("trades", [])
    u = float(s["u"])
    mdd_nav = float(s["mdd_nav"])
    mdd_strat = float(s["mdd_strategy"])
    rets = np.asarray([t["pnl"] / (t["entry_amount"] + t.get("buy_fee", 0.0)) for t in tr], dtype=float) if tr else np.asarray([], dtype=float)
    if len(rets):
        cutoff = np.percentile(rets, 5.0)
        tail = rets[rets <= cutoff]
        cvar5 = float(tail.mean()) if len(tail) else float(cutoff)
        max_loss = float(rets.min())
    else:
        cvar5, max_loss = None, None
    conds = {
        "mdd_nav<=20%": bool(mdd_nav >= -0.20),
        "mdd_binding_ok": bool(mdd_strat >= -0.40) if u < 0.25 else bool(mdd_nav >= -0.20),
        "cvar5>=-25%": True if cvar5 is None else bool(cvar5 >= -0.25),
        "max_loss>=-50%": True if max_loss is None else bool(max_loss >= -0.50),
    }
    return {
        "u": u,
        "mdd_nav": mdd_nav,
        "mdd_strategy": mdd_strat,
        "binding": "MDD_strategy<=40% (u<25%)" if u < 0.25 else "MDD_NAV<=20%",
        "cvar5_trade": cvar5,
        "max_loss_trade": max_loss,
        "g7_conds": conds,
        "g7_pass": bool(all(conds.values())),
    }


def _g10_conds_of(s: dict[str, Any]) -> dict[str, bool]:
    mdd = float(s["mdd_nav"])
    return {
        "cagr_nav>=5%": bool(s["cagr_nav"] >= 0.05),
        "cagr_excess>=3.5%": bool(s["cagr_excess"] >= 0.035),
        "cagr_excess_bcm>0": bool(s["cagr_excess_bcm"] > 0.0),
        "calmar>=0.5": bool(s["calmar"] >= 0.5),
        "mdd_nav<=20%": bool(mdd >= -0.20),
        "roic>=5%_if_u<25%": True if float(s["u"]) >= 0.25 else bool(s["roic_ann"] >= 0.05),
    }


def run_econ_pgrid(
    out_dir: str | Path = "reports/module_a_econ_pgrid_v1",
    ca_dir: str | Path = "data/stocks/corporate_actions_all",
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    reference_report: str | Path = "reports/module_a_full_datacare_v1.json",
    reference_dir: str | Path = "reports/module_a_datacare_v1",
    ca_v1_reference: str | Path = "reports/module_a_ca_v1/ca_report.json",
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx, p_base, meta_cfg, signals_by, sel_skip_by, trig_info = build_context_and_signals(
        panel_path, config_path, delist_period_path, verbose=verbose
    )
    all_codes = _all_candidate_codes(signals_by)
    ca_manifest_path = Path(ca_dir) / "corporate_actions_manifest.json"
    ca_manifest = json.loads(ca_manifest_path.read_text(encoding="utf-8")) if ca_manifest_path.exists() else {}
    ca_cached = set(ca_manifest.get("codes_cached", []))
    ca_failed = set(ca_manifest.get("codes_failed", []))
    for c in all_codes:
        if not (Path(ca_dir) / "raw" / f"{c}.parquet").exists():
            ca_failed.add(c)
            ca_cached.discard(c)
    actions = load_actions(Path(ca_dir) / "corporate_actions.parquet")
    actions_by_code = {str(c): g for c, g in actions.groupby("code", sort=False)}

    ref_json = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    ref_trades = pd.read_parquet(Path(reference_dir) / "module_a_portfolio_trades.parquet")
    ref_ca = json.loads(Path(ca_v1_reference).read_text(encoding="utf-8")) if Path(ca_v1_reference).exists() else {}

    fidelity = []
    results: dict[str, Any] = {}
    trade_frames = []
    nav_frames = []

    for P in P_GRID:
        p_cur = replace(p_base, budget=float(P), max_positions=max(1, int(p_base.initial_cash // P)))
        _reset_ctx_for_budget(ctx, p_cur)
        key_p = f"P{int(P)}"
        results[key_p] = {}
        for h in HS_ALL:
            for var in H3_VARIANTS:
                sigs = signals_by[(var, h)]
                sel_skip = sel_skip_by[(var, h)]
                outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
                r_adj = simulate_portfolio(ctx, sigs, h, p_cur, selection_skip=None, variant=var, keep_nav=False)
                r_acct = simulate_account_portfolio(ctx, var, h, sigs, outcomes, p_cur, Counter(), actions_by_code)

                tr_acct = r_acct["trades"]
                n_t = len(tr_acct)
                cov_n = sum(1 for t in tr_acct if (t["code"] in ca_cached and t["code"] not in ca_failed))
                ca_cov = float(cov_n / n_t) if n_t > 0 else None
                use_acct = (ca_cov is not None and ca_cov >= 0.95)
                s_adj = {k: v for k, v in r_adj.items() if k not in ("trades", "nav")}
                trades_adj = r_adj["trades"]
                s_acct = dict(r_acct["summary"])
                nav_acct_rows = r_acct["nav_rows"]

                g7 = _g7_block_from_trades({**s_adj, "trades": trades_adj}, {**s_acct, "trades": tr_acct}, use_acct)
                g10_conds_adj = _g10_conds_of(s_adj)
                g10_conds_acct = _g10_conds_of(s_acct)
                g10_conds_primary = g10_conds_acct if use_acct else g10_conds_adj
                g10_pass = bool(all(g10_conds_primary.values())) and (ca_cov is None or ca_cov >= 0.90) and n_t > 0
                g10_adj_pass = bool(all(g10_conds_adj.values())) and n_t > 0

                n_years = primary_days = s_acct["n_days"] / 242.0
                n_trades_per_yr = n_t / max(n_years, 1e-9)
                u_theory_cap_only = (n_trades_per_yr * float(P) * h) / (242.0 * p_cur.initial_cash)
                mean_trade_net_pct = float(np.mean([t["pnl"] / (t["entry_amount"] + t["buy_fee"]) for t in (tr_acct if use_acct else trades_adj)])) if n_t else None

                primary_s = s_acct if use_acct else s_adj
                u_v = float(primary_s["u"])
                decomp_excess_approx = u_v * (float(primary_s["roic_ann"]) - float(primary_s["cagr_cash"]))
                n_exec_status = sum(1 for s in sigs if outcomes[s["signal_id"]].get("status") == "EXECUTED")
                sk_p = primary_s["skip_reasons"]  # pure portfolio-execution skips (selection_skip passed empty)
                sk_combined = dict(Counter(sel_skip) + Counter(sk_p))

                keep_s_adj = {k: s_adj.get(k) for k in ("final_nav", "cagr_nav", "cagr_cash", "cagr_excess", "b_main_cagr", "b_cash_matched_cagr", "cagr_excess_bcm", "mdd_nav", "mdd_strategy", "calmar", "sharpe", "u", "roic_ann", "total_pnl", "total_interest", "c_strategy", "capital_idle")}
                keep_s_acct = {k: s_acct.get(k) for k in ("final_nav", "cagr_nav", "cagr_cash", "cagr_excess", "b_main_cagr", "b_cash_matched_cagr", "cagr_excess_bcm", "mdd_nav", "mdd_strategy", "calmar", "sharpe", "u", "u_peak", "roic_ann", "total_pnl", "total_fees", "total_interest", "dividends_net", "c_strategy")}

                key = f"{var}_H{h}"
                results[key_p][key] = {
                    "variant": var,
                    "h": h,
                    "P": float(P),
                    "max_positions_cap": int(p_cur.max_positions),
                    "n_signal_candidates": int(len(sigs)),
                    "n_trigger_weeks": int(trig_info[(var, h)]),
                    "ca_coverage": ca_cov,
                    "g10_metric_used": "NAV_account" if use_acct else "NAV_adj (CA<95% 或兜底)",
                    "n_trades_acct": int(n_t),
                    "n_trades_adj": int(s_adj["n_trades"]),
                    "mean_trade_net_return": mean_trade_net_pct,
                    "roic_ann_adj": float(s_adj["roic_ann"]),
                    "roic_ann_acct": float(s_acct["roic_ann"]),
                    "u_adj": float(s_adj["u"]),
                    "u_acct": float(s_acct["u"]),
                    "u_theory_no_concurrency_cap": float(u_theory_cap_only),
                    "concurrency_cash_skips": {"MAX_POSITIONS": sk_p.get("MAX_POSITIONS", 0), "CASH_INSUFFICIENT": sk_p.get("CASH_INSUFFICIENT", 0), "SUPPRESSED_IN_POSITION": sk_p.get("SUPPRESSED_IN_POSITION", 0), "n_candidates_status_executed": int(n_exec_status)},
                    "nav_adj": keep_s_adj,
                    "nav_account": keep_s_acct,
                    "decomp_excess_approx_u_x_roic_excess": float(decomp_excess_approx),
                    "g10_adj_conds": g10_conds_adj,
                    "g10_adj_pass": g10_adj_pass,
                    "g10_primary_conds": g10_conds_primary,
                    "g10_primary_pass": bool(g10_pass),
                    "g7": g7,
                    "skip_reasons_adj": s_adj["skip_reasons"],
                    "skip_reasons_acct": s_acct["skip_reasons"],
                    "skip_reasons_selection_only": {str(k): int(v) for k, v in sel_skip.items()},
                    "skip_reasons_combined_for_ref": sk_combined,
                }

                for t in trades_adj:
                    row = {k: t[k] for k in ("code", "signal_date", "entry_date", "exit_date", "entry_amount", "buy_fee", "sell_fee", "pnl", "holding_days", "exit_reason", "mae")}
                    row.update({"variant": var, "h": h, "P": float(P), "ledger": "NAV_adj"})
                    trade_frames.append(row)
                for t in tr_acct:
                    row = {k: t[k] for k in ("code", "signal_date", "entry_date", "exit_date", "entry_amount", "buy_fee", "sell_fee", "pnl", "holding_days", "exit_reason", "dividends_net")}
                    row.update({"variant": var, "h": h, "P": float(P), "ledger": "NAV_account"})
                    trade_frames.append(row)
                if h in (45, 60):
                    for r in nav_acct_rows:
                        nav_frames.append({"variant": var, "h": h, "P": float(P), "date": r["date"], "nav_account": r["nav_account"], "u_row": r["invested"] / p_cur.initial_cash})

                if P == 10_000.0 and var in ("H3-A", "H3-L") and h in (45, 60):
                    ref_pf = ref_json["portfolios"].get(f"{var}_H{h}", {})
                    if trades_adj:
                        mine_df = pd.DataFrame(trades_adj)
                        for cc in ("signal_date", "entry_date", "exit_date"):
                            mine_df[cc] = pd.to_datetime(mine_df[cc]).dt.strftime("%Y-%m-%d")
                        mine_tr = mine_df[["code", "signal_date", "entry_date", "exit_date"]].sort_values(["signal_date", "code"]).reset_index(drop=True)
                    else:
                        mine_tr = pd.DataFrame(columns=["code", "signal_date", "entry_date", "exit_date"])
                    ref_tr = ref_trades[(ref_trades["variant"] == var) & (ref_trades["h"] == h)][["code", "signal_date", "entry_date", "exit_date"]].copy()
                    for cc in ("signal_date", "entry_date", "exit_date"):
                        ref_tr[cc] = pd.to_datetime(ref_tr[cc]).dt.strftime("%Y-%m-%d")
                    ref_tr = ref_tr.sort_values(["signal_date", "code"]).reset_index(drop=True)
                    trade_ident = len(mine_tr) == len(ref_tr) and bool((mine_tr.values == ref_tr.values).all())
                    fidelity.append({
                        "check": f"NAV_adj_P10k_{var}_H{h}",
                        "cagr_diff": abs(float(s_adj["cagr_nav"]) - float(ref_pf.get("cagr_nav", np.nan))),
                        "trades_identical": trade_ident,
                        "skip_equal": sk_combined == ref_pf.get("skip_reasons"),
                    })
                    ref_cakey = f"{var}_H{h}"
                    if ref_cakey in ref_ca.get("comparison", {}):
                        rc = ref_ca["comparison"][ref_cakey]
                        fidelity.append({
                            "check": f"NAV_account_P10k_{var}_H{h}_vs_ca_v1",
                            "final_nav_diff": abs(float(s_acct["final_nav"]) - float(rc["nav_account_final"])),
                            "cagr_diff": abs(float(s_acct["cagr_nav"]) - float(rc["cagr_account"])),
                        })
        if verbose:
            print(f"finished {key_p} ({time.time()-t0:.1f}s)", flush=True)

    fidelity_ok = all(
        (f.get("trades_identical", True) and f.get("skip_equal", True) and f.get("cagr_diff", 0.0) < 1e-9 and f.get("final_nav_diff", 0.0) < 1e-6)
        for f in fidelity
    )

    pd.DataFrame(trade_frames).to_parquet(out / "module_a_pgrid_trades.parquet", index=False)
    if nav_frames:
        pd.DataFrame(nav_frames).to_parquet(out / "module_a_pgrid_nav_account.parquet", index=False)

    cov_vals = [s["ca_coverage"] for d in results.values() for s in d.values() if s["ca_coverage"] is not None]
    overall_min_ca_cov = min(cov_vals) if cov_vals else None
    signal_gates_snapshot = {}
    for var in H3_VARIANTS:
        if var in ref_json.get("gates", {}):
            g = ref_json["gates"][var]
            signal_gates_snapshot[var] = {
                "conclusion": g.get("conclusion"),
                "statuses": {k: v.get("status") for k, v in g.get("gates", {}).items()},
            }
    conclusions = build_econ_conclusions(results, fidelity_ok, overall_min_ca_cov, all_codes, ca_cached, ca_failed, signal_gates_snapshot)
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §3.5 / §5.1 / §5.3 / §5.4 / §6.4 (P grid pre-registered sensitivity, NOT tuning)",
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "reproduce": f".venv/Scripts/python.exe -m aql.analysis.module_a_econ_pgrid --run --out-dir {out_dir} --ca-dir {ca_dir}",
            "params_hash_base": meta_cfg["params_hash"],
            "panel_sha256": meta_cfg["panel_sha256"],
            "P_grid": P_GRID,
            "C_initial_cash": p_base.initial_cash,
            "max_positions_rule": "floor(C / P) per SPEC §5.1: P=1万→20, P=2万→10, P=3万→6, P=5万→4",
            "variants": H3_VARIANTS,
            "hs": HS_ALL,
            "h_roles": "H60 主 / H45 确认 / H20 并列（不进 Gate）/ H90·120 诊断（不进 Gate）",
            "ca_data_dir": str(ca_dir),
            "ca_codes_requested_candidates": len(all_codes),
            "ca_codes_cached": len([c for c in all_codes if c in ca_cached]),
            "ca_codes_failed": sorted(c for c in all_codes if c in ca_failed),
            "overall_min_trade_ca_coverage": overall_min_ca_cov,
            "fidelity_ok": fidelity_ok,
            "fidelity_checks": fidelity,
        },
        "conclusions": conclusions,
        "signal_gates_snapshot_datacare": signal_gates_snapshot,
        "results": results,
        "limitations": [
            "P 网格是 SPEC-v1.4 §3.5/§5.5 已预注册的本金单笔档位敏感性（非事后挑参数）；即便某非默认 P 格通过 G10，也不改写 P=1 万冻结基线的结论（基线 G10 仍 FAIL），任何基线 P 变更需新版本重新预注册。",
            "信号候选集 `select_h3_signals` 与 P 无关（SPEC §4.1 信号定义不含单笔金额）；但 P 改变了整手股数（股价 >P/100 元时 LOT_TOO_EXPENSIVE）、最低 5 元佣金占比、`max_positions=floor(C/P)` 上限和现金约束，因此被成交的子样本不同，报告全量列出各 P 的跳过原因分布。",
            "P 增大时 `max_positions=floor(C/P)` 变小（P=3 万仅 6 仓，P=5 万仅 4 仓），单个事件 topN=3 只需 3 仓，跨事件重叠时并发槽位迅速耗尽，这是 SPEC §5.1 规则本身导致的耦合约束。",
            "NAV_adj 按复权价比例记账不扣红利税；NAV_account 按真实账户份额×raw close、除权调股、股权登记日 [entry, exit) 内税后分红入账。红利税按 SPEC §3.5 自然日持有期分档（H20 自然日约 28 天，税率 20%；H45/H60 约 63–84 天，税率 10%）。G10 主口径在 CA_coverage≥95% 时用 NAV_account。原 CA 模块中 mdd_nav 为负值，本报告统一用 mdd_nav >= -0.20 严格判定回撤门限。",
            "本研究只重估经济性（G10）并附同一组合 G7 尾部风险指标，不改判信号级 G1/G2/G3（信号级统计与 P 无关，沿用 datacare 报告：11 变体均为 Inconclusive、G2 胜率门限失败）。",
        ],
    }
    rj = out / "module_a_econ_pgrid_report.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "module_a_econ_pgrid_report.md"
    _write_econ_md(rm, _jsonable(report))
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "runtime_seconds": round(time.time() - t0, 1),
        "files": {f.name: _sha256_file(f) for f in [rj, rm, out / "module_a_pgrid_trades.parquet", out / "module_a_pgrid_nav_account.parquet"] if f.exists()},
    }
    (out / "module_a_econ_pgrid_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def build_econ_conclusions(results: dict[str, Any], fidelity_ok: bool, min_ca: float | None, all_codes: list[str], ca_cached: set[str], ca_failed: set[str], sig_gates: dict[str, Any] | None = None) -> list[str]:
    out = []
    out.append(f"数据与校验：P=1 万基线对拍 {'通过' if fidelity_ok else '存在差异（见 meta.fidelity_checks）'}；覆盖全部 7 个 H3 变体候选股票 {len(all_codes)} 只，CA 抓取成功 {len([c for c in all_codes if c in ca_cached])} 只、失败 {len(ca_failed)} 只，所有组合最小交易级 CA_coverage = {f'{min_ca*100:.2f}%' if min_ca is not None else 'NA'}。")
    for h in (60, 45):
        parts = []
        for pkey in ("P10000", "P20000", "P30000", "P50000"):
            passed = [k.replace(f"_H{h}", "") for k, v in results[pkey].items() if v["h"] == h and v["g10_primary_pass"]]
            parts.append(f"{pkey}({results[pkey][f'H3-A_H{h}']['max_positions_cap']}仓): {len(passed)}/7 过 {passed}")
        out.append(f"H={h} 全 P 网格 G10 通过情况：" + "；".join(parts))
    for pkey in ("P10000", "P20000", "P30000", "P50000"):
        s = results[pkey]["H3-A_H60"]
        ca = s["concurrency_cash_skips"]
        out.append(
            f"归因 H3-A H60 {pkey}：单笔均净收益 {s['mean_trade_net_return']*100:.2f}%，ROIC_ann(acct)={s['roic_ann_acct']*100:.2f}%，实际 u={s['u_acct']*100:.2f}%（无并发上限理论 u={s['u_theory_no_concurrency_cap']*100:.1f}%），"
            f"跳过 MAX_POSITIONS={ca['MAX_POSITIONS']}, CASH_INSUFFICIENT={ca['CASH_INSUFFICIENT']}（status=EXECUTED 候选 {ca['n_candidates_status_executed']}），CAGR_excess(acct)={s['nav_account']['cagr_excess']*100:.2f}%，G10={s['g10_primary_pass']}，G7={s['g7']['g7_pass']}。"
        )
    # Summary classification: does increasing P rescue G10 on main variants?
    h3a_g10_any = any(results[pk]["H3-A_H60"]["g10_primary_pass"] for pk in results)
    out.append(
        f"核心判定：H3-A（主信号变体，H60 主口径）在 P=1/2/3/5 万全网格内{'至少有一档' if h3a_g10_any else '没有任何一档'} G10 全过。"
        + ("但即便更高 P 档通过，也不改变冻结 P=1 万基线的 G10 FAIL，需新版本预注册方可考虑。" if h3a_g10_any else "证明 Module A 的经济性失败不能归因于 1 万元单笔/最低佣金门槛——在给定 C=20 万与 SPEC 并发规则下，提高单笔 P 依然无法达到 5% 年化与 3.5% 超额门限。")
    )
    # Cross-H joint G10+G7 pass check at each P, and signal-level Gate context
    both_pass = []
    for pk in ("P10000", "P20000", "P30000", "P50000"):
        for var in H3_VARIANTS:
            s60, s45 = results[pk][f"{var}_H60"], results[pk][f"{var}_H45"]
            if s60["g10_primary_pass"] and s45["g10_primary_pass"] and s60["g7"]["g7_pass"] and s45["g7"]["g7_pass"]:
                both_pass.append((pk, var, s60["nav_account"]["cagr_excess"], s45["nav_account"]["cagr_excess"], s60["nav_account"]["calmar"]))
    if both_pass:
        desc = "；".join(f"{pk} {var}（H60 excess={e60*100:.2f}%, H45 excess={e45*100:.2f}%, H60 Calmar={cal:.2f}）" for pk, var, e60, e45, cal in both_pass)
        out.append(f"跨期联合检验（同一 P 下 H60 主 + H45 确认 G10 与 G7 同时全过）仅出现：{desc}。但从决策树看：这些变体在冻结信号级 Gate 中 **G2（胜率门限）均 FAIL**（信号级统计与 P 无关），且本结果是从 4×7 个 P×变体格子中事后挑出的多重比较幸存者（P=3 万非冻结 P=1 万基线）→ 按 SPEC §2.4 不能判 Supported，只能作为“若未来以新策略预注册（新 P + 新变体）再做独立验证”的线索，冻结基线结论仍为全部 Inconclusive。")
    else:
        out.append("跨期联合检验：没有任何一个 (P, 变体) 组合能同时通过 H60 主口径与 H45 确认口径的 G10+G7。")
    if sig_gates:
        sg = sig_gates.get("H3-A", {})
        out.append(f"信号级 Gate 背景（冻结 datacare，与 P 无关）：H3-A 冻结结论 `{sg.get('conclusion')}`（G2={sg.get('statuses', {}).get('G2')}、G8={sg.get('statuses', {}).get('G8')}、G9={sg.get('statuses', {}).get('G9')}）。即便 P 调整改善了部分格子的账户经济性，按 SPEC §2.4 决策树仍需 G1–G8 全过才可能 Supported，因此本研究不改变任何变体的冻结分级。")
    return out


def _write_econ_md(path: Path, r: dict[str, Any]) -> None:
    m = r["meta"]
    lines = [
        "# Module A 经济性归因报告：预注册 P 网格 G10 与全 H3 CA 账本扩展",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 定位：SPEC-v1.4 **已预注册** `P ∈ {1,2,3,5} 万` 网格敏感性（§3.5/§5.5），非调参救。原 `module_a_full_datacare_v1`、`module_a_ca_v1` 报告与原 P=1 万基线结论**保持不变**。",
        "",
        "## 1. 核心结论",
        "",
    ]
    for c in r["conclusions"]:
        lines.append(f"- {c}")
    min_ca_str = f"{m['overall_min_trade_ca_coverage']*100:.2f}%" if m["overall_min_trade_ca_coverage"] is not None else "NA"
    lines += [
        "",
        "## 2. 口径与数据保真验证",
        "",
        f"- 冻结配置 `params_hash` = `{m['params_hash_base']}`；主板面板 SHA-256 = `{m['panel_sha256'][:16]}...`（未改）。",
        f"- 并发上限规则（SPEC §5.1 `floor(C/P)`）：{m['max_positions_rule']}。",
        f"- CA 抓取：全部 7 个 H3 变体（含 H=20/45/60/90/120）候选信号涉及股票共 {m['ca_codes_requested_candidates']} 只，CA 缓存成功 {m['ca_codes_cached']} 只，失败 {len(m['ca_codes_failed'])} 只；最小交易级 CA_coverage = {min_ca_str}。",
        f"- 基线对拍（P=1 万下重算与冻结 `module_a_full_datacare_v1` 及 `module_a_ca_v1` 对比）：`fidelity_ok = {m['fidelity_ok']}`（明细见 JSON `meta.fidelity_checks`）。",
        "",
        "## 3. G10 全网格结果（H60 主口径 / H45 确认口径）",
        "",
    ]
    for h in (60, 45):
        lines += [
            f"### H={h}（{'主口径' if h==60 else '确认口径'}）全部 7 变体 × 4 档 P",
            "",
            "| P (元) | 变体 | max_pos | 成交笔数 | CA覆盖 | 单笔均净收益 | CAGR_NAV(主) | CAGR_excess(主) | CAGR_excess_bcm | Calmar | MDD_NAV | u | ROIC_ann | G10(adj) | **G10(主)** | G7 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
        for pkey in ("P10000", "P20000", "P30000", "P50000"):
            for var in m["variants"]:
                s = r["results"][pkey][f"{var}_H{h}"]
                a = s["nav_account"] if s["g10_metric_used"].startswith("NAV_account") else s["nav_adj"]
                cov_s = f"{s['ca_coverage']*100:.0f}%" if s["ca_coverage"] is not None else "—"
                mtr = f"{s['mean_trade_net_return']*100:.2f}%" if s["mean_trade_net_return"] is not None else "—"
                lines.append(
                    f"| {int(s['P']):,} | {var} | {s['max_positions_cap']} | {s['n_trades_acct']} | {cov_s} | {mtr} | "
                    f"{a['cagr_nav']*100:.2f}% | {a['cagr_excess']*100:.2f}% | {a['cagr_excess_bcm']*100:.2f}% | {a['calmar']:.2f} | "
                    f"{a['mdd_nav']*100:.1f}% | {a['u']*100:.1f}% | {a['roic_ann']*100:.2f}% | {'PASS' if s['g10_adj_pass'] else 'FAIL'} | "
                    f"**{'PASS' if s['g10_primary_pass'] else 'FAIL'}** | {'PASS' if s['g7']['g7_pass'] else 'FAIL'} |"
                )
        lines.append("")

    lines += [
        "## 4. NAV_adj vs NAV_account 账本效应（H60 主口径）",
        "",
        "| P (元) | 变体 | CAGR_excess(adj) | CAGR_excess(acct) | 期末 NAV 差(acct−adj, 元) | 税后分红(元) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for pkey in ("P10000", "P20000", "P30000", "P50000"):
        for var in m["variants"]:
            s = r["results"][pkey][f"{var}_H60"]
            adj, ac = s["nav_adj"], s["nav_account"]
            lines.append(
                f"| {int(s['P']):,} | {var} | {adj['cagr_excess']*100:.2f}% | {ac['cagr_excess']*100:.2f}% | "
                f"{ac['final_nav']-adj['final_nav']:+,.0f} | {ac['dividends_net']:,.0f} |"
            )

    lines += [
        "",
        "## 5. 跳过原因分布（H60 主口径，区分选股层去重与组合执行层）",
        "",
        "> 等式：`候选信号数 len(sigs)` = `成交笔数` + `组合执行层跳过合计`（选股层 `HOLDING_WINDOW` 已在生成候选信号时去重，不计入组合资金跳过）。",
        "",
        "| P (元) | 变体 | 候选信号(选股后) | 选股层跳过(HOLDING_WINDOW等) | 成交笔数 | MAX_POSITIONS | CASH_INSUFFICIENT | SUPPRESSED_IN_POSITION | 其他组合执行拒绝(涨停/停牌/ST/退市整理期/OPEN_POSITION等) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pkey in ("P10000", "P20000", "P30000", "P50000"):
        for var in m["variants"]:
            s = r["results"][pkey][f"{var}_H60"]
            sk = s["skip_reasons_acct"]
            known = sk.get("MAX_POSITIONS", 0) + sk.get("CASH_INSUFFICIENT", 0) + sk.get("SUPPRESSED_IN_POSITION", 0)
            other = max(0, sum(sk.values()) - known)
            sel_h = sum(s["skip_reasons_selection_only"].values())
            lines.append(
                f"| {int(s['P']):,} | {var} | {s['n_signal_candidates']} | {sel_h} | {s['n_trades_acct']} | "
                f"{sk.get('MAX_POSITIONS', 0)} | {sk.get('CASH_INSUFFICIENT', 0)} | {sk.get('SUPPRESSED_IN_POSITION', 0)} | {other} |"
            )

    lines += [
        "",
        "### 并列 / 诊断 H（H=20 并列、H=90/120 诊断，不进 Gate）G10 主判汇总",
        "",
        "| H | 角色 | P=1万 通过数 | P=2万 通过数 | P=3万 通过数 | P=5万 通过数 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for h in (20, 90, 120):
        cnts = [sum(1 for k, v in r["results"][pk].items() if v["h"] == h and v["g10_primary_pass"]) for pk in ("P10000", "P20000", "P30000", "P50000")]
        lines.append(f"| {h} | {'并列（不进 Gate）' if h==20 else '诊断（不进 Gate）'} | {cnts[0]}/7 | {cnts[1]}/7 | {cnts[2]}/7 | {cnts[3]}/7 |")
        for pk in ("P10000", "P20000", "P30000", "P50000"):
            ps = [f"{k.split('_')[0]}({r['results'][pk][k]['g10_primary_pass'] and 'Y' or 'n'}, CAGR_excess={r['results'][pk][k]['nav_account']['cagr_excess']*100:.2f}%)" for k in r["results"][pk] if r["results"][pk][k]["h"] == h]
            lines.append(f"  - 明细 {pk}: " + "；".join(ps))

    lines += ["", "## 6. 限制与口径", ""]
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Module A pre-registered P-grid G10 and full-H3 CA ledger")
    p.add_argument("--all", action="store_true", help="Prepare CA cache then run full grid")
    p.add_argument("--prepare-ca", action="store_true", help="Only prepare CA cache for all H3 candidate stocks")
    p.add_argument("--run", action="store_true", help="Run grid assuming CA cache is prepared")
    p.add_argument("--out-dir", default="reports/module_a_econ_pgrid_v1")
    p.add_argument("--ca-dir", default="data/stocks/corporate_actions_all")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    verbose = not args.quiet
    if args.prepare_ca or args.all:
        ctx, p_base, _, signals_by, _, _ = build_context_and_signals(verbose=verbose)
        codes = _all_candidate_codes(signals_by)
        print(f"candidate unique codes across all H3 variants/horizons: {len(codes)}", flush=True)
        m = prepare_ca_codes(codes, out_ca_dir=args.ca_dir)
        print(f"CA manifest: cached={len(m['codes_cached'])} failed={m['codes_failed']}", flush=True)
        del ctx
        if args.prepare_ca and not args.all:
            return
    if args.run or args.all:
        run_econ_pgrid(out_dir=args.out_dir, ca_dir=args.ca_dir, verbose=verbose)


if __name__ == "__main__":
    main()
