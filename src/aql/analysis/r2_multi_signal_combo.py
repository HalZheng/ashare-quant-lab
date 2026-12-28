"""R2 扩展研究：买入端多信号并联（同一族 H3 变体合并）—— 探索报告 v1。

问题：冻结基线 H3-MR-L × H60 已达标，但一年只有约 5 笔、20 万里平均只有 6.5% 在干活。
      同一族的其他 H3 变体（都是"超跌反弹小盘"，只是广度触发/流动性过滤不同）在 v1.6 正确口径下
      也全部/多数过 8 项底线。把这几个变体的买入信号**并到一个卫星仓**（同一套 60 天固定持有、
      单笔 1 万、C=20 万、最多 20 仓），利用率、年化、回撤、机会数会怎样？

做法（完全沿用冻结引擎，不新增参数、不抓数、不改冻结件）：
  * 用 module_a_econ_pgrid.build_context_and_signals 重建 7 个 H3 变体 × H60 的冻结信号（与冻结报告一致）；
  * 组合 = 各变体信号的并集，按 (代码, 信号日) 去重；组合内按冻结规则执行（同一套费率、交割、CA 账本、
    ST overlay）；每天新开仓按 (流通市值, 代码) 排序，最多 20 仓、现金不足跳过并记原因；
  * 组合账户净值用 v1.6 口径重算：闲置现金按主仓 10%/年复利（每日 10%/242），
    沿用 v16_baseline_recalc 的精确资金流反推法（旧利率重建 NAV 误差 ~1e-10）；
  * 评价沿用 SPEC-v1.6 §5.3 八项底线；所有预先声明的组合全部报告，不挑最好。

产出（全部新增）：
  reports/r2_multi_signal_v1/r2_multi_signal_report.md
  reports/r2_multi_signal_v1/r2_multi_signal_report.json
  reports/r2_multi_signal_v1/r2_multi_signal_trades.parquet （各组合成交明细）
  reports/r2_multi_signal_v1/manifest.json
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

from ..data.corporate_actions import load_actions
from .module_a_econ_pgrid import build_context_and_signals
from .module_a_nav_account import simulate_account_portfolio
from .v16_baseline_recalc import (
    CAGR_MAIN,
    INITIAL_CASH,
    HURDLE_DAYS,
    judge_v16,
    recalc_cell_nav,
    sha256_file,
)

CODE_VERSION = "aql.r2_multi_signal_combo.v1.0.0"
STUDY_VERSION = "r2_multi_signal_v1"

H = 60
P = 10_000.0
SPAN_YEARS = 17  # 2010–2026

# 预先声明的组合（全部报告；"单变体"是参照系，不作为并联结论）
SINGLE_VARIANTS = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
COMBOS: list[dict[str, Any]] = [
    {"key": "BASE_H3MR_L", "label": "基线：只做 H3-MR-L", "members": ["H3-MR-L"]},
    {"key": "C1_MRL_A", "label": "基线 + 最宽触发 H3-A", "members": ["H3-MR-L", "H3-A"]},
    {"key": "C2_MRL_M", "label": "基线 + 中触发 H3-M", "members": ["H3-MR-L", "H3-M"]},
    {"key": "C3_MRL_A_M", "label": "三强并联：MR-L + A + M", "members": ["H3-MR-L", "H3-A", "H3-M"]},
    {"key": "C4_L_only", "label": "只并联带流动性过滤的 L 系列：L + M-L + MR-L", "members": ["H3-L", "H3-M-L", "H3-MR-L"]},
    {"key": "C5_noR6", "label": "全部 6 个非 R 变体", "members": ["H3-A", "H3-L", "H3-M", "H3-M-L", "H3-MR", "H3-MR-L"]},
    {"key": "C6_all7", "label": "全部 7 个 H3 变体（含 R）", "members": ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]},
    {"key": "C7_noL3", "label": "无流动性过滤三强（A+M+MR）", "members": ["H3-A", "H3-M", "H3-MR"]},
]


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def _pct(v: Any, d: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{d}f}%"


def _pp(v: Any, d: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:+.{d}f}pp"


def _merge_signals(signals_by: dict[tuple[str, int], list[dict[str, Any]]], members: list[str]) -> list[dict[str, Any]]:
    """组合信号 = 各变体 H60 信号的并集，按 (代码, 信号日) 去重（先出现的变体优先）。"""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for var in members:
        for s in signals_by[(var, H)]:
            k = (str(s["code"]), str(s["signal_date"]))
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
    return out


def _metrics_from_result(
    r_acct: dict[str, Any],
    signals: list[dict[str, Any]],
    cash_rate: pd.DataFrame,
) -> dict[str, Any]:
    """把一次账户模拟结果整理成 v1.6 口径指标。"""
    trades = r_acct["trades"]
    nav_rows = r_acct["nav_rows"]
    wk = {(str(s["code"]), str(s["signal_date"])): str(s["week_id"]) for s in signals}
    n_clusters_signal = len({str(s["week_id"]) for s in signals})

    df_tr = pd.DataFrame(trades)
    if len(df_tr):
        df_tr["week_id"] = [wk.get((str(c), str(d)), "?") for c, d in zip(df_tr["code"], df_tr["signal_date"])]
        df_tr["net_return"] = df_tr["pnl"] / (df_tr["entry_amount"] + df_tr["buy_fee"])
        df_tr["hurdle"] = CAGR_MAIN * df_tr["holding_days"] / HURDLE_DAYS
        df_tr["E_hurdle"] = df_tr["net_return"] - df_tr["hurdle"]
        ret = df_tr["net_return"].to_numpy(float)
        e = df_tr["E_hurdle"].to_numpy(float)
        wins, losses = ret[ret > 0], ret[ret < 0]
        payoff = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else None
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else None
        mean_net = float(ret.mean())
        mean_e = float(e.mean())
        win_h = float((e > 0).mean())
        mean_hd = float(df_tr["holding_days"].mean())
        n_trades = int(len(df_tr))
        n_clusters_tr = int(df_tr["week_id"].nunique())
        exit_reasons = df_tr["exit_reason"].value_counts().to_dict()
        div_net = float(df_tr["dividends_net"].sum()) if "dividends_net" in df_tr.columns else 0.0
    else:
        payoff = pf = mean_net = mean_e = win_h = mean_hd = None
        n_trades = n_clusters_tr = 0
        exit_reasons = {}
        div_net = 0.0

    nav_df = pd.DataFrame(
        {
            "date": [r["date"] for r in nav_rows],
            "nav_account": [r["nav_account"] for r in nav_rows],
            "u_row": [r["invested"] / INITIAL_CASH for r in nav_rows],
        }
    )
    nm = recalc_cell_nav(nav_df, cash_rate, CAGR_MAIN)
    st = {
        **nm,
        "n_trades": n_trades,
        "n_clusters": n_clusters_tr,
        "n_clusters_signal": n_clusters_signal,
        "n_signals": int(len(signals)),
        "trades_per_year": n_trades / SPAN_YEARS,
        "clusters_per_year_signal": n_clusters_signal / SPAN_YEARS,
        "mean_net": mean_net,
        "mean_E_hurdle": mean_e,
        "win_hurdle": win_h,
        "mean_holding_days": mean_hd,
        "payoff": payoff,
        "profit_factor": pf,
        "dividends_net_total": div_net,
        "exit_reasons": {str(k): int(v) for k, v in exit_reasons.items()},
    }
    st["verdict"] = judge_v16(st)
    st["skip_reasons"] = {str(k): int(v) for k, v in r_acct["summary"].get("skip_reasons", {}).items()}
    st["max_concurrent"] = int(r_acct["summary"].get("max_concurrent", 0))
    return st, df_tr


def run_combos(
    out_dir: str | Path = "reports/r2_multi_signal_v1",
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    ca_dir: str | Path = "data/stocks/corporate_actions_all",
    cash_rate_path: str | Path = "data/cash_rate_shibor_1w.parquet",
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ctx, p_base, meta_cfg, signals_by, sel_skip_by, trig_info = build_context_and_signals(
        panel_path=panel_path,
        config_path=config_path,
        delist_period_path=delist_period_path,
        verbose=verbose,
    )
    cash_rate = pd.read_parquet(cash_rate_path)
    actions = load_actions(Path(ca_dir) / "corporate_actions.parquet")
    actions_by_code = {str(c): g for c, g in actions.groupby("code", sort=False)}
    ca_manifest = json.loads((Path(ca_dir) / "corporate_actions_manifest.json").read_text(encoding="utf-8"))
    ca_cached = set(ca_manifest.get("codes_cached", []))
    ca_failed = set(ca_manifest.get("codes_failed", []))

    # 单变体参照（v1.6 口径），全部 7 个变体 × P=1万 × H60（与 v16 报告一致）
    single_rows: list[dict[str, Any]] = []
    single_navs: dict[str, Any] = {}
    for var in SINGLE_VARIANTS:
        sigs = signals_by[(var, H)]
        outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], H) for s in sigs}
        r = simulate_account_portfolio(ctx, var, H, sigs, outcomes, p_base, Counter(), actions_by_code)
        st, _ = _metrics_from_result(r, sigs, cash_rate)
        single_rows.append({"key": var, "label": var, "members": [var], **st})
        single_navs[var] = r["nav_rows"]
        if verbose:
            print(f"single {var}: trades={st['n_trades']} cagr={st['cagr_nav']*100:.2f}% mdd={st['mdd_nav']*100:.2f}%", flush=True)

    combo_rows: list[dict[str, Any]] = []
    trade_frames: list[pd.DataFrame] = []
    fidelity = {}
    for c in COMBOS:
        members = c["members"]
        sigs = _merge_signals(signals_by, members)
        outcomes = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], H) for s in sigs}
        r = simulate_account_portfolio(ctx, c["key"], H, sigs, outcomes, p_base, Counter(), actions_by_code)
        st, df_tr = _metrics_from_result(r, sigs, cash_rate)
        ca_cov = float(np.mean([str(cd) in ca_cached and str(cd) not in ca_failed for cd in df_tr["code"]])) if len(df_tr) else None
        combo_rows.append({"key": c["key"], "label": c["label"], "members": members, "ca_coverage": ca_cov, **st})
        if len(df_tr):
            f = df_tr.copy()
            f["combo"] = c["key"]
            trade_frames.append(
                f[[
                    "combo", "code", "signal_date", "entry_date", "exit_date", "week_id", "holding_days",
                    "entry_amount", "buy_fee", "sell_fee", "pnl", "dividends_net", "net_return", "hurdle",
                    "E_hurdle", "exit_reason",
                ]]
            )
        if c["key"] == "BASE_H3MR_L":
            # 保真校验：单变体基线应与冻结 v16 报告一致
            fidelity = {
                "n_trades": st["n_trades"],
                "cagr_nav": st["cagr_nav"],
                "mdd_nav": st["mdd_nav"],
                "mean_E_hurdle": st["mean_E_hurdle"],
                "win_hurdle": st["win_hurdle"],
                "n_clusters_signal": st["n_clusters_signal"],
                "recon_max_abs_diff": st["recon_max_abs_diff"],
            }
        if verbose:
            print(
                f"combo {c['key']}: signals={st['n_signals']} trades={st['n_trades']} cagr={st['cagr_nav']*100:.2f}% "
                f"mdd={st['mdd_nav']*100:.2f}% u={st['u']*100:.1f}% meanE={st['mean_E_hurdle']*100:.2f}pp win={st['win_hurdle']*100:.1f}%",
                flush=True,
            )

    if trade_frames:
        pd.concat(trade_frames, ignore_index=True).to_parquet(out / "r2_multi_signal_trades.parquet", index=False)

    # 汇总判定
    base = next(r for r in combo_rows if r["key"] == "BASE_H3MR_L")
    combo_only = [r for r in combo_rows if r["key"] != "BASE_H3MR_L"]
    ranked = sorted(combo_only, key=lambda x: -(x["cagr_nav"] or -9))
    passes = [r for r in combo_only if r["verdict"]["pass_all"]]
    better = [r for r in passes if (r["cagr_nav"] or 0) > (base["cagr_nav"] or 0) and r["mean_E_hurdle"] is not None and r["mean_E_hurdle"] > (base["mean_E_hurdle"] or 0)]

    summary = {
        "base": {"cagr_nav": base["cagr_nav"], "mdd_nav": base["mdd_nav"], "mean_E_hurdle": base["mean_E_hurdle"],
                 "win_hurdle": base["win_hurdle"], "u": base["u"], "n_trades": base["n_trades"],
                 "n_clusters_signal": base["n_clusters_signal"], "trades_per_year": base["trades_per_year"]},
        "n_combos": len(combo_only),
        "n_combos_pass_8_lines": len(passes),
        "pass_8_lines_keys": [r["key"] for r in passes],
        "n_combos_better_than_base": len(better),
        "better_keys": [r["key"] for r in better],
        "fidelity": fidelity,
    }

    limitations = [
        "这是探索性研究，不是预注册验证；所有组合预先声明、全部报告，但仍属同一段 2010–2026 历史（in-sample），任何候选若要用必须先写新预注册。",
        "组并 = 把同一族（超跌反弹小盘）多个广度触发变体的信号并进一个账户；各变体本身高度相关（同一批超跌行情里同时/先后触发），独立机会数不是简单相加，报告只看去重后的独立周数。",
        "资金上限 20 仓 × 1 万、现金不足即顺延（先到先得按流通市值从小到大），组合变大后很多信号会被 MAX_POSITIONS / CASH_INSUFFICIENT 拦掉，跳过原因全量披露；被拦下的样本不进成交统计。",
        "单变体参照行与 v16_baseline_recalc 报告对拍应为 0 差异；组合行沿用同一套 CA 账本（254 只全覆盖）与冻结费率。",
        "回撤与年化按 v1.6 口径（闲置按主仓 10%/242 复利）；组合后若利用率变高，『闲置利息』这块会变少，年化是否真的改善要看它就是看这笔账。",
    ]
    conclusions = [
        f"基线（只做 H3-MR-L）：年化 {_pct(base['cagr_nav'])}、回撤 {_pct(base['mdd_nav'])}、一年 {base['trades_per_year']:.1f} 笔、利用率 u={_pct(base['u'], 1)}、独立周 {base['n_clusters_signal']}。",
        f"预先声明的 {len(combo_only)} 个并联组合里：通过 8 项底线 {len(passes)} 个（{('、'.join(r['key'] for r in passes)) or '无'}）；同时『年化 + 平均 E_hurdle 都高于基线』的 {len(better)} 个（{('、'.join(r['key'] for r in better)) or '无'}）。",
    ]
    if ranked:
        best = ranked[0]
        conclusions.append(
            f"年化最高的组合是 `{best['key']}`（{best['label']}）：年化 {_pct(best['cagr_nav'])}、回撤 {_pct(best['mdd_nav'])}、"
            f"一年 {best['trades_per_year']:.1f} 笔（成交 {best['n_trades']} 笔 / 信号 {best['n_signals']} 笔）、平均 E_hurdle {_pct(best['mean_E_hurdle'])}、"
            f"赢过门槛 {_pct(best['win_hurdle'])}、利用率 u={_pct(best['u'], 1)}。"
        )
    conclusions.append("详见结果表；『通过 8 项底线』只是底线，不等于建议切换——切换需要：先看跳过原因是否正常、回撤是否留有余量，然后另写新预注册由用户拍板。")

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "spec": "SPEC-v1.6.md §5.3 / §5.4 / §6.1（买入沿用冻结信号；另立新信号/组合 = 探索 → 预注册）",
            "reproduce": f".venv/Scripts/python.exe -m aql.analysis.r2_multi_signal_combo --out-dir {out_dir}",
            "runtime_seconds": round(time.time() - t0, 1),
            "h": H,
            "P": P,
            "initial_cash": INITIAL_CASH,
            "max_positions": int(p_base.max_positions),
            "params_hash": meta_cfg.get("params_hash"),
            "panel_sha256": meta_cfg.get("panel_sha256"),
            "ca_codes_cached": len(ca_cached),
            "ca_codes_failed": len(ca_failed),
        },
        "summary": summary,
        "combos": combo_rows,
        "single_variants": single_rows,
        "conclusions": conclusions,
        "limitations": limitations,
    }
    rj = out / "r2_multi_signal_report.json"
    rj.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "r2_multi_signal_report.md"
    rm.write_text(render_markdown(_clean(report)), encoding="utf-8")
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "code_version": CODE_VERSION,
        "files": {f.name: sha256_file(f) for f in [rj, rm, out / "r2_multi_signal_trades.parquet"] if f.exists()},
        "inputs": {"panel": {"path": str(panel_path), "sha256": sha256_file(Path(panel_path))}},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def render_markdown(r: dict[str, Any]) -> str:
    m = r["meta"]
    s = r["summary"]
    base = s["base"]
    lines: list[str] = [
        "# R2 扩展研究：买入端多信号并联（同族 H3 变体合并）v1",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 定位：探索性研究（先出报告，不直接改冻结基线）。规则源：SPEC-v1.6 §6.1『买入沿用冻结信号，必要时可另立预注册检验其他买入信号』。",
        f"- 口径：单笔 {m['P']:,.0f} 元；初始资金 {m['initial_cash']:,.0f}；最多 {m['max_positions']} 仓；持有 60 个交易日固定到期；费率与 ST/退市 overlay 完全沿用冻结；净值按 v1.6 口径重算（闲置按主仓 10%/242 复利）。",
        "",
        "## 0. 核心结论（先看这段）",
        "",
    ]
    for c in r["conclusions"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 1. 并联规则（怎么把几个变体放一个账户里）",
        "",
        "- 同一族 7 个冻结 H3 变体：H3-A / H3-L / H3-R / H3-M / H3-MR / H3-M-L / H3-MR-L —— 都是『超跌反弹小盘』，只是广度触发条件（A 看数量、R 看比例、M 看超卖占比、MR 看超卖+反转占比）与是否加流动性过滤（L 系列）不同。",
        "- 组合信号 = 各成员变体买信号的并集，按 (代码, 信号日) 去重；每个交易日先执行到期的、再按冻结规则开新仓（按流通市值从小到大），最多 20 仓，现金不足跳过并记原因。",
        "- 预先声明的组合（全部报告，不挑最好）：" + "；".join(f"`{c['key']}`={c['label']}" for c in r["combos"]),
        "",
        "## 2. 结果总表（P=1 万，H60，v1.6 口径）",
        "",
        "| 组合 | 说明 | 成员数 | 信号笔数 | 成交笔数 | 跳过笔数 | 独立周(信号) | 独立周(成交) | 一年笔数 | 综合年化 | 最大回撤 | 平均E | 赢过门槛 | 盈亏比 | PF | 利用率u | 底线8项 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in r["combos"]:
        sk = sum(row["skip_reasons"].values()) if isinstance(row["skip_reasons"], dict) else 0
        v = row["verdict"]
        lines.append(
            f"| `{row['key']}` | {row['label']} | {len(row['members'])} | {row['n_signals']} | {row['n_trades']} | {sk} | "
            f"{row['n_clusters_signal']} | {row['n_clusters']} | {row['trades_per_year']:.1f} | {_pct(row['cagr_nav'])} | {_pct(row['mdd_nav'])} | "
            f"{_pct(row['mean_E_hurdle'])} | {_pct(row['win_hurdle'])} | {row['payoff']:.2f} | {row['profit_factor']:.2f} | {_pct(row['u'], 1)} | {v['n_pass']}/{v['n_items']} |"
        )
    lines += [
        "",
        "> 表头说明：**信号笔数** = 并集去重后的买入信号数；**跳过笔数** = 组合执行层被拦掉的信号（仓位满/现金不足/重复持仓/停牌等，明细见 §3）；**独立周** = 信号所在自然周去重（一年 ≤10 次的判据按信号周计）；**综合年化** = 闲置按主仓 10%/年复利重算后的账户年化；**利用率 u** = 持仓市值占 20 万的平均比例。",
        "",
        "## 3. 组合执行层跳过原因分布",
        "",
        "| 组合 | 信号数 | 成交 | 跳过合计 | MAX_POSITIONS | CASH_INSUFFICIENT | SUPPRESSED_IN_POSITION | 其他(涨停/停牌/手数/ST等) | 最高同时持仓 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["combos"]:
        sk = row["skip_reasons"] if isinstance(row["skip_reasons"], dict) else {}
        tot = sum(sk.values())
        known = sk.get("MAX_POSITIONS", 0) + sk.get("CASH_INSUFFICIENT", 0) + sk.get("SUPPRESSED_IN_POSITION", 0)
        lines.append(
            f"| `{row['key']}` | {row['n_signals']} | {row['n_trades']} | {tot} | {sk.get('MAX_POSITIONS', 0)} | {sk.get('CASH_INSUFFICIENT', 0)} | "
            f"{sk.get('SUPPRESSED_IN_POSITION', 0)} | {tot - known} | {row['max_concurrent']} |"
        )
    lines += [
        "",
        "## 4. 单变体参照（同一个引擎、同一口径，与 v16 报告对拍）",
        "",
        "| 变体 | 信号笔数 | 成交笔数 | 独立周 | 一年笔数 | 综合年化 | 最大回撤 | 平均E | 赢过门槛 | 利用率u | 底线8项 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in r["single_variants"]:
        v = row["verdict"]
        lines.append(
            f"| {row['key']} | {row['n_signals']} | {row['n_trades']} | {row['n_clusters_signal']} | {row['trades_per_year']:.1f} | {_pct(row['cagr_nav'])} | {_pct(row['mdd_nav'])} | "
            f"{_pct(row['mean_E_hurdle'])} | {_pct(row['win_hurdle'])} | {_pct(row['u'], 1)} | {v['n_pass']}/{v['n_items']} |"
        )
    fid = s.get("fidelity") or {}
    lines += [
        "",
        f"> 保真校验（基线单变体重跑 vs v16 重算报告）：成交 {fid.get('n_trades')} 笔，年化 {_pct(fid.get('cagr_nav'))}，回撤 {_pct(fid.get('mdd_nav'))}，平均 E {_pct(fid.get('mean_E_hurdle'))}，赢过门槛 {_pct(fid.get('win_hurdle'))}，独立周 {fid.get('n_clusters_signal')}；资金流反推重建误差 {fid.get('recon_max_abs_diff', 0):.2e}。",
        "",
        "## 5. 限制与口径",
        "",
    ]
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    lines += [
        "",
        "## 6. 产物",
        "",
        "- `r2_multi_signal_report.json`：全部数据（含每行八项底线逐项、跳过原因、单变体参照）。",
        "- `r2_multi_signal_trades.parquet`：各组合成交明细（代码、信号日、买入日、卖出日、周、天数、费用、分红、净赚、E_hurdle、退出原因）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="R2 扩展研究：买入端多信号并联（同族 H3 变体合并）")
    ap.add_argument("--out-dir", default="reports/r2_multi_signal_v1")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    rep = run_combos(out_dir=args.out_dir, verbose=not args.quiet)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'r2_multi_signal_report.md'}")


if __name__ == "__main__":
    main()
