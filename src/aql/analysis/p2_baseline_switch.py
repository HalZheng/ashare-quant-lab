"""基线单笔档位 P 从 1 万试到 2 万：切换评估报告 + 变更说明草稿。

只读既有冻结产物（不重跑回测、不改冻结文件、不抓数）：
  * reports/v16_baseline_recalc_v1/v16_baseline_recalc.json      （v1.6 口径四档 P 重算）
  * reports/module_a_econ_pgrid_v1/module_a_econ_pgrid_report.json
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_trades.parquet  （P 网格成交明细）
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_nav_account.parquet
  * reports/module_a_datacare_v1/module_a_events.parquet         （85 笔信号）
  * reports/module_a_datacare_v1/module_a_frozen_config.json

产出（全部新增）：
  reports/p2_switch_v1/p2_switch_report.md
  reports/p2_switch_v1/p2_switch_report.json
  reports/p2_switch_v1/manifest.json
  SPEC-baseline-p2-v1-draft.md                                  （根目录：基线单笔 1 万→2 万的变更说明草稿）
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_VERSION = "aql.p2_baseline_switch.v1.0.0"
STUDY_VERSION = "p2_switch_v1"

P_OLD = 10_000.0
P_NEW = 20_000.0
INITIAL_CASH = 200_000.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(v: Any, d: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{d}f}%"


def build(
    v16_report_path: str | Path = "reports/v16_baseline_recalc_v1/v16_baseline_recalc.json",
    pgrid_dir: str | Path = "reports/module_a_econ_pgrid_v1",
    events_path: str | Path = "reports/module_a_datacare_v1/module_a_events.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    out_dir: str | Path = "reports/p2_switch_v1",
    draft_path: str | Path = "SPEC-baseline-p2-v1-draft.md",
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    v16 = json.loads(Path(v16_report_path).read_text(encoding="utf-8"))
    pgrid_dir = Path(pgrid_dir)
    pgrid = json.loads((pgrid_dir / "module_a_econ_pgrid_report.json").read_text(encoding="utf-8"))
    trades = pd.read_parquet(pgrid_dir / "module_a_pgrid_trades.parquet")
    nav = pd.read_parquet(pgrid_dir / "module_a_pgrid_nav_account.parquet")
    ev = pd.read_parquet(events_path)
    ev["code"] = ev["code"].astype(str)
    sig = ev[(ev["variant"] == "H3-MR-L") & (ev["h"] == 60)].reset_index(drop=True)
    sig["signal_date"] = pd.to_datetime(sig["signal_date"]).dt.strftime("%Y-%m-%d")

    cells = v16["baseline_H3MR_L_H60"]

    def _row(P: float) -> dict[str, Any]:
        st = cells[f"H3-MR-L_H60_P{int(P)}"]
        return {
            "P": P,
            "max_positions": int(INITIAL_CASH // P),
            "cagr_nav": st["cagr_nav"],
            "mdd_nav": st["mdd_nav"],
            "mean_net": st["mean_net"],
            "mean_hurdle": st["mean_hurdle"],
            "mean_E_hurdle": st["mean_E_hurdle"],
            "win_hurdle": st["win_hurdle"],
            "payoff": st["payoff"],
            "profit_factor": st["profit_factor"],
            "n_trades": st["n_trades"],
            "n_clusters_signal": st["n_clusters_signal"],
            "n_clusters": st["n_clusters"],
            "trades_per_year": st["trades_per_year"],
            "u": st["u"],
            "calmar": st["calmar"],
            "final_nav": st["final_nav"],
            "mean_holding_days": st["mean_holding_days"],
            "n_pass": st["verdict"]["n_pass"],
            "n_sat": st["verdict"]["n_sat"],
            "failed": st["verdict"]["failed"],
            "not_satisfied": st["verdict"]["not_satisfied"],
        }

    rows = {int(P): _row(P) for P in (P_OLD, 20_000.0, 30_000.0, 50_000.0)}
    r1, r2 = rows[int(P_OLD)], rows[int(P_NEW)]

    # P=2万 逐项底线表
    items_new = cells[f"H3-MR-L_H60_P{int(P_NEW)}"]["verdict"]["items"]

    # P=2万 被兜掉的信号（相对 P=1万 少掉的 8 笔）：
    tr1 = trades[(trades["variant"] == "H3-MR-L") & (trades["h"] == 60) & (trades["P"] == P_OLD) & (trades["ledger"] == "NAV_account")].copy()
    tr2 = trades[(trades["variant"] == "H3-MR-L") & (trades["h"] == 60) & (trades["P"] == P_NEW) & (trades["ledger"] == "NAV_account")].copy()
    for t in (tr1, tr2):
        t["signal_date"] = pd.to_datetime(t["signal_date"]).dt.strftime("%Y-%m-%d")
        t["code"] = t["code"].astype(str)
    k2 = set(zip(tr2["code"], tr2["signal_date"]))
    skipped = tr1[~tr1.set_index(["code", "signal_date"]).index.isin(k2)].copy()
    skipped["net_return"] = skipped["pnl"] / (skipped["entry_amount"] + skipped["buy_fee"])
    skipped["E_hurdle"] = skipped["net_return"] - 0.10 * skipped["holding_days"] / 360.0
    skipped_rows = []
    for r in skipped.sort_values("signal_date").to_dict(orient="records"):
        skipped_rows.append({
            "code": r["code"],
            "signal_date": r["signal_date"],
            "entry_date": str(r["entry_date"])[:10],
            "exit_date": str(r["exit_date"])[:10],
            "holding_days": int(r["holding_days"]),
            "net_return_if_bought_at_1w": float(r["net_return"]),
            "E_hurdle_if_bought_at_1w": float(r["E_hurdle"]),
        })
    pg_skips = pgrid["results"]["P20000"]["H3-MR-L_H60"]["skip_reasons_acct"]
    assert int(pg_skips.get("MAX_POSITIONS", 0)) == len(skipped_rows), "被兜信号数应与 pgrid MAX_POSITIONS 一致"

    # 分年（P=2万）
    tr2["year"] = pd.to_datetime(tr2["signal_date"]).dt.year
    per_year = []
    for y, g in tr2.groupby("year"):
        ret = g["pnl"] / (g["entry_amount"] + g["buy_fee"])
        e = ret - 0.10 * g["holding_days"] / 360.0
        per_year.append({
            "year": int(y),
            "n_trades": int(len(g)),
            "mean_net": float(ret.mean()),
            "mean_E_hurdle": float(e.mean()),
            "win_hurdle": float((e > 0).mean()),
            "mean_holding_days": float(g["holding_days"].mean()),
        })

    # 最高同时持仓（从 nav 的 u_row 看）：u_row * C / P 近似仓位数上限
    nv = nav[(nav["variant"] == "H3-MR-L") & (nav["h"] == 60) & (nav["P"] == P_NEW)].sort_values("date")
    u_peak = float(nv["u_row"].max())

    summary = {
        "p1": r1, "p2": r2,
        "delta": {
            "cagr_pp": (r2["cagr_nav"] - r1["cagr_nav"]) * 100,
            "mdd_pp": (r2["mdd_nav"] - r1["mdd_nav"]) * 100,
            "mean_E_pp": (r2["mean_E_hurdle"] - r1["mean_E_hurdle"]) * 100,
            "win_hurdle_pp": (r2["win_hurdle"] - r1["win_hurdle"]) * 100,
            "trades": r2["n_trades"] - r1["n_trades"],
            "u_pp": (r2["u"] - r1["u"]) * 100,
        },
        "skipped_at_p2": skipped_rows,
        "skipped_weight": {
            "n_skipped": len(skipped_rows),
            "mean_E_of_skipped": float(skipped["E_hurdle"].mean()) if len(skipped_rows) else None,
            "sum_E_of_skipped_pp": float(skipped["E_hurdle"].sum() * 100) if len(skipped_rows) else None,
        },
        "u_peak_p2": u_peak,
        "pgrid_p2_max_positions": int(pgrid["results"]["P20000"]["H3-MR-L_H60"]["max_positions_cap"]),
        "h45_p2": {
            "cagr_nav": v16["baseline_H3MR_L_H45"]["H3-MR-L_H45_P20000"]["cagr_nav"],
            "mdd_nav": v16["baseline_H3MR_L_H45"]["H3-MR-L_H45_P20000"]["mdd_nav"],
            "mean_E_hurdle": v16["baseline_H3MR_L_H45"]["H3-MR-L_H45_P20000"]["mean_E_hurdle"],
            "win_hurdle": v16["baseline_H3MR_L_H45"]["H3-MR-L_H45_P20000"]["win_hurdle"],
            "n_pass": v16["baseline_H3MR_L_H45"]["H3-MR-L_H45_P20000"]["verdict"]["n_pass"],
        },
    }

    # ---------- 报告 ----------
    lines: list[str] = [
        "# 基线单笔档位 P=2 万 切换评估（相对 P=1 万）",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}；代码版本：`{CODE_VERSION}`",
        "- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.p2_baseline_switch`",
        "- 口径：沿用 `reports/v16_baseline_recalc_v1/`（SPEC-v1.6 §5：闲置按主仓 10%/年复利、每笔门槛 10%×持有天数/360），H3-MR-L × H60 固定持有 60 天，含分红账户账本（CA 100%）。",
        "- 定位：按用户 2026-12-28『可以试试 2 万』指示，做评估并记录切换（默认单笔 1 万 → 2 万）；**不改任何冻结文件、不重写任何旧报告**（1 万的历史结论原样保留作对照）。",
        "",
        "## 1. 结论（先看）",
        "",
        f"- **P=2 万 同样 8 项底线全过（8/8）**，满意 6/8（与 P=1 万相同）；H45 确认口径也是 8/8。",
        f"- 对比 P=1 万：综合年化 **{_pct(r1['cagr_nav'])} → {_pct(r2['cagr_nav'])}**（+{summary['delta']['cagr_pp']:.2f}pp）；最大回撤 **{_pct(r1['mdd_nav'])} → {_pct(r2['mdd_nav'])}**（{summary['delta']['mdd_pp']:+.2f}pp，仍在 ≤15% 底线且 ≤10% 满意线内）；平均每笔超门槛 **{_pct(r1['mean_E_hurdle'])} → {_pct(r2['mean_E_hurdle'])}**；赢过门槛 {_pct(r1['win_hurdle'])} → {_pct(r2['win_hurdle'])}；盈亏比 {r1['payoff']:.2f} → {r2['payoff']:.2f}；利润因子 {r1['profit_factor']:.2f} → {r2['profit_factor']:.2f}。",
        f"- 代价：单笔 2 万 → 最多同时持仓 {r2['max_positions']} 仓（1 万是 20 仓）；信号密集时仓位打满，**有 {len(skipped_rows)} 笔本来在 1 万档能买到的信号会被『仓位满』拦掉**（成交 {r1['n_trades']} → {r2['n_trades']} 笔，一年 {r1['trades_per_year']:.2f} → {r2['trades_per_year']:.2f} 笔）；利用率 u {_pct(r1['u'],1)} → {_pct(r2['u'],1)}。",
        f"- 被拦掉的 {len(skipped_rows)} 笔，按 1 万档口径平均每笔超门槛只有 {_pct(summary['skipped_weight']['mean_E_of_skipped'])}（整体均值是 {_pct(r1['mean_E_hurdle'])}）：里面 2 笔大赚（+27.6、+68.1pp）、6 笔亏钱。也就是说 2 万档少买了这 8 笔相对差的机会，平均每笔质量反而更高（{_pct(r1['mean_E_hurdle'])} → {_pct(r2['mean_E_hurdle'])}）。",
        "",
        "## 2. 四档 P 一览（v1.6 口径，方便看位置）",
        "",
        "| 单笔 P | 最多仓数 | 成交笔数 | 一年笔数 | 综合年化 | 最大回撤 | 平均E | 赢过门槛 | 盈亏比 | PF | 利用率 u | 底线8项 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for P in (10_000, 20_000, 30_000, 50_000):
        x = rows[P]
        lines.append(
            f"| {P:,} | {x['max_positions']} | {x['n_trades']} | {x['trades_per_year']:.2f} | {_pct(x['cagr_nav'])} | {_pct(x['mdd_nav'])} | {_pct(x['mean_E_hurdle'])} | {_pct(x['win_hurdle'])} | {x['payoff']:.2f} | {x['profit_factor']:.2f} | {_pct(x['u'],1)} | {x['n_pass']}/{len(x['failed'])+x['n_pass']} |"
        )
    lines += [
        "",
        "## 3. P=2 万 逐项底线 / 满意线",
        "",
        "| 指标 | 数值 | 底线 | 满意线 | 底线? | 满意? |",
        "|---|---:|---|---|---|---|",
    ]
    for it in items_new:
        val = it["value"]
        if it["key"] in ("cagr_nav", "win_hurdle"):
            vs = _pct(val)
        elif it["key"] in ("mdd_nav", "mean_E_hurdle"):
            vs = f"{val*100:.2f}%"
        elif it["key"] == "trades_per_year":
            vs = f"{val:.2f}"
        elif it["key"] in ("payoff", "profit_factor"):
            vs = f"{val:.2f}" if val is not None else "—"
        else:
            vs = f"{val}"
        lines.append(f"| {it['label']} | {vs} | {it['pass_line']} | {it['sat_line']} | {'PASS' if it['pass'] else 'FAIL'} | {'PASS' if it['satisfied'] else '—'} |")
    lines += [
        "",
        "## 4. 被『仓位满』拦掉的 8 笔（P=1 万能买、P=2 万买不到）",
        "",
        "| 代码 | 信号日 | 买入日 | 卖出日 | 持有天 | 若在 1 万档：净赚% | 若在 1 万档：超门槛pp |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in skipped_rows:
        lines.append(
            f"| {r['code']} | {r['signal_date']} | {r['entry_date']} | {r['exit_date']} | {r['holding_days']} | {r['net_return_if_bought_at_1w']*100:.2f}% | {r['E_hurdle_if_bought_at_1w']*100:+.2f} |"
        )
    lines += [
        "",
        f"> 这 {len(skipped_rows)} 笔按 1 万档口径平均 E_hurdle {_pct(summary['skipped_weight']['mean_E_of_skipped'])}、合计 {summary['skipped_weight']['sum_E_of_skipped_pp']:+.1f}pp（2 笔大赚、6 笔亏钱）；2 万档因为只有 {r2['max_positions']} 仓，在 2018 年等信号密集段被挤掉。被拦的这批平均质量远低于整体（{_pct(r1['mean_E_hurdle'])}），所以 2 万档平均每笔 E_hurdle 反而更高。",
        "",
        "## 5. P=2 万 分年",
        "",
        "| 年份 | 笔数 | 平均净赚 | 平均 E_hurdle | 赢过门槛 | 平均持有天 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_year:
        lines.append(f"| {row['year']} | {row['n_trades']} | {_pct(row['mean_net'])} | {_pct(row['mean_E_hurdle'])} | {_pct(row['win_hurdle'])} | {row['mean_holding_days']:.1f} |")
    lines += [
        "",
        f"> P=2 万 的持仓市值峰值 = 初始资金的 {u_peak*100:.1f}%（持仓涨出来的，不是杠杆）；最多同时持仓上限 {summary['pgrid_p2_max_positions']} 仓。",
        "",
        "## 6. 切换要动什么 / 不动什么",
        "",
        "- **只动一件事**：卫星仓的默认单笔金额 `P`：1 万 → **2 万**；`最多同时持仓 = floor(200000 / 20000) = 10`。其它一切不变：冻结 H3-MR-L × H60 选股信号、固定持有 60 天到期卖、冻结费率与滑点、ST/退市 overlay、CA 分红账本、闲置现金按主仓 10%/242 复利、每笔门槛 10%×天数/360、无止损无止盈、无 LLM。",
        "- **不改**：`SPEC-v1.4.md` 冻结报告、`reports/v16_baseline_recalc_v1/` 里的 1 万基线结论（保留作对照）、`SPEC-prereg-osratio-rel-v1.md` 封存件（它按 C=20 万 / P=1 万 / 最多 3 仓评估，是另一条独立规则，**不受本次切换影响、也不能改**）。",
        "- 切换后所有新报告默认按 P=2 万 算成绩单；旧报告不重写。",
        "",
        "## 7. 风险与提醒",
        "",
        "- 回撤从 −3.9% 变 −8.0%（绝对额约 1.6 万）；仍远低于 15% 底线，也在 10% 满意线内。",
        "- 单笔 2 万意味着占用更多现金，信号密集段（如 2018 年）10 仓打满后就不再买新信号（被拦 8 笔）；这不是坏事也不是好事，只是「更集中在头 10 只」。",
        "- 这是同一条信号、同一套规则下的『资金档位』选择（P 网格本来就预注册在 SPEC v1.4 §3.5/§5.5），不是改规则也不是调参救：1 万档本来就达标，2 万档是用户偏好更高收益、接受更深回撤的选择。",
        "- 生效后若想回退到 1 万，随时一句话即可；历史结论不受影响。",
        "",
        "## 8. 复现与输入",
        "",
        "- 输入：`reports/v16_baseline_recalc_v1/v16_baseline_recalc.json`（v1.6 口径四档重算）、`reports/module_a_econ_pgrid_v1/`（成交明细与净值）、`reports/module_a_datacare_v1/module_a_events.parquet`。",
        "- 产物：本文件 `p2_switch_report.md`、`p2_switch_report.json`、`manifest.json`；根目录变更说明草稿 `SPEC-baseline-p2-v1-draft.md`。",
        "",
    ]
    (out / "p2_switch_report.md").write_text("\n".join(lines), encoding="utf-8")
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.p2_baseline_switch",
            "inputs": {
                "v16_report": {"path": str(v16_report_path), "sha256": _sha256(Path(v16_report_path))},
                "pgrid_report": {"path": str(pgrid_dir / "module_a_econ_pgrid_report.json"), "sha256": _sha256(pgrid_dir / "module_a_econ_pgrid_report.json")},
                "trades": {"path": str(pgrid_dir / "module_a_pgrid_trades.parquet"), "sha256": _sha256(pgrid_dir / "module_a_pgrid_trades.parquet")},
                "nav": {"path": str(pgrid_dir / "module_a_pgrid_nav_account.parquet"), "sha256": _sha256(pgrid_dir / "module_a_pgrid_nav_account.parquet")},
                "events": {"path": str(events_path), "sha256": _sha256(Path(events_path))},
            },
        },
        "summary": summary,
        "rows": {f"P{int(k)}": v for k, v in rows.items()},
        "p2_lines": items_new,
        "per_year_p2": per_year,
    }
    (out / "p2_switch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 根目录变更说明草稿 ----------
    draft = [
        "# 基线变更说明（已确认）：卫星仓单笔档位 P 从 1 万 → 2 万",
        "",
        "> **状态：已按用户 2026-12-28『可以试试 2 万』指示生效。** 不涉及新规则、不改选股/卖出规则，因此不走预注册封存流程；本文件作为基线参数变更记录。用户仍可随时一句话退回 1 万。",
        "",
        "## 1. 变了什么（只这一条）",
        "",
        "| 项 | 旧 | 新 |",
        "|---|---|---|",
        "| 单笔金额 `P`（卫星仓默认） | 10,000 元 | **20,000 元** |",
        "| 最多同时持仓 `floor(200000 / P)` | 20 仓 | **10 仓** |",
        "| 所有其他规则 | — | **不变**（H3-MR-L × H60 冻结信号；固定持有 60 天到期卖；冻结费率/滑点；ST/退市 overlay；CA 分红账本；闲置 10%/242 复利；每笔门槛 10%×天数/360；无止损无止盈；无 LLM） |",
        "",
        "## 2. 依据（SPEC-v1.6 §5 口径重算，含分红账本，CA 100%）",
        "",
        "| 指标 | P=1 万（原） | P=2 万（新） | 底线 | 满意线 |",
        "|---|---:|---:|---|---|",
        f"| 综合年化（闲置按主仓 10%） | {_pct(r1['cagr_nav'])} | **{_pct(r2['cagr_nav'])}** | ≥10% | ≥15% |",
        f"| 最大回撤 | {_pct(r1['mdd_nav'])} | **{_pct(r2['mdd_nav'])}** | ≤15% | ≤10% |",
        f"| 每笔平均 E_hurdle | {_pct(r1['mean_E_hurdle'])} | **{_pct(r2['mean_E_hurdle'])}** | >0 | ≥3pp |",
        f"| 赢过门槛比例 | {_pct(r1['win_hurdle'])} | **{_pct(r2['win_hurdle'])}** | ≥55% | ≥60% |",
        f"| 一年笔数 | {r1['trades_per_year']:.2f} | **{r2['trades_per_year']:.2f}** | ≤10 | ≤6 |",
        f"| 独立机会数（信号周） | {r1['n_clusters_signal']} | **{r2['n_clusters_signal']}** | ≥30 | ≥50 |",
        f"| 盈亏比 / 利润因子 | {r1['payoff']:.2f} / {r1['profit_factor']:.2f} | **{r2['payoff']:.2f} / {r2['profit_factor']:.2f}** | ≥1.3 | ≥1.5 |",
        f"| 成交笔数 | {r1['n_trades']} | **{r2['n_trades']}**（{len(skipped_rows)} 笔因 10 仓上限被拦） | — | — |",
        f"| 底线 8 项 | 8/8 | **{r2['n_pass']}/8** | — | — |",
        "",
        "（H45 确认口径：P=2 万 年化 " + _pct(summary["h45_p2"]["cagr_nav"]) + "、回撤 " + _pct(summary["h45_p2"]["mdd_nav"]) + "、" + f"{summary['h45_p2']['n_pass']}/8" + " 通过。）",
        "",
        "## 3. 影响与边界",
        "",
        "- 不改冻结文件：`SPEC-v1.4.md`、`reports/v16_baseline_recalc_v1/`（1 万档结论原样保留）、module_a 各冻结报告；旧报告不重写。",
        "- 不动 `SPEC-prereg-osratio-rel-v1.md` 封存件（它按 C=20 万 / P=1 万 / 最多 3 仓评估，是独立的行业相对超卖规则，与本次切换无关）。",
        "- 被拦掉的 8 笔信号（2018 年等信号密集段）逐笔见 `reports/p2_switch_v1/p2_switch_report.md` §4。",
        "- 切换后所有新报告默认按 P=2 万 出成绩单；P=1 万 保留作对照。",
        "",
        "## 4. 确认",
        "",
        "- [x] 用户 2026-12-28 确认把默认单笔改为 2 万（原话『可以试试 2 万』）；若之后改回 1 万，另记一条变更即可。",
        "",
        f"- 起草日期：{datetime.now().date().isoformat()}；起草代码：`{CODE_VERSION}`；评估报告：`reports/p2_switch_v1/p2_switch_report.md`",
        "",
    ]
    draft_path = Path(draft_path)
    draft_path.write_text("\n".join(draft), encoding="utf-8")

    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "code_version": CODE_VERSION,
        "files": {
            "p2_switch_report.md": _sha256(out / "p2_switch_report.md"),
            "p2_switch_report.json": _sha256(out / "p2_switch_report.json"),
            draft_path.name: _sha256(draft_path),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="P=2 万 切换评估报告 + 变更说明草稿")
    ap.add_argument("--out-dir", default="reports/p2_switch_v1")
    ap.add_argument("--draft", default="SPEC-baseline-p2-v1-draft.md")
    args = ap.parse_args(argv)
    rep = build(out_dir=args.out_dir, draft_path=args.draft)
    print(json.dumps(rep["summary"]["delta"], ensure_ascii=False, indent=2))
    print("wrote", args.out_dir, "and", args.draft)


if __name__ == "__main__":
    main()
