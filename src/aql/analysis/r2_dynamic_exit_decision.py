"""R2 动态卖出：H_min / H_max / 节奏 的确定 + 第一版组合决定 + 预注册草稿（DRAFT，待用户批准）。

只读 `reports/r2_sell_lab_v1/r2_sell_lab_report.json`（实验室产物），不重跑回测、不抓数、不碰冻结件。
产出（全部新文件）：
  reports/r2_dynamic_exit_v1/r2_dynamic_exit_decision.json
  reports/r2_dynamic_exit_v1/r2_dynamic_exit_decision.md      （决策备忘 / 大白话版）
  reports/r2_dynamic_exit_v1/prereg_config_v1_draft.json      （预注册草稿的结构化配置，未封存）
  reports/r2_dynamic_exit_v1/r2_dynamic_exit_manifest.json
  SPEC-prereg-h3mrl-dynexit-v1-draft.md                       （根目录：预注册草稿正文，未封存）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

CODE_VERSION = "aql.r2_dynamic_exit_decision.v1.0.0"
STUDY_VERSION = "r2_dynamic_exit_decision_v1"

MAIN_FACTOR = "A2_touch_prev_high"
PROPOSED_H_MIN = 20
PROPOSED_H_MAX = 75
PROPOSED_CADENCE = "daily"

CAGR_MAIN = 0.10
HURDLE_DAYS = 360
TRADING_DAYS = 242
INITIAL_CASH = 200_000.0
P_PRIMARY = 10_000.0

OOS_START = "2027-01-01"
OOS_END = "2029-12-31"
EVAL_LOCK_DATE = "2030-04-01"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float,)):
        return obj if math.isfinite(obj) else None
    return obj


def _pct(v: Any, d: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{d}f}%"


def _pp(v: Any, d: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:+.{d}f}pp"


def _ci(ci: Any, d: int = 2) -> str:
    if not ci or ci[0] is None:
        return "—"
    return f"[{ci[0] * 100:+.{d}f}, {ci[1] * 100:+.{d}f}]"


def build_decision(
    lab_report_path: str | Path = "reports/r2_sell_lab_v1/r2_sell_lab_report.json",
    out_dir: str | Path = "reports/r2_dynamic_exit_v1",
    prereg_draft_path: str | Path = "SPEC-prereg-h3mrl-dynexit-v1-draft.md",
) -> dict[str, Any]:
    lab_path = Path(lab_report_path)
    lab = json.loads(lab_path.read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    s = lab["summary"]
    grid = pd.DataFrame(lab["grid_rows"])
    screen = {r["key"]: r for r in lab["screen"]}
    curve = lab["holding_curve"]
    a2 = screen[MAIN_FACTOR]
    a2_grid = grid[grid["factor"] == MAIN_FACTOR].sort_values(["h_max", "h_min", "cadence"]).reset_index(drop=True)

    # 逐因子汇总（18 格）
    agg = grid.groupby("factor").agg(
        n_pos=("mean_delta_E", lambda x: int((x > 0).sum())),
        mean_d=("mean_delta_E", "mean"),
        best=("mean_delta_E", "max"),
        n_weak=("weak_positive", "sum"),
    )
    candidate_list = []
    for key, row in agg[agg["mean_d"] > 0].sort_values("mean_d", ascending=False).iterrows():
        w = screen[key]["wide_replication"]["delta"]
        fb = screen[key].get("fullboard") or {}
        candidate_list.append({
            "factor": key,
            "label": screen[key]["label"],
            "n_positive_cells": int(row["n_pos"]),
            "grid_mean_delta_E": float(row["mean_d"]),
            "grid_best_delta_E": float(row["best"]),
            "grid_weak_cells": int(row["n_weak"]),
            "wide_delta_E": w["mean"],
            "wide_ci95": w["ci95"],
            "fullboard_excess_20d": fb.get("mean_excess_20d"),
            "screen_verdict": screen[key]["verdict"],
        })

    # 选定格
    sel = grid[(grid["factor"] == MAIN_FACTOR) & (grid["h_min"] == PROPOSED_H_MIN) & (grid["h_max"] == PROPOSED_H_MAX) & (grid["cadence"] == PROPOSED_CADENCE)]
    sel = sel.iloc[0].to_dict() if len(sel) else {}
    # 邻域与备选格（全部列出，不隐藏）
    a2_table = a2_grid.to_dict(orient="records")

    # 粗估账户年化改善量级：ΔE × 交易笔数 × P / C / 年数
    n_years = 17.0
    delta_e = float(sel.get("mean_delta_E_vs_fixed60", 0.0) or 0.0)
    n_trades = int(s["universe"]["n_events"])
    rough_cagr_uplift = delta_e * n_trades * P_PRIMARY / INITIAL_CASH / n_years

    # 规则 JSON（结构化，供封存与后续评估脚本读取）
    prereg_config = {
        "status": "DRAFT_PENDING_USER_APPROVAL — 未封存、未生效；用户批准后才生成 frozen_manifest 与时间锁",
        "prereg_id": "h3mrl-dynexit-v1",
        "version": "v1-draft",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "rule_source": "SPEC-v1.6.md §5 / §6；SPEC-v1.4 冻结 H3-MR-L 买入信号；本文件只新增卖出规则",
        "evidence_level": {
            "label": "WEAK（弱证据候选，未达严格通过；按用户 2026-12-28 拍板不得直接进组合）",
            "screen_setting": {"h_min": 10, "h_max": 60, "cadence": "daily"},
            "screen_delta_E": a2["delta"]["mean"],
            "screen_ci95": a2["delta"]["ci95"],
            "screen_p_gt0": a2["delta"]["p_gt0"],
            "grid_positive_cells": "18/18",
            "n_trials_disclosed": 475,
        },
        "buy_side": {
            "signal": "冻结 H3-MR-L × H60（SPEC-v1.4 冻结信号，不改正股/参数；top_n=3；流动性过滤底部 20% ADV20；广度触发；PIT ST 覆盖；信号日次日开盘买入）",
            "position_sizing": "P 网格 {1万, 2万, 3万, 5万}；max_positions = floor(20万 / P)；单笔整手；冻结费率假设（佣金0.025%最低5元、印花税、过户费、滑点单边0.05%）",
            "cash": "未持仓现金按主仓 10%/年复利（每日 10%/242）；持仓按 NAV_account 盯市（CA 覆盖 ≥95% 才发布账户结论）",
            "hurdle": "每笔门槛 = 0.10 × holding_days / 360；E_hurdle = net_return − hurdle",
        },
        "sell_rule": {
            "h_min": PROPOSED_H_MIN,
            "h_max": PROPOSED_H_MAX,
            "cadence": PROPOSED_CADENCE,
            "trigger": {
                "name": "触及前高（A2_touch_prev_high）",
                "definition": "在持有第 h 个交易日收盘（h ≥ H_min−1=19 且 h ≤ H_max−1=74）评估：若当日复权收盘价 adj_close ≥ 0.99 × 买入前 60 个交易日最高复权价（含信号日；max(adj_high) 过去 60 根）→ 次日开盘卖出。",
                "execution": "收盘评估、次日开盘卖出；次日停牌/跌停开盘（open ≤ prev_close×(1−limit_pct)+0.005）顺延到下一个可卖日开盘（记 EXIT_DEFERRED）；到第 H_max=75 个持有日收盘仍无触发则无条件卖出（与冻结 simulate_trade 同规则）。",
                "before_hmin": "持有第 20 个交易日开盘之前不主动卖；不设硬止损（−8%/−10% 硬止损在 R2 实验室被证伪为负，不入规则）。",
                "no_llm": True,
            },
            "holding_days_definition": "holding_days = exit_cal − entry_cal + 1（与冻结引擎一致）",
        },
        "evaluation_design": {
            "out_of_sample_window": {"start": OOS_START, "end": OOS_END, "months": 36, "earliest_unlock_date": EVAL_LOCK_DATE},
            "retrospective_benchmark": "可在 2010–2026 冻结样本上出一份完整账户回测作『回顾性基准记录』，但属 in-sample（从中挑出的候选），不得单独作为达标依据。",
            "gates": {
                "spec_v16_5_3_all": [
                    "综合年化（闲置按主仓10%）≥10%（满意≥15%）",
                    "每笔平均 E_hurdle >0（满意 ≥3pp）",
                    "赢过门槛比例 ≥55%（满意 ≥60%）",
                    "最大回撤 MDD ≤15%（满意 ≤10%）",
                    "一年信号/笔数 ≤10（满意 ≤6）",
                    "独立机会数 ≥30（满意 ≥50）",
                    "盈亏比 ≥1.3（满意 ≥1.5）",
                    "利润因子 ≥1.3（满意 ≥1.5）",
                ],
                "improvement_vs_frozen_baseline": [
                    "平均 E_hurdle 相对冻结固定 60 天基线（同口径）提高 ≥ +1.0pp（样本内估计 +3.13pp，取 1/3 作样本外门槛）",
                    "最大回撤不劣于基线（允许相同或更好）",
                ],
                "power": "样本外窗口内至少 5 个独立买入周或 ≥15 笔成交，否则判 Inconclusive → 延期 1 年再评一次，最多一次。",
                "failure_condition": "若样本外平均 E_hurdle 低于固定 60 天基线，或 8 项底线任一未过 → 判该规则失败，永久归档，不得改参数重试。",
            },
            "execution_rules": "不自动抓数、不建定时任务；到期由用户手动一次性运行（与 OS_rel 预注册同样的纪律）；封存后不得偷看；与 OS_rel 封存件互不干扰。",
        },
        "pre_registration_for_history": {
            "n_trials": 475,
            "expected_false_positive_at_5pct": 24,
            "reason_for_weak_label": f"主池 85 笔 / 35 独立周，95% 聚类置信区间下界 {sel.get('ci95_lo', 0) * 100:+.2f}pp（未排除 0）；只在 450 格网格里方向一致（18/18 正）与扩池/全板得到方向性支持。",
        },
        "provenance": {
            "lab_report": str(lab_path),
            "lab_report_sha256": _sha256(lab_path),
            "spec_v16": "SPEC-v1.6.md",
        },
    }

    # ---------- 决策备忘 markdown ----------
    lines: list[str] = [
        "# R2 动态卖出：区间 / 节奏 / 第一版组合的决策备忘",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}；代码版本：`{CODE_VERSION}`",
        "- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.r2_sell_lab` 然后 `.venv/Scripts/python.exe -m aql.analysis.r2_dynamic_exit_decision`",
        "- 输入：`reports/r2_sell_lab_v1/r2_sell_lab_report.json`（R2 卖出因子实验室 v1）",
        "",
        "## 0. 结论（大白话，先看这段）",
        "",
        "1. **第一版动态卖出组合 = 空。** 按你 2026-12-28 拍板的尺子（严格档才进组合，弱证据只能进候选名单），25 条候选在预筛设定（[H_min=10, H_max=60, 日频]）里 0 条严格通过、0 条弱证据；450 格网格里 0 格严格通过。所以**不立正式预注册、不改冻结基线**——继续用已经达标的 H3-MR-L × 固定 60 天（年化 11.87%–14.72%，回撤 −3.9% ~ −11.4%）。",
        "2. **区间与节奏的研究结论（给候选用的）**：H_max 取 **75 个交易日**（固定持有曲线 30–75 天累积主要收益、75 天见顶 11.95pp，90 天后衰减）；H_min 取 **20 个交易日**（10/20/30 三档差 ≤0.3pp，取中间值）；**日频**收盘评估（日频与周频差 0.16pp，取定义最简）。",
        f"3. **候选名单第一档 = A2「触及前高」**（收盘 ≥ 买入前 60 日最高价 × 0.99 → 次日开盘卖）：18/18 格方向为正（均值 +1.85pp）、[20,75] 日频 {_pp(sel.get('mean_delta_E'))}（P(Δ>0)={float(sel.get('p_gt0', 0)):.2f}，但 95%CI {_ci([sel.get('ci95_lo'), sel.get('ci95_hi')])} 仍跨 0）、H2 扩池 {_pp(a2['wide_replication']['delta']['mean'])}（95%CI {_ci(a2['wide_replication']['delta']['ci95'])} 显著）、全板 3,423 只横截面 {_pct((a2.get('fullboard') or {}).get('mean_excess_20d'))}（方向支持）。**它是弱证据，按规矩不能直接进组合。**",
        "4. 我另写了一份**预注册草稿** `SPEC-prereg-h3mrl-dynexit-v1-draft.md`（根目录，**未封存**）：把 A2 的规则、[H_min=20, H_max=75, 日频]、门槛、样本外窗口（2027-01-01 ~ 2029-12-31，2030-04-01 后由你手动一次性跑）全部写死，**只等你拍板**：同意就封存等 2027 年后新数据验证；不同意就作废、什么都不变。",
        f"5. 按单笔粗估：若 A2 规则真如样本内所示（每笔平均 E_hurdle {_pp(sel.get('mean_delta_E_vs_fixed60'))} vs 固定 60 天基线），按 85 笔/17 年、P=1 万 估算，对卫星仓年化的量级改善约 **{rough_cagr_uplift * 100:+.1f}pp**（量级粗估，未做正式账户回测）。别指望它翻天——它只是把『涨到前期高点附近先落袋』做一个纪律化的尝试。",
        "",
        "## 1. H_min / H_max / 节奏 是怎么一步步定出来的",
        "",
        "### 1.1 第一步：固定持有曲线（决定 H_max 的候选带）",
        "",
        "| 固定持有 H | 平均 E_hurdle | 95%CI | 赢过门槛 | 非重叠窗口数 |",
        "|---:|---:|---|---:|---:|",
    ]
    for row in curve:
        lines.append(f"| {row['h']} | {_pct(row['mean_E_hurdle'])} | {_ci(row['ci95_E'])} | {_pct(row['win_hurdle'])} | {row['n_nonoverlap_windows']} |")
    lines += [
        "",
        "- 解读：H≤20 天平均只赚到 3–5pp 的 E_hurdle；第 30–75 天是主要收益段；75 天见顶 11.95pp 后不再上升。**因此 H_max 只能在 60–90 的峰值带里取；H_min 之前不设卖点，就是保护前 20 天的筑底期、不让早卖条件砍在反弹初期。**",
        "",
        "### 1.2 第二步：预筛 [H_min=10, H_max=60, 日频]（对照固定 60 天）",
        "",
        f"- 25 条候选：严格通过 **0**、弱证据 **0**、显著反向 **{s['verdict_counts'].get('CONTRADICT', 0)}**、无区分度 **{s['verdict_counts'].get('FAIL', 0)}**。",
        "- 早卖型（破 5/10 日线、死叉、MACD 缩柱、大盘破位、硬止损、移动止损、回吐一半）系统性亏钱；阶段高点型（触及前高、筹码密集区、RSI 超买、放量滞涨、换手放大）方向为正但 95%CI 跨 0。",
        "",
        "### 1.3 第三步：450 格网格（决定 H_min / H_max / 节奏）",
        "",
        f"- 25 因子 × H_min∈{{10,20,30}} × H_max∈{{60,75,90}} × 节奏∈{{日频,周频}} = {s['grid']['n_cells']} 格：严格通过 **{s['grid']['strict_positive_cells']}** 格；弱证据 **{s['grid']['weak_positive_cells']}** 格（与随机期望 40–50 格同量级）。",
        "- 逐因子网格方向（18 格中为正的格数）前八：",
        "",
        "| 因子 | 18格中为正 | 18格平均ΔE | 最好格ΔE | 网格弱证据格数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in candidate_list[:8]:
        lines.append(f"| `{row['factor']}` {row['label']} | {row['n_positive_cells']}/18 | {_pp(row['grid_mean_delta_E'])} | {_pp(row['grid_best_delta_E'])} | {row['grid_weak_cells']} |")
    lines += [
        "",
        "### 1.4 第四步：对第一档候选 A2「触及前高」逐格查看，确定 [20, 75, 日频]",
        "",
        "| H_min | H_max | 节奏 | 触发 | ΔE(对同H_max固定) | 95%CI | P(Δ>0) | 牛熊同正? | ΔE(对固定60基线) | 规则平均E | 赢过门槛 | 平均持有 |",
        "|---:|---:|---|---:|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in a2_table:
        lines.append(
            f"| {int(r['h_min'])} | {int(r['h_max'])} | {'日频' if r['cadence'] == 'daily' else '周频'} | {int(r['n_fired'])} | {_pp(r['mean_delta_E'])} | {_ci([r['ci95_lo'], r['ci95_hi']])} | {r['p_gt0']:.2f} | {'是' if r['both_regime_positive'] else '否'} | {_pp(r['mean_delta_E_vs_fixed60'])} | {_pct(r['rule_mean_E'])} | {_pct(r['rule_win_hurdle'])} | {r['rule_mean_hd']:.1f} |"
        )
    lines += [
        "",
        "选型依据（按事前偏好，不按『最好格』）：",
        "",
        "- **H_max = 75**：固定持有曲线峰值（11.95pp）在此；A2 在 H_max=75/90 段的 ΔE 为 +2.2~2.8pp，在 60 段只有 +0.2~1.0pp（60 天太短，前高还没碰到就到时间被卖掉）。",
        "- **H_min = 20**：10/20/30 三档 ΔE 差 ≤0.3pp（噪声级），取中间值 20；既不早早乱卖，也不无谓压缩可检查窗口。",
        "- **节奏 = 日频**：A2 [20,75] 日频 +2.50pp vs 周频 +2.34pp（差 0.16pp，噪声级）；日频对『收盘评估、次日开盘执行』定义最简、无需再规定周内哪一天。",
        f"- 选定格的样本内表现（A2、[20,75]、日频）：触发 {int(sel.get('n_fired', 0))} 笔（占 85 笔的 {float(sel.get('n_fired', 0)) / s['universe']['n_events'] * 100:.0f}%），ΔE = {_pp(sel.get('mean_delta_E'))}（95%CI {_ci([sel.get('ci95_lo'), sel.get('ci95_hi')])}，P(Δ>0)={float(sel.get('p_gt0', 0)):.2f}），相对固定 60 天基线 ΔE = {_pp(sel.get('mean_delta_E_vs_fixed60'))}，规则平均 E_hurdle = {_pct(sel.get('rule_mean_E'))}，赢过门槛 {_pct(sel.get('rule_win_hurdle'))}，平均持有 {float(sel.get('rule_mean_hd', 0)):.1f} 天。",
        "",
        "> 注意：该格 ΔE 的 95% CI 下界仍 < 0（不显著）。按你定的规矩，它只能进候选名单，不能直接当规则用。",
        "",
        "## 2. 为什么第一版组合为空（以及没有做什么）",
        "",
        "- 严格通过的定义（与实验室报告 §4.3 一致）：主池 ΔE>0、按周聚类 95%CI 下界>0、牛熊两段均>0、H2 扩池同号。**25 条因子在预筛设定下 0 条满足；450 格网格 0 格满足。**",
        "- 按纪律『只组合单因子检验通过的规则』→ 组合元素集为空 → 组合为空；**没有做任何多因子组合测试**（避免『组合钓鱼』）。",
        "- 因此：**不立正式预注册**（没有规则可注册）；冻结基线（H3-MR-L × H60）维持不变；旧冻结结论不追溯改判。",
        "",
        "## 3. 候选名单（弱证据；只供观察，不进组合）",
        "",
        "| 因子 | 18格中为正 | 网格平均ΔE | 最好格ΔE | 预筛判定 | H2扩池ΔE(95%CI) | 全板超额(20日) |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for row in candidate_list:
        fb = row.get("fullboard_excess_20d")
        lines.append(
            f"| `{row['factor']}` {row['label']} | {row['n_positive_cells']}/18 | {_pp(row['grid_mean_delta_E'])} | {_pp(row['grid_best_delta_E'])} | {row['screen_verdict']} | {_pp(row['wide_delta_E'])} {_ci(row['wide_ci95'])} | {_pct(fb)} |"
        )
    lines += [
        "",
        "> 按事前约定：候选名单仅作研究记录，一律不得直接进第一版组合；它们只是 475 次检验里方向一致、值得用新数据（2027 年后）再看一眼的线索。",
        "",
        "## 4. 可选路径：样本外验证预注册草稿（未封存，待你拍板）",
        "",
        "- 文件：`SPEC-prereg-h3mrl-dynexit-v1-draft.md`（根目录）+ `reports/r2_dynamic_exit_v1/prereg_config_v1_draft.json`。",
        "- 内容：只锁第一档候选 A2（触及前高）与选定参数 [H_min=20, H_max=75, 日频]；评价窗口 2027-01-01 ~ 2029-12-31（36 个月），2030-04-01 后由你手动一次性跑；门槛 = SPEC-v1.6 §5.3 八项底线 + 相对固定 60 天基线平均 E_hurdle 提升 ≥ +1.0pp + 回撤不劣于基线；样本量不足则判 Inconclusive 并延期一次（最多一次）。",
        "- 重要声明：这是**样本外确认**用的预注册（用 2027 年后新数据判断它对不对），不是『批准现在就用』。它诞生于同一段 2010–2026 历史里 475 次检验的挑选，样本内数字（+2.50pp / +3.13pp）自带乐观偏差。",
        "- 你的选择：**A) 不批准**（默认推荐：维持冻结基线，什么都别改）；**B) 批准并封存**这份预注册（只增加 2027 年后的观察项，不改当前规则）。",
        "",
        "## 5. 复现与产物",
        "",
        "```bash",
        ".venv/Scripts/python.exe -m aql.analysis.r2_sell_lab            # 生成实验室报告（约 1–2 分钟）",
        ".venv/Scripts/python.exe -m aql.analysis.r2_dynamic_exit_decision  # 生成本决策备忘 + 预注册草稿",
        "```",
        "",
        "- 实验室产物：`reports/r2_sell_lab_v1/r2_sell_lab_report.md`、`r2_sell_lab_report.json`、`r2_shadow_records.parquet`、`r2_grid_450.parquet`、`r2_fullboard_check.json`、`r2_manifest.json`。",
        "- 本步产物：`reports/r2_dynamic_exit_v1/r2_dynamic_exit_decision.md`、`r2_dynamic_exit_decision.json`、`prereg_config_v1_draft.json`、`r2_dynamic_exit_manifest.json`、`SPEC-prereg-h3mrl-dynexit-v1-draft.md`。",
        "",
    ]
    memo = "\n".join(lines)

    # ---------- 预注册草稿 markdown ----------
    a2d = a2["delta"]
    a2w = a2["wide_replication"]["delta"]
    a2fb = a2.get("fullboard") or {}
    agg_a2 = agg.loc[MAIN_FACTOR]
    sel_dE = float(sel.get("mean_delta_E", 0.0) or 0.0)
    sel_ci = [sel.get("ci95_lo"), sel.get("ci95_hi")]
    sel_p = float(sel.get("p_gt0", 0.0) or 0.0)
    draft: list[str] = [
        "# SPEC 预注册草稿（DRAFT，未封存，待用户批准）：H3-MR-L 动态卖出 · 候选 A2「触及前高」",
        "",
        "> **状态：DRAFT — 未封存、未生效。** 本文件不是军令状，不改变任何冻结结论。只有用户明确回复同意后，才由项目生成 `frozen_manifest.json` 与时间锁；用户不同意则本文件直接作废，冻结基线（H3-MR-L × 固定 60 天）原样运行。",
        "",
        f"- 生成日期：{datetime.now().date().isoformat()}；起草代码版本：`{CODE_VERSION}`",
        "- 规则源：`SPEC-v1.6.md` §5 / §6（不改）；买入信号 = `SPEC-v1.4.md` 冻结 H3-MR-L（不改）",
        "- 预注册编号：`h3mrl-dynexit-v1`（草稿）",
        "",
        "## 0. 证据等级与诚实披露（先读这段）",
        "",
        "- 该规则来自 Phase R2 卖出因子实验室（`reports/r2_sell_lab_v1/`）：预筛 25 条候选因子 × 1 设定 + 网格 25 因子 × 3×3×2 = **475 次检验**；按 5% 显著性水平，即使所有因子都无效，也期望出现约 **24 次**假阳性。",
        f"- 它在主池（冻结 H3-MR-L × H60 买入信号 85 笔 / 35 个独立周）**没有达到严格通过**：预筛设定 ΔE = {_pp(a2d['mean'])}（95%CI {_ci(a2d['ci95'])}）；最好的格 [20,75] 日频 ΔE = {_pp(sel_dE)}（95%CI {_ci(sel_ci)}，P(Δ>0)={sel_p:.2f}）；网格 {int(agg_a2['n_pos'])}/18 格方向为正（均值 {_pp(agg_a2['mean_d'])}）。",
        f"- 外部复核：H2 同族扩池（4,232 笔 / 1,929 只 / 269 周）预筛设定 {_pp(a2w['mean'])}（95%CI {_ci(a2w['ci95'])}，{'显著' if (a2w['ci95'][0] or 0) > 0 else '不显著'}）；全板 3,423 只横截面（步长 20 非重叠，202 个截面）未来 20 日超额 {_pct(a2fb.get('mean_excess_20d'))}（95%CI {_ci(a2fb.get('ci95'))}，方向支持、不显著）。",
        f"- 结论：这是**弱证据候选**，只能通过『2027 年以后的新数据』做样本外确认。所有样本内数字（含 {_pp(sel_dE)} / {_pp(sel.get('mean_delta_E_vs_fixed60'))}）都有选择偏差，**不得**当作业绩承诺。",
        "",
        "## 1. 规则（若获批准，立即冻结，不得再改）",
        "",
        "### 1.1 买入（沿用冻结 H3-MR-L × H60，不修改）",
        "",
        "- 信号：`SPEC-v1.4.md` 冻结 H3-MR-L 选股信号（周度超卖 + 日度反转 + 小盘 + 流动性过滤 + 广度触发；top_n=3；PIT ST 覆盖 `special_treatment_v1`）。",
        "- 执行：信号日次日开盘买入；单笔 P ∈ {1万, 2万, 3万, 5万}（P=1万为主档）；`max_positions = floor(200000/P)`；冻结费率（佣金 0.025% 最低 5 元、印花税、过户费、滑点单边 0.05%）。",
        "- 记账：持仓按 NAV_account（真实份额×原始收盘、除权调股、税后分红入账；CA 覆盖 ≥95% 才发布账户结论）；未持仓现金按主仓 **10%/年** 复利（每日 10%/242）。",
        "- 每笔门槛：`hurdle = 0.10 × holding_days / 360`；`E_hurdle = net_return − hurdle`；`holding_days = exit_cal − entry_cal + 1`。",
        "",
        "### 1.2 卖出（本次新增规则）",
        "",
        "```text",
        "持有期区间：[H_min, H_max] = [20, 75] 个交易日",
        "检查节奏：每个交易日收盘（日频）",
        "触发条件 A2「触及前高」：",
        "  在第 h 个持有日收盘评估，h ∈ {19, 20, ..., 74}（即最早卖在持有第 20 个交易日开盘）",
        "  若 当日复权收盘价 ≥ 0.99 × 买入前高",
        "    其中 买入前高 = 信号日（含）往前数 60 个交易日的最高复权价 max(adj_high)",
        "  → 次日开盘卖出；若次日停牌（无 bar）或跌停开盘",
        "    （open ≤ prev_close × (1 − limit_pct) + 0.005）→ 顺延到下一个可卖日开盘，记 EXIT_DEFERRED",
        "到期无条件卖：若到第 75 个持有日收盘仍无触发，收盘卖出",
        "  （跌停收盘顺延规则同冻结 simulate_trade，记 EXIT_FIXED / EXIT_DEFERRED）",
        "H_min 之前不主动卖出；不设硬止损（−8% / −10% 硬止损在 R2 实验室为负，被否）",
        "全程无 LLM、确定性代码、只用到当日收盘及以前数据",
        "```",
        "",
        "### 1.3 明确不做（继承 SPEC-v1.6 §6.4 与 §5.5）",
        "",
        "- 不做 LLM 决策、盘中触发、无限持有、改买入信号、改参数、调参救；不做 2027 实时前瞻/推送/定时任务/自动抓数/云端部署/杠杆做空。",
        "- 与 `SPEC-prereg-osratio-rel-v1.md` 封存件互不干扰；不得以本规则试验为由动 OS_rel 封存件。",
        "",
        "## 2. 评价设计（冻结）",
        "",
        "- **主窗口（样本外）**：2027-01-01 ~ 2029-12-31（36 个月）；**时间锁**：2030-04-01 之前不得用真实 2027+ 数据运行评估。到期由用户手动一次性运行（不自动抓数、不建定时任务）。",
        "- **回顾性基准（记录用）**：可在 2010–2026 冻结样本上出一份完整账户回测作为基准记录；它属于 in-sample（从 475 次检验中挑出），不得单独作为达标依据、不得据此宣布成功。",
        "- **样本量门槛**：主窗口内至少 5 个独立买入周（或 ≥15 笔成交），否则判 `Inconclusive`，延期 1 年再评一次（最多一次，至 2032-04-01）。",
        "",
        "### 2.1 成功 / 失败判定（先写死）",
        "",
        "`方向一致 / 达标` 需同时满足：",
        "",
        "| # | 判据 | 底线 | 满意 |",
        "|---|---|---|---|",
        "| 1 | 综合年化（闲置按主仓 10%） | ≥10% | ≥15% |",
        "| 2 | 每笔平均 E_hurdle | >0 | ≥3pp |",
        "| 3 | 赢过门槛比例 | ≥55% | ≥60% |",
        "| 4 | 最大回撤 MDD | ≤15% | ≤10% |",
        "| 5 | 一年信号/笔数 | ≤10 | ≤6 |",
        "| 6 | 独立机会数（信号层） | ≥30 | ≥50 |",
        "| 7 | 盈亏比 / 利润因子 | ≥1.3 / ≥1.3 | ≥1.5 / ≥1.5 |",
        "| 8 | 相对冻结固定 60 天基线：平均 E_hurdle 提升 | ≥ +1.0pp（同口径、同窗口） | — |",
        "| 9 | 相对固定 60 天基线：最大回撤 | 不劣于基线 | — |",
        "",
        "（1–7 为 `SPEC-v1.6` §5.3 八项底线的完整复述——盈亏比/利润因子合并为一行；8–9 是本条规则新增的改进判据；样本内估计的提升是 +3.13pp，取约 1/3 作样本外门槛。）",
        "",
        "`失败`（任意一条）：",
        "- 样本外平均 E_hurdle 低于固定 60 天基线；或 1–7 任一底线未过；或触发后出现规则系统性反向（ΔE<0 且 95%CI 上界<0）。→ 判该规则失败，永久归档，不得改参数重试。",
        "",
        "`Inconclusive`：样本量不足（独立周 <5 或成交 <15）→ 延期一次；或 CI 跨 0 但点估计为正且底线全过 → 记 `方向一致但证据不足`，交用户裁决是否延期。",
        "",
        "## 3. 封存流程（待用户批准后执行）",
        "",
        "1. 用户回复同意后：将本文件去除 DRAFT 标记 → 生成 `reports/r2_dynamic_exit_v1/frozen_manifest.json`（记录本文件与 `prereg_config_v1_draft.json` 的 SHA-256、冻结数据文件清单），写 `SEAL_README.md`（到期日期 2030-04-01、手动运行方式、可延期一次至 2032-04-01）。",
        "2. 封存后不得修改本文件、不得改参数、不得提前偷看 2027+ 数据。",
        "3. 若用户不批准：本文件保留原样作为『已讨论未采纳』记录，不生成封存件，规则不生效。",
        "",
        "## 4. 已知限制",
        "",
        "- 样本内基础薄：85 笔 / 35 个独立周；95%CI 下界跨 0。",
        "- 多重比较：475 次检验中挑出的方向一致候选，期望假阳性约 24 次。",
        "- 主池仅主板中小市值超跌反弹一类信号；结论不外推到其他信号族或其他市场状态。",
        "- 全板横截面复核与扩池复核只是方向性佐证，估计对象不同。",
        "",
    ]
    draft_text = "\n".join(draft)

    # 落盘
    decision = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r2_dynamic_exit_decision",
            "inputs": {"lab_report": str(lab_path), "lab_report_sha256": _sha256(lab_path)},
        },
        "decision": {
            "first_version_combination": [],
            "first_version_combination_reason": "无任何单因子达到严格通过（0/25 预筛、0/450 网格）；按用户 2026-12-28 拍板『弱证据只进候选名单、不直接进组合』→ 组合为空；未做任何多因子组合测试。",
            "new_formal_prereg": False,
            "frozen_baseline_unchanged": "H3-MR-L × 固定 60 天（v1.6 综合年化 11.87%–14.72%、回撤 −3.9% ~ −11.4%）",
            "optional_oos_prereg_draft": str(prereg_draft_path),
        },
        "research_parameters": {
            "h_min": PROPOSED_H_MIN,
            "h_max": PROPOSED_H_MAX,
            "cadence": PROPOSED_CADENCE,
            "selection_basis": {
                "h_max": "固定持有曲线峰值在 75（11.95pp）；A2 在 H_max=75/90 段 ΔE 2.2–2.8pp，60 段仅 0.2–0.7pp",
                "h_min": "10/20/30 三档 ΔE 差 ≤0.3pp（噪声级），取中间值 20",
                "cadence": "A2 [20,75] 日频 +2.50pp vs 周频 +2.34pp（差 0.16pp 噪声级），取定义最简的日频",
            },
            "selected_factor": MAIN_FACTOR,
            "selected_cell": _clean(sel),
            "rough_cagr_uplift_if_true": rough_cagr_uplift,
            "rough_cagr_uplift_note": f"ΔE({delta_e * 100:+.2f}pp) × 85 笔 × 1 万元 / 20 万 / 17 年，量级粗估，未做正式账户回测",
        },
        "candidate_list": candidate_list,
        "a2_grid_18": _clean(a2_table),
        "n_trials_disclosed": 475,
    }

    (out / "r2_dynamic_exit_decision.md").write_text(memo, encoding="utf-8")
    jd = out / "r2_dynamic_exit_decision.json"
    jd.write_text(json.dumps(_clean(decision), ensure_ascii=False, indent=2), encoding="utf-8")
    jp = out / "prereg_config_v1_draft.json"
    jp.write_text(json.dumps(_clean(prereg_config), ensure_ascii=False, indent=2), encoding="utf-8")
    draft_path = Path(prereg_draft_path)
    draft_path.write_text(draft_text, encoding="utf-8")
    manifest = {
        "generated_at": decision["meta"]["generated_at"],
        "code_version": CODE_VERSION,
        "files": {
            "r2_dynamic_exit_decision.md": _sha256(out / "r2_dynamic_exit_decision.md"),
            "r2_dynamic_exit_decision.json": _sha256(jd),
            "prereg_config_v1_draft.json": _sha256(jp),
            draft_path.name: _sha256(draft_path),
        },
        "note": "预注册草稿为 DRAFT（未封存、未生效）；封存件在用户批准后才生成。",
    }
    (out / "r2_dynamic_exit_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return decision


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="R2 动态卖出决策备忘 + 预注册草稿（DRAFT）")
    ap.add_argument("--lab-report", default="reports/r2_sell_lab_v1/r2_sell_lab_report.json")
    ap.add_argument("--out-dir", default="reports/r2_dynamic_exit_v1")
    ap.add_argument("--prereg-draft", default="SPEC-prereg-h3mrl-dynexit-v1-draft.md")
    args = ap.parse_args(argv)
    dec = build_decision(args.lab_report, args.out_dir, args.prereg_draft)
    print("combination:", dec["decision"]["first_version_combination"])
    print("params:", dec["research_parameters"]["h_min"], dec["research_parameters"]["h_max"], dec["research_parameters"]["cadence"])
    print("wrote", args.out_dir, "and", args.prereg_draft)


if __name__ == "__main__":
    main()
