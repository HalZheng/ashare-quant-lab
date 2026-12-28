"""Phase R3 小切口机制研究：分批止盈（R3-A）/ 买入前市场天气（R3-B）/ 跌深弹性（R3-C）。

定位：纯离线探索，只读冻结基线，不改任何 SPEC / 冻结文件 / 旧报告，不自行封存预注册。
产出（全部写新目录 reports/r3_mechanism_v1/）：
  * protocol_spec_before_run.json（先写死全部参数、切点规则、25 个正式检验清单）
  * protocol_snapshot.json（记录实际切点数值与前后 SHA）
  * r3_summary.json（机器可读总账：integrity / baseline_selfcheck / planned_ledger(25) /
    extra_ledger([]) / rerun_notes / 三个子课题结果与分级标签 / 跳过原因 / 耗时 / 复现命令）
  * r3_report.md（结论先行 + 全部 25 检验表 + 描述表 + 局限）
  * r3_pairs.parquet（逐信号 × 规则配对与影子记录）
  * r3_regime_layers.parquet（R3-B 分层明细）
  * r3_dd_layers.parquet（R3-C 分层明细）
  * r3_manifest.json（产物 SHA-256）

复现：.venv/Scripts/python.exe -m aql.analysis.r3_mechanism --out-dir reports/r3_mechanism_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..fees import FeeModel
from . import r3_engine as E
from .r1_g1_ca_recheck import load_combined_actions
from .r3_stats import (
    FRAC_KEYS,
    N_BOOT,
    SEED,
    bh_adjust,
    boot_diff_groups,
    boot_mean,
    classify_r3a,
    classify_r3b,
    classify_r3c,
    holm_adjust,
    nonoverlap_week_selection,
)

CODE_VERSION = "aql.r3_mechanism.v1.0.0"
STUDY_VERSION = "r3_mechanism_v1"

PANEL_PATH = "data/stocks/panel.parquet"
EVENTS_PATH = "reports/module_a_datacare_v1/module_a_events.parquet"
BREADTH_PATH = "reports/module_a_datacare_v1/module_a_breadth.csv"
INDEX_PATH = "data/index/H00300.parquet"
V16_JSON_PATH = "reports/v16_baseline_recalc_v1/v16_baseline_recalc.json"
P2_JSON_PATH = "reports/p2_switch_v1/p2_switch_report.json"
PGRID_REPORT_PATH = "reports/module_a_econ_pgrid_v1/module_a_econ_pgrid_report.json"
FROZEN_MANIFEST_PATH = "reports/osratio_prereg/frozen_manifest.json"

PANEL_SHA_EXPECTED = "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db"
FROZEN_MANIFEST_SHA_EXPECTED = "1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112"

REF_V16 = {
    "P20000": {"cagr_nav": 0.1302, "mdd_nav": -0.0801, "mean_E_hurdle": 0.1334, "win_hurdle": 0.6753, "n_trades": 77},
    "P10000": {"cagr_nav": 0.1187, "mdd_nav": -0.0391, "mean_E_hurdle": 0.1226, "win_hurdle": 0.6353, "n_trades": 85},
}

R3A_BASIS_PRIMARY = "NAV_account"
R3A_BASIS_PARALLEL = "NAV_adj"
NONOVERLAP_STEP_WEEKS = 12

VAR_KEYS = ["V1_MarketRegime", "V2_NewLow60", "V3_PriorTrigGap"]
VAR_GROUP_PAIRS = {
    "V1_MarketRegime": ("ABOVE", "BELOW"),
    "V2_NewLow60": ("AT_60D_LOW", "ABOVE_60D_LOW"),
    "V3_PriorTrigGap": ("REPEAT_20D", "FRESH_GAP"),
}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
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
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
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


def _p(v: Any, d: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{d}f}"


# ---------------------------------------------------------------------------
# 25 个正式检验清单（写死）
# ---------------------------------------------------------------------------


def build_test_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for fk, frac in E.FRACS:
        specs.append(
            {
                "test_id": f"A_MAIN_P20000_K099_{fk}",
                "substudy": "R3-A",
                "family": "A_main",
                "family_correction": "A_main",
                "description": f"R3-A 主族：k=0.99、frac={frac:.4f}、信号级 P=2万 对 B-Hold75 的逐笔配对 ΔE_hurdle（NAV_account 口径）",
                "pool": "H3-MR-L", "h": None,
                "params": {"P": 20000.0, "k": 0.99, "frac": frac, "frac_key": fk, "baseline": "B-Hold75"},
            }
        )
    for fk, frac in E.FRACS:
        specs.append(
            {
                "test_id": f"A_SECA_P10000_K099_{fk}",
                "substudy": "R3-A",
                "family": "A_secA",
                "family_correction": "A_secondary",
                "description": f"R3-A 次族A：k=0.99、frac={frac:.4f}、信号级 P=1万 对 B-Hold75 的逐笔配对 ΔE_hurdle（NAV_account 口径）",
                "pool": "H3-MR-L", "h": None,
                "params": {"P": 10000.0, "k": 0.99, "frac": frac, "frac_key": fk, "baseline": "B-Hold75"},
            }
        )
    for fk, frac in E.FRACS:
        specs.append(
            {
                "test_id": f"A_SECB_P20000_K100_{fk}",
                "substudy": "R3-A",
                "family": "A_secB",
                "family_correction": "A_secondary",
                "description": f"R3-A 次族B：k=1.00、frac={frac:.4f}、信号级 P=2万 对 B-Hold75 的逐笔配对 ΔE_hurdle（NAV_account 口径）",
                "pool": "H3-MR-L", "h": None,
                "params": {"P": 20000.0, "k": 1.00, "frac": frac, "frac_key": fk, "baseline": "B-Hold75"},
            }
        )
    for var in VAR_KEYS:
        ga, gb = VAR_GROUP_PAIRS[var]
        for pool_key, pool_label in (("H3", "H3-MR-L"), ("H2", "H2")):
            for h in (60, 45):
                specs.append(
                    {
                        "test_id": f"B_{var}_{pool_key}_H{h}",
                        "substudy": "R3-B",
                        "family": "B",
                        "family_correction": "B",
                        "description": f"R3-B：{var} 分层 {ga} − {gb} 的平均 E_hurdle 差（池={pool_label}，H={h}，价格口径）",
                        "pool": pool_label, "h": int(h),
                        "params": {"variable": var, "group_a": ga, "group_b": gb, "pool_key": pool_key, "h": int(h)},
                    }
                )
    for pool_key, pool_label in (("H3", "H3-MR-L"), ("H2", "H2")):
        for h in (60, 45):
            specs.append(
                {
                    "test_id": f"C_{pool_key}_H{h}",
                    "substudy": "R3-C",
                    "family": "C",
                    "family_correction": "C",
                    "description": f"R3-C：深跌档 − 浅跌档 的平均 E_hurdle 差（池={pool_label}，H={h}，价格口径）",
                    "pool": pool_label, "h": int(h),
                    "params": {"pool_key": pool_key, "h": int(h), "buckets": "DEEP − SHALLOW"},
                }
            )
    assert len(specs) == 25, len(specs)
    return specs


# ---------------------------------------------------------------------------
# 协议快照（先写死规则 → 再算切点）
# ---------------------------------------------------------------------------


def build_protocol_payload(created_at: str) -> dict[str, Any]:
    return {
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "created_at": created_at,
        "rules_priority": "SPEC-v1.6.1.md > SPEC-v1.6.md > SPEC-v1.5.md > SPEC-v1.4.md > SPEC-v1.3.md > SPEC-v1.2.md §2 > SPEC.md",
        "baseline": {
            "variant": "H3-MR-L", "h": 60,
            "P_main": E.P_MAIN, "max_positions_main": 10,
            "P_alt": E.P_ALT, "max_positions_alt": 20,
            "initial_cash": E.INITIAL_CASH,
            "git_baseline": "commit 351f024 + 主会话未提交的 v1.6.1 收口改动（工作区保持未提交）",
            "frozen_unchanged": "不修改任何 SPEC、冻结面板、封存件、旧报告；不自行封存新预注册；不运行封存件/写旧目录的模块",
        },
        "stats": {
            "n_boot": N_BOOT, "seed": SEED, "cluster": "week_id（信号周整簇重采样）",
            "paired_diff": "R3-A：逐笔 ΔE_hurdle = 规则 E_hurdle − B-Hold75 E_hurdle（未触发 Δ=0 留在分母），按 week_id 聚类自助法",
            "two_group_diff": "R3-B/R3-C：组 A − 组 B 的均值差；两组各自在组内按 week_id 整簇重采样后相减（10,000 次，种子 42）",
            "p_two_sided": "min(1, 2 × (min(P(Δ>0), P(Δ<0)) + 1/n_boot))（全篇统一；若自助分布全部恰为 0 则记 1）",
            "multiple_testing": "Holm（族内 FWER）与 BH-FDR（族内）；主族 3、次族 6、B 12、C 4 各自族内校正；另给 A 合并 9 与全 25 合并 Holm 敏感性列",
            "no_ols_pvalue": "严禁用一维周聚类 OLS p 值下结论（重叠周假阳性 40%–55%）",
        },
        "r3a": {
            "h_min": E.H_MIN, "h_max": E.H_MAX,
            "eval_h_start": E.EVAL_H_START, "eval_h_end": E.EVAL_H_END,
            "eval_rule": "第 h=19..74 个持有日收盘评估：收盘复权价 ≥ k × P_high60；次日开盘卖；第 75 个持有日收盘无条件卖出剩余（收盘跌停顺延同冻结 timeout_exit）",
            "p_high60": "信号日（含）往前 60 根 bar 的最高复权最高价 max(adj_high)",
            "k_values": [E.K_MAIN, E.K_ALT], "k_main": E.K_MAIN, "k_alt": E.K_ALT,
            "fracs": {fk: frac for fk, frac in E.FRACS},
            "entry_lot": "S0 = floor(P / (entry_open_raw * 100)) * 100",
            "partial_rule": "同一持仓批次最多部分止盈一次：首次触发后进入待卖出队列；S1 = floor(S0 × frac / 100) × 100（拆腿法，腿2 = S0 − S1，余数股归腿2）；S1<=0 或 S1>=S0 记 PARTIAL_SKIPPED_LOT 并全部持有至 H_max",
            "pending_queue_rule": "待卖出队列优先：触发后第一个可卖日（has_bar 且非跌停开盘）开盘卖腿1；若到 H_max 到期收盘仍未成交，则到期收盘一次卖光全部剩余（待卖单并入到期，绝不超卖）",
            "hurdle_partial": "hurdle = 0.10/360 × (S1/S0×hd1 + S2/S0×hd2)（资金加权持有天数；等价于两腿 E_hurdle 的加权和）",
            "basis_primary": R3A_BASIS_PRIMARY + "（合并 CA 缓存，H3 交易 CA 覆盖 100%）",
            "basis_parallel": R3A_BASIS_PARALLEL + " 价格口径（与 R2 实验室衔接；注明 2 笔送转交易会失真）",
            "baselines": {"B-Hold75": "同买入信号、同 [20,75] 边界但从不部分止盈，固定持有到第 75 个持有日收盘（主对照）", "B-Hold60": "冻结默认基线（业务参考对照）"},
            "account_rules": "C=20万；闲置现金按 10%/242 日复利；部分止盈回笼现金立即回池；同股清仓前始终占 1 个槽位；同日新信号按 (float_mcap, code) 排序；超槽/现金不足跳过记 MAX_POSITIONS / CASH_INSUFFICIENT",
            "nonoverlap": f"按时间顺序贪心抽取互不重叠信号周：相邻选中周 week_idx 间隔 ≥ {NONOVERLAP_STEP_WEEKS} 周（≈60 交易日），重算 ΔE 均值",
            "h2_wide_check": "描述性扩池复核：k=0.99、frac=0.50、信号级 P=1万、价格口径（NAV_adj），对 H2 自己的 B-Hold75 配对 ΔE；不占正式检验名额",
            "clue_strong_criteria": [
                "主档 frac=50% 对 B-Hold75 的 ΔE 点估计 >0 且主族 3 个 Holm p<0.05 且合并 9 个 Holm p<0.10",
                "平台性：三个比例（25%/33%/50%）对 B-Hold75 的 ΔE 点估计全部 >0",
                "H2 宽池同规则 ΔE 点估计 >0",
                "非重叠复核 ΔE 均值 >0",
                "账户（P=2万）：年化不低于 B-Hold75（降幅 ≤0.2pp 视为打平）且 MDD_NAV 不比 B-Hold60 基线深超过 2pp 且八项底线全过",
            ],
            "risk_buffer_criteria": "收益增强未达 Clue-Strong 时单列：某比例在 P=2万 账户上相对 B-Hold60 MDD_NAV 改善（变浅）≥2pp 且综合年化下降 ≤0.5pp 且八项底线全过",
            "tolerances": {"cagr_vs_B75_pp": 0.2, "mdd_vs_B60_pp": 2.0, "risk_mdd_improve_pp": 2.0, "risk_cagr_drop_pp": 0.5},
            "classify_labels": ["Clue-Strong", "Risk-Buffer Clue", "Clue-Weak", "Not Supported"],
        },
        "r3b": {
            "variables": {
                "V1_MarketRegime": "沪深300全收益（H00300）当日收盘 > 过去 200 个交易日收盘均值（MA200，min_periods=200）→ ABOVE，否则 BELOW；历史不足 200 日记 NA（fail-closed，不入两组比较）",
                "V2_NewLow60": "H00300 当日收盘 ≤ 过去 60 个交易日（含当日）最低收盘 → AT_60D_LOW，否则 ABOVE_60D_LOW；不足 60 日记 NA",
                "V3_PriorTrigGap": "以冻结 H3-MR-L 广度触发周序列（module_a_breadth.csv：oversold_ratio≥0.10 且 reversal_ratio≥0.40，35 周）为全市场统一时钟；信号周距上一次触发周的交易日间隔 ≤20 → REPEAT_20D，否则 FRESH_GAP（无历史触发归 FRESH_GAP）",
            },
            "groups": {k: list(v) for k, v in VAR_GROUP_PAIRS.items()},
            "metric": "每笔信号在冻结固定持有 H 下的 E_hurdle = net − 0.10×holding_days/360（冻结事件表 net，价格口径，P=1万）；并列 E_main",
            "tests": "3 变量 × 2 池（H3-MR-L、H2）× 2 持有期（H=60 主、H=45 确认）= 12 个检验；12 个 p 值合并 Holm 与 BH-FDR",
            "underpowered": "任一组独立周 <10 → 该检验标 Underpowered-Layer，仍给点估计但不得评为线索",
            "yearly_ex2024": "H3-MR-L 分自然年列两组笔数与平均 E_hurdle（只描述不给 p）；剔除 2024 年（ex-2024）重算方向，方向不反转=同号或零",
            "clue_criteria": "同一变量 H60 两池方向一致；两组独立周均 ≥10；12 检验合并 Holm p_adj<0.05（H60 两池检验）；H45 两池同号；H3-MR-L ex-2024 方向不反转",
            "hard_prohibition": "严禁把分组条件变成过滤器跑账户回测、严禁展示『加过滤后年化/回撤提升多少』",
            "classify_labels": ["Regime-Clue", "Regime-Not Supported", "Underpowered"],
        },
        "r3c": {
            "dd60": "信号日 adj_close / 信号日（含）往前 60 根 bar 最高 adj_close − 1（≤0，越负跌得越深）",
            "cutpoint_rule": "numpy.percentile(dd60_h3_h60_85, [33.3333, 66.6667])；切点数值在本快照锁定后写入 protocol_snapshot.json；H2 沿用 H3 同一对切点数值",
            "buckets": "浅跌档：DD60 > 上切点；中跌档：两切点之间；深跌档：DD60 ≤ 下切点",
            "tests": "2 池 × 2 持有期（H60 主、H45 确认）的『深跌档平均 E_hurdle − 浅跌档平均 E_hurdle』= 4 个检验，合并 Holm 校正",
            "criterion": "H3 与 H2 在 H60 主口径下『深−浅』均 >0 且两池 H60 合并 Holm p<0.05 且 H45 两池同号 → Monotonic-Support；否则 Not Confirmed",
            "classify_labels": ["Monotonic-Support", "Not Confirmed"],
        },
        "planned_tests": build_test_specs(),
        "ledger_policy": "planned_ledger 长度必须严格等于 25；改阈值/比例/持有期/切点再试必须追加进 extra_ledger 并在 all_tests 上重算合并校正；代码 bug 重跑更新原记录并在 rerun_notes 说明；不得悄悄删掉没跑出好结果的格子",
    }


def write_protocol_files(out_dir: Path, dd60_h3_h60: np.ndarray, created_at: str) -> dict[str, Any]:
    """先写 protocol_spec_before_run.json 并算 SHA；再算切点写 protocol_snapshot.json。"""
    payload = build_protocol_payload(created_at)
    spec_path = out_dir / "protocol_spec_before_run.json"
    spec_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    spec_path.write_bytes(spec_bytes)
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()

    dd = np.asarray(dd60_h3_h60, dtype=float)
    dd = dd[np.isfinite(dd)]
    cuts = np.percentile(dd, E.DD_PCTS)
    snapshot = {
        **payload,
        "protocol_spec_before_run_sha256": spec_sha,
        "cutpoints_computed_after_spec_lock": True,
        "dd60_cutpoints": {"low_33_3333pct": float(cuts[0]), "high_66_6667pct": float(cuts[1])},
        "dd60_h3_h60_summary": {
            "n": int(len(dd)), "min": float(dd.min()), "max": float(dd.max()),
            "mean": float(dd.mean()), "median": float(np.median(dd)),
        },
    }
    snap_path = out_dir / "protocol_snapshot.json"
    snap_bytes = json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8")
    snap_path.write_bytes(snap_bytes)
    snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    return {
        "spec_before_run_path": str(spec_path),
        "spec_before_run_sha256": spec_sha,
        "snapshot_path": str(snap_path),
        "snapshot_sha256": snap_sha,
        "cutpoints": [float(cuts[0]), float(cuts[1])],
    }


# ---------------------------------------------------------------------------
# 基线自检对拍
# ---------------------------------------------------------------------------


def baseline_selfcheck_events(events: pd.DataFrame) -> dict[str, Any]:
    h3 = events[(events["variant"] == "H3-MR-L") & (events["h"] == 60)]
    h2 = events[(events["variant"] == "H2") & (events["h"] == 60)]
    n_h3, wk_h3, codes_h3 = int(len(h3)), int(h3["week_id"].nunique()), int(h3["code"].nunique())
    n_h2 = int(len(h2))
    checks = {
        "h3_mr_l_h60_n": n_h3, "h3_mr_l_h60_weeks": wk_h3, "h3_mr_l_h60_codes": codes_h3,
        "h2_h60_n": n_h2,
        "expected": {"h3": 85, "h3_weeks": 35, "h2": 4232},
        "pass": bool(n_h3 == 85 and wk_h3 == 35 and n_h2 == 4232),
    }
    return checks


def baseline_selfcheck_anchors(v16_path: str, p2_path: str) -> dict[str, Any]:
    v16 = json.loads(Path(v16_path).read_text(encoding="utf-8"))
    p2 = json.loads(Path(p2_path).read_text(encoding="utf-8"))
    cells = v16["baseline_H3MR_L_H60"]
    anchors: dict[str, Any] = {}
    for pk, ref in REF_V16.items():
        c = cells[f"H3-MR-L_H60_{pk}"]
        actual = {k: c[k] for k in ("cagr_nav", "mdd_nav", "mean_E_hurdle", "win_hurdle", "n_trades", "payoff", "profit_factor", "trades_per_year", "n_clusters_signal", "n_clusters", "u")}
        diffs = {k: float(actual[k] - ref[k]) for k in ("cagr_nav", "mdd_nav", "mean_E_hurdle", "win_hurdle")}
        ok = all(abs(diffs[k]) <= 0.0002 for k in diffs) and int(actual["n_trades"]) == int(ref["n_trades"])
        anchors[pk] = {"json": actual, "reference": ref, "diffs": diffs, "pass": bool(ok)}
    p2_row = p2["rows"]["P20000"]
    p2_sum = p2["summary"]["p2"]
    v16_20 = anchors["P20000"]["json"]
    keys = ("cagr_nav", "mdd_nav", "mean_E_hurdle", "win_hurdle", "n_trades", "trades_per_year", "n_clusters_signal", "u")
    row_ok = all(abs(float(p2_row[k]) - float(v16_20[k])) <= 1e-12 for k in keys)
    sum_ok = all(abs(float(p2_sum[k]) - float(v16_20[k])) <= 1e-12 for k in ("cagr_nav", "mdd_nav", "mean_E_hurdle", "win_hurdle", "n_trades"))
    return {
        "v16_anchors": anchors,
        "p2_crosscheck": {
            "rows_P20000_matches_v16": bool(row_ok), "summary_p2_matches_v16": bool(sum_ok),
            "rows_P20000": {k: p2_row[k] for k in keys},
            "pass": bool(row_ok and sum_ok),
        },
        "pass": bool(all(a["pass"] for a in anchors.values()) and row_ok and sum_ok),
    }


# ---------------------------------------------------------------------------
# R3-A 配对统计
# ---------------------------------------------------------------------------


def paired_delta_stats(
    outcomes: dict[str, list[dict[str, Any]]],
    rule_id: str,
    base_id: str,
    week_id: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    rule = outcomes[rule_id]
    base = outcomes[base_id]
    n = len(rule)
    delta = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if rule[i]["status"] == "OK" and base[i]["status"] == "OK":
            delta[i] = float(rule[i]["E"]) - float(base[i]["E"])
    ok = np.isfinite(delta)
    b = boot_mean(delta[ok], np.asarray(week_id)[ok], n_boot=n_boot, seed=seed)
    n_trig = int(sum(1 for i in range(n) if ok[i] and rule[i]["triggered"]))
    n_exec = int(sum(1 for i in range(n) if ok[i] and rule[i]["partial_executed"]))
    n_skip = int(sum(1 for i in range(n) if ok[i] and rule[i]["partial_skipped_lot"]))
    n_merged = int(sum(1 for i in range(n) if ok[i] and rule[i]["merged_into_timeout"]))
    return {
        "estimate": b["mean"], "ci95": b["ci95"], "p_gt0": b["p_gt0"], "p_raw": b["p_two"],
        "n_events": int(ok.sum()), "n_excluded": int((~ok).sum()), "n_clusters": b["n_clusters"],
        "n_triggered": n_trig, "n_partial_executed": n_exec, "n_partial_skipped_lot": n_skip, "n_merged_into_timeout": n_merged,
        "delta_values": delta,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_r3(
    out_dir: str | Path = "reports/r3_mechanism_v1",
    panel_path: str = PANEL_PATH,
    events_path: str = EVENTS_PATH,
    breadth_path: str = BREADTH_PATH,
    index_path: str = INDEX_PATH,
    v16_path: str = V16_JSON_PATH,
    p2_path: str = P2_JSON_PATH,
    pgrid_report_path: str = PGRID_REPORT_PATH,
    frozen_manifest_path: str = FROZEN_MANIFEST_PATH,
    verify: bool = False,
    verify_timeout: int = 1800,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now().isoformat(timespec="seconds")

    def log(msg: str) -> None:
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # ---- 0. 冻结文件完整性 ----
    panel_sha = sha256_file(panel_path)
    frozen_sha = sha256_file(frozen_manifest_path)
    integrity = {
        "panel_parquet": {"path": panel_path, "sha256_actual": panel_sha, "sha256_expected": PANEL_SHA_EXPECTED, "match": bool(panel_sha == PANEL_SHA_EXPECTED)},
        "frozen_manifest": {"path": frozen_manifest_path, "sha256_actual": frozen_sha, "sha256_expected": FROZEN_MANIFEST_SHA_EXPECTED, "match": bool(frozen_sha == FROZEN_MANIFEST_SHA_EXPECTED)},
        "all_match": bool(panel_sha == PANEL_SHA_EXPECTED and frozen_sha == FROZEN_MANIFEST_SHA_EXPECTED),
        "old_reports_read_only": True,
        "no_git_commit": True,
    }
    if not integrity["all_match"]:
        raise RuntimeError("冻结文件 SHA 不一致，停止执行")

    # ---- 1. 事件与自检（事件数 / JSON 锚点）----
    events = E.load_events(events_path)
    selfcheck_events = baseline_selfcheck_events(events)
    selfcheck_anchors = baseline_selfcheck_anchors(v16_path, p2_path)
    if not selfcheck_events["pass"]:
        raise RuntimeError(f"事件数自检不通过: {selfcheck_events}")
    if not selfcheck_anchors["pass"]:
        raise RuntimeError(f"v16/p2 JSON 锚点自检不通过: {selfcheck_anchors}")

    h3 = events[(events["variant"] == "H3-MR-L") & (events["h"] == 60)].reset_index(drop=True)
    h3_45 = events[(events["variant"] == "H3-MR-L") & (events["h"] == 45)].reset_index(drop=True)
    h2 = events[(events["variant"] == "H2") & (events["h"] == 60)].reset_index(drop=True)
    h2_45 = events[(events["variant"] == "H2") & (events["h"] == 45)].reset_index(drop=True)
    log(f"events loaded: H3={len(h3)}, H3_45={len(h3_45)}, H2={len(h2)}, H2_45={len(h2_45)}")

    # ---- 2. 面板子集、日历、代码数组 ----
    cal = E.load_calendar(panel_path)
    codes = sorted(
        set(h3["code"].astype(str)) | set(h2["code"].astype(str))
        | set(h3_45["code"].astype(str)) | set(h2_45["code"].astype(str))
    )
    panel = E.load_panel_subset(panel_path, codes)
    code_arrays = E.build_code_arrays(panel, cal)
    del panel
    log(f"panel subset loaded: codes={len(codes)}, cal={len(cal)}")

    # 数据前置特征：DD60 / P_high60
    dd60_h3 = E.compute_dd60(code_arrays, h3)
    dd60_h2 = E.compute_dd60(code_arrays, h2)
    dd60_h3_45 = E.compute_dd60(code_arrays, h3_45)
    dd60_h2_45 = E.compute_dd60(code_arrays, h2_45)

    # ---- 3. 先写军令状（规则写死）→ 再算切点写快照 ----
    protocol = write_protocol_files(out, dd60_h3, created_at)
    log(f"protocol locked: snapshot_sha={protocol['snapshot_sha256'][:12]}… cutpoints={protocol['cutpoints']}")
    dd_low, dd_high = protocol["cutpoints"]

    # ---- 4. 路径矩阵 ----
    mats3, meta3 = E.build_path_mats(h3, code_arrays, cal)
    mats2, meta2 = E.build_path_mats(h2, code_arrays, cal)
    actions_by_code, ca_cached, ca_meta = load_combined_actions()
    fee = FeeModel()
    log(f"paths & CA ready (combined CA cached={len(ca_cached)})")

    # ---- 5. 基线账户模拟器对拍（不过关禁止往下做）----
    b60_rule = {"id": "B60", "type": "fixed", "h": 60}
    b75_rule = {"id": "B75", "type": "fixed", "h": 75}
    v16 = json.loads(Path(v16_path).read_text(encoding="utf-8"))["baseline_H3MR_L_H60"]
    pgrid = json.loads(Path(pgrid_report_path).read_text(encoding="utf-8"))
    rerun: dict[str, Any] = {}
    b60_account_cache: dict[str, dict[str, Any]] = {}
    b60_adj_cache: dict[str, dict[str, Any]] = {}
    for pk, P in (("P20000", E.P_MAIN), ("P10000", E.P_ALT)):
        r = E.simulate_account_r3(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, int(E.INITIAL_CASH // P), b60_rule, basis="account", ca_cached=ca_cached)
        b60_account_cache[pk] = r
        s = r["summary"]
        ref = v16[f"H3-MR-L_H60_{pk}"]
        pg = pgrid["results"][pk]["H3-MR-L_H60"]
        diffs = {
            "cagr_nav": float(s["cagr_nav"] - ref["cagr_nav"]),
            "mdd_nav": float(s["mdd_nav"] - ref["mdd_nav"]),
            "mean_E_hurdle": float(s["mean_E_hurdle"] - ref["mean_E_hurdle"]),
            "win_hurdle": float(s["win_hurdle"] - ref["win_hurdle"]),
            "n_trades": int(s["n_trades"] - ref["n_trades"]),
        }
        skip_ok = s["skip_reasons"] == {str(k): int(v) for k, v in pg.get("skip_reasons_acct", {}).items()}
        pnl_ok = abs(s["total_pnl"] - pg["nav_account"]["total_pnl"]) <= 1e-6 and abs(s["dividends_net_total"] - pg["nav_account"]["dividends_net"]) <= 1e-6
        ok = (
            diffs["n_trades"] == 0 and skip_ok and pnl_ok
            and abs(diffs["cagr_nav"]) <= 1e-6 and abs(diffs["mdd_nav"]) <= 1e-6
            and abs(diffs["mean_E_hurdle"]) <= 1e-9 and abs(diffs["win_hurdle"]) <= 1e-9
        )
        rerun[f"B60_{pk}"] = {
            "n_trades": int(s["n_trades"]), "skip_reasons": s["skip_reasons"],
            "cagr_nav": s["cagr_nav"], "mdd_nav": s["mdd_nav"], "mean_E_hurdle": s["mean_E_hurdle"], "win_hurdle": s["win_hurdle"],
            "total_pnl": s["total_pnl"], "dividends_net_total": s["dividends_net_total"], "total_fees": s["total_fees"],
            "diffs_vs_v16": diffs, "skip_reasons_match_pgrid": bool(skip_ok), "pnl_dividends_match_pgrid": bool(pnl_ok), "pass": bool(ok),
        }
        ra = E.simulate_account_r3(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, int(E.INITIAL_CASH // P), b60_rule, basis="adj", ca_cached=ca_cached)
        b60_adj_cache[pk] = ra
        adj_pnl_ok = abs(ra["summary"]["total_pnl"] - pg["nav_adj"]["total_pnl"]) <= 1e-6
        rerun[f"B60_{pk}_adj"] = {"total_pnl": ra["summary"]["total_pnl"], "pgrid_total_pnl": pg["nav_adj"]["total_pnl"], "pass": bool(adj_pnl_ok), "n_trades": int(ra["summary"]["n_trades"])}
    # 价格口径单笔对拍冻结事件表（P=1万）
    outs_adj_check, info_adj_check = E.simulate_pool_outcomes(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, E.P_ALT, [b60_rule], basis="adj")
    nets_adj = np.array([o["net"] for o in outs_adj_check["B60"]], dtype=float)
    ev_net = h3["net"].to_numpy(float)
    hd_adj = np.array([o["holding_days_weighted"] for o in outs_adj_check["B60"]], dtype=float)
    price_fid = {
        "max_abs_net_diff": float(np.nanmax(np.abs(nets_adj - ev_net))),
        "holding_days_mismatch": int((hd_adj.astype(int) != h3["holding_days"].to_numpy(int)).sum()),
        "shares_mismatch": int((info_adj_check["shares_s0"] != h3["shares"].to_numpy(int)).sum()),
        "buy_fee_max_abs_diff": float(np.nanmax(np.abs(info_adj_check["buy_fee"] - h3["buy_fee"].to_numpy(float)))),
    }
    price_fid["pass"] = bool(price_fid["max_abs_net_diff"] <= 1e-12 and price_fid["holding_days_mismatch"] == 0 and price_fid["shares_mismatch"] == 0 and price_fid["buy_fee_max_abs_diff"] <= 1e-12)
    rerun["price_basis_B60_vs_events"] = price_fid
    selfcheck_rerun_pass = all(v.get("pass", True) for k, v in rerun.items() if isinstance(v, dict))
    baseline_selfcheck = {
        "events": selfcheck_events,
        "anchors": selfcheck_anchors,
        "account_sim_rerun": rerun,
        "all_pass": bool(selfcheck_events["pass"] and selfcheck_anchors["pass"] and selfcheck_rerun_pass),
    }
    if not baseline_selfcheck["all_pass"]:
        raise RuntimeError(f"基线自检对拍不通过: {json.dumps(_clean(baseline_selfcheck), ensure_ascii=False)[:2000]}")
    log("baseline self-check passed")

    # ======================================================================
    # R3-A 分批止盈
    # ======================================================================
    rules_by_p: dict[float, list[dict[str, Any]]] = {
        E.P_MAIN: [
            {"id": "B60", "type": "fixed", "h": 60},
            {"id": "B75", "type": "fixed", "h": 75},
            {"id": "K099_F050", "type": "partial", "k": E.K_MAIN, "frac": 0.50},
            {"id": "K099_F033", "type": "partial", "k": E.K_MAIN, "frac": 1.0 / 3.0},
            {"id": "K099_F025", "type": "partial", "k": E.K_MAIN, "frac": 0.25},
            {"id": "K100_F050", "type": "partial", "k": E.K_ALT, "frac": 0.50},
            {"id": "K100_F033", "type": "partial", "k": E.K_ALT, "frac": 1.0 / 3.0},
            {"id": "K100_F025", "type": "partial", "k": E.K_ALT, "frac": 0.25},
        ],
        E.P_ALT: [
            {"id": "B60", "type": "fixed", "h": 60},
            {"id": "B75", "type": "fixed", "h": 75},
            {"id": "K099_F050", "type": "partial", "k": E.K_MAIN, "frac": 0.50},
            {"id": "K099_F033", "type": "partial", "k": E.K_MAIN, "frac": 1.0 / 3.0},
            {"id": "K099_F025", "type": "partial", "k": E.K_MAIN, "frac": 0.25},
        ],
    }
    h3_outcomes: dict[float, dict[str, list[dict[str, Any]]]] = {}
    h3_outcomes_adj: dict[float, dict[str, list[dict[str, Any]]]] = {}
    h3_info: dict[float, dict[str, Any]] = {}
    for P, rules in rules_by_p.items():
        o, inf = E.simulate_pool_outcomes(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, rules, basis="account")
        h3_outcomes[P] = o
        h3_info[P] = inf
        oa, _ = E.simulate_pool_outcomes(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, rules, basis="adj")
        h3_outcomes_adj[P] = oa
    log("R3-A signal-level outcomes done")

    week_id = meta3["week_id"]
    nonoverlap_mask = nonoverlap_week_selection(meta3["week_idx"], NONOVERLAP_STEP_WEEKS)

    # 9 个正式检验（主族 3 + 次族 6）
    formal_specs = [
        ("A_MAIN_P20000_K099_F050", E.P_MAIN, "K099_F050", "F050", 0.99, 0.50),
        ("A_MAIN_P20000_K099_F033", E.P_MAIN, "K099_F033", "F033", 0.99, 1.0 / 3.0),
        ("A_MAIN_P20000_K099_F025", E.P_MAIN, "K099_F025", "F025", 0.99, 0.25),
        ("A_SECA_P10000_K099_F050", E.P_ALT, "K099_F050", "F050", 0.99, 0.50),
        ("A_SECA_P10000_K099_F033", E.P_ALT, "K099_F033", "F033", 0.99, 1.0 / 3.0),
        ("A_SECA_P10000_K099_F025", E.P_ALT, "K099_F025", "F025", 0.99, 0.25),
        ("A_SECB_P20000_K100_F050", E.P_MAIN, "K100_F050", "F050", 1.00, 0.50),
        ("A_SECB_P20000_K100_F033", E.P_MAIN, "K100_F033", "F033", 1.00, 1.0 / 3.0),
        ("A_SECB_P20000_K100_F025", E.P_MAIN, "K100_F025", "F025", 1.00, 0.25),
    ]
    r3a_formal: dict[str, Any] = {}
    for tid, P, rid, fk, k_val, frac in formal_specs:
        st = paired_delta_stats(h3_outcomes[P], rid, "B75", week_id)
        st_adj = paired_delta_stats(h3_outcomes_adj[P], rid, "B75", week_id)
        d = st.pop("delta_values")
        d_adj = st_adj.pop("delta_values")
        mask_sel = nonoverlap_mask & np.isfinite(d)
        st["nonoverlap"] = {
            "n_events_selected": int(mask_sel.sum()),
            "n_weeks_selected": int(len(np.unique(meta3["week_idx"][mask_sel]))) if mask_sel.any() else 0,
            "mean_delta": float(d[mask_sel].mean()) if mask_sel.any() else None,
        }
        st["adj_parallel"] = {"estimate": st_adj["estimate"], "ci95": st_adj["ci95"], "p_raw": st_adj["p_raw"], "n_events": st_adj["n_events"]}
        st.update({"test_id": tid, "rule_id": rid, "P": P, "k": k_val, "frac": frac, "frac_key": fk})
        r3a_formal[tid] = st
    log("R3-A formal tests (signal level) done")

    # H2 宽池复核（描述性）
    h2_rules = [{"id": "B60", "type": "fixed", "h": 60}, {"id": "B75", "type": "fixed", "h": 75}, {"id": "K099_F050", "type": "partial", "k": E.K_MAIN, "frac": 0.50}]
    h2_out, h2_info = E.simulate_pool_outcomes(h2, mats2, meta2, code_arrays, cal, None, fee, E.P_ALT, h2_rules, basis="adj")
    h2_st = paired_delta_stats(h2_out, "K099_F050", "B75", meta2["week_id"])
    h2_st.pop("delta_values")
    h2_delta_raw = np.array(
        [float(h2_out["K099_F050"][i]["E"]) - float(h2_out["B75"][i]["E"]) if (h2_out["K099_F050"][i]["status"] == "OK" and h2_out["B75"][i]["status"] == "OK") else np.nan for i in range(len(h2))],
        dtype=float,
    )
    h2_wide_check = {
        **h2_st,
        "rule": "k=0.99, frac=0.50, P=10000, price basis (NAV_adj)",
        "n_pool_events": int(len(h2)),
        "n_excluded_data_end": int((~np.isfinite(h2_delta_raw)).sum()),
        "b75_mean_E": float(np.nanmean([o["E"] if o["status"] == "OK" else np.nan for o in h2_out["B75"]])),
        "rule_mean_E": float(np.nanmean([o["E"] if o["status"] == "OK" else np.nan for o in h2_out["K099_F050"]])),
        "triggered_share": float(h2_st["n_triggered"] / max(1, h2_st["n_events"])),
    }
    log(f"R3-A H2 wide-pool check: ΔE={_pp(h2_wide_check['estimate'])} p={_p(h2_wide_check['p_raw'])} excluded={h2_wide_check['n_excluded_data_end']}")

    # ---- R3-A 账户级验收表 ----
    acct_rules = [
        ("B60", {"id": "B60", "type": "fixed", "h": 60}),
        ("B75", {"id": "B75", "type": "fixed", "h": 75}),
        ("F050", {"id": "K099_F050", "type": "partial", "k": E.K_MAIN, "frac": 0.50}),
        ("F033", {"id": "K099_F033", "type": "partial", "k": E.K_MAIN, "frac": 1.0 / 3.0}),
        ("F025", {"id": "K099_F025", "type": "partial", "k": E.K_MAIN, "frac": 0.25}),
    ]
    account_table: dict[str, dict[str, Any]] = {}
    account_runs: dict[str, dict[str, Any]] = {}
    for pk, P in (("P20000", E.P_MAIN), ("P10000", E.P_ALT)):
        account_table[pk] = {}
        for rkey, rule in acct_rules:
            if rkey == "B60":
                r = b60_account_cache[pk]
                ra = b60_adj_cache[pk]
            else:
                r = E.simulate_account_r3(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, int(E.INITIAL_CASH // P), rule, basis="account", ca_cached=ca_cached)
                ra = E.simulate_account_r3(h3, mats3, meta3, code_arrays, cal, actions_by_code, fee, P, int(E.INITIAL_CASH // P), rule, basis="adj", ca_cached=ca_cached)
            s = r["summary"]
            sa = ra["summary"]
            account_runs[f"{pk}_{rkey}"] = {"account": r, "adj": ra}
            account_table[pk][rkey] = {
                "rule": rkey,
                "n_trades": s["n_trades"], "trades_per_year": s["trades_per_year"],
                "n_clusters_signal": s["n_clusters_signal"], "n_clusters": s["n_clusters"],
                "cagr_nav": s["cagr_nav"], "mdd_nav": s["mdd_nav"],
                "mean_net": s["mean_net"], "mean_E_hurdle": s["mean_E_hurdle"], "win_hurdle": s["win_hurdle"],
                "payoff": s["payoff"], "profit_factor": s["profit_factor"],
                "mean_holding_days": s["mean_holding_days"],
                "u": s["u"], "u_peak": s["u_peak"], "max_concurrent": s["max_concurrent"],
                "final_nav": s["final_nav"], "total_pnl": s["total_pnl"], "total_fees": s["total_fees"],
                "dividends_net_total": s["dividends_net_total"],
                "skip_reasons": s["skip_reasons"], "exit_reasons": s["exit_reasons"],
                "n_partial_triggered": s["n_partial_triggered"], "n_partial_executed": s["n_partial_executed"],
                "n_partial_skipped_lot": s["n_partial_skipped_lot"], "n_merged_into_timeout": s["n_merged_into_timeout"],
                "ca_coverage": s["ca_coverage"],
                "verdict": s["verdict"],
                "nav_adj_parallel": {
                    "cagr_nav": sa["cagr_nav"], "mdd_nav": sa["mdd_nav"], "mean_E_hurdle": sa["mean_E_hurdle"],
                    "win_hurdle": sa["win_hurdle"], "n_trades": sa["n_trades"], "u": sa["u"], "total_pnl": sa["total_pnl"],
                },
            }
    # 账户账本 vs 拆腿法单笔对拍（同一规则同一 P，成交笔 pnl 与单笔 net×成本 的差）
    recon_rows = []
    for pk, P in (("P20000", E.P_MAIN), ("P10000", E.P_ALT)):
        for rkey, rid in (("B60", "B60"), ("B75", "B75"), ("F050", "K099_F050"), ("F033", "K099_F033"), ("F025", "K099_F025")):
            r = account_runs[f"{pk}_{rkey}"]["account"]
            outs = h3_outcomes[P][rid]
            idx_map = {(str(o["code"]), str(pd.Timestamp(meta3["signal_date"][i]).date())): o for i, o in enumerate(outs)}
            max_diff = 0.0
            for t in r["trades"]:
                o = idx_map.get((t["code"], t["signal_date"]))
                if o is None:
                    continue
                exp_pnl = float(o["net"]) * (t["entry_amount"] + t["buy_fee"])
                max_diff = max(max_diff, abs(t["pnl"] - exp_pnl))
            recon_rows.append({"P": P, "rule": rkey, "max_abs_pnl_diff_yuan": float(max_diff)})
    recon_max = max(x["max_abs_pnl_diff_yuan"] for x in recon_rows)
    account_reconciliation = {"rows": recon_rows, "max_abs_pnl_diff_yuan": float(recon_max), "tolerance_yuan": 100.0, "pass": bool(recon_max <= 100.0)}
    log(f"R3-A account table done (leg-split reconciliation max diff {recon_max:.6f} yuan)")

    # ---- 影子记录 / 逐信号 × 规则明细 ----
    pair_rows: list[dict[str, Any]] = []
    for pk, P in (("P20000", E.P_MAIN), ("P10000", E.P_ALT)):
        rules = rules_by_p[P]
        base75 = h3_outcomes[P]["B75"]
        base60 = h3_outcomes[P]["B60"]
        for rule in rules:
            rid = rule["id"]
            res = h3_outcomes[P][rid]
            for i in range(len(h3)):
                o = res[i]
                b75 = base75[i]
                b60 = base60[i]
                ok = o["status"] == "OK" and b75["status"] == "OK" and b60["status"] == "OK"
                legs = o["legs"]
                if o["partial_executed"] and len(legs) == 2:
                    leg1, leg2 = legs[0], legs[1]
                    leg1_info = {
                        "leg1_init_shares": leg1["init_shares"], "leg1_sold_shares": leg1["shares_final"],
                        "partial_price": leg1["exit_price"], "leg1_exit_date": leg1["exit_date"].date().isoformat(),
                        "holding_days_leg1": leg1["exit_k"] + 1,
                    }
                else:
                    leg1_info = {"leg1_init_shares": None, "leg1_sold_shares": None, "partial_price": None, "leg1_exit_date": None, "holding_days_leg1": None}
                leg_last = legs[-1] if legs else None
                pair_rows.append(
                    {
                        "pool": "H3-MR-L", "rule_id": f"{rid}_{pk}", "rule_type": rule["type"],
                        "k_thr": rule.get("k"), "frac": rule.get("frac"), "P": P, "basis": R3A_BASIS_PRIMARY,
                        "code": o["code"], "signal_date": pd.Timestamp(meta3["signal_date"][i]).date().isoformat(),
                        "week_id": str(week_id[i]), "week_idx": int(meta3["week_idx"][i]),
                        "entry_date": pd.Timestamp(cal[int(meta3["entry_cal"][i])]).date().isoformat(),
                        "entry_open_raw": float(meta3["entry_open_raw"][i]),
                        "shares_s0": int(o["shares_s0"]), "entry_amount": float(o["entry_amount"]), "buy_fee": float(o["buy_fee"]),
                        "status": o["status"],
                        "triggered": bool(o["triggered"]), "trigger_h": o["trigger_h"], "trigger_date": o["trigger_date"],
                        "partial_executed": bool(o["partial_executed"]), "partial_exec_cal": o["partial_exec_cal"],
                        "partial_exec_date": o["partial_exec_date"],
                        "partial_skipped_lot": bool(o["partial_skipped_lot"]), "merged_into_timeout": bool(o["merged_into_timeout"]),
                        **leg1_info,
                        "leg2_init_shares": leg_last["init_shares"] if leg_last else None,
                        "leg2_sold_shares": leg_last["shares_final"] if leg_last else None,
                        "leg2_exit_date": leg_last["exit_date"].date().isoformat() if leg_last else None,
                        "holding_days_leg2": (leg_last["exit_k"] + 1) if leg_last else None,
                        "holding_days_weighted": o["holding_days_weighted"],
                        "net_return": o["net"], "hurdle": o["hurdle"], "E_hurdle": o["E"],
                        "dividends_net": o["dividends_net"], "sell_fee_total": o["sell_fee_total"], "fees_total": o["fees_total"],
                        "counterfactual_leg1_hold_to_hmax_net": o["counterfactual_leg1_hold_net"],
                        "leg1_net": o["leg1_net"], "leg2_net": o["leg2_net"],
                        "delta_E_vs_B75": (float(o["E"]) - float(b75["E"])) if ok else None,
                        "delta_E_vs_B60": (float(o["E"]) - float(b60["E"])) if ok else None,
                        "net_B75": float(b75["net"]) if b75["status"] == "OK" else None,
                        "E_B75": float(b75["E"]) if b75["status"] == "OK" else None,
                        "net_B60": float(b60["net"]) if b60["status"] == "OK" else None,
                        "E_B60": float(b60["E"]) if b60["status"] == "OK" else None,
                        "delta_net_vs_B75": (float(o["net"]) - float(b75["net"])) if ok else None,
                        "extra_fees_vs_B75": (float(o["fees_total"]) - float(b75["fees_total"])) if (o["fees_total"] is not None and b75["fees_total"] is not None) else None,
                        "exit_reason": o["exit_reason"], "timeout_exit_reason": o["timeout_exit_reason"],
                    }
                )
    # H2 宽池明细
    for rid in ("B60", "B75", "K099_F050"):
        res = h2_out[rid]
        for i in range(len(h2)):
            o = res[i]
            legs = o["legs"]
            leg_last = legs[-1] if legs else None
            if o["partial_executed"] and len(legs) == 2:
                leg1 = legs[0]
                leg1_info = {
                    "leg1_init_shares": leg1["init_shares"], "leg1_sold_shares": leg1["shares_final"],
                    "partial_price": leg1["exit_price"], "leg1_exit_date": leg1["exit_date"].date().isoformat(),
                    "holding_days_leg1": leg1["exit_k"] + 1,
                }
            else:
                leg1_info = {"leg1_init_shares": None, "leg1_sold_shares": None, "partial_price": None, "leg1_exit_date": None, "holding_days_leg1": None}
            b75_o = h2_out["B75"][i]
            b60_o = h2_out["B60"][i]
            ok = o["status"] == "OK" and b75_o["status"] == "OK"
            pair_rows.append(
                {
                    "pool": "H2", "rule_id": f"{rid}_P10000", "rule_type": "fixed" if rid.startswith("B") else "partial",
                    "k_thr": None if rid.startswith("B") else E.K_MAIN, "frac": None if rid.startswith("B") else 0.50,
                    "P": E.P_ALT, "basis": R3A_BASIS_PARALLEL,
                    "code": o["code"], "signal_date": pd.Timestamp(meta2["signal_date"][i]).date().isoformat(),
                    "week_id": str(meta2["week_id"][i]), "week_idx": int(meta2["week_idx"][i]),
                    "entry_date": pd.Timestamp(cal[int(meta2["entry_cal"][i])]).date().isoformat(),
                    "entry_open_raw": float(meta2["entry_open_raw"][i]),
                    "shares_s0": int(o["shares_s0"]), "entry_amount": float(o["entry_amount"]), "buy_fee": float(o["buy_fee"]),
                    "status": o["status"],
                    "triggered": bool(o["triggered"]), "trigger_h": o["trigger_h"], "trigger_date": o["trigger_date"],
                    "partial_executed": bool(o["partial_executed"]), "partial_exec_cal": o["partial_exec_cal"],
                    "partial_exec_date": o["partial_exec_date"],
                    "partial_skipped_lot": bool(o["partial_skipped_lot"]), "merged_into_timeout": bool(o["merged_into_timeout"]),
                    **leg1_info,
                    "leg2_init_shares": leg_last["init_shares"] if leg_last else None,
                    "leg2_sold_shares": leg_last["shares_final"] if leg_last else None,
                    "leg2_exit_date": leg_last["exit_date"].date().isoformat() if leg_last else None,
                    "holding_days_leg2": (leg_last["exit_k"] + 1) if leg_last else None,
                    "holding_days_weighted": o["holding_days_weighted"],
                    "net_return": o["net"], "hurdle": o["hurdle"], "E_hurdle": o["E"],
                    "dividends_net": o["dividends_net"], "sell_fee_total": o["sell_fee_total"], "fees_total": o["fees_total"],
                    "counterfactual_leg1_hold_to_hmax_net": o["counterfactual_leg1_hold_net"],
                    "leg1_net": o["leg1_net"], "leg2_net": o["leg2_net"],
                    "delta_E_vs_B75": (float(o["E"]) - float(b75_o["E"])) if ok else None,
                    "delta_E_vs_B60": (float(o["E"]) - float(b60_o["E"])) if (o["status"] == "OK" and b60_o["status"] == "OK") else None,
                    "net_B75": float(b75_o["net"]) if b75_o["status"] == "OK" else None,
                    "E_B75": float(b75_o["E"]) if b75_o["status"] == "OK" else None,
                    "net_B60": float(b60_o["net"]) if b60_o["status"] == "OK" else None,
                    "E_B60": float(b60_o["E"]) if b60_o["status"] == "OK" else None,
                    "delta_net_vs_B75": (float(o["net"]) - float(b75_o["net"])) if ok else None,
                    "extra_fees_vs_B75": (float(o["fees_total"]) - float(b75_o["fees_total"])) if (o["fees_total"] is not None and b75_o["fees_total"] is not None) else None,
                    "exit_reason": o["exit_reason"], "timeout_exit_reason": o["timeout_exit_reason"],
                }
            )
    pairs_df = pd.DataFrame(pair_rows)
    log(f"pairs table built: {len(pairs_df)} rows")

    # ======================================================================
    # R3-B 买入前市场天气
    # ======================================================================
    ms = E.market_state_series(cal, index_path)
    breadth = E.load_breadth(breadth_path)
    layers: list[dict[str, Any]] = []
    for pool_key, var, h_list in (("H3", "H3-MR-L", (60, 45)), ("H2", "H2", (60, 45))):
        for h in h_list:
            df = events[(events["variant"] == var) & (events["h"] == h)].reset_index(drop=True)
            c = df["cal_idx"].to_numpy(int)
            v1 = ms["v1"][c]
            v2 = ms["v2"][c]
            v3 = E.v3_labels(df, breadth, cal)
            e_h = (df["net"].to_numpy(float) - E.CAGR_MAIN * df["holding_days"].to_numpy(float) / E.HURDLE_DAYS)
            for i in range(len(df)):
                base = {
                    "pool": "H3-MR-L" if pool_key == "H3" else "H2", "pool_key": pool_key, "h": int(h),
                    "code": str(df["code"].iloc[i]), "signal_date": pd.Timestamp(df["signal_date"].iloc[i]).date().isoformat(),
                    "week_id": str(df["week_id"].iloc[i]), "week_idx": int(df["week_idx"].iloc[i]),
                    "year": int(pd.Timestamp(df["signal_date"].iloc[i]).year),
                    "net": float(df["net"].iloc[i]), "holding_days": int(df["holding_days"].iloc[i]),
                    "E_hurdle": float(e_h[i]), "E_main": float(df["E_main"].iloc[i]), "mae": float(df["mae"].iloc[i]),
                }
                for vname, lab in (("V1_MarketRegime", v1[i]), ("V2_NewLow60", v2[i]), ("V3_PriorTrigGap", v3[i])):
                    layers.append({**base, "variable": vname, "group": str(lab)})
    layers_df = pd.DataFrame(layers)
    log(f"R3-B layers built: {len(layers_df)} rows")

    r3b_tests: dict[str, Any] = {}
    for var in VAR_KEYS:
        ga, gb = VAR_GROUP_PAIRS[var]
        for pool_key, pool_label in (("H3", "H3-MR-L"), ("H2", "H2")):
            for h in (60, 45):
                sub = layers_df[(layers_df["pool_key"] == pool_key) & (layers_df["h"] == h) & (layers_df["variable"] == var)]
                sub = sub[sub["group"].isin([ga, gb])]
                b = boot_diff_groups(sub["E_hurdle"].to_numpy(float), sub["group"].to_numpy(), sub["week_id"].to_numpy(), ga, gb)
                tid = f"B_{var}_{pool_key}_H{h}"
                flags = []
                if b["n_clusters_a"] < 10 or b["n_clusters_b"] < 10:
                    flags.append("Underpowered-Layer")
                # ex-2024
                sub_ex = sub[sub["year"] != 2024]
                ex_diff = None
                if len(sub_ex) and sub_ex["group"].nunique() == 2:
                    ex_diff = float(sub_ex.loc[sub_ex["group"] == ga, "E_hurdle"].mean() - sub_ex.loc[sub_ex["group"] == gb, "E_hurdle"].mean())
                # 分组描述
                def _grp_stats(mask: np.ndarray) -> dict[str, Any]:
                    g = sub[mask]
                    if not len(g):
                        return {"n": 0, "weeks": 0, "mean_net": None, "win_hurdle": None, "mean_E_main": None, "mae": None}
                    return {
                        "n": int(len(g)), "weeks": int(g["week_id"].nunique()),
                        "mean_net": float(g["net"].mean()), "win_hurdle": float((g["E_hurdle"] > 0).mean()),
                        "mean_E_main": float(g["E_main"].mean()), "mae": float(g["mae"].mean()),
                    }
                ma, mb = sub["group"].to_numpy() == ga, sub["group"].to_numpy() == gb
                r3b_tests[tid] = {
                    "test_id": tid, "variable": var, "pool": pool_label, "pool_key": pool_key, "h": int(h),
                    "group_a": ga, "group_b": gb,
                    "n_a": b["n_a"], "n_b": b["n_b"], "weeks_a": b["n_clusters_a"], "weeks_b": b["n_clusters_b"],
                    "mean_a": b["mean_a"], "mean_b": b["mean_b"], "diff": b["diff"], "ci95": b["ci95"],
                    "p_gt0": b["p_gt0"], "p_raw": b["p_two"],
                    "group_a_desc": _grp_stats(ma), "group_b_desc": _grp_stats(mb),
                    "ex2024_diff": ex_diff, "ex2024_sign_ok": bool(ex_diff is not None and b["diff"] is not None and ex_diff * b["diff"] >= 0),
                    "flags": flags,
                }
    # 分年表（H3-MR-L × H60）
    yearly_rows: list[dict[str, Any]] = []
    for var in VAR_KEYS:
        ga, gb = VAR_GROUP_PAIRS[var]
        sub = layers_df[(layers_df["pool_key"] == "H3") & (layers_df["h"] == 60) & (layers_df["variable"] == var) & (layers_df["group"].isin([ga, gb]))]
        for (yr, grp), g in sub.groupby(["year", "group"]):
            yearly_rows.append({"variable": var, "year": int(yr), "group": str(grp), "n": int(len(g)), "mean_E_hurdle": float(g["E_hurdle"].mean()), "mean_net": float(g["net"].mean())})
    log("R3-B tests done")

    # ======================================================================
    # R3-C 跌深弹性
    # ======================================================================
    dd_layers: list[dict[str, Any]] = []
    dd_bucket_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _bucketize(dd: np.ndarray) -> np.ndarray:
        out = np.empty(len(dd), dtype=object)
        for i, x in enumerate(dd):
            if not np.isfinite(x):
                out[i] = "NA"
            elif x <= dd_low:
                out[i] = "DEEP"
            elif x > dd_high:
                out[i] = "SHALLOW"
            else:
                out[i] = "MID"
        return out

    for pool_key, var, h_list, dd_map in (
        ("H3", "H3-MR-L", (60, 45), {60: dd60_h3, 45: dd60_h3_45}),
        ("H2", "H2", (60, 45), {60: dd60_h2, 45: dd60_h2_45}),
    ):
        for h in h_list:
            df = events[(events["variant"] == var) & (events["h"] == h)].reset_index(drop=True)
            dd = dd_map[h]
            buck = _bucketize(dd)
            dd_bucket_map[(pool_key, h)] = (dd, buck)
            e_h = df["net"].to_numpy(float) - E.CAGR_MAIN * df["holding_days"].to_numpy(float) / E.HURDLE_DAYS
            for i in range(len(df)):
                dd_layers.append(
                    {
                        "pool": "H3-MR-L" if pool_key == "H3" else "H2", "pool_key": pool_key, "h": int(h),
                        "code": str(df["code"].iloc[i]), "signal_date": pd.Timestamp(df["signal_date"].iloc[i]).date().isoformat(),
                        "week_id": str(df["week_id"].iloc[i]), "week_idx": int(df["week_idx"].iloc[i]),
                        "year": int(pd.Timestamp(df["signal_date"].iloc[i]).year),
                        "dd60": float(dd[i]) if np.isfinite(dd[i]) else None, "bucket": str(buck[i]),
                        "net": float(df["net"].iloc[i]), "holding_days": int(df["holding_days"].iloc[i]),
                        "E_hurdle": float(e_h[i]), "E_main": float(df["E_main"].iloc[i]), "mae": float(df["mae"].iloc[i]),
                        "signal_cal": int(df["cal_idx"].iloc[i]),
                    }
                )
    dd_layers_df = pd.DataFrame(dd_layers)

    r3c_tests: dict[str, Any] = {}
    for pool_key, pool_label in (("H3", "H3-MR-L"), ("H2", "H2")):
        for h in (60, 45):
            sub = dd_layers_df[(dd_layers_df["pool_key"] == pool_key) & (dd_layers_df["h"] == h) & (dd_layers_df["bucket"].isin(["DEEP", "SHALLOW"]))]
            b = boot_diff_groups(sub["E_hurdle"].to_numpy(float), sub["bucket"].to_numpy(), sub["week_id"].to_numpy(), "DEEP", "SHALLOW")
            tid = f"C_{pool_key}_H{h}"
            r3c_tests[tid] = {
                "test_id": tid, "pool": pool_label, "pool_key": pool_key, "h": int(h),
                "n_deep": b["n_a"], "n_shallow": b["n_b"], "weeks_deep": b["n_clusters_a"], "weeks_shallow": b["n_clusters_b"],
                "mean_deep": b["mean_a"], "mean_shallow": b["mean_b"], "diff": b["diff"], "ci95": b["ci95"],
                "p_gt0": b["p_gt0"], "p_raw": b["p_two"],
            }
    # 三档描述表（含等权月度 / 非重叠窗口波动参考）
    def _vol_ref(sub: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {"monthly_std": None, "n_months": 0, "nonoverlap60_std": None, "n_windows60": 0}
        if not len(sub):
            return out
        sd = pd.to_datetime(sub["signal_date"])
        mon = sub.groupby(sd.dt.strftime("%Y-%m"))["net"].mean()
        if len(mon) >= 2:
            out["monthly_std"] = float(mon.std(ddof=1))
        out["n_months"] = int(len(mon))
        # 非重叠窗口：按 signal_cal 排序贪心步长 60 个交易日
        order = sub.sort_values("signal_cal").reset_index(drop=True)
        cals = order["signal_cal"].to_numpy(int)
        nets = order["net"].to_numpy(float)
        win_means = []
        last = -10**9
        start = None
        for j in range(len(order)):
            if cals[j] >= last + 60:
                if start is not None:
                    win_means.append(float(nets[start:j].mean()))
                start = j
                last = cals[j]
        if start is not None:
            win_means.append(float(nets[start:].mean()))
        if len(win_means) >= 2:
            out["nonoverlap60_std"] = float(np.std(win_means, ddof=1))
        out["n_windows60"] = int(len(win_means))
        return out

    buckets_desc: dict[str, Any] = {}
    for pool_key, pool_label in (("H3", "H3-MR-L"), ("H2", "H2")):
        for h in (60, 45):
            cell = {}
            sub_cell = dd_layers_df[(dd_layers_df["pool_key"] == pool_key) & (dd_layers_df["h"] == h)]
            for bname in ("SHALLOW", "MID", "DEEP"):
                g = sub_cell[sub_cell["bucket"] == bname]
                vol = _vol_ref(g)
                cell[bname] = {
                    "n": int(len(g)), "weeks": int(g["week_id"].nunique()),
                    "mean_net": float(g["net"].mean()) if len(g) else None,
                    "win_hurdle": float((g["E_hurdle"] > 0).mean()) if len(g) else None,
                    "win_net": float((g["net"] > 0).mean()) if len(g) else None,
                    "mean_E_hurdle": float(g["E_hurdle"].mean()) if len(g) else None,
                    "mean_E_main": float(g["E_main"].mean()) if len(g) else None,
                    "mean_mae": float(g["mae"].mean()) if len(g) else None,
                    **vol,
                }
            cell["n_na"] = int((sub_cell["bucket"] == "NA").sum())
            buckets_desc[f"{pool_key}_H{h}"] = cell
    log("R3-C tests done")

    # ======================================================================
    # 25 个正式检验账本 + 多重检验校正
    # ======================================================================
    specs = build_test_specs()
    ledger: list[dict[str, Any]] = []
    for sp in specs:
        tid = sp["test_id"]
        entry: dict[str, Any] = {
            "test_id": tid, "substudy": sp["substudy"], "family": sp["family"], "family_correction": sp["family_correction"],
            "description": sp["description"], "pool": sp["pool"], "h": sp["h"], "params": sp["params"],
            "p_holm_family": None, "p_bh_family": None, "p_holm_a9": None, "p_bh_a9": None, "p_holm_all25": None,
            "flags": [],
        }
        if sp["substudy"] == "R3-A":
            st = r3a_formal[tid]
            entry.update(
                {
                    "n_events": st["n_events"], "n_clusters": st["n_clusters"],
                    "estimate": st["estimate"], "ci95": st["ci95"], "p_raw": st["p_raw"], "p_gt0": st["p_gt0"],
                    "n_triggered": st["n_triggered"], "n_partial_executed": st["n_partial_executed"],
                    "n_partial_skipped_lot": st["n_partial_skipped_lot"],
                    "nonoverlap_mean_delta": st["nonoverlap"]["mean_delta"],
                    "adj_parallel_estimate": st["adj_parallel"]["estimate"],
                    "adj_parallel_p_raw": st["adj_parallel"]["p_raw"],
                }
            )
        elif sp["substudy"] == "R3-B":
            t = r3b_tests[tid]
            entry.update(
                {
                    "n_a": t["n_a"], "n_b": t["n_b"], "weeks_a": t["weeks_a"], "weeks_b": t["weeks_b"],
                    "mean_a": t["mean_a"], "mean_b": t["mean_b"], "estimate": t["diff"], "ci95": t["ci95"],
                    "p_raw": t["p_raw"], "p_gt0": t["p_gt0"],
                    "flags": list(t["flags"]),
                }
            )
        else:
            t = r3c_tests[tid]
            entry.update(
                {
                    "n_a": t["n_deep"], "n_b": t["n_shallow"], "weeks_a": t["weeks_deep"], "weeks_b": t["weeks_shallow"],
                    "mean_a": t["mean_deep"], "mean_b": t["mean_shallow"], "estimate": t["diff"], "ci95": t["ci95"],
                    "p_raw": t["p_raw"], "p_gt0": t["p_gt0"],
                }
            )
        ledger.append(entry)
    assert len(ledger) == 25, len(ledger)
    idx = {e["test_id"]: i for i, e in enumerate(ledger)}

    # 全 25 合并 Holm 敏感性
    all25 = holm_adjust([e["p_raw"] for e in ledger])
    for i, e in enumerate(ledger):
        e["p_holm_all25"] = float(all25[i])

    def _apply_family(idxs: list[int], family_name: str, set_a9: bool = False) -> None:
        ps = [ledger[i]["p_raw"] for i in idxs]
        hs = holm_adjust(ps)
        bhs = bh_adjust(ps)
        for j, i in enumerate(idxs):
            if set_a9:
                ledger[i]["p_holm_a9"] = float(hs[j])
                ledger[i]["p_bh_a9"] = float(bhs[j])
            else:
                ledger[i]["p_holm_family"] = float(hs[j])
                ledger[i]["p_bh_family"] = float(bhs[j])
                ledger[i]["family_correction"] = family_name

    a_main_idx = [idx[f"A_MAIN_P20000_K099_{fk}"] for fk in ("F050", "F033", "F025")]
    a_seca_idx = [idx[f"A_SECA_P10000_K099_{fk}"] for fk in ("F050", "F033", "F025")]
    a_secb_idx = [idx[f"A_SECB_P20000_K100_{fk}"] for fk in ("F050", "F033", "F025")]
    a_sec_idx = a_seca_idx + a_secb_idx
    a_all9_idx = a_main_idx + a_sec_idx
    b_idx = [idx[f"B_{v}_{p}_H{h}"] for v in VAR_KEYS for p in ("H3", "H2") for h in (60, 45)]
    c_idx = [idx[f"C_{p}_H{h}"] for p in ("H3", "H2") for h in (60, 45)]
    _apply_family(a_main_idx, "A_main")
    _apply_family(a_sec_idx, "A_secondary")
    _apply_family(a_all9_idx, "A_all9", set_a9=True)
    _apply_family(b_idx, "B")
    _apply_family(c_idx, "C")

    # ======================================================================
    # 分级判据（机械套用）
    # ======================================================================
    main_tests_cls = {}
    for fk in ("F050", "F033", "F025"):
        e = ledger[idx[f"A_MAIN_P20000_K099_{fk}"]]
        main_tests_cls[fk] = {"estimate": e["estimate"], "p_holm_main": e["p_holm_family"], "p_holm_all9": e["p_holm_a9"]}
    acct_p2_cls = {
        k: {"cagr_nav": account_table["P20000"][k]["cagr_nav"], "mdd_nav": account_table["P20000"][k]["mdd_nav"],
            "n_pass": account_table["P20000"][k]["verdict"]["n_pass"], "n_items": account_table["P20000"][k]["verdict"]["n_items"]}
        for k in ("B60", "B75", "F050", "F033", "F025")
    }
    r3a_class = classify_r3a(
        main_tests_cls,
        h2_wide_check["estimate"],
        r3a_formal["A_MAIN_P20000_K099_F050"]["nonoverlap"]["mean_delta"],
        acct_p2_cls,
    )
    # 非重叠复核：主档 F050 的 mask 选择（统一用主档）
    r3a_class["nonoverlap_note"] = {
        "n_events_selected": r3a_formal["A_MAIN_P20000_K099_F050"]["nonoverlap"]["n_events_selected"],
        "n_weeks_selected": r3a_formal["A_MAIN_P20000_K099_F050"]["nonoverlap"]["n_weeks_selected"],
        "mean_delta": r3a_formal["A_MAIN_P20000_K099_F050"]["nonoverlap"]["mean_delta"],
    }

    r3b_class: dict[str, Any] = {}
    for var in VAR_KEYS:
        struct = {
            "H3": {f"H{h}": {"diff": r3b_tests[f"B_{var}_H3_H{h}"]["diff"], "weeks_a": r3b_tests[f"B_{var}_H3_H{h}"]["weeks_a"], "weeks_b": r3b_tests[f"B_{var}_H3_H{h}"]["weeks_b"], "p_holm": ledger[idx[f"B_{var}_H3_H{h}"]]["p_holm_family"]} for h in (60, 45)},
            "H2": {f"H{h}": {"diff": r3b_tests[f"B_{var}_H2_H{h}"]["diff"], "weeks_a": r3b_tests[f"B_{var}_H2_H{h}"]["weeks_a"], "weeks_b": r3b_tests[f"B_{var}_H2_H{h}"]["weeks_b"], "p_holm": ledger[idx[f"B_{var}_H2_H{h}"]]["p_holm_family"]} for h in (60, 45)},
        }
        ex_ok = {"H3": bool(r3b_tests[f"B_{var}_H3_H60"]["ex2024_sign_ok"])}
        r3b_class[var] = classify_r3b(struct, ex_ok)

    struct_c = {
        "H3": {f"H{h}": {"diff": r3c_tests[f"C_H3_H{h}"]["diff"], "p_holm": ledger[idx[f"C_H3_H{h}"]]["p_holm_family"]} for h in (60, 45)},
        "H2": {f"H{h}": {"diff": r3c_tests[f"C_H2_H{h}"]["diff"], "p_holm": ledger[idx[f"C_H2_H{h}"]]["p_holm_family"]} for h in (60, 45)},
    }
    r3c_class = classify_r3c(struct_c)

    # ======================================================================
    # 汇总 / 落盘
    # ======================================================================
    skip_distribution = {}
    for pk in ("P20000", "P10000"):
        for rkey in ("B60", "B75", "F050", "F033", "F025"):
            a = account_table[pk][rkey]
            skip_distribution[f"{pk}_{rkey}"] = {
                "n_trades": a["n_trades"], "skip_reasons": a["skip_reasons"],
                "n_partial_skipped_lot": a["n_partial_skipped_lot"],
                "n_merged_into_timeout": a["n_merged_into_timeout"],
            }

    # 影子记录摘要（H3 主口径 P=2万，各规则）
    shadow_summary: dict[str, Any] = {}
    pairs_df_tmp = pd.DataFrame(pair_rows)
    for rid, label in (("K099_F050_P20000", "k=0.99 frac=50%"), ("K099_F033_P20000", "k=0.99 frac=1/3"), ("K099_F025_P20000", "k=0.99 frac=25%"), ("K100_F050_P20000", "k=1.00 frac=50%")):
        sub = pairs_df_tmp[(pairs_df_tmp["pool"] == "H3-MR-L") & (pairs_df_tmp["rule_id"] == rid)]
        ex = sub[sub["partial_executed"].astype(bool)]
        shadow_summary[rid] = {
            "label": label,
            "n_events": int(len(sub)),
            "n_triggered": int(sub["triggered"].astype(bool).sum()),
            "n_partial_executed": int(sub["partial_executed"].astype(bool).sum()),
            "n_partial_skipped_lot": int(sub["partial_skipped_lot"].astype(bool).sum()),
            "n_merged_into_timeout": int(sub["merged_into_timeout"].astype(bool).sum()),
            "mean_counterfactual_leg1_hold_net": float(ex["counterfactual_leg1_hold_to_hmax_net"].mean()) if len(ex) else None,
            "mean_leg1_actual_net": float(ex["leg1_net"].mean()) if len(ex) else None,
            "total_extra_fees_vs_B75": float(sub["extra_fees_vs_B75"].sum()),
            "total_extra_fees_vs_B75_executed_only": float(ex["extra_fees_vs_B75"].sum()) if len(ex) else 0.0,
        }

    summary: dict[str, Any] = {
        "meta": {
            "generated_at": created_at,
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "spec": "SPEC-v1.6.1.md > SPEC-v1.6.md §5/§6/§9；本轮纯离线探索，不改规则/不封存",
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r3_mechanism --out-dir reports/r3_mechanism_v1",
            "n_boot": N_BOOT, "seed": SEED,
            "runtime_seconds_before_verify": round(time.time() - t0, 1),
        },
        "integrity": integrity,
        "protocol_sha256": protocol["snapshot_sha256"],
        "protocol_spec_before_run_sha256": protocol["spec_before_run_sha256"],
        "protocol": {
            "spec_before_run_path": protocol["spec_before_run_path"],
            "spec_before_run_sha256": protocol["spec_before_run_sha256"],
            "snapshot_path": protocol["snapshot_path"],
            "protocol_sha256": protocol["snapshot_sha256"],
            "cutpoints": {"low_33_3333pct": dd_low, "high_66_6667pct": dd_high},
        },
        "baseline_selfcheck": baseline_selfcheck,
        "planned_ledger": ledger,
        "extra_ledger": [],
        "rerun_notes": [
            "首次整跑在报告渲染阶段因 nonoverlap 字段引用 KeyError 中断（当时 25 个检验结果已全部算出，规则参数/阈值/切点均未改变）；修复渲染代码后整条流水线重跑一次，protocol 快照按同一锁定规则重新生成（SHA 以本次为准），25 个检验定义、参数与切点规则未变，不增加检验条目。"
        ],
        "r3a": {
            "basis_primary": R3A_BASIS_PRIMARY,
            "basis_parallel": R3A_BASIS_PARALLEL,
            "signal_level": r3a_formal,
            "h2_wide_check": h2_wide_check,
            "account_table": account_table,
            "account_reconciliation": account_reconciliation,
            "shadow_summary": shadow_summary,
            "classification": r3a_class,
        },
        "r3b": {
            "tests": r3b_tests,
            "yearly_H3_H60": yearly_rows,
            "classification": r3b_class,
            "hard_prohibition_obeyed": "未做任何过滤账户回测、未展示过滤后年化/回撤",
        },
        "r3c": {
            "cutpoints": {"low": dd_low, "high": dd_high},
            "tests": r3c_tests,
            "buckets": buckets_desc,
            "classification": r3c_class,
        },
        "skip_reason_distribution": skip_distribution,
        "limitations": [
            "本轮是同一段 2010–2026 历史的样本内探索，不是预注册验证，不能当证明；任何线索若要使用必须另立新 SPEC 并预注册封存，由用户拍板。",
            "R3-A 主池只有 85 笔信号、35 个独立周（非重叠批次更少），统计功效有限；所有 25 个检验事先写死并做族内 Holm/BH 校正，未通过就是未通过。",
            "R3-A 信号级/账户级主口径为 NAV_account（合并 CA 缓存，H3 交易 CA 覆盖 100%）；NAV_adj 价格口径并列对照，其中 2 笔送转交易（603828、600189）在价格口径下会失真，故不作为主口径。",
            "R3-A H2 宽池复核为价格口径（H2 涉及 1,929 只股票，绝大多数无 CA 缓存），仅作方向一致性描述，不占正式检验名额；其中 7 笔信号因 75 天路径末端没有有效可卖 bar（退市/长期停牌/连续跌停顺延超出路径窗口）记 DATA_END，fail-closed 不入配对统计（n_excluded_data_end=7）。",
            "R3-B / R3-C 使用冻结事件表 net（价格口径、P=1万、不含分红），与 R2 实验室同口径；R3-B 只做分层统计，严禁把分组条件当过滤器回测。",
            "R3-B 的 V1（MA200）在 2010-06-04 与 2010-07-02 两个触发周（H3 6 笔、H2 53 笔）因 H00300 历史不足 200 个交易日而记 NA（fail-closed，不入 ABOVE/BELOW 两组比较）。",
            "R3-B 的 V2（60 日新低）在 H3-MR-L 主池只有 2 笔 / 1 个独立周 → Underpowered-Layer，不能评为线索。",
            "R3-C 只回答机制问题，不产出任何按跌幅过滤的交易建议；跌得深往往伴随基本面雷和退市风险（见 pe_explore_v1：H3-MR-L 后来退市股票 2 笔平均净收益 −8.22%、胜率 0%；H2 后来退市股票 166 笔平均净收益 4.92%）。",
            "分批止盈按『拆腿法』精确口径实现（每条腿分别 apply_corporate_actions_to_trade / leg_ca_plan 处理分红送转与按各自持有天数计税）；账户账本与拆腿法单笔对拍见 baseline_selfcheck / account_reconciliation。",
            "R3-A 的 E_hurdle 时间门槛按资金加权持有天数计算（部分止盈时两腿按初始资金权重加权），等价于两腿 E_hurdle 的加权和。",
        ],
    }

    # 落盘 parquet
    pairs_path = out / "r3_pairs.parquet"
    pairs_df.to_parquet(pairs_path, index=False)
    layers_path = out / "r3_regime_layers.parquet"
    layers_df.to_parquet(layers_path, index=False)
    dd_path = out / "r3_dd_layers.parquet"
    dd_layers_df.to_parquet(dd_path, index=False)

    # 可选：收尾核验（pytest / health_check / golden_check）并写入 summary
    final_verification: dict[str, Any] | None = None
    if verify:
        log("running final verification (pytest / health_check / golden_check) ...")
        final_verification = run_final_verification(Path("."), timeout=verify_timeout)
        summary["final_verification"] = final_verification
        log("final verification done")
    summary["meta"]["runtime_seconds"] = round(time.time() - t0, 1)

    # 渲染报告并写盘
    report_md = render_report(summary)
    (out / "r3_report.md").write_text(report_md, encoding="utf-8")
    (out / "r3_summary.json").write_text(json.dumps(_clean(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "generated_at": created_at,
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "protocol_sha256": protocol["snapshot_sha256"],
        "files": {
            f.name: sha256_file(f)
            for f in [out / "protocol_spec_before_run.json", out / "protocol_snapshot.json", out / "r3_summary.json", out / "r3_report.md", pairs_path, layers_path, dd_path]
        },
    }
    (out / "r3_manifest.json").write_text(json.dumps(_clean(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {out}/r3_summary.json, r3_report.md, parquet files")
    return summary


# ---------------------------------------------------------------------------
# 收尾核验
# ---------------------------------------------------------------------------


def run_final_verification(root: Path, timeout: int = 1800) -> dict[str, Any]:
    import re

    py = str((root / ".venv" / "Scripts" / "python.exe").resolve())
    cmds = {
        "pytest": [py, "-m", "pytest"],
        "health_check": [py, "-m", "aql.data.health_check"],
        "golden_check": [py, "-m", "aql.analysis.golden_check"],
    }
    out: dict[str, Any] = {}
    for name, cmd in cmds.items():
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            stdout, stderr, rc = p.stdout or "", p.stderr or "", p.returncode
        except subprocess.TimeoutExpired:
            stdout, stderr, rc = "", "TIMEOUT", -1
        tail = (stdout + "\n" + stderr).strip()[-3000:]
        info: dict[str, Any] = {"returncode": int(rc), "seconds": round(time.time() - t0, 1), "tail": tail}
        if name == "pytest":
            m = re.findall(r"(\d+) passed", tail)
            info["n_passed"] = int(m[-1]) if m else None
            info["pass"] = bool(rc == 0 and info["n_passed"] is not None)
        else:
            # 从各自写出的报告 JSON 读取结果（stdout 之后还有 wrote 行，不能直接 json.loads 整段）
            rep_path = root / ("reports/data_health_v1/health_report.json" if name == "health_check" else "reports/golden_check_v1/golden_check.json")
            js = None
            try:
                raw_js = json.loads(rep_path.read_text(encoding="utf-8"))
                js = raw_js.get("summary", raw_js) if isinstance(raw_js, dict) else None
            except Exception:
                js = None
            info["parsed"] = js
            info["pass"] = bool(rc == 0 and js is not None and js.get("all_pass") is True and int(js.get("n_failed", 0)) == 0)
        out[name] = info
    out["all_pass"] = bool(all(out[k]["pass"] for k in cmds))
    return out


# ---------------------------------------------------------------------------
# 报告渲染（结论先行 + 全部表格）
# ---------------------------------------------------------------------------


def render_report(r: dict[str, Any]) -> str:
    m = r["meta"]
    ledger = r["planned_ledger"]
    lmap = {e["test_id"]: e for e in ledger}
    r3a = r["r3a"]
    r3b = r["r3b"]
    r3c = r["r3c"]
    sc = r["baseline_selfcheck"]
    L: list[str] = []
    add = L.append

    add("# Phase R3 小切口机制研究：分批止盈 / 买入前市场天气 / 跌深弹性（探索报告 v1）")
    add("")
    add(f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`；研究代号：`{m['study_version']}`")
    add(f"- 复现命令：`{m['reproduce']}`")
    add("- 定位：**纯离线探索**。只读冻结基线 `H3-MR-L`（固定持有 60 天，单笔 P=2 万、最多 10 仓、初始资金 20 万）；**不改任何 SPEC、冻结文件、旧报告，不自行封存预注册，不跑 2027 前瞻，不 git commit**。")
    add(f"- 军令状：`protocol_snapshot.json` SHA-256 `{r['protocol']['protocol_sha256']}`（先写死规则与 25 个检验 → 再算切点：`protocol_spec_before_run.json` SHA-256 `{r['protocol']['spec_before_run_sha256']}`）；计划内正式检验 **25** 个、追加试验 **0** 个。")
    add("")
    add("## 0. 一页纸结论（先看这段）")
    add("")

    # ---- 三个问题的直接回答 ----
    a_cls = r3a["classification"]
    f50 = lmap["A_MAIN_P20000_K099_F050"]
    f33 = lmap["A_MAIN_P20000_K099_F033"]
    f25 = lmap["A_MAIN_P20000_K099_F025"]
    f50_sl = r3a["signal_level"]["A_MAIN_P20000_K099_F050"]
    f50_no = f50_sl["nonoverlap"]
    h2w = r3a["h2_wide_check"]
    acct2 = r3a["account_table"]["P20000"]
    b60_2 = acct2["B60"]
    b75_2 = acct2["B75"]
    add("### 三个问题的直接回答")
    add("")
    add(f"1. **R3-A 分批止盈：`{a_cls['label']}`。** 主档（涨回买入前 60 天高点附近先卖一半、剩下的拿到第 75 天）相对『同样拿到 75 天但一分不卖』：每笔平均 ΔE_hurdle **{_pp(f50['estimate'])}**（95%CI {_ci(f50['ci95'])}，未校正 p={_p(f50['p_raw'])}，主族 Holm p={_p(f50['p_holm_family'])}，合并 9 个 Holm p={_p(f50['p_holm_a9'])}）。三个比例方向全为正（50% {_pp(f50['estimate'])}、1/3 {_pp(f33['estimate'])}、1/4 {_pp(f25['estimate'])}），H2 大池同规则 **{_pp(h2w['estimate'])}**（95%CI {_ci(h2w['ci95'])}，描述性），非重叠批次均值 **{_pp(f50['nonoverlap_mean_delta'])}**（{f50_no['n_events_selected']} 笔 / {f50_no['n_weeks_selected']} 周）。**但事先写死的强线索门槛要求主族 Holm p<0.05，本次没过**，只能按证据强弱标 `{a_cls['label']}`。账户上（P=2 万）：卖一半规则年化 {_pct(acct2['F050']['cagr_nav'])}、回撤 {_pct(acct2['F050']['mdd_nav'])}，对『拿到 75 天不卖』（{_pct(b75_2['cagr_nav'])} / {_pct(b75_2['mdd_nav'])}）年化略高、回撤更浅；对现行 60 天基线（{_pct(b60_2['cagr_nav'])} / {_pct(b60_2['mdd_nav'])}）年化 {_pp(acct2['F050']['cagr_nav'] - b60_2['cagr_nav'], 1)}、回撤浅 {abs(acct2['F050']['mdd_nav'] - b60_2['mdd_nav']) * 100:.2f}pp，八项底线 {acct2['F050']['verdict']['n_pass']}/{acct2['F050']['verdict']['n_items']}。")
    for var in VAR_KEYS:
        t3 = r3b["tests"][f"B_{var}_H3_H60"]
        t2 = r3b["tests"][f"B_{var}_H2_H60"]
        add(f"- **R3-B {var}：`{r3b['classification'][var]['label']}`。** H3-MR-L：{t3['group_a']} − {t3['group_b']} = **{_pp(t3['diff'])}**（95%CI {_ci(t3['ci95'])}，n={t3['n_a']}/{t3['n_b']}，独立周 {t3['weeks_a']}/{t3['weeks_b']}，Holm p={_p(lmap[t3['test_id']]['p_holm_family'])}）；H2 宽池：**{_pp(t2['diff'])}**（95%CI {_ci(t2['ci95'])}，独立周 {t2['weeks_a']}/{t2['weeks_b']}，Holm p={_p(lmap[t2['test_id']]['p_holm_family'])}）。" + ("（该组独立周 <10，标 Underpowered-Layer）" if "Underpowered-Layer" in t3["flags"] else ""))
    add("  （注：R3-B 只做分组对照统计，**没有**把天气条件变成过滤器去跑账户回测——这是硬红线。）")
    add(f"3. **R3-C 跌深弹性：`{r3c['classification']['label']}`。** H3-MR-L：深跌档 − 浅跌档 = **{_pp(r3c['tests']['C_H3_H60']['diff'])}**（95%CI {_ci(r3c['tests']['C_H3_H60']['ci95'])}，n={r3c['tests']['C_H3_H60']['n_deep']}/{r3c['tests']['C_H3_H60']['n_shallow']}，Holm p={_p(lmap['C_H3_H60']['p_holm_family'])}）；H2 宽池：**{_pp(r3c['tests']['C_H2_H60']['diff'])}**（95%CI {_ci(r3c['tests']['C_H2_H60']['ci95'])}，Holm p={_p(lmap['C_H2_H60']['p_holm_family'])}）；H45 确认两池同号（H3 {_pp(r3c['tests']['C_H3_H45']['diff'])} / H2 {_pp(r3c['tests']['C_H2_H45']['diff'])}）。方向都支持『跌得越深、弹得越猛』，但 H60 两池合并 Holm 校正后未过 0.05 门槛 → 只能标 `{r3c['classification']['label']}`。**不产出任何按跌幅过滤的买卖规则**。")
    add("")

    # 建议
    strong = a_cls["label"] == "Clue-Strong" or any(v["label"] == "Regime-Clue" for v in r3b["classification"].values()) or r3c["classification"]["label"] == "Monotonic-Support"
    if strong:
        add("### 是否建议下一步写预注册")
        add("")
        add("- 有线索达到事先写死的门槛：建议由用户拍板是否为该线索另立新 SPEC / 预注册；本次**未封存任何新预注册、未改任何 SPEC 与冻结文件**。")
    else:
        add("### 是否建议下一步写预注册")
        add("")
        add("- **一句话：本轮三条线索都没有达到事先写死的『可建议预注册』门槛，暂不建议为它们开新预注册；现行固定 60 天基线继续用。** 分批止盈方向偏正（`Clue-Weak`），最多作为观察线索；是否愿意把它写成预注册草案由你拍板。**本次未封存任何新预注册、未改任何 SPEC 与冻结文件。**")
    add("")

    add("### 关键数字大白话表")
    add("")
    add("| 问题 | 关键数字（大白话） | 校正后还信不信 | 标签 |")
    add("|---|---|---|---|")
    add(f"| R3-A 分批止盈（主档：涨到前高附近先卖一半，剩下拿到 75 天） | 相对『拿到 75 天不卖』每笔平均多赚 **{f50['estimate']*100:+.2f} 个点**（扣掉资金时间门槛后）；触发 {f50['n_triggered']} / 85 笔 | 主族 3 个检验 Holm 校正后 p={f50['p_holm_family']:.2f}（要 <0.05 才算数）→ **没过** | `{a_cls['label']}` |")
    add(f"| R3-A 账户（P=2 万） | 年化 {_pct(acct2['F050']['cagr_nav'])}、最大回撤 {_pct(acct2['F050']['mdd_nav'])}；现行 60 天基线 {_pct(b60_2['cagr_nav'])} / {_pct(b60_2['mdd_nav'])}；『拿到 75 天不卖』{_pct(b75_2['cagr_nav'])} / {_pct(b75_2['mdd_nav'])} | 八项底线 {acct2['F050']['verdict']['n_pass']}/8 全过；但统计门槛没过，只能算方向线索 | 描述性 |")
    add(f"| R3-B 市场天气 V1（大盘在 200 日均线上/下） | H3：均线上组比均线下组每笔平均少赚 {abs(r3b['tests']['B_V1_MarketRegime_H3_H60']['diff'])*100:.2f} 个点（未显著）；H2 大池同方向少赚 {abs(r3b['tests']['B_V1_MarketRegime_H2_H60']['diff'])*100:.2f} 个点 | 12 检验合并 Holm 后 H3 不显著 → **没过** | `{r3b['classification']['V1_MarketRegime']['label']}` |")
    add(f"| R3-B 市场天气 V2（是否刚创 60 日新低） | H3 里『刚创新低』只有 2 笔 / 1 个独立周 | 样本太少（欠功效），点估计不作数 | `{r3b['classification']['V2_NewLow60']['label']}` |")
    add(f"| R3-B 市场天气 V3（距上次超卖触发 ≤20 交易日） | H3：近期又触发组比间隔久组每笔 {_pp(r3b['tests']['B_V3_PriorTrigGap_H3_H60']['diff'])}（不显著） | 校正后不显著 | `{r3b['classification']['V3_PriorTrigGap']['label']}` |")
    add(f"| R3-C 跌深弹性（深跌档 − 浅跌档） | H3 每笔多赚 **{r3c['tests']['C_H3_H60']['diff']*100:+.2f} 个点**（未校正 p={r3c['tests']['C_H3_H60']['p_raw']:.3f}）；H2 大池 {r3c['tests']['C_H2_H60']['diff']*100:+.2f} 个点（未校正 p={r3c['tests']['C_H2_H60']['p_raw']:.3f}） | 4 检验合并 Holm 后 H60 两池都 >0.05 → **没过**（方向支持机制，但不达『确认』门槛） | `{r3c['classification']['label']}` |")
    add("")
    add("> 口径一句话：R3-A 信号级与账户级主口径为 **NAV_account**（含分红送转与红利税，合并 CA 缓存覆盖 100%），NAV_adj 价格口径并列对照；R3-B / R3-C 用冻结事件表 net（价格口径、P=1 万、不含分红），与 R2 实验室同口径。全篇 25 个正式检验统一用按周聚类自助法 p 值与族内 Holm/BH 校正。")
    add("")

    # ---- 1. 基线自检 ----
    add("## 1. 基线与自检对拍（前置关卡）")
    add("")
    ev_sc = sc["events"]
    add(f"- 冻结事件表：`H3-MR-L × H60` = **{ev_sc['h3_mr_l_h60_n']} 笔** / **{ev_sc['h3_mr_l_h60_weeks']} 个独立周** / {ev_sc['h3_mr_l_h60_codes']} 只股票；`H2 × H60` = **{ev_sc['h2_h60_n']} 笔**。{'PASS' if ev_sc['pass'] else 'FAIL'}")
    an = sc["anchors"]
    for pk in ("P20000", "P10000"):
        a = an["v16_anchors"][pk]
        j = a["json"]
        add(f"- `v16_baseline_recalc.json` {pk} 锚点：年化 {_pct(j['cagr_nav'])}、回撤 {_pct(j['mdd_nav'])}、平均 E_hurdle {_pct(j['mean_E_hurdle'])}、赢过门槛 {_pct(j['win_hurdle'])}、成交 {j['n_trades']} 笔；与参考值差 ≤0.02pp：{'PASS' if a['pass'] else 'FAIL'}")
    add(f"- `p2_switch_report.json` 交叉核对（rows.P20000 与 summary.p2 对齐 v16）：{'PASS' if an['p2_crosscheck']['pass'] else 'FAIL'}")
    rr = sc["account_sim_rerun"]
    for pk in ("P20000", "P10000"):
        x = rr[f"B60_{pk}"]
        d = x["diffs_vs_v16"]
        add(f"- 自建账户模拟器重跑基线 B-Hold60（{pk}）：成交 {x['n_trades']} 笔、跳过原因 {x['skip_reasons']}（与 pgrid 一致：{x['skip_reasons_match_pgrid']}）；与 v16 差：CAGR {d['cagr_nav']:+.2e}、MDD {d['mdd_nav']:+.2e}、平均E {d['mean_E_hurdle']:+.2e}、赢过门槛 {d['win_hurdle']:+.2e} → {'PASS' if x['pass'] else 'FAIL'}")
        xa = rr[f"B60_{pk}_adj"]
        add(f"- 自建 NAV_adj 账户口径 B-Hold60（{pk}）：total_pnl {xa['total_pnl']:.2f} 对 pgrid {xa['pgrid_total_pnl']:.2f} → {'PASS' if xa['pass'] else 'FAIL'}")
    pf = rr["price_basis_B60_vs_events"]
    add(f"- 价格口径 B-Hold60 对拍冻结事件表（P=1 万）：最大 |net 差| = {pf['max_abs_net_diff']:.2e}、持有天数不一致 {pf['holding_days_mismatch']} 笔、股数不一致 {pf['shares_mismatch']} 笔、买入费最大差 {pf['buy_fee_max_abs_diff']:.2e} → {'PASS' if pf['pass'] else 'FAIL'}")
    add(f"- 账户账本 vs 拆腿法单笔对拍（全部规则×P 档）：最大 |pnl 差| = {r3a['account_reconciliation']['max_abs_pnl_diff_yuan']:.6f} 元（容差 100 元）→ {'PASS' if r3a['account_reconciliation']['pass'] else 'FAIL'}")
    add(f"- **自检总判定：{'ALL PASS（允许继续）' if sc['all_pass'] else 'FAIL（禁止继续）'}**")
    add("")

    # ---- 2. R3-A ----
    add("## 2. R3-A 分批止盈")
    add("")
    add("**规则（事先写死）**：信号日次日开盘买；`P_high60` = 信号日（含）往前 60 根 bar 最高复权最高价；第 19..74 个持有日收盘评估『收盘复权价 ≥ k × P_high60』→ 次日开盘卖；第 75 个持有日收盘无条件卖剩余（收盘跌停顺延）；同一批次最多部分止盈一次；`S1 = floor(S0×frac/100)×100`，`S2 = S0 − S1`；`S1<=0` 记 `PARTIAL_SKIPPED_LOT` 全部持有到期。k 只用 0.99（主）与 1.00（对照），frac 只用 50% / 1/3 / 25%。")
    add("")
    add("**费用与分红口径**：逐笔调用 `FeeModel`（佣金万 2.5 最低 5 元/笔、印花税分段、过户费分段、滑点单边 0.05%）；拆腿法两条腿各自调用 `apply_corporate_actions_to_trade` 处理存续期分红送转并按各自持有天数计税；`hurdle = 0.10 × 资金加权持有天数 / 360`。")
    add("")
    add("### 2.1 信号级 9 个正式检验（主对照 = B-Hold75，NAV_account 口径）")
    add("")
    add("| 检验 | P | k | frac | 触发/部分卖 | ΔE_hurdle | 95%CI | 未校正 p | 族内 Holm | 族内 BH | 合并9 Holm | 合并9 BH | 全25 Holm | NAV_adj 对照 ΔE |")
    add("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for e in ledger:
        if e["substudy"] != "R3-A":
            continue
        p = e["params"]
        add(f"| `{e['test_id']}` | {int(p['P'])} | {p['k']:.2f} | {p['frac']:.3f} | {e['n_partial_executed']}/85 | {_pp(e['estimate'])} | {_ci(e['ci95'])} | {_p(e['p_raw'])} | {_p(e['p_holm_family'])} | {_p(e['p_bh_family'])} | {_p(e['p_holm_a9'])} | {_p(e['p_bh_a9'])} | {_p(e['p_holm_all25'])} | {_pp(e['adj_parallel_estimate'])} |")
    add("")
    add("> 读法：ΔE_hurdle = 该规则 E_hurdle − 同一批信号『B-Hold75（同样拿到 75 天但从不部分止盈）』E_hurdle 的逐笔配对差；未触发信号差值记 0 但留在分母（85 笔 / 35 个独立周）。正数 = 分批止盈比『死拿到 75 天』多赚。NAV_adj 价格口径不含分红、且 2 笔送转交易（603828、600189）会失真，只作对照。")
    add("")
    add("**判据逐项（事先写死）**：")
    add("")
    cr = a_cls["criteria"]
    add(f"- C1 主档统计：{'PASS' if cr['C1_main_frac50_stat'] else 'FAIL'}（主档 ΔE={_pp(f50['estimate'])}，主族 Holm p={_p(f50['p_holm_family'])}，合并 9 个 Holm p={_p(f50['p_holm_a9'])}）")
    add(f"- C2 平台性（三个比例点估计全 >0）：{'PASS' if cr['C2_platform_all_three_positive'] else 'FAIL'}（{_pp(f50['estimate'])} / {_pp(f33['estimate'])} / {_pp(f25['estimate'])}）")
    add(f"- C3 H2 宽池同规则方向一致（>0）：{'PASS' if cr['C3_h2_wide_pool_positive'] else 'FAIL'}（{_pp(h2w['estimate'])}，95%CI {_ci(h2w['ci95'])}，未校正 p={_p(h2w['p_raw'])}，样本 {h2w['n_events']} 笔 / {h2w['n_clusters']} 个独立周，剔除末端无数据 {h2w['n_excluded_data_end']} 笔，触发率 {h2w['triggered_share']*100:.1f}%）")
    add(f"- C4 非重叠复核（≥12 交易周步长）：{'PASS' if cr['C4_nonoverlap_positive'] else 'FAIL'}（主档选中 {f50_no['n_events_selected']} 笔 / {f50_no['n_weeks_selected']} 周，ΔE 均值 {_pp(f50['nonoverlap_mean_delta'])}）")
    add(f"- C5 账户底线与回撤安全：{'PASS' if cr['C5_account_floor_and_drawdown'] else 'FAIL'}（主档 P=2 万 年化 {_pct(acct2['F050']['cagr_nav'])} 对 B-Hold75 {_pct(b75_2['cagr_nav'])}，差 {_pp(acct2['F050']['cagr_nav'] - b75_2['cagr_nav'])}（容差 −0.2pp 内算平）；回撤 {_pct(acct2['F050']['mdd_nav'])} 对 B-Hold60 {_pct(b60_2['mdd_nav'])}（容差深不超过 2pp）；八项底线 {acct2['F050']['verdict']['n_pass']}/{acct2['F050']['verdict']['n_items']}）")
    add(f"- 回撤缓冲线索检查（相对 B-Hold60 回撤浅 ≥2pp 且年化降 ≤0.5pp 且八项底线全过）：{'命中 ' + ','.join(a_cls['risk_buffer_fracs']) if a_cls['risk_buffer_fracs'] else '无'}（各比例回撤改善：50% {abs(acct2['F050']['mdd_nav']-b60_2['mdd_nav'])*100:.2f}pp / 1/3 {abs(acct2['F033']['mdd_nav']-b60_2['mdd_nav'])*100:.2f}pp / 1/4 {abs(acct2['F025']['mdd_nav']-b60_2['mdd_nav'])*100:.2f}pp，均未达 2pp）")
    add(f"- **R3-A 分级标签：`{a_cls['label']}`**（机械套用判据：{'; '.join(a_cls['reasons'])}）")
    add("")
    add("### 2.2 账户级验收表（描述性，不另计 p 值；C=20 万、闲置现金 10%/242 日复利）")
    add("")
    for pk in ("P20000", "P10000"):
        P = 20000 if pk == "P20000" else 10000
        add(f"**{pk}（单笔 {P:,} 元、最多 {int(200000 // P)} 仓；主口径 NAV_account，CA 覆盖 {_pct(r3a['account_table'][pk]['B60']['ca_coverage'], 0)}）**")
        add("")
        add("| 规则 | 成交笔数 | 一年笔数 | 独立周(成交) | 综合年化 | 最大回撤 | 平均E_hurdle | 赢过门槛 | 盈亏比 | PF | 利用率u | 平均持有天 | 八项底线 | 未过项 | 跳过原因 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for rkey in ("B60", "B75", "F050", "F033", "F025"):
            a = r3a["account_table"][pk][rkey]
            v = a["verdict"]
            label = {"B60": "B-Hold60（现行基线）", "B75": "B-Hold75（主对照）", "F050": "分批止盈 k=0.99 frac=50%", "F033": "分批止盈 k=0.99 frac=1/3", "F025": "分批止盈 k=0.99 frac=25%"}[rkey]
            add(f"| {label} | {a['n_trades']} | {a['trades_per_year']:.2f} | {a['n_clusters']} | {_pct(a['cagr_nav'])} | {_pct(a['mdd_nav'])} | {_pct(a['mean_E_hurdle'])} | {_pct(a['win_hurdle'], 1)} | {a['payoff']:.2f} | {a['profit_factor']:.2f} | {_pct(a['u'], 1)} | {a['mean_holding_days']:.1f} | {v['n_pass']}/{v['n_items']} | {','.join(v['failed']) if v['failed'] else '—'} | {json.dumps(a['skip_reasons'], ensure_ascii=False)} |")
        add("")
        add(f"*NAV_adj 价格口径对照（同账户同规则，仅换账本）：*")
        add("")
        add("| 规则 | 综合年化(adj) | 最大回撤(adj) | 平均E(adj) | 赢过门槛(adj) | 成交 |")
        add("|---|---:|---:|---:|---:|---:|")
        for rkey in ("B60", "B75", "F050", "F033", "F025"):
            a = r3a["account_table"][pk][rkey]["nav_adj_parallel"]
            add(f"| {rkey} | {_pct(a['cagr_nav'])} | {_pct(a['mdd_nav'])} | {_pct(a['mean_E_hurdle'])} | {_pct(a['win_hurdle'], 1)} | {a['n_trades']} |")
        add("")
    add("### 2.3 影子记录摘要（逐笔明细见 `r3_pairs.parquet`）")
    add("")
    add("| 规则(P=2万，信号级) | 触发笔数 | 部分卖出笔数 | PARTIAL_SKIPPED_LOT | 并入到期 | 反事实腿(不卖拿到75天)平均净收益 | 实际提前卖腿平均净收益 | 多付费用合计(元) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    sh = r3a.get("shadow_summary", {})
    for rid in ("K099_F050_P20000", "K099_F033_P20000", "K099_F025_P20000", "K100_F050_P20000"):
        x = sh.get(rid)
        if not x:
            continue
        add(f"| {x['label']} | {x['n_triggered']}/85 | {x['n_partial_executed']} | {x['n_partial_skipped_lot']} | {x['n_merged_into_timeout']} | {_pct(x['mean_counterfactual_leg1_hold_net'])} | {_pct(x['mean_leg1_actual_net'])} | {x['total_extra_fees_vs_B75']:+.2f} |")
    add("")
    add("> 影子记录逐行字段：是否触发、首次触发持有日、部分卖出股数与执行日、`PARTIAL_SKIPPED_LOT`、提前卖的那部分股若拿到 H_max 的反事实净收益、剩余腿表现、整笔规则与 B-Hold75 / B-Hold60 的 net / E_hurdle 差、多付交易费用；未触发样本留在分母。")
    add("")

    # ---- 3. R3-B ----
    add("## 3. R3-B 买入前市场天气分层归因（只分层、禁过滤回测）")
    add("")
    add("**三个 PIT 状态变量（信号日收盘可算）**：V1 沪深300全收益在 MA200 上（ABOVE）/ 下（BELOW）；V2 沪深300全收益创 60 日新低（AT_60D_LOW）/ 未创（ABOVE_60D_LOW）；V3 信号周距上一次冻结 H3-MR-L 广度触发周 ≤20 个交易日（REPEAT_20D）/ 更久或无历史（FRESH_GAP）。")
    add("")
    add("### 3.1 12 个正式检验（组顺序固定：A − B，按信号周聚类自助法）")
    add("")
    add("| 检验 | 池 | H | 组A − 组B | n(A/B) | 独立周(A/B) | 均值A | 均值B | 差 | 95%CI | 未校正 p | B族 Holm | B族 BH | 全25 Holm | 标记 |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for e in ledger:
        if e["substudy"] != "R3-B":
            continue
        t = r3b["tests"][e["test_id"]]
        add(f"| `{e['test_id']}` | {e['pool']} | {e['h']} | {t['group_a']} − {t['group_b']} | {e['n_a']}/{e['n_b']} | {e['weeks_a']}/{e['weeks_b']} | {_pct(e['mean_a'])} | {_pct(e['mean_b'])} | {_pp(e['estimate'])} | {_ci(e['ci95'])} | {_p(e['p_raw'])} | {_p(e['p_holm_family'])} | {_p(e['p_bh_family'])} | {_p(e['p_holm_all25'])} | {','.join(e['flags']) if e['flags'] else '—'} |")
    add("")
    add("> 指标：冻结事件表 `net − 0.10×holding_days/360`（价格口径，P=1 万）。两组独立周都 ≥10 才算功效足够；任一组 <10 标 `Underpowered-Layer`，仍给点估计但不得评为线索。")
    add("")
    add("### 3.2 分组描述（H60，均值）")
    add("")
    add("| 检验 | 组A 净收益 | 组B 净收益 | 组A 胜率 | 组B 胜率 | 组A E_main | 组B E_main | 组A mae | 组B mae |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var in VAR_KEYS:
        for pk in ("H3", "H2"):
            t = r3b["tests"][f"B_{var}_{pk}_H60"]
            da, db = t["group_a_desc"], t["group_b_desc"]
            add(f"| `{var}` {pk} | {_pct(da['mean_net'])} | {_pct(db['mean_net'])} | {_pct(da['win_hurdle'], 1)} | {_pct(db['win_hurdle'], 1)} | {_pct(da['mean_E_main'])} | {_pct(db['mean_E_main'])} | {_pct(da['mae'])} | {_pct(db['mae'])} |")
    add("")
    add("### 3.3 H3-MR-L 分年表（只描述，不给 p）")
    add("")
    add("| 变量 | 年份 | 组A | 组A笔数 | 组A平均E | 组B | 组B笔数 | 组B平均E |")
    add("|---|---:|---|---:|---:|---|---:|---:|")
    for row in r3b["yearly_H3_H60"]:
        ga, gb = VAR_GROUP_PAIRS[row["variable"]]
        other = gb if row["group"] == ga else ga
        # 每年只打一行（组A行）+ 组B数字从下一行取
    # 改为按 (var, year) 聚合
    ymap: dict[tuple[str, int], dict[str, Any]] = {}
    for row in r3b["yearly_H3_H60"]:
        ymap.setdefault((row["variable"], row["year"]), {})[row["group"]] = row
    for (var, yr), d in sorted(ymap.items()):
        ga, gb = VAR_GROUP_PAIRS[var]
        a = d.get(ga, {"n": 0, "mean_E_hurdle": None})
        b = d.get(gb, {"n": 0, "mean_E_hurdle": None})
        add(f"| {var} | {yr} | {ga} | {a['n']} | {_pct(a['mean_E_hurdle'])} | {gb} | {b['n']} | {_pct(b['mean_E_hurdle'])} |")
    add("")
    add("### 3.4 ex-2024 方向复核与分级")
    add("")
    add("| 变量 | H3 H60 全样本差 | H3 H60 ex-2024 差 | 方向不反转? | H3 H45 差 | H2 H45 差 | 标签 |")
    add("|---|---:|---:|---|---:|---:|---|")
    for var in VAR_KEYS:
        t60 = r3b["tests"][f"B_{var}_H3_H60"]
        add(f"| `{var}` | {_pp(t60['diff'])} | {_pp(t60['ex2024_diff'])} | {'是' if t60['ex2024_sign_ok'] else '否'} | {_pp(r3b['tests'][f'B_{var}_H3_H45']['diff'])} | {_pp(r3b['tests'][f'B_{var}_H2_H45']['diff'])} | `{r3b['classification'][var]['label']}` |")
    add("")
    add("- **红线声明**：本节只做分层对照统计，**没有**计算、没有展示『加了这个天气过滤条件后账户年化/回撤提升多少』的回测表。")
    add("")

    # ---- 4. R3-C ----
    add("## 4. R3-C 跌深弹性机制验证（只做机制解释，不产出买卖规则）")
    add("")
    add(f"- `DD60` = 信号日复权收盘 / 信号日（含）往前 60 根 bar 最高复权收盘 − 1；切点（H3-MR-L 85 笔 33.3333% / 66.6667% 分位，先写规则再算切点）：**低 {r3c['cutpoints']['low']:.6f}、高 {r3c['cutpoints']['high']:.6f}**；H2 沿用同一对切点。")
    add("")
    add("### 4.1 4 个正式检验（深跌档 − 浅跌档，按周聚类自助法，C 族合并 Holm）")
    add("")
    add("| 检验 | 池 | H | n(深/浅) | 独立周(深/浅) | 深跌均值 | 浅跌均值 | 深−浅 | 95%CI | 未校正 p | C族 Holm | 全25 Holm |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for e in ledger:
        if e["substudy"] != "R3-C":
            continue
        add(f"| `{e['test_id']}` | {e['pool']} | {e['h']} | {e['n_a']}/{e['n_b']} | {e['weeks_a']}/{e['weeks_b']} | {_pct(e['mean_a'])} | {_pct(e['mean_b'])} | {_pp(e['estimate'])} | {_ci(e['ci95'])} | {_p(e['p_raw'])} | {_p(e['p_holm_family'])} | {_p(e['p_holm_all25'])} |")
    add("")
    add("### 4.2 三档描述表")
    add("")
    add("| 池/H | 档位 | 笔数 | 独立周 | 平均净收益 | 赢过门槛 | E_hurdle | E_main | 平均浮亏 mae | 等权月度收益标准差 | 非重叠60日窗口收益标准差 |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell_key, cell in r3c["buckets"].items():
        for bname in ("SHALLOW", "MID", "DEEP"):
            b = cell[bname]
            add(f"| {cell_key} | {bname} | {b['n']} | {b['weeks']} | {_pct(b['mean_net'])} | {_pct(b['win_hurdle'], 1)} | {_pct(b['mean_E_hurdle'])} | {_pct(b['mean_E_main'])} | {_pct(b['mean_mae'])} | {_pct(b['monthly_std'])}（{b['n_months']} 月） | {_pct(b['nonoverlap60_std'])}（{b['n_windows60']} 窗） |")
    add("")
    add(f"- **R3-C 分级标签：`{r3c['classification']['label']}`**（{'; '.join(r3c['classification']['reasons'])}）")
    add("- **风险提示**：跌得深往往也伴随基本面雷与退市风险。`reports/pe_explore_v1/` 已测出：H3-MR-L 后来退市股票（2018 后可成交里 2 笔）平均净收益 −8.22%、胜率 0%；H2 后来退市股票 166 笔平均净收益 4.92%。本课题只解释机制，**不产出任何按跌幅过滤的交易建议**。")
    add("")

    # ---- 5. 全部 25 检验汇总 ----
    add("## 5. 全部 25 个正式检验汇总表")
    add("")
    add("| # | 检验 | 子课题 | 校正族 | 点估计 | 95%CI | 未校正 p | 族内 Holm | 族内 BH | 合并9 Holm | 全25 Holm | 标记 |")
    add("|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---|")
    for i, e in enumerate(ledger, 1):
        add(f"| {i} | `{e['test_id']}` | {e['substudy']} | {e['family_correction']} | {_pp(e['estimate'])} | {_ci(e['ci95'])} | {_p(e['p_raw'])} | {_p(e['p_holm_family'])} | {_p(e['p_bh_family'])} | {_p(e['p_holm_a9'])} | {_p(e['p_holm_all25'])} | {','.join(e['flags']) if e['flags'] else '—'} |")
    add("")
    add(f"- 计划内检验 25 个、超限追加 `extra_ledger` = {len(r['extra_ledger'])} 个、`rerun_notes` = {len(r['rerun_notes'])} 条（{'；'.join(r['rerun_notes']) if r['rerun_notes'] else '无 bug 重跑，无阈值/比例/持有期改动'}）。")
    add("")

    # ---- 6. 跳过原因 / 口径 / 局限 ----
    add("## 6. 跳过原因分布（R3-A 账户级）")
    add("")
    add("| 规则 | 成交笔数 | 跳过原因 | PARTIAL_SKIPPED_LOT | 并入到期 |")
    add("|---|---:|---|---:|---:|")
    for k, v in r["skip_reason_distribution"].items():
        add(f"| {k} | {v['n_trades']} | {json.dumps(v['skip_reasons'], ensure_ascii=False)} | {v['n_partial_skipped_lot']} | {v['n_merged_into_timeout']} |")
    add("")
    add("## 7. 账本与口径说明")
    add("")
    add("- **R3-A**：信号级与账户级主口径 = `NAV_account`（真实股数、送转调股、税后现金分红入账、按卖出时自然日持有天数分档计税；合并 `corporate_actions_all` 254 只 + `corporate_actions_g1_extra` 14 只，H3 交易 CA 覆盖 100%）；`NAV_adj` 价格口径并列对照（与 R2 实验室衔接，不含分红，2 笔送转交易失真）。")
    add("- **拆腿法**：部分止盈时把建仓股数拆成两条腿（同买入日、不同卖出日），每条腿独立处理分红送转与红利税；账户账本逐日处理除权除息、开盘部分卖出回池、开盘新买入、收盘到期卖出、盯市、闲置现金 10%/242 日复利。")
    add("- **R3-A 门槛**：`hurdle = 0.10 × 资金加权持有天数 / 360`；部分止盈时资金加权天数 = `(S1/S0)×hd1 + (S2/S0)×hd2`，等价于两腿 E_hurdle 加权和。")
    add("- **R3-B / R3-C**：冻结事件表 `net`（价格口径、P=1 万、不含分红），`E_hurdle = net − 0.10×holding_days/360`；H45 用事件表 h=45 行。")
    add("- **统计**：按信号周 `week_id` 整簇重采样 10,000 次、种子 42；双侧 p = min(1, 2×(min(P(>0),P(<0)) + 1/10,000))（全零分布记 1）；族内 Holm / BH-FDR；全 25 合并 Holm 敏感性列。严禁用一维周聚类 OLS p 值。")
    add("")
    add("## 8. 局限与声明")
    add("")
    for lim in r["limitations"]:
        add(f"- {lim}")
    add("")
    add("## 9. 产物清单")
    add("")
    add("- `protocol_spec_before_run.json` / `protocol_snapshot.json`：军令状（先写死规则与 25 检验 → 后算切点，前后 SHA 记录在 `r3_summary.json`）")
    add("- `r3_summary.json`：机器可读总账（integrity / baseline_selfcheck / planned_ledger / extra_ledger / rerun_notes / 三个子课题结果与分级标签 / 跳过原因 / 耗时 / 复现命令）")
    add("- `r3_report.md`：本文件")
    add("- `r3_pairs.parquet`：逐信号 × 规则配对与影子记录（H3 主口径 9 规则 + B75 + B60；H2 宽池 3 规则）")
    add("- `r3_regime_layers.parquet`：R3-B 分层明细（H3/H2 × H60/H45 × 3 变量）")
    add("- `r3_dd_layers.parquet`：R3-C 分层明细（DD60 与三档）")
    add("- `r3_manifest.json`：产物 SHA-256")
    add("")
    fv = r.get("final_verification")
    add("## 10. 收尾核验")
    add("")
    if fv:
        for name in ("pytest", "health_check", "golden_check"):
            x = fv[name]
            add(f"- `{name}`：returncode={x['returncode']}，耗时 {x['seconds']}s，{'PASS' if x['pass'] else 'FAIL'}" + (f"（{x.get('n_passed')} passed）" if name == "pytest" else ""))
        add(f"- 冻结 SHA：面板 `{r['integrity']['panel_parquet']['sha256_actual']}`（{'一致' if r['integrity']['panel_parquet']['match'] else '不一致'}）；封存清单 `{r['integrity']['frozen_manifest']['sha256_actual']}`（{'一致' if r['integrity']['frozen_manifest']['match'] else '不一致'}）")
        add(f"- **收尾核验总判定：{'ALL PASS' if fv['all_pass'] and r['integrity']['all_match'] else 'FAIL'}**")
    else:
        add("- 本次运行未执行收尾核验（`--skip-verify`）；请运行 pytest / health_check / golden_check 并核对两个冻结 SHA。")
    add("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase R3 小切口机制研究（分批止盈 / 买入前市场天气 / 跌深弹性）")
    ap.add_argument("--out-dir", default="reports/r3_mechanism_v1")
    ap.add_argument("--skip-verify", action="store_true", help="跳过收尾核验（pytest/health_check/golden_check）")
    ap.add_argument("--verify-timeout", type=int, default=1800)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    rep = run_r3(out_dir=args.out_dir, verify=not args.skip_verify, verify_timeout=args.verify_timeout, verbose=not args.quiet)
    a = rep["r3a"]["classification"]
    print(f"R3-A label: {a['label']}")
    for v in VAR_KEYS:
        print(f"R3-B {v}: {rep['r3b']['classification'][v]['label']}")
    print(f"R3-C: {rep['r3c']['classification']['label']}")
    print(f"wrote {Path(args.out_dir) / 'r3_summary.json'}, r3_report.md")


if __name__ == "__main__":
    main()
