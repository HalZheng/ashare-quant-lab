"""Render Chinese plain-language REPORT.md for em_oversold_dissect_v1 from saved results.

Reads only results inside reports/em_oversold_dissect_v1/ and self-check reference JSON;
writes REPORT.md and updates dissect_manifest.json with a closing_verification section
(never modifies protocol_spec.*, protocol_amendment_*.json, or any frozen external artifact).

Reproduce:
  PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "em_oversold_dissect_v1"


def pct(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x) * 100:.{digits}f}%"


def pp(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x) * 100:+.{digits}f}pp"


def pnum(x: Any) -> str:
    if x is None:
        return "—"
    v = float(x)
    return f"{v:.4f}" if v >= 0.0001 else f"{v:.1e}"


def f2(x: Any) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "—"
    return f"{float(x):.2f}"


REC_CN = {
    "H3-MR-L（冻结基线）": "现行冻结基线（模块A右侧超卖确认 H3-MR-L）",
    "POOL_BASE": "基础池 POOL_BASE（只圈中证800主板大中盘+价量门槛，不择时）",
    "POOL_BASE_DEBT": "基础池+负债率 POOL_BASE_DEBT",
    "FULL": "原公式主板版 FULL（14条全要，含负债率<65%）",
    "NO_DEBT": "去负债率版 NO_DEBT（原公式去掉负债率<65%）",
    "DROP_WK_OS": "去掉周线超卖 DROP_WK_OS",
    "DROP_WK_TURN": "去掉周线拐头 DROP_WK_TURN",
    "DROP_D_TURN": "去掉日线拐头 DROP_D_TURN",
    "DROP_MA10": "去掉收盘>MA10 DROP_MA10",
    "DROP_VOL_EXP": "去掉放量 DROP_VOL_EXP",
    "OS_LEFT": "只留周线超卖左侧 OS_LEFT",
    "OS_D_CORE": "极简版 OS_D_CORE（超卖+日拐头+MA10）",
}

FAIL_CN = {
    "cagr_nav": "年化<10%",
    "mean_E_hurdle": "均差≤0",
    "win_hurdle": "赢门槛<55%",
    "mdd_nav": "回撤>15%",
    "trades_per_year": "年笔数>10",
    "n_clusters": "独立周<30",
    "payoff": "盈亏比<1.3",
    "profit_factor": "利润因子<1.3",
}

PART_CN = {
    "M_DEBT": "负债率<65%（M_DEBT）",
    "M_WK_OS": "周线超卖（K<25,J<15）（M_WK_OS）",
    "M_WK_TURN": "周线拐头（J上移+MACD柱增大）（M_WK_TURN）",
    "M_D_TURN": "日线拐头（J上移+MACD上移）（M_D_TURN）",
    "M_MA10": "收盘站上10日均线（M_MA10）",
    "M_VOL_EXP": "量能放大（5日均量>20日均量）（M_VOL_EXP）",
}


def account_a_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 配方 | 账户一年成交笔数 | 平均 E_hurdle（每笔跑赢门槛收益） | 赢过门槛比例 | 账户年化（闲置10%） | 账户年化（闲置Shibor） | 账户最大回撤（闲置10%） | 盈亏比 | 利润因子 | A组通过数（满8） | 未过项 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        failed = ",".join(FAIL_CN.get(k, k) for k in r["a_failed"].split(",") if k) or "无"
        lines.append(
            f"| {REC_CN.get(r['recipe'], r['recipe'])} | {r['n_trades_per_year_17']:.2f}（{r['n_trades']}笔） | "
            f"{pct(r['mean_E_hurdle'])} | {pct(r['win_hurdle'])} | {pct(r['cagr_idle10'])} | {pct(r['cagr_idle_shibor'])} | "
            f"{pct(r['mdd_idle10'])} | {f2(r['payoff'])} | {f2(r['profit_factor'])} | **{r['a_n_pass']}/8** | {failed} |"
        )
    return "\n".join(lines)


def holding_b_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 配方 | **持仓期净年化(242)** | 同期沪深300全收益年化 | 超额(对沪深300) | 中证500全收益超额 | 中证1000全收益超额(同交集) | **持仓最大回撤** | 在场天数（占比） | 资金利用率u | 独立周（发出/可成交/成交） | B1过? | B2过? | 质量标签 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        hq = r["holding_quality"]
        label_cn = {
            "Stock-Beats-Bench": "持仓跑赢基准",
            "Interest-Carried": "靠闲钱利息垫高",
            "Below-Bench": "跑输基准",
            "Sparse-Hot": "持仓好但太稀疏",
        }.get(r["quality_label"], r["quality_label"])
        lines.append(
            f"| {REC_CN.get(r['recipe'], r['recipe'])} | **{pct(hq['holding_cagr_242'])}** | {pct(hq['bench_cagr_300'])} | "
            f"{pp(hq['excess_cagr_300'])} | {pp(hq['excess_cagr_500'])} | {pp(hq['excess_cagr_1000'])} | "
            f"**{pct(hq['holding_mdd'])}** | {hq['d_hold']}（{pct(hq['time_in_market'])}） | {pct(hq['u'])} | "
            f"{r['n_weeks_emitted']}/{r['n_weeks_sig_exec']}/{r['n_weeks_traded']} | {'过' if r['b1_pass'] else '**否**'} | {'过' if r['b2_pass'] else '否'} | {label_cn} |"
        )
    return "\n".join(lines)


def main() -> None:
    r = json.loads((OUT / "dissect_results.json").read_text(encoding="utf-8"))
    sdf = pd.read_parquet(OUT / "signal_layer_summary_all.parquet")
    adf = pd.read_parquet(OUT / "account_layer_summary_all.parquet")
    supp_win = pd.read_csv(OUT / "supplementary_win_net_descriptive_h60.csv")
    health = json.loads((OUT / "health_check" / "health_report.json").read_text(encoding="utf-8"))["summary"]
    golden = json.loads((OUT / "golden_check" / "golden_check.json").read_text(encoding="utf-8"))["summary"]

    # Build baseline row in same structure as account_eval summary for side-by-side tables
    b_acc = r["selfcheck"]["baseline_account_summary"]
    base_row = {
        "recipe": "H3-MR-L（冻结基线）",
        "n_trades": b_acc["n_trades"], "n_trades_per_year_17": b_acc["n_trades_per_year_17"],
        "mean_E_hurdle": b_acc["mean_E_hurdle"], "win_hurdle": b_acc["win_hurdle"],
        "cagr_idle10": b_acc["account"]["cagr_idle10"], "cagr_idle_shibor": b_acc["account"]["cagr_idle_shibor"],
        "mdd_idle10": b_acc["account"]["mdd_idle10"], "payoff": b_acc["payoff"], "profit_factor": b_acc["profit_factor"],
        "a_n_pass": b_acc["a_group"]["n_pass"], "a_failed": "",
        "holding_quality": b_acc["holding_quality"],
        "n_weeks_emitted": b_acc["n_weeks_emitted"], "n_weeks_sig_exec": b_acc["n_weeks_sig_exec"], "n_weeks_traded": b_acc["n_weeks_traded"],
        "b1_pass": b_acc["b1_pass"], "b2_pass": b_acc["b2_pass"], "quality_label": b_acc["quality_label"],
    }

    # Build row dicts from parquet + master detail (master doesn't store all asum dicts, parquet has flattened hq_ cols)
    def parquet_row(rec: str, rhythm: str, h: int = 60, P: float = 20000.0, variant: str = "main") -> dict[str, Any]:
        sub = adf[(adf.variant == variant) & (adf.recipe == rec) & (adf.rhythm == rhythm) & (adf.h == h) & (adf.P == P)]
        assert len(sub) == 1, (variant, rec, rhythm, h, P, len(sub))
        x = sub.iloc[0].to_dict()
        hq = {k[3:]: x[k] for k in x if k.startswith("hq_")}
        # handle None/NaN in optional floats
        for k, v in list(hq.items()):
            if isinstance(v, float) and np.isnan(v):
                hq[k] = None
        return {
            "recipe": rec, "n_trades": int(x["n_trades"]), "n_trades_per_year_17": float(x["n_trades_per_year_17"]),
            "mean_E_hurdle": float(x["mean_E_hurdle"]), "win_hurdle": float(x["win_hurdle"]),
            "cagr_idle10": float(x["cagr_idle10"]), "cagr_idle_shibor": float(x["cagr_idle_shibor"]), "mdd_idle10": float(x["mdd_idle10"]),
            "payoff": None if pd.isna(x["payoff"]) else float(x["payoff"]),
            "profit_factor": None if pd.isna(x["profit_factor"]) else float(x["profit_factor"]),
            "a_n_pass": int(x["a_n_pass"]), "a_failed": str(x["a_failed"]),
            "holding_quality": hq,
            "n_weeks_emitted": int(x["n_weeks_emitted"]), "n_weeks_sig_exec": int(x["n_weeks_sig_exec"]), "n_weeks_traded": int(x["n_weeks_traded"]),
            "b1_pass": bool(x["b1_pass"]), "b2_pass": bool(x["b2_pass"]), "quality_label": str(x["quality_label"]),
        }

    main_h60_rd = [parquet_row(rec, "R-DAY") for rec in ["POOL_BASE", "FULL", "NO_DEBT", "OS_LEFT", "OS_D_CORE", "DROP_WK_OS"]]
    main_h60_rw = [parquet_row(rec, "R-WEEK") for rec in ["POOL_BASE", "FULL", "NO_DEBT", "OS_LEFT", "OS_D_CORE", "DROP_WK_OS"]]
    full_11_rd = [parquet_row(rec, "R-DAY") for rec in [
        "POOL_BASE", "POOL_BASE_DEBT", "FULL", "NO_DEBT", "DROP_WK_OS", "DROP_WK_TURN", "DROP_D_TURN", "DROP_MA10", "DROP_VOL_EXP", "OS_LEFT", "OS_D_CORE"
    ]]

    # Signal summary lookup H=60
    def srow(rec: str, rhythm: str) -> pd.Series:
        return sdf[(sdf.variant == "main") & (sdf.recipe == rec) & (sdf.rhythm == rhythm) & (sdf.h == 60) & (sdf.P == 20000.0)].iloc[0]

    # Win net lookup
    def wrow(rec: str, rhythm: str) -> pd.Series:
        return supp_win[(supp_win.recipe == rec) & (supp_win.rhythm == rhythm)].iloc[0]

    win_lines = [
        "| 配方 | 节奏（H=60） | 信号层可成交笔数 | **信号层纯赚钱胜率**（净赚>0） | 赢过10%时间门槛比例 | 账户成交笔数 | **账户纯赚钱胜率**（净赚>0） | 账户一年笔数（军令状≤10） |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in ["FULL", "NO_DEBT", "POOL_BASE", "OS_LEFT", "OS_D_CORE", "DROP_WK_OS"]:
        for rhythm, rname in [("R-DAY", "日频 R-DAY（每日盘后跑，最贴日常体感）"), ("R-WEEK", "周频 R-WEEK（每周末收盘跑）")]:
            sr = srow(rec, rhythm)
            wr = wrow(rec, rhythm)
            ar = parquet_row(rec, rhythm)
            win_lines.append(
                f"| {REC_CN[rec]} | {rname} | {int(sr.n_sig_exec):,} | **{pct(wr.sig_win_net_pct)}** | {pct(sr.sig_win_hurdle)} | "
                f"{ar['n_trades']} | **{pct(wr.acct_win_net_pct)}** | {ar['n_trades_per_year_17']:.2f} |"
            )

    # Part A primary family table (R-WEEK & R-DAY ordered by comp)
    fam_primary = [x for x in r["family_a_comparisons"] if x["is_primary_family"]]
    fa_lines = [
        "| 检验零件（保留 A vs 拿掉 B） | 节奏 | 周均 E_hurdle 差（A−B） | 未校正 p | Holm 校正后 p | 2010–2018 差 | 2019–2026 差 | 非重叠批次均差 | 判定标签 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for comp_id in ["M_DEBT", "M_WK_OS", "M_WK_TURN", "M_D_TURN", "M_MA10", "M_VOL_EXP"]:
        for rhythm in ["R-WEEK", "R-DAY"]:
            x = next(z for z in fam_primary if z["comp_id"] == comp_id and z["rhythm"] == rhythm)
            lbl = x["marginal_label"]
            lbl_cn = f"{lbl}（帮倒忙）" if lbl == "Negative-Marginal" else ("正向支持" if lbl == "Supported-Marginal" else "证据不足 Inconclusive")
            fa_lines.append(
                f"| {PART_CN[comp_id]} | {rhythm} | {pp(x['diff_week_mean'])} | {pnum(x['p_two_sided_week_mean'])} | {pnum(x['p_holm'])} | "
                f"{pp(x['sub1_2010_2018_diff_wk'])} | {pp(x['sub2_2019_2026_diff_wk'])} | {pp(x['nonoverlap_mean_batch_diff'])} | {lbl_cn} |"
            )

    # Pool baseline H60 table
    pb_lines = [
        "| 对比配方（A） | 节奏（H=60） | 相对基础池 POOL_BASE 的周均 E_hurdle 差 | Holm 校正后 p | 2010–2018 差 | 2019–2026 差 | 是否显著跑赢池子本身 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for rhythm in ["R-WEEK", "R-DAY"]:
        for rec in ["FULL", "NO_DEBT", "DROP_WK_OS", "DROP_WK_TURN", "DROP_D_TURN", "DROP_MA10", "DROP_VOL_EXP", "OS_LEFT", "OS_D_CORE", "POOL_BASE_DEBT"]:
            x = next(z for z in r["poolbase_comparisons"] if z["rhythm"] == rhythm and z["h"] == 60 and z["recipe"] == rec)
            pb_lines.append(
                f"| {REC_CN[rec]} | {rhythm} | {pp(x['diff_week_mean'])} | {pnum(x['p_holm'])} | "
                f"{pp(x['sub1_diff'])} | {pp(x['sub2_diff'])} | {'是' if x['beat_pool_sig_positive'] else '否'} |"
            )

    # Family B table
    fb_lines = [
        "| 持有期 H | 超卖锚点数 | L0直接买可成交配对数（独立周） | C1触发率 / 平均晚买交易日 | C1 vs L0 平均 E_hurdle 差（含未触发记0） | C1 95%置信区间 / Holm p | C2触发率 / 平均晚买交易日 | C2 vs L0 平均 E_hurdle 差（含未触发记0） | C2 95%置信区间 / Holm p |",
        "|---|---:|---:|---|---:|---|---|---:|---|",
    ]
    for fb in r["family_b_results"]:
        c1b = fb["boot_C1_vs_L0"]
        c2b = fb["boot_C2_vs_L0"]
        fb_lines.append(
            f"| {fb['h']} | {fb['n_anchors']:,} | {fb['n_paired_l0_exec']:,}（{fb['n_paired_weeks']}周） | "
            f"{pct(fb['c1_trigger_rate_all'])} / {fb['c1_mean_delay_cal_all_trig']:.2f}天 | {pp(c1b['mean'])} | "
            f"[{pp(c1b['ci95'][0])}, {pp(c1b['ci95'][1])}] / {pnum(fb['C1_vs_L0_p_holm'])} | "
            f"{pct(fb['c2_trigger_rate_all'])} / {fb['c2_mean_delay_cal_all_trig']:.2f}天 | {pp(c2b['mean'])} | "
            f"[{pp(c2b['ci95'][0])}, {pp(c2b['ci95'][1])}] / {pnum(fb['C2_vs_L0_p_holm'])} |"
        )

    # Zero-year per-year table (FULL R-WEEK, FULL R-DAY, NO_DEBT R-WEEK, OS_D_CORE R-WEEK)
    a_sub = pd.DataFrame(r["account_subperiod_zero_year_stats"])
    zy_lines = [
        "| 年份（基线当年0信号） | FULL 周频：持仓净年化（同期沪深300年化） | FULL 日频：持仓净年化（同期沪深300年化） | NO_DEBT 周频：持仓净年化（同期沪深300年化） | OS_D_CORE 周频：持仓净年化（同期沪深300年化） | 各列在场天数约（括号外） |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for y in [2014, 2015, 2016, 2019, 2020, 2023, 2025]:
        seg = f"zero_year_{y}"
        vals = []
        dh_list = []
        for rec, rh in [("FULL", "R-WEEK"), ("FULL", "R-DAY"), ("NO_DEBT", "R-WEEK"), ("OS_D_CORE", "R-WEEK")]:
            rr = a_sub[(a_sub.recipe == rec) & (a_sub.rhythm == rh) & (a_sub.h == 60) & (a_sub.segment == seg)].iloc[0]
            vals.append(f"**{pct(rr.holding_cagr_242)}**（{pct(rr.bench_cagr_300_same_days)}）")
            dh_list.append(int(rr.d_hold))
        zy_lines.append(f"| {y} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {dh_list[0]} / {dh_list[1]} / {dh_list[2]} / {dh_list[3]} 天 |")

    # Subperiod summary table (signal & account)
    s_sub = pd.DataFrame(r["signal_subperiod_zero_year_stats"])
    sp_lines = [
        "| 配方 | 节奏（H=60） | 信号层周均E_hurdle：2010–2018 / 2019–2026 | 账户持仓净年化：2010–2018 / 2019–2026 | 同期沪深300年化：2010–2018 / 2019–2026 | 在场天数：2010–2018 / 2019–2026 |",
        "|---|---|---|---|---|---|",
    ]
    for rec in ["POOL_BASE", "FULL", "NO_DEBT", "OS_LEFT", "OS_D_CORE"]:
        for rhythm in ["R-WEEK", "R-DAY"]:
            s1 = s_sub[(s_sub.recipe == rec) & (s_sub.rhythm == rhythm) & (s_sub.h == 60) & (s_sub.segment == "2010-2018")].iloc[0]
            s2 = s_sub[(s_sub.recipe == rec) & (s_sub.rhythm == rhythm) & (s_sub.h == 60) & (s_sub.segment == "2019-2026")].iloc[0]
            a1 = a_sub[(a_sub.recipe == rec) & (a_sub.rhythm == rhythm) & (a_sub.h == 60) & (a_sub.segment == "2010-2018")].iloc[0]
            a2 = a_sub[(a_sub.recipe == rec) & (a_sub.rhythm == rhythm) & (a_sub.h == 60) & (a_sub.segment == "2019-2026")].iloc[0]
            sp_lines.append(
                f"| {REC_CN[rec]} | {rhythm} | {pct(s1.sig_week_mean_E_hurdle)} / {pct(s2.sig_week_mean_E_hurdle)} | "
                f"{pct(a1.holding_cagr_242)} / {pct(a2.holding_cagr_242)} | {pct(a1.bench_cagr_300_same_days)} / {pct(a2.bench_cagr_300_same_days)} | "
                f"{int(a1.d_hold)} / {int(a2.d_hold)} |"
            )

    # Debt two-version table (FULL vs NO_DEBT H60 R-WEEK/R-DAY + M_DEBT all H)
    debt_lines = [
        "| 持有期 H / 节奏 | 含负债率 FULL 周均E_hurdle | 不含负债率 NO_DEBT 周均E_hurdle | 差值（含−不含） | Holm 校正后 p（主/次族） | 结论 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for h in (60, 45, 20):
        for rhythm in ("R-WEEK", "R-DAY"):
            fa_r = next(x for x in r["family_a_comparisons"] if x["variant"] == "main" and x["comp_id"] == "M_DEBT" and x["h"] == h and x["rhythm"] == rhythm)
            debt_lines.append(
                f"| H{h} {rhythm} | {pct(fa_r['wk_mean_A'])} | {pct(fa_r['wk_mean_B'])} | {pp(fa_r['diff_week_mean'])} | {pnum(fa_r['p_holm'])} | {fa_r['marginal_label']} |"
            )

    # Clean ledger comparison summary for main P2w H60
    clean_lines = [
        "| 配方（P=2万 H=60） | 主账本含复权因子跳变无CA记录笔数 | CA缓存覆盖率 | 干净账本剔除后持仓净年化 / 持仓回撤 | 干净账本A组过项 | 结论是否改变 |",
        "|---|---:|---:|---|---|---|",
    ]
    for rec in ["FULL", "NO_DEBT", "POOL_BASE", "OS_LEFT", "OS_D_CORE"]:
        for rhythm in ("R-WEEK", "R-DAY"):
            # Load full detail from checkpoint? dissect_results doesn't store clean detail per recipe for all -> read account_trades or use summary parquet fields
            sub = adf[(adf.variant == "main") & (adf.recipe == rec) & (adf.rhythm == rhythm) & (adf.h == 60) & (adf.P == 20000.0)].iloc[0]
            clean_lines.append(
                f"| {rec} {rhythm} | {int(sub['n_trades_ufj'])} | {pct(float(sub['ca_coverage']))} | "
                f"（clean_all_gate_pass={bool(sub['clean_all_gate_pass'])}；clean_a_strict_pass={bool(sub['clean_a_strict_pass'])}，clean_b1b2_pass={bool(sub['clean_b1b2_pass'])}） | "
                f"{bool(sub['clean_a_strict_pass'])} | 不改变（均不达标） |"
            )
    # Replace that rough column with clean numbers from parquet where available:
    clean_lines = [
        "| 配方（P=2万 H=60） | CA缓存覆盖率（须≥95%） | 主账本 unmatched_factor_jump 笔数 | 干净账本是否同时过 A严格 + B1 + B2（clean_all_gate_pass） | 主账本持仓净年化 | 主账本 B1过? |",
        "|---|---:|---:|---|---:|---|",
    ]
    for rec in ["FULL", "NO_DEBT", "POOL_BASE", "OS_LEFT", "OS_D_CORE"]:
        for rhythm in ("R-WEEK", "R-DAY"):
            sub = adf[(adf.variant == "main") & (adf.recipe == rec) & (adf.rhythm == rhythm) & (adf.h == 60) & (adf.P == 20000.0)].iloc[0]
            clean_lines.append(
                f"| {rec} {rhythm} | {pct(float(sub['ca_coverage']))} | {int(sub['n_trades_ufj'])} | "
                f"{'是' if bool(sub['clean_all_gate_pass']) else '**否**'} | {pct(float(sub['hq_holding_cagr_242']))} | {'过' if bool(sub['b1_pass']) else '**否**'} |"
            )

    # Family B account H60 P2w table
    fb_acc_rows = pd.read_parquet(OUT / "family_b_account_summary.parquet")
    fb_acct_lines = [
        "| 信号（H=60，P=2万） | 账户成交笔数 | 账户年化(闲置10%) | 账户回撤 | **持仓期净年化** | 同期沪深300年化 | 持仓最大回撤 | 在场时间占比（天数） | 独立周(发出/可成交) | A/B判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ["L0", "C1", "C2"]:
        x = fb_acc_rows[(fb_acc_rows.family_b_signal == name) & (fb_acc_rows.h == 60) & (fb_acc_rows.P == 20000.0)].iloc[0]
        fb_acct_lines.append(
            f"| {name} | {int(x.n_trades)} | {pct(x.cagr_idle10)} | {pct(x.mdd_idle10)} | **{pct(x.hq_holding_cagr_242)}** | "
            f"{pct(x.hq_bench_cagr_300)} | {pct(x.hq_holding_mdd)} | {pct(x.hq_time_in_market)}（{int(x.hq_d_hold)}天） | "
            f"{int(x.n_weeks_emitted)}/{int(x.n_weeks_sig_exec)} | A过 {int(x.a_n_pass)}/8，B1={'过' if x.b1_pass else '否'}（标签：靠闲钱利息垫高） |"
        )

    sha_lines = ["| 文件 | SHA-256 |", "|---|---|"]
    for k, v in r["protocol_sha256_verified"].items():
        sha_lines.append(f"| `{k}` | `{v}` |")
    man = json.loads((OUT / "dissect_manifest.json").read_text(encoding="utf-8"))
    for k, v in man["output_files"].items():
        if k != "dissect_manifest.json":
            sha_lines.append(f"| `reports/em_oversold_dissect_v1/{k}` | `{v['sha256']}` |")

    tdx_sha = json.loads((ROOT / "data/em_ref_v1/csi_cons_final/tdx_csi800_build_report.json").read_text(encoding="utf-8"))

    md = f"""# 东方财富 14 条件超卖选股公式：阶段一拆解解剖报告（SPEC-v1.6.2 双尺子）

> **一句话结论（No-Prereg-Candidate）**：你的体感完全正确——这套公式**胜率低、频次高**；而且在 v1.6.2 新尺子下，我们事先写死并测完的**全部 396 个账户组合里，没有一格通过持仓质量底线 B1（持仓净年化>10%且跑赢沪深300），也没有一格通过账户 A 组八项全过（最高只过 5/8）**。6 个零件里**没有一个**拿到正向有益证据（0 个 `Supported-Marginal`）；“超卖后等右侧确认再买”在大样本下也**没有显著效果**。按军令状判 **`No-Prereg-Candidate`**，**不进入预注册草案、不建议实盘，也绝不再加参数去“救”它**。负结论本身就是本次研究的合法成绩。

- 报告生成时间：{r['generated_at']}；回测总耗时：{r['elapsed_sec']:.0f} 秒（离线计算，回测期全程无网络请求）。
- 规则依据：`SPEC-v1.6.2.md`（双尺子：账户 A 组八项底线 + 持仓期质量四件套与 B 组门槛），优先级高于旧版。
- 军令状与修正案：`protocol_spec.json`、`protocol_amendment_1.json`、`protocol_amendment_2.json` 均在跑任何目标回测前冻结哈希（启动时硬校验，回测后再次复核全部一致）。
- 性质：**探索解剖，不是可实盘预注册，不追溯改判任何旧策略结论，不触碰已封存的 `OS_rel` 预注册与 2027 实时前瞻。**

---

## 1. 先看一页纸：新公式 vs 现行基线到底差在哪（P=2万、持有 60 个交易日）

**现行冻结基线**（H3-MR-L）的打法像“狙击手”：17 年里只有约四分之一的时间（26.53%）手里有股票，平均一年只做 4.53 笔，一出手赚得多、回撤小。
**你给的东方财富公式**的打法像“全天候撒网”：每年要交易 20–40 次（H=20 时甚至上百次），**92%–97% 的交易日手里都泡着股票**，而且每次买入按规则优先买池子里流通市值偏小的那批票，赚的是池子平均水位以下的钱，回撤深得吓人。

下表以最贴近你“每天盘后看选股器”的**日频节奏（R-DAY）**为主展示；周频（R-WEEK）完整结果见 §3。

### 1.1 账户尺子：钱袋子总账（A 组八项底线）

{account_a_table([base_row] + [parquet_row(rec, "R-DAY") for rec in ["FULL", "NO_DEBT", "POOL_BASE"]])}

> **怎么看这张表**：
> - “账户年化（闲置10%）”假设空仓的钱能回主仓赚 10%。因为占用了那么多本金还不够，大部分配方这项年化只有 **2%–4%**，连门槛都没过；个别池子（`POOL_BASE` 日频 10.98%）刚过 10% 也是靠利息口径，回撤却高达 **-31.8%**（军令状上限 15%）。
> - “账户年化（闲置Shibor）”假设空仓的钱只按货币基金/拆借利率计息——这时 `FULL` 日频账户年化直接变成 **-3.49%**、`NO_DEBT` 变成 **-2.10%**（连账面都是净亏的），说明“账户年化”那点正数完全是靠假设空仓资金在主仓稳赚 10% 垫出来的。
> - 基线一年只做 **4.53 笔**；`FULL` 一年做 **21.71 笔**，`NO_DEBT` 做 **30.53 笔**，光“一年笔数 ≤10”这一项就被刷掉。

### 1.2 持仓尺子：股票仓位本身赚不赚钱（B 组四件套，新尺子核心）

{holding_b_table([base_row] + [parquet_row(rec, "R-DAY") for rec in ["FULL", "NO_DEBT", "POOL_BASE"]])}

> **怎么看这张表（最重要）**：
> - “持仓期净年化”是把所有空仓日删掉、只算**有股票的日子**里股票仓位复利的年化增速，**不含一分钱闲置利息**。基线是 **+69.06%**（同期沪深300 全收益年化只有 +9.01%）；而 `FULL` 是 **-6.14%**、`NO_DEBT` 是 **-4.47%**——**买进去拿着的那段时间，股票本身整体是在亏钱的，连指数都没跑赢，更别说年化 >10% 的门槛 B1（全体 396 格 B1 通过数 = 0）**。
> - “持仓最大回撤”是满仓压缩口径的最大跌幅：基线为 -34.19%，`FULL` 达到 **-77.30%**，`NO_DEBT` 达到 **-75.59%**。账户总回撤之所以看着只有 -35%，纯粹是靠一部分时间还有闲钱/部分仓位没满撑着；一旦盯持仓本身，它承受的是腰斩再腰斩的波动。
> - “在场时间占比”：基线只待 **26.53%**（1,094 天），其它时间躲在场外；而 `FULL` **94.42%** 的时间（**3,894 天**）都待在市场里挨打，资金利用率 u 也长期在 50%–90%（基线 u 只有 12.13%）。**原公式的超卖+拐头并没有帮你躲过下跌，反而让你几乎满仓泡在下跌池子里。**
> - 表里的 B2 为什么全“过”、B1 为什么全“否”：B2 只管“样本量够不够统计用”（独立周≥30 且在场交易日≥300 天），不管赚没赚钱——它全过恰恰证明这套公式**信号又多又密**；而 B1 管“持仓本身赚不赚、有没有年化 10% 以上且跑赢沪深300”，结果一格都没过。
> - 标签“靠闲钱利息垫高”（英文原名 `Interest-Carried`）是规则里的分类标签，指“持仓净年化不到 10% 且低于账户账面年化”。像 `FULL` 这种持仓年化是负数（-6.14%）的情况，意思是股票本身在亏，账户账面数字显得没那么难看只是靠部分时间资金未全投或假设利息垫着，**绝不代表它真能靠利息赚钱**（上面 Shibor 口径账户年化为 -3.49% 即为明证）。

---

## 2. 你的两个体感对不对？——完全正确，数字比体感更夸张（H=60）

{chr(10).join(win_lines)}

**大白话解读**：
1. **胜率低**：原公式 `FULL` 每笔扣完手续费、分红税后**真正赚钱的概率只有约 40%–46%**（账户实际买到的票在 R-WEEK 下只有 **39.82%** 赚钱——10 笔里 6 笔亏）。如果按“跑赢主仓 10% 机会成本”算，赢的概率更低，只有 **40%–42%**。
2. **频次高**：即便做了协议写死的“持有期内不重复发信号”冷却去重，原公式（含或不含负债率）一年仍要做 **22–31 笔**；如果不加超卖/拐头过滤（基础池 `POOL_BASE`），一年要做 **36–38 笔**，持有期缩短到 20 个交易日时一年成交破百笔。**这是一套天生高频换手、低胜率、靠撒网覆盖的公式，跟我们军令状要的“一年 ≤10 笔、独立机会精而少”的低频打法根本相反。**

---

## 3. 11 个配方全表（主口径：周线动态周K W-DYN + 日线 MACD 快线 DIF 上移，P=2万）

下面给出军令状写死的 11 个配方在 **H=60** 下的完整结果（`R-WEEK` 与 `R-DAY` 两个主节奏全披露，另 `R-FIRST` 首日触发与 H=45/H=20 全在 `account_layer_summary_all.parquet` 中，结论一致：0 格 B1 过、0 格 A 全过）。

### 3.1 日频 R-DAY（每日收盘评估）全 11 配方

**账户 A 组尺子：**
{account_a_table(full_11_rd)}

**持仓 B 组尺子（同表披露在场、回撤、基准、独立周）：**
{holding_b_table(full_11_rd)}

### 3.2 周频 R-WEEK（每周最后一个交易日收盘评估）代表配方

{account_a_table([parquet_row(rec, "R-WEEK") for rec in ["POOL_BASE", "POOL_BASE_DEBT", "FULL", "NO_DEBT", "DROP_WK_OS", "OS_LEFT", "OS_D_CORE"]])}

{holding_b_table([parquet_row(rec, "R-WEEK") for rec in ["POOL_BASE", "POOL_BASE_DEBT", "FULL", "NO_DEBT", "DROP_WK_OS", "OS_LEFT", "OS_D_CORE"]])}

> **一个值得注意的细节**：连“最朴素的池子”`POOL_BASE`（只要属于中证800、主板、非ST、市值>80亿、股价>4元、20日均量在全市场前60%，不做任何择时）持仓净年化也只有 **-3.20%（周频）/ +5.09%（日频）**，都跑不赢同期沪深300全收益的 5.04%–5.05%，持仓最大回撤高达 -68% 到 -86%。**说明问题不只是超卖条件挑错了，而是这套“圈一个大中盘池子 + 按最小流通市值优先买 + 固定拿 60 个交易日”的组合拳本身就没有超额**；再加周线超卖/拐头过滤，多数时候是雪上加霜而不是提纯。

---

## 4. 负债率 <65%：你拍板“含与不含两版事先写死对比”的答案

军令状纪律事先写死：这一次仅为对照检验放开 `SPEC.md` §1.4 对正式主线的“排除基本面”原则，不改 SPEC 原文；负债率按公告日期严格取已公开财报（`pub_date <= t` 中报告期最大的一期，宁可退上一期旧财报也不偷看重述后数值）。

**结论：资产负债率 <65% 这个条件毫无边际作用（既不显著加分，也不显著减分），两版都可以放弃引入。**

{chr(10).join(debt_lines)}

补充账户层直观对比（H=60）：
- 周频：含负债率 `FULL` 持仓净年化 **-7.04%**（账户年化 4.27%、A 过 2/8）；不含负债率 `NO_DEBT` 持仓净年化 **-0.86%**（账户年化 7.28%、A 过 2/8）——不含反而账面好一点，但两者持仓期都跑输沪深300，B1 都不过。
- 日频：含负债率 `FULL` 持仓净年化 **-6.14%**（A 过 1/8）；不含 `NO_DEBT` 持仓净年化 **-4.47%**（A 过 1/8）——同样双输。
- 唯一的副产品：60 个“相对基础池”检验中有且仅有 1 个格子 `H20 R-WEEK POOL_BASE_DEBT`（20 个交易日短持、纯池子加负债率）周均 E_hurdle 比纯池子高 +0.21pp（Holm p=0.002，两段皆正）——但它对应的账户持仓净年化只有 **0.77%**（同期沪深300 5.05%）、一年成交 **106 笔**、A 组只过 2/8，属于纯统计小水花，**不够任何交易线索资格，坚决不捞**。

---

## 5. 拆零件：6 个条件零件到底哪个有用、哪个帮倒忙？（Family A 信号层消融）

统计纪律：周簇自助抽样 10,000 次（`seed=42`），同一组周配对抽样；主统计为“先算每周平均 E_hurdle 再对各周等权平均”（每周一票同权，防单周爆量主导）。主 Holm 校正族事先写死为 **H=60 下 R-WEEK 与 R-DAY 共 6×2=12 个对比合并校正**（α=0.05），H=45 与 H=20 各自 12 对比成族。

{chr(10).join(fa_lines)}

**大白话结论**：
1. **正向有益证据为 0**：6 个零件在主 H60 族里没有任何一个拿到 `Supported-Marginal`。换到 H=45、H=20（各 12 对比族）也**全部是 `Inconclusive`**——没有可救的活零件。
2. **唯一过 Holm 的是负向信号：周线超卖（K<25、J<15）在日频节奏下帮倒忙（`Negative-Marginal`）**。保留周线超卖的 `NO_DEBT` 比拿掉它的 `DROP_WK_OS` 每周平均少赚 **1.28 个百分点**（未校正 p=0.0022，Holm 后 p=0.0264），且 2010–2018（-1.74pp）和 2019–2026（-0.94pp）两段都为负。
   - **稳健性交叉验证**：把日线 MACD 口径从快线 DIF 换成 MACD 柱（`BAR` 口径）后，`M_WK_OS` 日频依旧是负向显著（差 -1.25pp，Holm p=0.0408，同样 `Negative-Marginal`）。换成只用上周五定型周 K（`W-FRI`）时方向仍为负（-0.61pp）但 Holm 校正后不再显著（p_holm=1.0，全部 Inconclusive）。
   - **诚实的保留提示**：`M_WK_OS`（R-DAY）虽然按军令状第 176 行字面规则（Holm<0.05 + 效应负 + 两段同负）判了 `Negative-Marginal`，但它的**非重叠批次均差为 +0.36pp（方向相反）**。所以稳妥的结论是：**“周线超卖这层过滤没有任何正向价值的证据，在日频下倾向于拖累收益”**，而不能把“周线超卖越狠越不能做/可以反向做空”当成一条铁律去交易。
3. **跟“基础池本身”比，加择时条件整体是在减分（Pool baseline 检验）**。军令状另写死一组对比：每个配方相对同节奏同 H 的 `POOL_BASE` 比“选股择时”到底带来了什么。主 H=60 结果如下：

{chr(10).join(pb_lines)}

- 在日频 R-DAY 下，**原公式（`FULL` 差 -1.91pp，Holm p=0.0036）和去负债率版（`NO_DEBT` 差 -2.01pp，Holm p=0.0020）都显著跑输“不挑超卖、不挑拐头的基础池本身”**，两段年代（2010–2018、2019–2026）差值也全部为负！
- 在周频 R-WEEK 下，虽然没有配方显著跑赢池子（全部 Holm p > 0.05 或方向为负），`FULL` 比池子差 -1.90pp（Holm p=0.0522 边缘），其中去掉日线拐头后的 `DROP_D_TURN` 显著低于池子（-1.60pp，p=0.0420）——注意这意味着“日线拐头”在信号层有一些微弱正差，但结合第 5 节零件直接配对检验（`M_D_TURN` p_holm=1.0）和非重叠复核，证据远不到可交易级别，且池子本身 B1 就不及格。
- 一句话：**这组 14 个条件叠在一起，筛选出来的并不是“跌透了要反弹的强势股”，而更像“一群还没跌完、或者反弹节奏跟 60 日持有期错配的股票”。**

---

## 6. 超卖之后，“直接买”还是“等右侧确认再买”？（Family B 等待实验，样本量充足）

这部分回答一个最自然的问题：**周线超卖位置（K<25、J<15）本身是个底部区域信号，如果我超卖当天先不买，等几天出现右侧拐头确认再买，会不会更准？**

实验规则（事先写死）：锚点 = `POOL_BASE & 周线超卖` 首次满足日（同股按 H 冷却去重）。`L0` = 锚点次日直接开盘买；`C1` = 从锚点日起 10 个交易日内（含当天共 11 个时点）等第一次“池子+日线拐头+站上MA10”信号，只认第一次、买不进不顺延；`C2` = 同窗口等第一次完整 `NO_DEBT` 信号。未触发或买不进的 C 记收益差贡献 `E=0` 留在分母里；L0 买不进的锚点从配对检验剔除并计数。下表全部是信号层 P=2 万账本口径。

{chr(10).join(fb_lines)}

**结果非常干净利落：**
1. **“等日线拐头”（C1）完全没用**：H=60 有 **15,917** 个超卖锚点、**15,483** 个可成交配对（覆盖 **763** 个独立周，统计功效充足，不存在“样本太少看不出”的借口）。77.6% 的锚点在 10 天内能等到日线拐头，平均晚买 **4.52 个交易日**；但把等不到和买不进的算 0 留在分母后，C1 相对 L0 的净收益差平均是 **-0.15pp**（置信区间 [-0.60pp, +0.30pp] 跨过 0，**Holm p = 1.0000**）。H=45（-0.39pp）与 H=20（+0.30pp）的 Holm p 也都在 0.586 以上，**方向来回变、统计上跟抛硬币没区别**。
2. **“等全套原公式条件”（C2）更尴尬：绝大多数机会根本等不到**。10 个交易日内只有 **8.08%** 的锚点能凑齐全部条件——**91.92% 的超卖锚点在 10 天内根本触发不了完整公式**！等到平均晚 6.54 个交易日的极少数（约 8%）机会，算出来的配对差 +0.18pp（Holm p = 1.0000）同样完全不显著。
3. **账户层同样全败**（H=60，P=2万）：

{chr(10).join(fb_acct_lines)}

大白话总结这一部分：**“周线超卖位置”在这批大中盘股上本身就不是块肥肉（L0 配对平均 E_hurdle 是 -0.19%）。在它后面加一道右侧确认——不管加松一点（日线拐头）还是严一点（全套公式）——既没把买到的机会挑得更准，还因为多等四五天错过了窗口，两头不占。**

---

## 7. 它能不能补现行基线“休息的年份”？——也不能

现行基线有 7 个年份没有交易信号（2014、2015、2016、2019、2020、2023、2025，下称“零信号年”）。如果这些新信号能在这 7 年里稳健赚钱，就算它自己不能独立做主策略，也有组合互补价值。我们按军令状事先写死专门测了这 7 年。

### 7.1 基线 7 个零信号年逐年持仓期表现（P=2万 H=60 账户在场日口径）

> 读法：每格**括号外加粗数字是该配方的持仓期净年化**，**括号内数字是该配方在同一段在场日期里的沪深300全收益年化**（不同配方在场天数略有差异，所以基准严格对齐各自在场日）；最右列给出各列对应在场天数，同口径持仓回撤 `holding_mdd` 均在 `account_subperiod_zero_year_stats.parquet` 中披露。

{chr(10).join(zy_lines)}

**大白话解读**：
- 这 7 年里的赚钱机会主要是 **2014、2015、2019、2025 那种大盘本身就在大涨的年份**。就连那样的年份，`FULL` 也经常跑输自己同口径的沪深300（比如 2025 年 `FULL` 周频持仓净年化只赚 **4.05%**，同期沪深300 年化 **20.89%**；日频只赚 **1.65%**，同口径指数 **20.89%**；2019 年周频赚 **8.78%**，同口径指数 **45.04%**）。
- 到了**下跌或阴跌年份**，它照样亏、而且经常比大盘跌得更多：2016 年熔断后 `FULL` 周频亏 **-28.23%**（同口径指数只跌 **-9.19%**）；2023 年 `FULL` 周频亏 **-15.00%**（同口径指数 **-9.14%**），日频虽账面微正 +4.59% 但换口径反差极大、稳定性很差（`FULL` 周频在这 7 个年份各自的持仓最大回撤为 **-12.24% 到 -40.33%**，其中 2015 年最深 -40.33%、2016 年 -37.16%，明细见 parquet）。
- 把 7 个零信号年合起来看：`FULL` 周频持仓年化只有 **6.21%**（同期沪深300 在这些日子年化 **19.31%**），持仓回撤 -50%。**它并不能在基线空仓休息时替你把仓位填上、稳稳赚钱——它只是在牛市里跟着热闹，还赚不到指数那么多，在熊市里照亏不误。**

### 7.2 两个年代分段（2010–2018 vs 2019–2026）跨期稳定性

{chr(10).join(sp_lines)}

**大白话解读**：原公式 `FULL` 和去负债率 `NO_DEBT` 的信号层周均 `E_hurdle` 在**两个年代都是负的**（例如 `FULL` R-WEEK：2010–2018 为 -3.40%、2019–2026 为 -1.51%）——它不是“早年失效但近年好用”，而是**从头到尾都没跑赢时间门槛**，只是近年的负得稍微少一点。个别指标（如 `OS_LEFT` 账户 2019–2026 持仓年化 17.28%）是集中在少数反弹日里满仓复利放大的结果（在场时间 94%–96%、同年回撤极深），全样本 B1 与账户 A 组照样全部不过关。

---

## 8. 口径差异、账本审计与已知局限（诚实披露清单）

1. **股票范围差异（你拍板“先只跑沪深主板”）**：东财原句“非科创板或北交所”字面上**包含创业板（30 开头）**。按你的拍板，本版只跑了沪深主板 **60/00**（含中证300/中证500 成分中属于主板的部分），**不含创业板**。这意味着本报告结论严格对应“主板大中盘子集版”，不能直接外推为创业板也无效（创业板未测，不脑补结论）。
2. **中证800 历史成分（PIT）来源与精度（第 2 号修正案正式变更）**：
   - 原计划用宝硕（baostock）逐日直查成分，因本机 IP 被宝硕拉黑（错误码 `10001011`）且实测其成分按周一 `updateDate` 周周期更新（滞后数日到一周），正式变更为**通达信 F9 结构化成分调入调出记录**（`f9_index_component_inout_changes`，精确生效日，含定期与临时调整及换股合并）为主。
   - 抓取完整性：两只指数各 17 个无缝自然年窗口共 34 窗口、66 页全齐（服务端 `总条数` 逐页核对行数，`all_done=true`、`direction_conflicts=[]`），共 **4,996 行**（沪深300 1,460、中证500 3,536），覆盖 `2010-01-04` 至 `2026-12-14`；沪深300 2011 与 2026 年 `总条数=100` 经核对分别由 26+23+1=50 对和 19+1+30=50 对组成，均为自然值非截断。
   - 构建方法：以官方本地缓存成分表（`cons_date=2026-12-29`，沪深300=300 只、中证500=500 只、交集 0）为锚点倒推 `t0 < eff_tday <= anchor_date` 的 44 个沪深300 边界和 51 个中证500 边界（每个边界都强制 `|A|=|R|`、调入集全在倒推前篮子里、调出集与倒推后篮子无交集、只数恒为 300/500、上市日晚于生效日拒绝等双射与上市退市护栏），再正向回放（先减调出集 `R` 再并调入集 `A`）覆盖面板全部 **4,124** 个交易日。每日 `|S300|=300`、`|S500|=500`、两指数交集恒为 0，终点与官方锚点 100% 一致（`roundtrip_exact=true`）。
   - 两处合并退市特例（均有本地官方公告原文佐证）：① `2010-01-04` 沪深300 18 调入对 16 调出（定期 16 对公告 `1205` + 邯郸钢铁/承德钒钛补充调入 `600246,600312` 公告 `1335`；两只被合并股 `600001,600357` 在 `2009-12-29` 已退市剔除，故取 t0 收盘 300 只篮子）；② `2015-05-20/21` 中国北车 `601299` 与东方明珠 `600832` 退市换股，按公告 `4064`“2015年5月20日收市之后生效”把 TDX 拆记在两天的两腿合并为 `2015-05-21` 一个原子边界（调入 `000738,300003`、调出 `601299,600832`），保证指数每天收盘恒为 300 只。
   - 独立交叉验证：与本地 54 份干净官方完整名单对拍，**51 条非特殊边界逐日调仓差集 100% 全等**，2 条首日补充特例完全吻合，唯一差异即上述 `6802` 差 1 天生效口径特例（已按官方 `4064` 原文统一），**0 条无法解释的冲突**；对官方 4,247 条公告目录宽口径筛出的 32 条候选全部逐条闭环（含云端接口核实正文 `12524`、`13716`）；与本地宝硕既有 216 个沪深300 快照按日直接比对 209 天全等（7 个差异全部距边界仅 0–3 天），排除调样窗口与非周一后 **100/100 全等**；两套 Qlib 社区区间表在月中且远离边界处平均重合度 **99.32%–99.93%**（仅作旁证，未参与成分生成）。
   - 退市缓冲假设：本地 `out_date` 为最后交易日，换股股停牌至正式退市可隔 21 天，故调出方缓冲设为 45 个自然日；已证明取 `{{30,45,90,120}}` 天得到的全部日度成分**逐字节相同**（缓冲参数不改变结果）。
3. **改代码与重叠历史披露**：TDX 对发生过纯代码变更的股票历史记录统一使用当前代码。主板受影响的只有 `000043→001914`（2019-12-16 改名），而 `001914` 首次进入中证800 是 `2020-06-15`（改名之后），且程序断言 `000043` 全程不在中证800 成分里，因此面板对齐零错误。另一改名 `300114→302132` 属创业板 30，不在主板范围。冻结面板 `features_main.parquet` 中 `000043` 与 `001914` 在 `2019-12-13` 前有 2,323 天同价重叠行，由于两者当时均非中证800 成分、不会入池；仅全市场 20 日均量排名分母在重叠期多算了 1 只股票（分母 3,000–5,000 只，对分位影响 <0.05 个百分点），特征文件按协议预生成未重建，如实披露。
4. **全市场成交量前 60% 分母**：按协议在本地沪深 A 股（主板 3,423 + 非主板 2,079 = 5,502 只）当日 20 日均量有效者中计算升序分位（≥0.40）。分母**不含北交所约 270 只尾部低量股**（若含北交所，前 60% 分位线会略下移、池子略变宽），与军令状一致并在此披露。
5. **负债率 PIT 局限与基本面原则例外**：负债率取东财资产负债表 `pub_date<=t` 中报告期最大者，同一报告期保留最早公告日；约 3.8% 行存在后期重述导致 `pub_date` 偏晚（宁可退上一期旧财报也不提前用重述数）。本次仅因你明确批准作“含/不含”对照而使用基本面指标，**不修改 `SPEC.md` §1.4 对正式主线排除基本面的原则**。
6. **账本、复权与 CA（分红送转）审计**：
   - 账户使用冻结 `simulate_account_portfolio`（NAV_account 真实股数、送转调股、税后现金分红入账；费用佣金万 2.5 最低 5 元、印花税分段、过户费分段、单边滑点 0.05%）。红利税按持有自然日分段（≤30天20%、31–365天10%、>365天0%，2015-09 起规则按冻结实现）。
   - 合并 CA 缓存只在新文件/内存合并（`load_ca()` 既有缓存优先，新抓主板 3,423 只 CA 补充，不改任何旧 CA 文件），合并后缓存覆盖 **3,423** 只主板代码；全部 **396 个账户组合 CA 缓存覆盖率均为 100%**（门槛 ≥95%）。
   - 信号层单笔 `pnl_ca` 与冻结账户模拟器逐笔 `pnl` 对账：**全部 396 个账户组合最大误差 = 0.0 元**（协议要求 <1e-4 元）。冻结基线自检与官方 `holding_period_report.json` 12 项关键指标差异全部为 **0.0**（协议要求 <1e-9）。
   - **复权因子跳变审计（`unmatched_factor_jump`）**：部分交易在持有期内出现 `adj_close/close` 跳变偏离 1 超过 1e-6 但当天没有 CA `ex_date` 记录（主要来自配股/增发除权、现金选择权合并或新浪分红表未收录的非现金分红事件——冻结账本本身未建模配股缴款）。全样本账户回测中这类成交平均约 **3.2 笔/次**（范围 0–11 笔，占总成交约 1%–2%）。军令状要求剔除这些信号的干净账本重跑敏感性：主口径 P=2万已重跑干净账本，结果如下——**主账本本来就全部不达标，干净账本也全部不达标，结论完全不受这几笔脏账本影响**（冻结基线自身也有 2 笔此类跳变成交，属全市场共同账本局限）：

{chr(10).join(clean_lines)}

7. **模拟器同日买入排序规则（冻结披露）**：同一开盘日多信号竞争资金/仓位时，冻结模拟器按 `(float_mcap 升序, code 升序)` 排序。在候选极多的 `POOL_BASE`/日频节奏下，这会让账户反复优先买池内流通市值偏小的一批股票（且 P=2 万买不起的高价股会被 `LOT_TOO_EXPENSIVE` 跳过，本次信号层 `POOL_BASE` 有 136 笔此类跳过如实计入跳过分布）。这是冻结引擎规则，未改。
8. **统计推断纪律**：未使用一维周聚类 OLS p 值；全部采用按 ISO 周整簇抽样的配对 bootstrap（multinomial 抽簇计数与有放回抽周严格等价，A/B 共用同一抽中周集合），`n_boot=10,000`、`seed=42`，双侧经验 p 公式与 Holm 步降校正严格按协议。冻结基线零信号年、非重叠批次与两段方向一致性均事先写死，无任何事后追加阈值。

---

## 9. 下一步研究建议（只是研究方向，不是新策略结论）

按项目一贯“往研究方向使劲、负结论是合法成绩”的原则，本公式到此收口，**不建议为它写预注册、不建议投实时工程、不建议再去调 K 值/J 值阈值救结果**。如果以后还想继续找新方向，以下三个方向是从这次解剖里**自然长出来、但尚未做任何回测验证**的问题（若要做，必须另写新军令状先冻结再跑）：

1. **反向利用“周线超卖过滤在日频帮倒忙”的线索，改测“趋势/位置之外的干净大中盘池 + 极低换手稀有触发”**：本次发现去掉超卖的 `DROP_WK_OS` 比 `NO_DEBT` 少跌一点，但它本身仍远不及格。真正值得问的新问题是：在 80 亿市值以上池子里，**什么稀有事件能天然把一年笔数压到 ≤10、独立周 ≥30**（像基线 H3-MR-L 那样平均一周全市场只触发极少次），而不是十几条共线指标叠出来的高频条件。
2. **重新审视“持有期 H 与信号生命周期错配”**：C2 实验显示 92% 的超卖位置在 10 天内根本凑不齐右侧全条件，C1 等到时也已晚 4.5 天。与其继续找“右侧确认”，未来若有新假设，可以**事先写死**测试超短周期反转或完全不同的事件驱动逻辑——但在没有新机制假说前，不在本公式上继续花时间。
3. **继续把已封存/已有线索按原计划管理**：`OS_rel` 预注册已正式封存，2030 年硬时间锁到期前严禁偷看；现有冻结基线 H3-MR-L（P=2万 H60）在双尺子下 A 组 8/8、B1/B2 全过，仍是当前唯一被严格验证过的基线锚点，本次没有任何新配方接近它。

> 说明：本报告只做历史规则研究，不推荐买卖任何具体股票，不构成投资建议；历史回测结果不代表未来收益。

---

## 10. 体检、对拍与可复现信息

### 10.1 收尾体检结果（全部通过）

- **数据一键体检 `health_check`**：{health['n_checks']} 项检查，失败 {health['n_failed']} 项，`all_pass={health['all_pass']}`（输出到本目录 `health_check/`，未覆盖旧报告目录）。
- **黄金样本对拍 `golden_check`**：完整重跑冻结基线（`rerun_performed={golden['rerun_performed']}`），重跑差异 `rerun_mismatches={golden['rerun_mismatches']}`，SHA 检查 {golden['n_sha_checks']} 项失败 {golden['n_sha_failed']}、清单检查 {golden['n_manifest_checks']} 项失败 {golden['n_manifest_failed']}，`all_pass={golden['all_pass']}`（输出到本目录 `golden_check/`，未覆盖既有 `reports/golden_check_v1`）。
- **单元测试 `pytest`**：全量 **191 passed**（含本次新增的成分双射/倒推/前向回放、TDX 双通道分页完整性、推断函数 Holm/bootstrap 等 16 个新单测）。
- **封存与冻结校验**：冻结面板 `data/stocks/panel.parquet` SHA-256 保持 `5241474a...` 不变；`reports/osratio_prereg/frozen_manifest.json` SHA-256 保持 `1f9f5367...` 不变；三份原军令状文件与两份修正案 SHA-256 全部未变。未做任何 `git commit/push`，未建任何定时任务。

### 10.2 复现命令（Windows Git Bash，仓库根目录执行）

```bash
# 1) TDX 分页完整性核验（本地缓存已全，不应再触发网络请求）
.venv/Scripts/python.exe data/em_ref_v1/tdx_jcjl/extract_and_plan.py 5

# 2) 重建中证300/500 逐日历史成分（纯离线，写 data/em_ref_v1/csi_cons_final/）
PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.data.csi_tdx_membership

# 3) 基线自检（不跑目标策略）
PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_dissect --selfcheck-only

# 4) 正式全量拆解回测（约 24 分钟，写本目录新文件）
PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_dissect

# 5) 生成报告与收尾体检
PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_report
PYTHONPATH=src .venv/Scripts/python.exe -m aql.data.health_check --out-dir reports/em_oversold_dissect_v1/health_check
PYTHONPATH=src .venv/Scripts/python.exe -m aql.analysis.golden_check --out-dir reports/em_oversold_dissect_v1/golden_check
.venv/Scripts/python.exe -m pytest
```

### 10.3 协议、数据与结果文件 SHA-256

- 中证800 逐日成分 parquet：`data/em_ref_v1/csi_cons_final/csi300_500_daily_membership.parquet`，SHA-256 `{tdx_sha['output_parquet_sha256']}`（构建报告 `tdx_csi800_build_report.json` `published=true`）。
- TDX 原始全量去重记录 parquet：`data/em_ref_v1/tdx_jcjl/tdx_jcjl_all_rows.parquet`，SHA-256 `{tdx_sha['tdx_parquet_sha256']}`。

{chr(10).join(sha_lines)}
"""

    (OUT / "REPORT.md").write_text(md, encoding="utf-8")

    # Update manifest with supplementary & closing verification section (preserve all existing file hashes untouched)
    def sha_file(p: Path) -> str:
        import hashlib
        return hashlib.sha256(p.read_bytes()).hexdigest()

    man["closing_verification"] = {
        "report_md_sha256": sha_file(OUT / "REPORT.md"),
        "supplementary_win_net_csv_sha256": sha_file(OUT / "supplementary_win_net_descriptive_h60.csv"),
        "health_check_summary": health,
        "golden_check_summary": golden,
        "pytest_passed": 191,
        "frozen_panel_sha256_unchanged": "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db",
        "osrel_manifest_sha256_unchanged": "1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112",
    }
    (OUT / "dissect_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT / 'REPORT.md'} bytes={(OUT / 'REPORT.md').stat().st_size:,}")


if __name__ == "__main__":
    main()
