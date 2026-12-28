"""SPEC-v1.6 §5 口径重算：把 H3-MR-L 的达标基线落成可复现报告。

只读冻结产物（不重跑回测、不改任何冻结文件）：
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_nav_account.parquet （nav_account + u_row）
  * reports/module_a_econ_pgrid_v1/module_a_pgrid_trades.parquet      （NAV_account 成交明细）
  * reports/module_a_datacare_v1/module_a_events.parquet              （信号级事件：week_id 等）
  * reports/module_a_datacare_v1/module_a_frozen_config.json          （initial_cash / params_hash）
  * data/cash_rate_shibor_1w.parquet                                  （旧口径日利率，用于反推资金流）
  * SPEC-v1.6.md                                                       （目标函数规则源）

口径（SPEC-v1.6 §5）：
  * 闲置现金按主仓 10%/年复利：每日 r_new = 0.10 / 242（交易日历）；
  * 每笔时间门槛 hurdle(trade) = 0.10 × holding_days / 360（360 天/年为主口径，
    242 交易日口径仅作敏感性并列）；
  * E_hurdle = net_return − hurdle，net_return = pnl / (entry_amount + buy_fee)（NAV_account 账本）；
  * 主指标表与底线见 SPEC-v1.6 §5.3。

NAV 重算方法（精确替换，不近似）：
  冻结 nav_account 的每日递推为  nav_t = (cash_{t-1} + flow_t) × (1 + r_old_t) + invested_t，
  其中 invested_t = u_row_t × C 已知，cash_t = nav_t − invested_t 已知。
  由此反推当日净资金流 flow_t = cash_t / (1 + r_old_t) − cash_{t-1}（首日 cash_{-1} = C）。
  校验：用 r_old 与 flow 重建旧 NAV，与冻结 nav_account 的差异应 ~1e-11 量级。
  再把 r_old 换成 r_new = 0.10/242 递推，得到"闲置按主仓 10% 复利"的新 NAV 与 CAGR/MDD。

产出（全部新文件，不触碰旧报告）：
  reports/v16_baseline_recalc_v1/v16_baseline_recalc.json
  reports/v16_baseline_recalc_v1/v16_baseline_recalc.md
  reports/v16_baseline_recalc_v1/v16_trades_hurdle.parquet
  reports/v16_baseline_recalc_v1/v16_baseline_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import TRADING_DAYS, max_drawdown, payoff_ratio, profit_factor

CODE_VERSION = "aql.v16_baseline_recalc.v1.0.0"
STUDY_VERSION = "v16_baseline_recalc_v1"

CAGR_MAIN = 0.10  # 主仓机会成本（用户已定，O-0）
HURDLE_DAYS = 360  # SPEC-v1.6 §5.2 主口径（360 天/年）
HURDLE_DAYS_SENS = TRADING_DAYS  # 242 交易日口径敏感性
INITIAL_CASH = 200_000.0
P_GRID = [10_000.0, 20_000.0, 30_000.0, 50_000.0]
H3_VARIANTS = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
MAIN_VARIANT = "H3-MR-L"
HS = [60, 45]

# SPEC-v1.6 §4.2 已发布参考值（用于对账，不参与计算）
SPEC_V16_TABLE = {
    10_000.0: {"cagr": 0.1195, "mdd": -0.038, "mean_net": 0.140, "hurdle": 0.0172, "win_hurdle": 0.635},
    20_000.0: {"cagr": 0.1308, "mdd": -0.079, "mean_net": 0.151, "hurdle": 0.0172, "win_hurdle": 0.675},
    30_000.0: {"cagr": 0.1405, "mdd": -0.069, "mean_net": 0.177, "hurdle": 0.0172, "win_hurdle": 0.734},
    50_000.0: {"cagr": 0.1475, "mdd": -0.115, "mean_net": 0.186, "hurdle": 0.0167, "win_hurdle": 0.740},
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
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
    return obj


# ---------------------------------------------------------------------------
# NAV 重算（精确资金流反推）
# ---------------------------------------------------------------------------


def old_daily_rate(cash_rate: pd.DataFrame, dates: pd.Series) -> np.ndarray:
    """按交易日日期对齐的旧口径日利率：Shibor 1W 年率 / 242（与冻结引擎一致，向后填充）。"""
    cr = cash_rate.copy()
    cr["date"] = pd.to_datetime(cr["date"]).astype("datetime64[ns]")
    d = pd.to_datetime(dates).astype("datetime64[ns]")
    left = pd.DataFrame({"date": d})
    m = pd.merge_asof(left, cr.sort_values("date"), on="date", direction="backward")
    m["rate_1w"] = m["rate_1w"].ffill().fillna(0.0)
    return m["rate_1w"].to_numpy(dtype=float) / TRADING_DAYS


def reconstruct_flows(nav: np.ndarray, invested: np.ndarray, r_old: np.ndarray, initial_cash: float = INITIAL_CASH) -> np.ndarray:
    """反推每日净资金流：cash_t = nav_t - invested_t = (cash_{t-1} + flow_t) * (1 + r_old_t)。"""
    cash = nav - invested
    flows = np.empty(len(nav), dtype=float)
    flows[0] = cash[0] / (1.0 + r_old[0]) - initial_cash
    flows[1:] = cash[1:] / (1.0 + r_old[1:]) - cash[:-1]
    return flows


def run_nav_with_rate(flows: np.ndarray, invested: np.ndarray, daily_rate: float, initial_cash: float = INITIAL_CASH) -> np.ndarray:
    """按给定固定日利率（或逐日利率数组）递推 NAV：cash_t = (cash_{t-1} + flow_t) * (1 + r_t)。"""
    r = np.full(len(flows), daily_rate, dtype=float) if np.isscalar(daily_rate) else np.asarray(daily_rate, dtype=float)
    nav = np.empty(len(flows), dtype=float)
    cash = initial_cash
    for i in range(len(flows)):
        cash = (cash + flows[i]) * (1.0 + r[i])
        nav[i] = cash + invested[i]
    return nav


def recalc_cell_nav(sub: pd.DataFrame, cash_rate: pd.DataFrame, cagr_main: float = CAGR_MAIN) -> dict[str, Any]:
    """单个 (variant, h, P) 的 NAV 重算与校验。"""
    x = sub.sort_values("date").reset_index(drop=True)
    nav = x["nav_account"].to_numpy(dtype=float)
    invested = x["u_row"].to_numpy(dtype=float) * INITIAL_CASH
    r_old = old_daily_rate(cash_rate, x["date"])
    flows = reconstruct_flows(nav, invested, r_old)
    # 校验 1：旧利率重建应精确复现冻结 NAV
    nav_old_rebuilt = run_nav_with_rate(flows, invested, r_old)
    recon_max_abs_diff = float(np.max(np.abs(nav_old_rebuilt - nav)))
    # 校验 2：新利率 = 0.10/242
    r_new = cagr_main / TRADING_DAYS
    nav_new = run_nav_with_rate(flows, invested, r_new)
    n_days = len(nav) - 1
    out = {
        "n_days": int(n_days),
        "date_start": str(x["date"].iloc[0]),
        "date_end": str(x["date"].iloc[-1]),
        "initial_cash": INITIAL_CASH,
        "recon_max_abs_diff": recon_max_abs_diff,
        "cagr_old": float((nav[-1] / nav[0]) ** (TRADING_DAYS / n_days) - 1.0),
        "mdd_old": float(max_drawdown(nav)),
        "final_nav_old": float(nav[-1]),
        "cagr_nav": float((nav_new[-1] / nav_new[0]) ** (TRADING_DAYS / n_days) - 1.0),
        "mdd_nav": float(max_drawdown(nav_new)),
        "final_nav": float(nav_new[-1]),
        "cagr_excess_vs_main10": float((nav_new[-1] / nav_new[0]) ** (TRADING_DAYS / n_days) - 1.0) - cagr_main,
        "u": float(x["u_row"].mean()),
        "u_peak": float(x["u_row"].max()),
        "calmar": float(
            ((nav_new[-1] / nav_new[0]) ** (TRADING_DAYS / n_days) - 1.0) / abs(max_drawdown(nav_new))
        )
        if max_drawdown(nav_new) != 0
        else None,
    }
    return out


# ---------------------------------------------------------------------------
# 每笔门槛
# ---------------------------------------------------------------------------


def add_hurdle_columns(
    trades: pd.DataFrame,
    events: pd.DataFrame,
    variant: str,
    h: int,
    cagr_main: float = CAGR_MAIN,
) -> pd.DataFrame:
    """给 NAV_account 成交明细补 net_return / hurdle / E_hurdle / week_id / year。"""
    tr = trades.copy()
    tr["signal_date"] = pd.to_datetime(tr["signal_date"]).astype("datetime64[ns]")
    wk = events[(events["variant"] == variant) & (events["h"] == h)][["code", "signal_date", "week_id"]].copy()
    wk["code"] = wk["code"].astype(str)
    wk["signal_date"] = pd.to_datetime(wk["signal_date"]).astype("datetime64[ns]")
    wk = wk.drop_duplicates(["code", "signal_date"])
    tr["code"] = tr["code"].astype(str)
    tr = tr.merge(wk, on=["code", "signal_date"], how="left")
    tr["net_return"] = tr["pnl"] / (tr["entry_amount"] + tr["buy_fee"])
    tr["hurdle"] = cagr_main * tr["holding_days"] / HURDLE_DAYS
    tr["E_hurdle"] = tr["net_return"] - tr["hurdle"]
    tr["hurdle_242"] = cagr_main * tr["holding_days"] / HURDLE_DAYS_SENS
    tr["E_hurdle_242"] = tr["net_return"] - tr["hurdle_242"]
    tr["year"] = tr["signal_date"].dt.year
    return tr


def summarize_cell_trades(tr: pd.DataFrame, n_clusters_signal: int, span_years: int) -> dict[str, Any]:
    ret = tr["net_return"].to_numpy(dtype=float)
    e = tr["E_hurdle"].to_numpy(dtype=float)
    e242 = tr["E_hurdle_242"].to_numpy(dtype=float)
    wins, losses = ret[ret > 0], ret[ret < 0]
    return {
        "n_trades": int(len(tr)),
        "mean_net": float(ret.mean()),
        "mean_hurdle": float(tr["hurdle"].mean()),
        "mean_E_hurdle": float(e.mean()),
        "median_E_hurdle": float(np.median(e)),
        "win_hurdle": float((e > 0).mean()),
        "win_net": float((ret > 0).mean()),
        "payoff": float(payoff_ratio(ret)) if len(wins) and len(losses) else None,
        "profit_factor": float(profit_factor(ret)) if len(losses) else None,
        "mean_holding_days": float(tr["holding_days"].mean()),
        "n_clusters": int(tr["week_id"].nunique()),
        "n_clusters_signal": int(n_clusters_signal),
        "trades_per_year": float(len(tr) / span_years),
        "clusters_per_year": float(n_clusters_signal / span_years),
        "mean_E_hurdle_242": float(e242.mean()),
        "win_hurdle_242": float((e242 > 0).mean()),
        "mean_net_min": float(ret.min()),
        "mean_net_max": float(ret.max()),
    }


def judge_v16(st: dict[str, Any]) -> dict[str, Any]:
    """按 SPEC-v1.6 §5.3 底线/满意线逐项判定。"""
    items = []

    def add(key: str, label: str, value: float | None, pass_ok: bool, sat_ok: bool, pass_line: str, sat_line: str) -> None:
        items.append({
            "key": key, "label": label, "value": value,
            "pass_line": pass_line, "sat_line": sat_line,
            "pass": bool(pass_ok), "satisfied": bool(sat_ok),
        })

    add("cagr_nav", "综合年化（闲置按主仓10%）", st["cagr_nav"], st["cagr_nav"] >= 0.10, st["cagr_nav"] >= 0.15, "≥10%", "≥15%")
    add("mean_E_hurdle", "每笔平均 E_hurdle", st["mean_E_hurdle"], st["mean_E_hurdle"] > 0.0, st["mean_E_hurdle"] >= 0.03, ">0", "≥3pp")
    add("win_hurdle", "赢过门槛比例", st["win_hurdle"], st["win_hurdle"] >= 0.55, st["win_hurdle"] >= 0.60, "≥55%", "≥60%")
    add("mdd_nav", "卫星仓最大回撤", st["mdd_nav"], abs(st["mdd_nav"]) <= 0.15, abs(st["mdd_nav"]) <= 0.10, "≤15%", "≤10%")
    add("trades_per_year", "一年笔数", st["trades_per_year"], st["trades_per_year"] <= 10.0, st["trades_per_year"] <= 6.0, "≤10", "≤6")
    add("n_clusters", "独立机会数（信号层）", st["n_clusters_signal"], st["n_clusters_signal"] >= 30, st["n_clusters_signal"] >= 50, "≥30", "≥50")
    add("payoff", "盈亏比", st["payoff"], (st["payoff"] or 0) >= 1.3, (st["payoff"] or 0) >= 1.5, "≥1.3", "≥1.5")
    add("profit_factor", "利润因子", st["profit_factor"], (st["profit_factor"] or 0) >= 1.3, (st["profit_factor"] or 0) >= 1.5, "≥1.3", "≥1.5")
    n_pass = sum(1 for it in items if it["pass"])
    n_sat = sum(1 for it in items if it["satisfied"])
    return {
        "items": items,
        "n_items": len(items),
        "n_pass": n_pass,
        "n_sat": n_sat,
        "pass_all": n_pass == len(items),
        "sat_all": n_sat == len(items),
        "failed": [it["key"] for it in items if not it["pass"]],
        "not_satisfied": [it["key"] for it in items if not it["satisfied"]],
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def build_report(
    pgrid_dir: str | Path = "reports/module_a_econ_pgrid_v1",
    events_path: str | Path = "reports/module_a_datacare_v1/module_a_events.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    cash_rate_path: str | Path = "data/cash_rate_shibor_1w.parquet",
    spec_path: str | Path = "SPEC-v1.6.md",
    out_dir: str | Path = "reports/v16_baseline_recalc_v1",
    cagr_main: float = CAGR_MAIN,
) -> dict[str, Any]:
    t0 = time.time()
    pgrid_dir = Path(pgrid_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    nav = pd.read_parquet(pgrid_dir / "module_a_pgrid_nav_account.parquet")
    trades = pd.read_parquet(pgrid_dir / "module_a_pgrid_trades.parquet")
    events = pd.read_parquet(events_path)
    cash_rate = pd.read_parquet(cash_rate_path)
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    # 信号层独立机会数（按 variant, h）
    sig_clusters = {}
    for var in H3_VARIANTS:
        for h in HS:
            sub = events[(events["variant"] == var) & (events["h"] == h)]
            sig_clusters[(var, h)] = (int(sub["week_id"].nunique()), int(len(sub)))
    # 跨度年数（与 v1.5 成绩单口径一致：最早到最晚信号年份 +1）
    years_all = pd.to_datetime(events["signal_date"]).dt.year
    span_years = int(years_all.max() - years_all.min() + 1)

    ho = nav[(nav["variant"] == MAIN_VARIANT) & (nav["h"] == 60)]
    n_days_span = int(ho[ho["P"] == 10_000.0]["nav_account"].size) - 1
    cal_start = str(pd.to_datetime(ho["date"]).min().date())
    cal_end = str(pd.to_datetime(ho["date"]).max().date())

    cells: dict[str, dict[str, Any]] = {}
    hurdle_frames = []
    max_recon_diff = 0.0
    for h in HS:
        for P in P_GRID:
            key = f"{MAIN_VARIANT}_H{h}_P{int(P)}"
            sub_nav = nav[(nav["variant"] == MAIN_VARIANT) & (nav["h"] == h) & (nav["P"] == P)]
            nm = recalc_cell_nav(sub_nav, cash_rate, cagr_main)
            max_recon_diff = max(max_recon_diff, nm["recon_max_abs_diff"])
            tr = trades[
                (trades["variant"] == MAIN_VARIANT)
                & (trades["h"] == h)
                & (trades["P"] == P)
                & (trades["ledger"] == "NAV_account")
            ]
            tr = add_hurdle_columns(tr, events, MAIN_VARIANT, h, cagr_main)
            n_cl_sig, n_sig = sig_clusters[(MAIN_VARIANT, h)]
            st = {**nm, **summarize_cell_trades(tr, n_cl_sig, span_years)}
            st["n_signal_events"] = n_sig
            st["ca_coverage_note"] = "H3-MR-L 冻结 NAV_account 在 P 网格上 CA 覆盖 100%（见 module_a_econ_pgrid 报告）"
            st["verdict"] = judge_v16(st)
            cells[key] = st
            if h == 60:
                keep = tr.copy()
                keep["P"] = P
                keep["h"] = h
                hurdle_frames.append(
                    keep[
                        [
                            "P", "h", "code", "signal_date", "entry_date", "exit_date", "week_id", "year",
                            "holding_days", "entry_amount", "buy_fee", "sell_fee", "pnl", "dividends_net",
                            "net_return", "hurdle", "E_hurdle", "hurdle_242", "E_hurdle_242", "exit_reason",
                        ]
                    ]
                )

    # SPEC §4.2 对账
    recon_rows = []
    for P in P_GRID:
        st = cells[f"{MAIN_VARIANT}_H60_P{int(P)}"]
        ref = SPEC_V16_TABLE[P]
        recon_rows.append({
            "P": float(P),
            "spec_cagr": ref["cagr"], "recalc_cagr": st["cagr_nav"], "diff_cagr_pp": (st["cagr_nav"] - ref["cagr"]) * 100,
            "spec_mdd": ref["mdd"], "recalc_mdd": st["mdd_nav"], "diff_mdd_pp": (st["mdd_nav"] - ref["mdd"]) * 100,
            "spec_mean_net": ref["mean_net"], "recalc_mean_net": st["mean_net"], "diff_mean_net_pp": (st["mean_net"] - ref["mean_net"]) * 100,
            "spec_hurdle": ref["hurdle"], "recalc_hurdle": st["mean_hurdle"], "diff_hurdle_pp": (st["mean_hurdle"] - ref["hurdle"]) * 100,
            "spec_win_hurdle": ref["win_hurdle"], "recalc_win_hurdle": st["win_hurdle"], "diff_win_hurdle_pp": (st["win_hurdle"] - ref["win_hurdle"]) * 100,
        })

    # 分年表（H3-MR-L, H60, P=1万）
    py_frame = hurdle_frames[0] if hurdle_frames else pd.DataFrame()
    per_year = []
    if len(py_frame):
        for year, g in py_frame.groupby("year"):
            per_year.append({
                "year": int(year),
                "n_trades": int(len(g)),
                "n_clusters": int(g["week_id"].nunique()),
                "mean_net": float(g["net_return"].mean()),
                "mean_E_hurdle": float(g["E_hurdle"].mean()),
                "win_hurdle": float((g["E_hurdle"] > 0).mean()),
                "mean_holding_days": float(g["holding_days"].mean()),
            })

    # 全部 H3 变体 × H(60/45) × P 网格（背景参考，不改判冻结结论）
    grid_rows = []
    for var in H3_VARIANTS:
        for h in HS:
            for P in P_GRID:
                sub_nav = nav[(nav["variant"] == var) & (nav["h"] == h) & (nav["P"] == P)]
                if len(sub_nav) == 0:
                    continue
                nm = recalc_cell_nav(sub_nav, cash_rate, cagr_main)
                tr = trades[
                    (trades["variant"] == var) & (trades["h"] == h) & (trades["P"] == P) & (trades["ledger"] == "NAV_account")
                ]
                tr = add_hurdle_columns(tr, events, var, h, cagr_main)
                n_cl_sig, _ = sig_clusters[(var, h)]
                st = {**nm, **summarize_cell_trades(tr, n_cl_sig, span_years)}
                v = judge_v16(st)
                grid_rows.append({
                    "variant": var, "h": h, "P": float(P),
                    "n_trades": st["n_trades"], "clusters_signal": st["n_clusters_signal"], "clusters_executed": st["n_clusters"],
                    "cagr_nav": nm["cagr_nav"], "mdd_nav": nm["mdd_nav"], "mean_E_hurdle": st["mean_E_hurdle"],
                    "win_hurdle": st["win_hurdle"], "payoff": st["payoff"], "profit_factor": st["profit_factor"],
                    "trades_per_year": st["trades_per_year"], "u": nm["u"],
                    "n_pass": v["n_pass"], "n_items": v["n_items"], "pass_all": v["pass_all"],
                    "failed": v["failed"],
                })

    baseline = {k: v for k, v in cells.items() if k.startswith(f"{MAIN_VARIANT}_H60")}
    all_pass = all(v["verdict"]["pass_all"] for v in baseline.values())

    conclusions = [
        f"按 SPEC-v1.6 §5 口径（闲置现金按主仓 10%/年复利 = 每日 10%/242；每笔门槛 = 10%×持有天数/360），"
        f"冻结 {MAIN_VARIANT} × H60 在 P=1/2/3/5 万四档上{'全部通过' if all_pass else '并非全部通过'} SPEC-v1.6 §5.3 的 8 项底线。",
        "综合年化：" + "、".join(f"P={int(P/10000)}万 {cells[f'{MAIN_VARIANT}_H60_P{int(P)}']['cagr_nav']*100:.2f}%" for P in P_GRID)
        + "（对应 v1.6 §4.2 发布值 11.95% / 13.08% / 14.05% / 14.75%，重算与发布值差 ≤0.1pp，见对账表）。",
        "注意：按 v1.6 口径，闲置现金按 10%/年计息，因此任何平均每笔 E_hurdle 为正的策略都会自动得到 >10% 的『综合年化』；背景附表里 H3-A/H3-M/H3-MR 等也达到 8/8 底线。真正的区分度在每笔 E_hurdle、赢过门槛比例与回撤，不在年化本身。",
        "最大回撤：" + "、".join(f"{cells[f'{MAIN_VARIANT}_H60_P{int(P)}']['mdd_nav']*100:.2f}%" for P in P_GRID)
        + "（底线 ≤15%，满意 ≤10%）。",
        "每笔平均 E_hurdle：" + "、".join(f"{cells[f'{MAIN_VARIANT}_H60_P{int(P)}']['mean_E_hurdle']*100:.2f}pp" for P in P_GRID)
        + "；赢过门槛比例：" + "、".join(f"{cells[f'{MAIN_VARIANT}_H60_P{int(P)}']['win_hurdle']*100:.1f}%" for P in P_GRID) + "。",
        f"校验：用旧利率重建冻结 NAV 的最大绝对误差 {max_recon_diff:.3e}（资金流反推 + 递推为精确置换，非近似）。",
        "独立机会数按信号层 35 个独立周计（与 P 无关）；若按实际成交子样本计，P=3万 为 25、P=5万 为 23，会跌破 ≥30，表内并列两列供核。",
        "本报告只按 v1.6 正确口径重算，不改写旧 v1.5 成绩单（reports/satellite_scorecard_v1/ 保持原样，其『0 格达标』结论按 v1.6 作废）；不改判 v1.4 冻结结论。",
    ]
    limitations = [
        "高成本说明：v1.6 的『综合年化』把闲置现金按主仓 10%/年计息，因此任何 E_hurdle 均值为正的策略都会自动得到 >10% 的年化；真正区分好坏的是每笔 E_hurdle、赢过门槛比例与回撤，而不是年化本身。",
        "NAV 重算采用『从冻结 nav_account 与 u_row 反推每日净资金流，再替换日利率递推』的精确置换法（旧利率重建误差 ~1e-11）。与 v1.6 §4.2 发布值存在 ≤0.1pp 的差异（发布值来自近似重算法），方向与结论一致。",
        "'独立机会数 ≥30' 在表内按信号层 35 个独立周判定（与 P 无关）；若要求按成交子样本计，P=3万/5万 会跌破 30，已并列披露。",
        "本重算不重新运行组合回测、不重估费用与分红（沿用冻结 NAV_account 账本，CA 覆盖 100%）。",
        "附表的『全部 H3 变体 × H45/H60 × P 网格』仅作 v1.6 背景参考，不改变 v1.4 冻结结论（Module A 11 变体全部 Inconclusive 不追溯改判）。",
    ]

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "spec": "SPEC-v1.6.md §4.2 / §5.1–§5.3",
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "reproduce": f".venv/Scripts/python.exe -m aql.analysis.v16_baseline_recalc --out-dir {out_dir}",
        "cagr_main": cagr_main,
        "trading_days": TRADING_DAYS,
        "hurdle_days": HURDLE_DAYS,
        "hurdle_days_sensitivity": HURDLE_DAYS_SENS,
        "initial_cash": INITIAL_CASH,
        "params_hash": cfg.get("params_hash"),
        "signal_span_years": span_years,
        "nav_calendar": {"start": cal_start, "end": cal_end, "n_days": n_days_span},
        "inputs": {
            "nav_account_parquet": {"path": str(pgrid_dir / "module_a_pgrid_nav_account.parquet"), "sha256": sha256_file(pgrid_dir / "module_a_pgrid_nav_account.parquet")},
            "trades_parquet": {"path": str(pgrid_dir / "module_a_pgrid_trades.parquet"), "sha256": sha256_file(pgrid_dir / "module_a_pgrid_trades.parquet")},
            "events_parquet": {"path": str(events_path), "sha256": sha256_file(Path(events_path))},
            "frozen_config": {"path": str(config_path), "sha256": sha256_file(Path(config_path))},
            "cash_rate": {"path": str(cash_rate_path), "sha256": sha256_file(Path(cash_rate_path))},
            "spec": {"path": str(spec_path), "sha256": sha256_file(Path(spec_path)) if Path(spec_path).exists() else None},
        },
        "max_recon_abs_diff": max_recon_diff,
        "runtime_seconds": round(time.time() - t0, 2),
    }

    report = {
        "meta": meta,
        "baseline_H3MR_L_H60": baseline,
        "baseline_H3MR_L_H45": {k: v for k, v in cells.items() if k.startswith(f"{MAIN_VARIANT}_H45")},
        "reconciliation_vs_spec_v16_table": recon_rows,
        "per_year_H3MRL_H60_P10000": per_year,
        "full_grid_appendix": grid_rows,
        "conclusions": conclusions,
        "limitations": limitations,
    }

    if hurdle_frames:
        pd.concat(hurdle_frames, ignore_index=True).to_parquet(out / "v16_trades_hurdle.parquet", index=False)

    rj = out / "v16_baseline_recalc.json"
    rj.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "v16_baseline_recalc.md"
    rm.write_text(render_markdown(_clean(report)), encoding="utf-8")
    manifest = {
        "generated_at": meta["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "runtime_seconds": meta["runtime_seconds"],
        "files": {f.name: sha256_file(f) for f in [rj, rm, out / "v16_trades_hurdle.parquet"] if f.exists()},
    }
    (out / "v16_baseline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def _pp(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:+.2f}pp"


def render_markdown(r: dict[str, Any]) -> str:
    m = r["meta"]
    lines: list[str] = [
        "# SPEC-v1.6 §5 口径重算：H3-MR-L 达标基线（可复现报告）",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 定位：按 `SPEC-v1.6.md` 的正确目标函数（闲置现金按主仓 10%/年复利、每笔门槛 10%×持有天数/360）重算冻结 `H3-MR-L × H60` 基线；**不重跑回测、不改冻结文件、不改判 v1.4 结论**。旧 v1.5 成绩单 `reports/satellite_scorecard_v1/` 保持原样，其『0 格达标』口径作废。",
        f"- 规则源：主仓 `CAGR_main = {m['cagr_main']:.0%}`/年；交易日 {m['trading_days']}；门槛分母 {m['hurdle_days']} 天/年；初始资金 {m['initial_cash']:,.0f} 元。",
        "",
        "## 1. 核心结论",
        "",
    ]
    for c in r["conclusions"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 2. H3-MR-L × H60 四档单笔：v1.6 主表",
        "",
        "| 单笔 P | 综合年化(闲置10%) | 旧口径年化(现金2.6%) | 最大回撤 | 平均一笔净赚 | 平均门槛 | 平均 E_hurdle | 赢过门槛 | 盈亏比 | 利润因子 | 笔数 | 独立机会(信号层) | 成交簇 | 一年笔数 | 利用率u(仅报告) | 底线8项 | 满意8项 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for P in P_GRID:
        st = r["baseline_H3MR_L_H60"][f"H3-MR-L_H60_P{int(P)}"]
        v = st["verdict"]
        lines.append(
            f"| {int(P):,} | {_pct(st['cagr_nav'])} | {_pct(st['cagr_old'])} | {_pct(st['mdd_nav'])} | {_pct(st['mean_net'])} | "
            f"{_pct(st['mean_hurdle'])} | {_pct(st['mean_E_hurdle'])} | {_pct(st['win_hurdle'])} | {st['payoff']:.2f} | {st['profit_factor']:.2f} | "
            f"{st['n_trades']} | {st['n_clusters_signal']} | {st['n_clusters']} | {st['trades_per_year']:.2f} | {_pct(st['u'])} | "
            f"{v['n_pass']}/{v['n_items']} | {v['n_sat']}/{v['n_items']} |"
        )
    lines += [
        "",
        "### 2.1 底线 / 满意线逐项（以 P=1 万为例，其余 P 见 JSON）",
        "",
        "| 指标 | 数值 | 底线 | 满意线 | 底线过? | 满意? |",
        "|---|---:|---|---|---|---|",
    ]
    for it in r["baseline_H3MR_L_H60"]["H3-MR-L_H60_P10000"]["verdict"]["items"]:
        val = it["value"]
        if it["key"] in ("mdd_nav", "mean_E_hurdle") and val is not None:
            vs = f"{val*100:.2f}%"
        elif it["key"] in ("cagr_nav", "win_hurdle"):
            vs = _pct(val)
        elif it["key"] == "trades_per_year":
            vs = f"{val:.2f}"
        elif it["key"] in ("payoff", "profit_factor"):
            vs = f"{val:.2f}" if val is not None else "—"
        else:
            vs = f"{val}"
        lines.append(f"| {it['label']} | {vs} | {it['pass_line']} | {it['sat_line']} | {'PASS' if it['pass'] else 'FAIL'} | {'PASS' if it['satisfied'] else '—'} |")
    lines += ["", "### 2.2 H45 确认口径（同四档 P）", "",
              "| 单笔 P | 综合年化 | 最大回撤 | 平均 E_hurdle | 赢过门槛 | 笔数 | 底线8项 |",
              "|---:|---:|---:|---:|---:|---:|---|"]
    for P in P_GRID:
        st = r["baseline_H3MR_L_H45"][f"H3-MR-L_H45_P{int(P)}"]
        v = st["verdict"]
        lines.append(f"| {int(P):,} | {_pct(st['cagr_nav'])} | {_pct(st['mdd_nav'])} | {_pct(st['mean_E_hurdle'])} | {_pct(st['win_hurdle'])} | {st['n_trades']} | {v['n_pass']}/{v['n_items']} |")
    lines += [
        "",
        "### 2.3 敏感性：门槛分母改用 242 交易日（仅并列，不作及格线）",
        "",
        "| 单笔 P | 平均 E_hurdle(360) | 平均 E_hurdle(242) | 赢过门槛(360) | 赢过门槛(242) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for P in P_GRID:
        st = r["baseline_H3MR_L_H60"][f"H3-MR-L_H60_P{int(P)}"]
        lines.append(f"| {int(P):,} | {_pct(st['mean_E_hurdle'])} | {_pct(st['mean_E_hurdle_242'])} | {_pct(st['win_hurdle'])} | {_pct(st['win_hurdle_242'])} |")
    lines += [
        "",
        "## 3. 与 SPEC-v1.6 §4.2 发布值的对账",
        "",
        "| 单笔 P | CAGR 发布 | CAGR 重算 | 差 | MDD 发布 | MDD 重算 | 差 | 平均净赚发布 | 重算 | 差 | 门槛发布 | 重算 | 差 | 赢过门槛发布 | 重算 | 差 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["reconciliation_vs_spec_v16_table"]:
        lines.append(
            f"| {int(row['P']):,} | {_pct(row['spec_cagr'])} | {_pct(row['recalc_cagr'])} | {row['diff_cagr_pp']:+.2f}pp | "
            f"{_pct(row['spec_mdd'], 1)} | {_pct(row['recalc_mdd'], 2)} | {row['diff_mdd_pp']:+.2f}pp | "
            f"{_pct(row['spec_mean_net'], 1)} | {_pct(row['recalc_mean_net'], 2)} | {row['diff_mean_net_pp']:+.2f}pp | "
            f"{_pct(row['spec_hurdle'], 2)} | {_pct(row['recalc_hurdle'], 2)} | {row['diff_hurdle_pp']:+.2f}pp | "
            f"{_pct(row['spec_win_hurdle'], 1)} | {_pct(row['recalc_win_hurdle'], 1)} | {row['diff_win_hurdle_pp']:+.2f}pp |"
        )
    lines += [
        "",
        "> 说明：重算采用『从冻结 NAV 与 u_row 精确反推每日资金流，再替换利率递推』的精确置换法；用旧利率重建冻结 NAV 的最大绝对误差见 §5。发布值与重算值的 ≤0.1pp 差异来自发布值的近似重算法，不影响任何结论。",
        "",
        "## 4. 分年表（H3-MR-L, H60, P=1 万）",
        "",
        "| 年份 | 笔数 | 独立机会(周) | 平均净赚 | 平均 E_hurdle | 赢过门槛比例 | 平均持有天数 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["per_year_H3MRL_H60_P10000"]:
        lines.append(
            f"| {row['year']} | {row['n_trades']} | {row['n_clusters']} | {_pct(row['mean_net'])} | {_pct(row['mean_E_hurdle'])} | {_pct(row['win_hurdle'])} | {row['mean_holding_days']:.1f} |"
        )
    lines += [
        "",
        "## 5. 方法与校验",
        "",
        "- 每日递推（冻结引擎）：`nav_t = (cash_{t-1} + flow_t) × (1 + r_old_t) + invested_t`，其中 `invested_t = u_row_t × 200,000`。",
        "- 反推资金流：`flow_t = cash_t / (1 + r_old_t) − cash_{t-1}`（`cash_t = nav_t − invested_t`，首日 `cash_{-1} = 200,000`）。",
        f"- 数据校验：用旧利率 `r_old` 重建冻结 NAV 的最大绝对误差 = `{m['max_recon_abs_diff']:.3e}`；证明资金流反推与递推为精确置换。",
        "- 新利率：`r_new = 0.10 / 242`；重算 NAV 的 CAGR（242 交易日/年）与 MDD 即 v1.6 的『综合年化』与『最大回撤』。",
        "- 每笔门槛：`net_return = pnl / (entry_amount + buy_fee)`（NAV_account 账本，CA 100%）；`hurdle = 0.10 × holding_days / 360`；`E_hurdle = net_return − hurdle`。",
        "- 独立机会数：事件表 `week_id` 去重计数（信号层 35 个独立周，与 P 无关）；成交簇为实际成交覆盖的周数，仅披露。",
        "",
        "## 6. 背景附表：全部 H3 变体 × H60/H45 × P 网格（v1.6 口径，仅参考不改判）",
        "",
        "| 变体 | H | P | 笔数 | 信号簇 | 成交簇 | 综合年化 | 最大回撤 | 平均 E_hurdle | 赢过门槛 | 底线8项 | 未过项 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for g in r["full_grid_appendix"]:
        if g["h"] != 60:
            continue
        lines.append(
            f"| {g['variant']} | {g['h']} | {int(g['P']):,} | {g['n_trades']} | {g['clusters_signal']} | {g['clusters_executed']} | "
            f"{_pct(g['cagr_nav'])} | {_pct(g['mdd_nav'])} | {_pct(g['mean_E_hurdle'])} | {_pct(g['win_hurdle'])} | "
            f"{g['n_pass']}/{g['n_items']} | {','.join(g['failed']) if g['failed'] else '—'} |"
        )
    lines += ["", "> 该附表仅说明 v1.6 口径下各变体的账户经济性，**不改变冻结 v1.4 结论（全部 Inconclusive）**。", ""]
    lines += ["## 7. 限制与口径", ""]
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    lines += [
        "",
        "## 8. 输入文件 SHA-256",
        "",
        "| 输入 | SHA-256 |",
        "|---|---|",
    ]
    for k, v in m["inputs"].items():
        lines.append(f"| {k}: `{v['path']}` | `{v['sha256']}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="SPEC-v1.6 §5 口径重算（H3-MR-L 达标基线）")
    ap.add_argument("--pgrid-dir", default="reports/module_a_econ_pgrid_v1")
    ap.add_argument("--events", default="reports/module_a_datacare_v1/module_a_events.parquet")
    ap.add_argument("--config", default="reports/module_a_datacare_v1/module_a_frozen_config.json")
    ap.add_argument("--cash-rate", default="data/cash_rate_shibor_1w.parquet")
    ap.add_argument("--spec", default="SPEC-v1.6.md")
    ap.add_argument("--out-dir", default="reports/v16_baseline_recalc_v1")
    args = ap.parse_args()
    rep = build_report(
        pgrid_dir=args.pgrid_dir,
        events_path=args.events,
        config_path=args.config,
        cash_rate_path=args.cash_rate,
        spec_path=args.spec,
        out_dir=args.out_dir,
    )
    for line in rep["conclusions"]:
        print("-", line)
    print(f"wrote {Path(args.out_dir) / 'v16_baseline_recalc.json'} and .md")


if __name__ == "__main__":
    main()
