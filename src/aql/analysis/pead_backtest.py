"""PEAD 预注册 v1 第一次回测（SPEC-prereg-pead-v1-draft.md 的规则，未封存）。

规则（按草稿写死）：
  * 事件：东财业绩预告（归母净利润），正面类型（预增/略增/扭亏/续盈），
    0 <= 公告日期 - 报告期末 <= 60 自然日，主板非 ST，公告日后第一个交易日开盘可买；
  * 选股：每个自然季度按 change_pct 降序取 top 2（同日同票只留 1 条），一年 ≤8 个信号；
  * 执行：公告日后第一个交易日开盘买，持有 60 个交易日到期收盘卖（跌停顺延同冻结引擎）；
  * 账户：P=2 万、最多 10 仓、初始 20 万、闲置现金 10%/242 日复利、冻结费率；
  * 记账：NAV_account（CA 分红送转、按持有自然日分档计税）；CA 覆盖 100%；
  * 检验：1 个主检验（平均 E_hurdle > 0），按信号周整簇自助法 10,000 次（seed 42）。

输出：reports/pead_backtest_v1/
"""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import load_actions
from ..data.health_check import sha256_file
from ..fees import FeeModel
from ..metrics import TRADING_DAYS, max_drawdown, payoff_ratio, profit_factor
from .r3_engine import leg_ca_plan
from .v16_baseline_recalc import judge_v16

CODE_VERSION = "aql.pead_backtest.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
EVENTS_PATH = ROOT / "data" / "pead" / "pead_events.parquet"
PANEL_PATH = ROOT / "data" / "stocks" / "panel.parquet"
CA_DIRS = [
    ROOT / "data" / "stocks" / "corporate_actions_all",
    ROOT / "data" / "stocks" / "corporate_actions_g1_extra",
    ROOT / "data" / "stocks" / "corporate_actions_pead_extra",
]
OUT_DIR = ROOT / "reports" / "pead_backtest_v1"

P = 20_000.0
MAX_POSITIONS = 10
INITIAL_CASH = 200_000.0
HOLD = 60
CAGR_MAIN = 0.10
HURDLE_DAYS = 360
SPAN_YEARS = 17
N_BOOT = 10_000
SEED = 42
POS_TYPES = ("预增", "略增", "扭亏", "续盈")
DELTA_LO, DELTA_HI = 0, 60
TOP_K = 2

PANEL_COLS = ["code", "date", "open", "close", "adj_close", "limit_down_close", "prev_close", "limit_pct", "is_st", "is_main_board", "tradestatus", "one_word_board", "limit_up_open", "float_mcap"]


def build_signals(events_path: Path = EVENTS_PATH) -> pd.DataFrame:
    ev = pd.read_parquet(events_path)
    ev["code"] = ev["code"].astype(str).str.zfill(6)
    ev["delta"] = (ev["announce_date"] - ev["report_period"]).dt.days
    t = ev[
        ev["tradable"]
        & ev["forecast_type"].isin(POS_TYPES)
        & (ev["delta"] >= DELTA_LO)
        & (ev["delta"] <= DELTA_HI)
    ].copy()
    t["quarter"] = t["announce_date"].dt.to_period("Q").astype(str)
    t = t.sort_values(["quarter", "change_pct", "code"], ascending=[True, False, True])
    sel = t.groupby("quarter", sort=False).head(TOP_K).copy()
    sel = sel.drop_duplicates(subset=["quarter", "code"], keep="first")
    sel = sel.sort_values(["announce_date", "code"]).reset_index(drop=True)
    sel["week_id"] = (
        sel["announce_date"].dt.isocalendar().year.astype(str)
        + "-W"
        + sel["announce_date"].dt.isocalendar().week.astype(str).str.zfill(2)
    )
    return sel


def load_ca() -> tuple[dict[str, pd.DataFrame], set[str], dict[str, Any]]:
    frames, cached, meta = [], set(), {}
    for d in CA_DIRS:
        mp = d / "corporate_actions_manifest.json"
        ap = d / "corporate_actions.parquet"
        if not ap.exists():
            meta[d.name] = {"exists": False}
            continue
        df = load_actions(ap)
        frames.append(df)
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            cached |= set(m.get("codes_cached", []))
        meta[d.name] = {"exists": True, "rows": int(len(df))}
    all_actions = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["code", "ex_date", "record_date"], keep="first")
    by_code = {str(c): g for c, g in all_actions.groupby("code", sort=False)}
    meta["combined_codes_cached"] = len(cached)
    return by_code, cached, meta


def cluster_boot(values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = pd.unique(clusters)
    idx_by = {c: np.where(clusters == c)[0] for c in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(len(uniq), size=len(uniq), replace=True)
        vals = np.concatenate([values[idx_by[uniq[j]]] for j in draw])
        means[b] = vals.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_pos = float((means > 0).mean())
    p_neg = float((means < 0).mean())
    p_two = min(1.0, 2.0 * (min(p_pos, p_neg) + 1.0 / n_boot))
    return {
        "mean": float(values.mean()),
        "ci95": [float(lo), float(hi)],
        "p_two_sided": float(p_two),
        "p_gt_zero": p_pos,
        "n_clusters": int(len(uniq)),
        "n_obs": int(len(values)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def run() -> dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sig = build_signals()
    codes = sorted(sig["code"].unique())

    panel = pd.read_parquet(PANEL_PATH, columns=PANEL_COLS, filters=[("code", "in", codes)])
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["code"] = panel["code"].astype(str)
    cal = np.sort(pd.read_parquet(PANEL_PATH, columns=["date"])["date"].astype("datetime64[ns]").unique())
    cal_pos = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    n_cal = len(cal)

    code_arrays: dict[str, dict[str, Any]] = {}
    for code, g in panel.sort_values(["code", "date"]).groupby("code", sort=False):
        g = g.reset_index(drop=True)
        pos = np.array([cal_pos[pd.Timestamp(d)] for d in g["date"]], dtype=np.int64)
        has_bar = np.zeros(n_cal, dtype=bool)
        has_bar[pos] = True
        arr = {
            "cal": pos,
            "has_bar": has_bar,
            "open": np.full(n_cal, np.nan),
            "close": np.full(n_cal, np.nan),
            "adj_close": np.full(n_cal, np.nan),
            "limit_down_close": np.zeros(n_cal, dtype=bool),
            "limit_down_open": np.zeros(n_cal, dtype=bool),
        }
        arr["open"][pos] = g["open"].to_numpy(float)
        arr["close"][pos] = g["close"].to_numpy(float)
        arr["adj_close"][pos] = g["adj_close"].to_numpy(float)
        arr["limit_down_close"][pos] = g["limit_down_close"].fillna(False).to_numpy(bool)
        ldo = g["open"].to_numpy(float) <= g["prev_close"].to_numpy(float) * (1.0 - g["limit_pct"].to_numpy(float)) + 0.005
        arr["limit_down_open"][pos] = np.where(np.isfinite(ldo), ldo, False).astype(bool)
        code_arrays[code] = arr

    actions_by_code, ca_cached, ca_meta = load_ca()
    fee = FeeModel()
    r_daily = CAGR_MAIN / TRADING_DAYS

    def next_true(mask: np.ndarray, start: int) -> int:
        idx = np.flatnonzero(mask[start:])
        return int(start + idx[0]) if len(idx) else n_cal

    signals: list[dict[str, Any]] = []
    skip: Counter = Counter()
    for i, row in sig.iterrows():
        code = row["code"]
        arr = code_arrays.get(code)
        entry_cal = cal_pos[pd.Timestamp(row["buy_date"])]
        if arr is None or not arr["has_bar"][entry_cal]:
            skip["NO_BAR"] += 1
            continue
        entry_open = float(arr["open"][entry_cal])
        s0 = int(np.floor(P / (entry_open * 100.0))) * 100
        if s0 <= 0:
            skip["LOT_TOO_EXPENSIVE"] += 1
            continue
        entry_date = pd.Timestamp(cal[entry_cal]).normalize()
        entry_amount = float(s0) * entry_open
        buy_fee = float(fee.cost("BUY", entry_amount, entry_date.date(), "stock").total)

        k0 = entry_cal + HOLD
        if k0 >= n_cal:
            skip["DATA_END"] += 1
            continue
        x = next_true(arr["has_bar"], k0)
        steps = 0
        while x < n_cal and arr["limit_down_close"][x] and steps < 80:
            x = next_true(arr["has_bar"], x + 1)
            steps += 1
        if x >= n_cal:
            skip["DATA_END"] += 1
            continue
        exit_reason = "EXIT_FIXED" if x == k0 else "EXIT_DEFERRED"
        exit_date = pd.Timestamp(cal[x]).normalize()

        ca = leg_ca_plan(actions_by_code.get(code), entry_date, exit_date, s0)
        proceeds = float(ca["shares_final"]) * float(arr["close"][x])
        sell_fee = float(fee.cost("SELL", proceeds, exit_date.date(), "stock").total)
        pnl = proceeds - sell_fee + float(ca["net"]) - entry_amount - buy_fee
        base = entry_amount + buy_fee
        net_ret = pnl / base
        holding_days = float(x - entry_cal + 1)
        hurdle = CAGR_MAIN * holding_days / HURDLE_DAYS
        signals.append(
            {
                "code": code,
                "report_period": pd.Timestamp(row["report_period"]).date().isoformat(),
                "announce_date": pd.Timestamp(row["announce_date"]).date().isoformat(),
                "entry_cal": int(entry_cal),
                "entry_date": entry_date.date().isoformat(),
                "exit_cal": int(x),
                "exit_date": exit_date.date().isoformat(),
                "holding_days": holding_days,
                "exit_reason": exit_reason,
                "forecast_type": str(row["forecast_type"]),
                "change_pct": float(row["change_pct"]),
                "quarter": str(row["quarter"]),
                "week_id": str(row["week_id"]),
                "float_mcap": float(row["float_mcap"]),
                "shares_s0": int(s0),
                "shares_final": int(ca["shares_final"]),
                "entry_amount": float(entry_amount),
                "buy_fee": float(buy_fee),
                "sell_fee": float(sell_fee),
                "dividends_net": float(ca["net"]),
                "dividends_gross": float(ca["gross"]),
                "dividends_tax": float(ca["tax"]),
                "ca_plan": ca["plan"],
                "proceeds": float(proceeds),
                "pnl": float(pnl),
                "net_return": float(net_ret),
                "hurdle": float(hurdle),
                "E_hurdle": float(net_ret - hurdle),
                "entry_open": entry_open,
                "exit_close": float(arr["close"][x]),
            }
        )

    # ---- account simulation ----
    by_entry: dict[int, list[dict[str, Any]]] = {}
    for s in signals:
        by_entry.setdefault(s["entry_cal"], []).append(s)
    for d in by_entry:
        by_entry[d].sort(key=lambda s: (s["float_mcap"], s["code"]))

    cash = float(INITIAL_CASH)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    nav = np.zeros(n_cal)
    invested_arr = np.zeros(n_cal)
    cash_arr = np.zeros(n_cal)
    npos_arr = np.zeros(n_cal, dtype=int)
    total_fees = 0.0
    cum_interest = 0.0
    max_concurrent = 0

    for d in range(n_cal):
        day_ts = pd.Timestamp(cal[d]).normalize()
        # 1) ex-div
        for code, pos in positions.items():
            while pos["ca_idx"] < len(pos["ca_plan"]) and pos["ca_plan"][pos["ca_idx"]]["ex_date"] <= day_ts:
                a = pos["ca_plan"][pos["ca_idx"]]
                pos["ca_idx"] += 1
                if a["ex_date"] < day_ts:
                    continue
                cash += float(a["net"])
                pos["shares"] = int(a["shares_after"])
        # 2) open buys
        for s in by_entry.get(d, []):
            code = s["code"]
            if code in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if len(positions) >= MAX_POSITIONS:
                skip["MAX_POSITIONS"] += 1
                continue
            need = s["entry_amount"] + s["buy_fee"]
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            total_fees += s["buy_fee"]
            positions[code] = {
                "code": code,
                "signal": s,
                "shares": int(s["shares_s0"]),
                "ca_plan": s["ca_plan"],
                "ca_idx": 0,
                "entry_cal": s["entry_cal"],
                "exit_cal": s["exit_cal"],
                "last_close": float(s["entry_open"]),
            }
            max_concurrent = max(max_concurrent, len(positions))
        # 3) close exits
        for code in list(positions.keys()):
            pos = positions[code]
            if pos["exit_cal"] == d:
                s = pos["signal"]
                cash += s["proceeds"] - s["sell_fee"]
                total_fees += s["sell_fee"]
                trades.append(s)
                del positions[code]
        # 4) mark to market
        invested = 0.0
        for code, pos in positions.items():
            arr = code_arrays[code]
            if arr["has_bar"][d]:
                pos["last_close"] = float(arr["close"][d])
            invested += pos["shares"] * pos["last_close"]
        # 5) interest & nav
        interest = cash * r_daily
        cash += interest
        cum_interest += interest
        nav[d] = cash + invested
        invested_arr[d] = invested
        cash_arr[d] = cash
        npos_arr[d] = len(positions)

    n_days = n_cal - 1
    cagr_nav = float((nav[-1] / nav[0]) ** (TRADING_DAYS / n_days) - 1.0)
    mdd = float(max_drawdown(nav))
    rets = np.array([t["net_return"] for t in trades], dtype=float)
    es = np.array([t["E_hurdle"] for t in trades], dtype=float)
    wins, losses = rets[rets > 0], rets[rets < 0]
    util = invested_arr / INITIAL_CASH

    st: dict[str, Any] = {
        "n_signals": int(len(sig)),
        "n_trades": int(len(trades)),
        "n_clusters_signal": int(sig["week_id"].nunique()),
        "n_clusters": int(len({t["week_id"] for t in trades})),
        "trades_per_year": float(len(trades) / SPAN_YEARS),
        "cagr_nav": cagr_nav,
        "mdd_nav": mdd,
        "mean_net": float(rets.mean()) if len(rets) else None,
        "mean_hurdle": float(np.mean([t["hurdle"] for t in trades])) if trades else None,
        "mean_E_hurdle": float(es.mean()) if len(es) else None,
        "win_hurdle": float((es > 0).mean()) if len(es) else None,
        "win_net": float((rets > 0).mean()) if len(rets) else None,
        "payoff": float(payoff_ratio(rets)) if len(wins) and len(losses) else None,
        "profit_factor": float(profit_factor(rets)) if len(losses) else None,
        "mean_holding_days": float(np.mean([t["holding_days"] for t in trades])) if trades else None,
        "u": float(util.mean()),
        "u_peak": float(util.max()),
        "max_concurrent": int(max_concurrent),
        "final_nav": float(nav[-1]),
        "total_pnl": float(sum(t["pnl"] for t in trades)),
        "total_fees": float(total_fees),
        "dividends_net_total": float(sum(t["dividends_net"] for t in trades)),
        "cum_interest": float(cum_interest),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
        "exit_reasons": {str(k): int(v) for k, v in Counter(t["exit_reason"] for t in trades).items()},
        "ca_coverage": float(np.mean([t["code"] in ca_cached for t in trades])) if trades else None,
    }
    verdict = judge_v16(st)
    st["verdict"] = verdict

    # primary test
    boot = cluster_boot(es, np.array([t["week_id"] for t in trades]))
    label = "Fail"
    if verdict["pass_all"]:
        label = "Pass" if boot["p_two_sided"] < 0.05 else "Inconclusive-Positive"
    st["label"] = label
    st["primary_test"] = boot

    # by-year table
    tr_df = pd.DataFrame(trades)
    tr_df["year"] = pd.to_datetime(tr_df["entry_date"]).dt.year
    by_year = (
        tr_df.groupby("year")
        .agg(n=("E_hurdle", "size"), mean_net=("net_return", "mean"), mean_E=("E_hurdle", "mean"), win_hurdle=("E_hurdle", lambda s: float((s > 0).mean())))
        .reset_index()
    )

    # ---- write outputs ----
    trades_path = OUT_DIR / "pead_trades.parquet"
    out_cols = [c for c in tr_df.columns if c != "ca_plan"]
    tr_df[out_cols].to_parquet(trades_path, index=False)
    nav_df = pd.DataFrame({"date": cal, "nav": nav, "invested": invested_arr, "cash": cash_arr, "npos": npos_arr})
    nav_df.to_parquet(OUT_DIR / "pead_nav.parquet", index=False)

    report = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "events_sha256": sha256_file(EVENTS_PATH),
            "panel_sha256": sha256_file(PANEL_PATH),
            "ca_dirs": ca_meta,
        },
        "rules": {
            "positive_types": list(POS_TYPES),
            "delta_days": [DELTA_LO, DELTA_HI],
            "top_k_per_quarter": TOP_K,
            "hold_trading_days": HOLD,
            "P": P,
            "max_positions": MAX_POSITIONS,
            "initial_cash": INITIAL_CASH,
            "idle_cash_rate": "10%/242 daily",
            "hurdle": "0.10 * holding_days / 360",
        },
        "summary": st,
        "by_year": by_year.to_dict(orient="records"),
        "signals": [
            {k: v for k, v in s.items() if k not in ("ca_plan",)}
            for s in signals
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "pead_backtest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    md = render_md(st, by_year, sig, trades)
    (OUT_DIR / "pead_backtest_report.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "code_version": CODE_VERSION,
                "files": {
                    "pead_backtest_report.json": sha256_file(OUT_DIR / "pead_backtest_report.json"),
                    "pead_backtest_report.md": sha256_file(OUT_DIR / "pead_backtest_report.md"),
                    "pead_trades.parquet": sha256_file(trades_path),
                    "pead_nav.parquet": sha256_file(OUT_DIR / "pead_nav.parquet"),
                },
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return report


def _pct(v: float | None, d: int = 2) -> str:
    return "—" if v is None else f"{v * 100:.{d}f}%"


def render_md(st: dict[str, Any], by_year: pd.DataFrame, sig: pd.DataFrame, trades: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# PEAD 预注册 v1 第一次回测报告（业绩预告超预期 · 每季 top2 · 持有 60 交易日）")
    add("")
    add(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}；代码：`{CODE_VERSION}`")
    add("- 规则源：`SPEC-prereg-pead-v1-draft.md`（草稿，按用户 2026-12-30 指示运行；**未封存**）")
    add("- 复现：`.venv/Scripts/python.exe -m aql.analysis.pead_backtest`")
    add("- 口径：NAV_account（CA 100%）、P=2 万/最多 10 仓、闲置 10%/242 日复利、冻结费率；`E_hurdle = net − 0.10×持有交易日/360`")
    add("")
    add("## 0. 结论（先看这段）")
    add("")
    add(f"- **分级：`{st['label']}`**（八项底线 {st['verdict']['n_pass']}/8，满意 {st['verdict']['n_sat']}/8；主检验 p={st['primary_test']['p_two_sided']:.4f}）")
    add(f"- 信号 {st['n_signals']} 个、成交 {st['n_trades']} 笔、一年 {st['trades_per_year']:.2f} 笔；综合年化 **{_pct(st['cagr_nav'])}**、最大回撤 **{_pct(st['mdd_nav'])}**")
    add(f"- 每笔平均净赚 {_pct(st['mean_net'])}、平均 E_hurdle **{_pct(st['mean_E_hurdle'])}**、赢过门槛 **{_pct(st['win_hurdle'])}**；盈亏比 {st['payoff']:.2f}、PF {st['profit_factor']:.2f}")
    add(f"- 主检验：平均 E_hurdle 95%CI [{_pct(st['primary_test']['ci95'][0])}, {_pct(st['primary_test']['ci95'][1])}]，p={st['primary_test']['p_two_sided']:.4f}（{st['primary_test']['n_clusters']} 个信号周，{st['primary_test']['n_obs']} 笔）")
    add(f"- 平均持有 {st['mean_holding_days']:.1f} 个交易日；利用率 u={_pct(st['u'])}（峰值 {_pct(st['u_peak'])}）；最大同时持仓 {st['max_concurrent']}")
    add(f"- 对照现行基线 H3-MR-L × H60 × P=2万：13.02% / -8.01% / 一年 4.53 笔（仅参考，非晋升条件）")
    add("")
    add("## 1. 八项底线逐项")
    add("")
    add("| 指标 | 数值 | 底线 | 满意线 | 底线? | 满意? |")
    add("|---|---:|---|---|---|---|")
    for it in st["verdict"]["items"]:
        val = it["value"]
        v = "—" if val is None else (f"{val * 100:.2f}%" if it["key"] not in ("trades_per_year", "payoff", "profit_factor", "n_clusters") else (f"{val:.2f}" if it["key"] != "n_clusters" else f"{int(val)}"))
        add(f"| {it['label']} | {v} | {it['pass_line']} | {it['sat_line']} | {'PASS' if it['pass'] else 'FAIL'} | {'PASS' if it['satisfied'] else '—'} |")
    add("")
    add("## 2. 分年")
    add("")
    add("| 年份 | 笔数 | 平均净赚 | 平均 E_hurdle | 赢过门槛 |")
    add("|---:|---:|---:|---:|---:|")
    for r in by_year.itertuples(index=False):
        add(f"| {int(r.year)} | {int(r.n)} | {_pct(r.mean_net)} | {_pct(r.mean_E)} | {_pct(r.win_hurdle)} |")
    add("")
    add("## 3. 跳过与退出")
    add("")
    add(f"- 跳过原因：{st['skip_reasons']}")
    add(f"- 退出原因：{st['exit_reasons']}")
    add(f"- CA 覆盖率：{_pct(st['ca_coverage'])}；分红净额合计 {st['dividends_net_total']:,.0f} 元；累计闲置利息 {st['cum_interest']:,.0f} 元；费用合计 {st['total_fees']:,.0f} 元")
    add("")
    add("## 4. 信号清单（前 20 条）")
    add("")
    add("| 公告日 | 代码 | 报告期 | 类型 | 增幅% | 买入日 | 卖出日 | 净赚 | E_hurdle |")
    add("|---|---|---|---|---:|---|---|---:|---:|")
    tr_by_key = {(t["code"], t["announce_date"]): t for t in trades}
    for s in sig.head(20).itertuples(index=False):
        t = tr_by_key.get((s.code, pd.Timestamp(s.announce_date).date().isoformat()))
        add(
            f"| {pd.Timestamp(s.announce_date).date()} | {s.code} | {pd.Timestamp(s.report_period).date()} | {s.forecast_type} | {s.change_pct:.0f} | "
            f"{pd.Timestamp(s.buy_date).date()} | {(t['exit_date'] if t else '—')} | {(_pct(t['net_return']) if t else '—')} | {(_pct(t['E_hurdle']) if t else '—')} |"
        )
    add("")
    add("## 5. 限制")
    add("")
    add("- 规则按草稿执行、**未封存**；这是同一段 2010–2026 历史的第一次样本内回测，不是样本外验证。")
    add("- PIT 抽检 21/34 精确匹配；已用 `delta∈[0,60]` + 次日开盘过滤，但未逐条核对 134 个信号的公告原文。")
    add("- 134 个信号 / 17 年，统计功效有限；不把样本内结果当未来承诺。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rep = run()
    st = rep["summary"]
    print(json.dumps({
        "label": st["label"], "n_signals": st["n_signals"], "n_trades": st["n_trades"],
        "cagr": round(st["cagr_nav"], 4), "mdd": round(st["mdd_nav"], 4),
        "mean_E": round(st["mean_E_hurdle"], 4), "win_hurdle": round(st["win_hurdle"], 4),
        "trades_per_year": round(st["trades_per_year"], 2),
        "p": round(st["primary_test"]["p_two_sided"], 4),
        "ci": [round(x, 4) for x in st["primary_test"]["ci95"]],
        "n_pass": st["verdict"]["n_pass"], "failed": st["verdict"]["failed"],
        "skip": st["skip_reasons"], "exit": st["exit_reasons"],
        "ca_coverage": st["ca_coverage"],
    }, ensure_ascii=False))
