"""R3 小切口机制研究：数据加载、特征与分批止盈模拟引擎。

口径（写死，写进 protocol_snapshot.json）：
  * 信号：冻结 H3-MR-L × H60（85 笔）与 H2 × H60（4,232 笔）；H45 确认用事件表 h=45 行。
  * 买入：信号日次日开盘，整手向下取整 S0 = floor(P / (open * 100)) * 100；冻结 FeeModel。
  * R3-A 固定边界：H_min=20、H_max=75；h=19..74 收盘评估触发（收盘复权价 ≥ k × P_high60），
    次日开盘卖；到第 75 个持有日收盘无条件卖出剩余（收盘跌停顺延，与冻结 timeout_exit 一致）。
  * 分批止盈（拆腿法）：触发一次后最多卖一次；腿 1 初始股数 S1 = floor(S0 * frac / 100) * 100，
    腿 2 = S0 − S1；腿 1 在部分止盈执行日开盘卖，腿 2 在 H_max 到期（含顺延）收盘卖；
    每条腿分别调用 apply_corporate_actions_to_trade 处理各自存续期分红送转与按各自持有天数计税。
  * E_hurdle：hurdle = 0.10 × 资金加权持有天数 / 360；部分止盈时按两腿初始资金权重加权
    （等价于两腿 E_hurdle 的加权和）。
  * 账户：C=20 万，闲置现金按 10%/242 日复利；每天顺序：除权除息（CA）→ 开盘部分卖出 →
    开盘新买入（按流通市值从小到大、同市值按代码）→ 收盘到期卖出 → 盯市 → 计息。
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import apply_corporate_actions_to_trade, dividend_tax_rate
from ..fees import FeeModel
from ..metrics import TRADING_DAYS, max_drawdown, payoff_ratio, profit_factor
from .r2_sell_lab import _next_true, timeout_exit

# ---------------------------------------------------------------------------
# 锁定参数
# ---------------------------------------------------------------------------

CAGR_MAIN = 0.10
HURDLE_DAYS = 360
INITIAL_CASH = 200_000.0
PATH_LEN = 160
H_MIN = 20
H_MAX = 75
EVAL_H_START = 19  # 第 19 个持有日收盘开始评估（最早执行日 = 第 20 个持有日开盘）
EVAL_H_END = 74    # 第 74 个持有日收盘最后评估（第 75 日直接走到期收盘卖出）
K_MAIN = 0.99
K_ALT = 1.00
FRACS: list[tuple[str, float]] = [("F050", 0.50), ("F033", 1.0 / 3.0), ("F025", 0.25)]
P_MAIN = 20_000.0
P_ALT = 10_000.0
DD_WINDOW = 60
DD_PCTS = [33.3333, 66.6667]
MA200_WINDOW = 200
LOW60_WINDOW = 60
V3_GAP_DAYS = 20
SPAN_YEARS = 17  # 2010–2026（与 v16_baseline_recalc 一致：max year − min year + 1）

PANEL_SUBSET_COLS = [
    "code", "date", "open", "close", "adj_open", "adj_close", "adj_high",
    "prev_close", "limit_pct", "limit_down_close",
]


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def load_events(events_path: str | Path) -> pd.DataFrame:
    ev = pd.read_parquet(events_path)
    ev["code"] = ev["code"].astype(str)
    ev["variant"] = ev["variant"].astype(str)
    ev["status"] = ev["status"].astype(str)
    ev["exit_reason"] = ev["exit_reason"].astype(str)
    ev["week_id"] = ev["week_id"].astype(str)
    for c in ("signal_date", "entry_date", "exit_date"):
        ev[c] = pd.to_datetime(ev[c]).astype("datetime64[ns]")
    return ev


def load_calendar(panel_path: str) -> np.ndarray:
    d = pd.read_parquet(panel_path, columns=["date"])["date"]
    return np.sort(pd.to_datetime(d).astype("datetime64[ns]").unique())


def load_panel_subset(panel_path: str, codes: list[str] | set[str]) -> pd.DataFrame:
    df = pd.read_parquet(panel_path, columns=PANEL_SUBSET_COLS, filters=[("code", "in", sorted(codes))])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["code", "date"], ignore_index=True)
    return df


def build_code_arrays(panel: pd.DataFrame, cal: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, g in panel.groupby("code", sort=False):
        dates = g["date"].to_numpy()
        cal_idx = np.searchsorted(cal, dates)
        arr: dict[str, np.ndarray] = {
            "cal": cal_idx.astype(np.int64),
            "open": g["open"].to_numpy(float),
            "close": g["close"].to_numpy(float),
            "adj_open": g["adj_open"].to_numpy(float),
            "adj_close": g["adj_close"].to_numpy(float),
            "adj_high": g["adj_high"].to_numpy(float),
            "limit_down_close": g["limit_down_close"].to_numpy(bool),
        }
        prev = g["prev_close"].to_numpy(float)
        lp = g["limit_pct"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            ldo = arr["open"] <= prev * (1.0 - lp) + 0.005
        arr["limit_down_open"] = np.where(np.isfinite(ldo), ldo, False).astype(bool)
        out[str(code)] = arr
    return out


# ---------------------------------------------------------------------------
# 信号日特征（PIT：只用信号日及以前）
# ---------------------------------------------------------------------------


def _signal_pos(arr: dict[str, np.ndarray], signal_cal: int) -> int:
    pos = int(np.searchsorted(arr["cal"], int(signal_cal)))
    if pos >= len(arr["cal"]) or int(arr["cal"][pos]) != int(signal_cal):
        return -1
    return pos


def compute_prev_high60(code_arrays: dict[str, dict[str, np.ndarray]], df: pd.DataFrame) -> np.ndarray:
    """P_high60 = 信号日（含）往前 60 根 bar 的最高复权最高价；不足 60 根或缺失记 NaN。"""
    out = np.full(len(df), np.nan, dtype=float)
    for i, r in enumerate(df.itertuples(index=False)):
        arr = code_arrays.get(str(r.code))
        if arr is None:
            continue
        pos = _signal_pos(arr, int(r.cal_idx))
        if pos < DD_WINDOW - 1:
            continue
        seg = arr["adj_high"][pos - DD_WINDOW + 1 : pos + 1]
        if np.isfinite(seg).all():
            out[i] = float(seg.max())
    return out


def compute_dd60(code_arrays: dict[str, dict[str, np.ndarray]], df: pd.DataFrame) -> np.ndarray:
    """DD60 = 信号日复权收盘 / 信号日（含）往前 60 根 bar 最高复权收盘 − 1（≤0）。"""
    out = np.full(len(df), np.nan, dtype=float)
    for i, r in enumerate(df.itertuples(index=False)):
        arr = code_arrays.get(str(r.code))
        if arr is None:
            continue
        pos = _signal_pos(arr, int(r.cal_idx))
        if pos < DD_WINDOW - 1:
            continue
        seg = arr["adj_close"][pos - DD_WINDOW + 1 : pos + 1]
        if np.isfinite(seg).all() and float(seg.max()) > 0:
            out[i] = float(arr["adj_close"][pos] / seg.max() - 1.0)
    return out


def build_path_mats(
    df: pd.DataFrame,
    code_arrays: dict[str, dict[str, np.ndarray]],
    cal: np.ndarray,
    L: int = PATH_LEN,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """把事件展开成 (n, L) 路径矩阵：k=0 为 entry_cal 当天，h=k+1。"""
    n = len(df)
    entry_cal = df["entry_cal"].to_numpy(int)
    signal_cal = df["cal_idx"].to_numpy(int)
    codes = df["code"].astype(str).to_numpy()
    n_cal = len(cal)
    mats: dict[str, np.ndarray] = {
        "has_bar": np.zeros((n, L), dtype=bool),
        "limit_down_open": np.zeros((n, L), dtype=bool),
        "limit_down_close": np.zeros((n, L), dtype=bool),
        "open_raw": np.full((n, L), np.nan, dtype=float),
        "close_raw": np.full((n, L), np.nan, dtype=float),
        "adj_close": np.full((n, L), np.nan, dtype=float),
    }
    for i in range(n):
        arr = code_arrays.get(str(codes[i]))
        if arr is None:
            continue
        ks = entry_cal[i] + np.arange(L, dtype=np.int64)
        in_cal = ks < n_cal
        pos = np.searchsorted(arr["cal"], ks)
        pos_c = np.clip(pos, 0, len(arr["cal"]) - 1)
        valid = in_cal & (pos < len(arr["cal"])) & (arr["cal"][pos_c] == ks)
        if not valid.any():
            continue
        pv = pos_c[valid]
        mats["has_bar"][i, valid] = True
        mats["limit_down_open"][i, valid] = arr["limit_down_open"][pv]
        mats["limit_down_close"][i, valid] = arr["limit_down_close"][pv]
        mats["open_raw"][i, valid] = arr["open"][pv]
        mats["close_raw"][i, valid] = arr["close"][pv]
        mats["adj_close"][i, valid] = arr["adj_close"][pv]
    meta: dict[str, Any] = {
        "entry_cal": entry_cal,
        "signal_cal": signal_cal,
        "code": codes,
        "week_id": df["week_id"].astype(str).to_numpy(),
        "week_idx": df["week_idx"].to_numpy(int),
        "signal_date": df["signal_date"].to_numpy(),
        "year": pd.to_datetime(df["signal_date"]).dt.year.to_numpy(int),
        "float_mcap": df["float_mcap"].to_numpy(float),
        "entry_open_raw": df["entry_open_raw"].to_numpy(float),
        "entry_open_adj": df["entry_open_adj"].to_numpy(float),
    }
    return mats, meta


# ---------------------------------------------------------------------------
# R3-B 市场天气变量（PIT）
# ---------------------------------------------------------------------------


def market_state_series(cal: np.ndarray, index_path: str = "data/index/H00300.parquet") -> dict[str, np.ndarray]:
    """沪深300全收益（H00300）对齐交易日历：V1=MA200 上/下，V2=60 日新低。"""
    idx = pd.read_parquet(index_path)
    idx["date"] = pd.to_datetime(idx["date"]).astype("datetime64[ns]")
    idx = idx.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    close = idx["close"].astype(float)
    df = pd.DataFrame(
        {
            "date": idx["date"],
            "csi_close": close,
            "csi_ma200": close.rolling(MA200_WINDOW, min_periods=MA200_WINDOW).mean(),
            "csi_min60": close.rolling(LOW60_WINDOW, min_periods=LOW60_WINDOW).min(),
        }
    )
    left = pd.DataFrame({"date": pd.to_datetime(cal).astype("datetime64[ns]")})
    m = pd.merge_asof(left, df, on="date", direction="backward")
    out: dict[str, np.ndarray] = {c: m[c].to_numpy(float) for c in ("csi_close", "csi_ma200", "csi_min60")}
    v1 = np.where(out["csi_close"] > out["csi_ma200"], "ABOVE", "BELOW").astype(object)
    v1[np.isnan(out["csi_ma200"])] = "NA"
    v2 = np.where(out["csi_close"] <= out["csi_min60"], "AT_60D_LOW", "ABOVE_60D_LOW").astype(object)
    v2[np.isnan(out["csi_min60"])] = "NA"
    out["v1"] = v1
    out["v2"] = v2
    return out


def load_breadth(breadth_path: str = "reports/module_a_datacare_v1/module_a_breadth.csv") -> pd.DataFrame:
    b = pd.read_csv(breadth_path)
    b["date"] = pd.to_datetime(b["date"]).astype("datetime64[ns]")
    return b


def v3_labels(df: pd.DataFrame, breadth: pd.DataFrame, cal: np.ndarray) -> np.ndarray:
    """V3：信号所属周距上一次冻结 H3-MR-L 触发周（广度触发）的交易日间隔 ≤20 → REPEAT_20D。"""
    trig = ((breadth["oversold_ratio"] >= 0.10) & (breadth["reversal_ratio"] >= 0.40)).to_numpy()
    trig_idx = np.flatnonzero(trig)
    bdates = breadth["date"].to_numpy()
    b_cals = np.searchsorted(cal, bdates).astype(np.int64)
    week_idx = df["week_idx"].to_numpy(int)
    out = np.empty(len(df), dtype=object)
    for i in range(len(df)):
        t = int(week_idx[i])
        j = int(np.searchsorted(trig_idx, t, side="left")) - 1
        if j < 0:
            out[i] = "FRESH_GAP"
        else:
            gap = int(b_cals[t]) - int(b_cals[int(trig_idx[j])])
            out[i] = "REPEAT_20D" if gap <= V3_GAP_DAYS else "FRESH_GAP"
    return out


# ---------------------------------------------------------------------------
# 公司行动：拆腿计划（与 apply_corporate_actions_to_trade 等价）
# ---------------------------------------------------------------------------


def leg_ca_plan(actions: pd.DataFrame | None, entry_date: Any, exit_date: Any, shares: int) -> dict[str, Any]:
    """单腿的公司行动计划：返回 shares_final / gross / tax / net / tax_rate / plan（按 ex_date 逐条）。"""
    entry = pd.Timestamp(entry_date).normalize()
    exit_ = pd.Timestamp(exit_date).normalize()
    hold_days = int((exit_ - entry).days)
    rate = dividend_tax_rate(exit_, hold_days)
    cur = int(shares)
    gross_total = 0.0
    plan: list[dict[str, Any]] = []
    if actions is not None and len(actions) > 0:
        rec = actions[(actions["record_date"] >= entry) & (actions["record_date"] < exit_)].sort_values("ex_date")
        for _, a in rec.iterrows():
            cash_ps = float(a["cash_per_share"])
            factor = float(a["share_factor"])
            gross = cur * cash_ps
            net = gross * (1.0 - rate)
            new_shares = int(np.floor(cur * factor + 1e-9)) if factor != 1.0 else cur
            plan.append(
                {
                    "ex_date": pd.Timestamp(a["ex_date"]).normalize(),
                    "record_date": pd.Timestamp(a["record_date"]).normalize(),
                    "cash_per_share": cash_ps,
                    "share_factor": factor,
                    "shares_before": cur,
                    "shares_after": new_shares,
                    "gross": float(gross),
                    "net": float(net),
                }
            )
            gross_total += gross
            cur = new_shares
    return {
        "shares_final": int(cur),
        "gross": float(gross_total),
        "tax": float(gross_total * rate),
        "net": float(gross_total * (1.0 - rate)),
        "tax_rate": float(rate),
        "plan": plan,
    }


def _leg_econ(
    init_shares: int,
    exit_k: int,
    exit_price: float,
    exit_at_open: bool,
    entry_cal: int,
    entry_date: pd.Timestamp,
    cal: np.ndarray,
    fee: FeeModel,
    actions: pd.DataFrame | None,
    basis: str,
) -> dict[str, Any]:
    exit_cal = int(entry_cal + exit_k)
    exit_date = pd.Timestamp(cal[exit_cal]).normalize()
    if basis == "account":
        ca = leg_ca_plan(actions, entry_date, exit_date, int(init_shares))
    else:
        ca = {"shares_final": int(init_shares), "gross": 0.0, "tax": 0.0, "net": 0.0, "tax_rate": 0.0, "plan": []}
    proceeds = float(ca["shares_final"]) * float(exit_price)
    sell_fee = float(fee.cost("SELL", proceeds, exit_date.date(), "stock").total)
    return {
        "init_shares": int(init_shares),
        "shares_final": int(ca["shares_final"]),
        "exit_k": int(exit_k),
        "exit_cal": exit_cal,
        "exit_date": exit_date,
        "exit_price": float(exit_price),
        "exit_at_open": bool(exit_at_open),
        "proceeds": proceeds,
        "sell_fee": sell_fee,
        "div_gross": float(ca["gross"]),
        "div_tax": float(ca["tax"]),
        "div_net": float(ca["net"]),
        "tax_rate": float(ca["tax_rate"]),
        "ca_plan": ca["plan"],
    }


# ---------------------------------------------------------------------------
# 单笔（信号级）规则模拟：固定持有 或 分批止盈
# ---------------------------------------------------------------------------


def simulate_rule_position(
    hb: np.ndarray,
    open_raw: np.ndarray,
    close_raw: np.ndarray,
    adj_close: np.ndarray,
    ldo: np.ndarray,
    x_to: int,
    timeout_reason: str,
    sellable_row: np.ndarray,
    entry_cal: int,
    entry_open_raw: float,
    shares_s0: int,
    buy_fee: float,
    p_high60: float,
    rule: dict[str, Any],
    actions: pd.DataFrame | None,
    cal: np.ndarray,
    fee: FeeModel,
    basis: str = "account",
) -> dict[str, Any]:
    """单笔规则模拟（拆腿法）。rule = {"type":"fixed","h":60/75} 或 {"type":"partial","k":0.99,"frac":0.5}。"""
    L = len(hb)
    entry_date = pd.Timestamp(cal[int(entry_cal)]).normalize()
    entry_amount = float(shares_s0) * float(entry_open_raw)
    cost = entry_amount + float(buy_fee)
    res: dict[str, Any] = {
        "status": "OK",
        "triggered": False,
        "trigger_h": None,
        "trigger_cal": None,
        "trigger_date": None,
        "partial_executed": False,
        "partial_exec_cal": None,
        "partial_exec_date": None,
        "partial_skipped_lot": False,
        "merged_into_timeout": False,
        "legs": [],
        "net": None,
        "hurdle": None,
        "E": None,
        "holding_days_weighted": None,
        "exit_reason": None,
        "timeout_exit_reason": timeout_reason,
        "sell_fee_total": None,
        "fees_total": None,
        "dividends_net": 0.0,
        "dividends_gross": 0.0,
        "dividends_tax": 0.0,
        "counterfactual_leg1_hold_net": None,
        "leg1_net": None,
        "leg2_net": None,
    }
    if int(x_to) >= L:
        res["status"] = "DATA_END"
        res["exit_reason"] = "DATA_END"
        return res
    x_to = int(x_to)

    if rule["type"] == "partial" and p_high60 is not None and np.isfinite(p_high60):
        k_lo = EVAL_H_START - 1
        k_hi = min(EVAL_H_END - 1, L - 1)
        ks = np.arange(k_lo, k_hi + 1)
        cond = hb[ks] & np.isfinite(adj_close[ks]) & (adj_close[ks] >= float(rule["k"]) * float(p_high60))
        hit = ks[cond]
        if len(hit):
            kf = int(hit[0])
            res["triggered"] = True
            res["trigger_h"] = kf + 1
            res["trigger_cal"] = int(entry_cal) + kf
            res["trigger_date"] = pd.Timestamp(cal[int(entry_cal) + kf]).date().isoformat()

    do_partial = False
    if res["triggered"]:
        kf = int(res["trigger_h"]) - 1
        xs: int | None = None
        if kf + 1 < L:
            cand = int(sellable_row[kf + 1])
            if cand < L:
                xs = cand
        if xs is None or xs > x_to:
            # 待卖出队列来不及在到期前成交：到期收盘一次卖光（待卖单并入到期，不超卖）
            res["merged_into_timeout"] = True
        else:
            s1_init = int(math.floor(float(shares_s0) * float(rule["frac"]) / 100.0)) * 100
            if s1_init <= 0 or s1_init >= int(shares_s0):
                res["partial_skipped_lot"] = True
            else:
                do_partial = True
                res["partial_executed"] = True
                res["partial_exec_cal"] = int(xs)
                res["partial_exec_date"] = pd.Timestamp(cal[int(entry_cal) + xs]).date().isoformat()
                leg1 = _leg_econ(s1_init, xs, float(open_raw[xs]), True, int(entry_cal), entry_date, cal, fee, actions, basis)
                leg2 = _leg_econ(int(shares_s0) - s1_init, x_to, float(close_raw[x_to]), False, int(entry_cal), entry_date, cal, fee, actions, basis)
                res["legs"] = [leg1, leg2]
                w1 = s1_init / float(shares_s0)
                w2 = 1.0 - w1
                cost1 = cost * w1
                cost2 = cost * w2
                leg1_net = (leg1["proceeds"] - leg1["sell_fee"] + leg1["div_net"] - cost1) / cost1
                leg2_net = (leg2["proceeds"] - leg2["sell_fee"] + leg2["div_net"] - cost2) / cost2
                net = w1 * leg1_net + w2 * leg2_net
                hd1 = float(xs + 1)
                hd2 = float(x_to + 1)
                hd_w = w1 * hd1 + w2 * hd2
                hurdle = CAGR_MAIN * hd_w / HURDLE_DAYS
                cf = _leg_econ(s1_init, x_to, float(close_raw[x_to]), False, int(entry_cal), entry_date, cal, fee, actions, basis)
                cf_net = (cf["proceeds"] - cf["sell_fee"] + cf["div_net"] - cost1) / cost1
                res.update(
                    {
                        "net": float(net),
                        "hurdle": float(hurdle),
                        "E": float(net - hurdle),
                        "holding_days_weighted": float(hd_w),
                        "exit_reason": "PARTIAL_DONE",
                        "sell_fee_total": float(leg1["sell_fee"] + leg2["sell_fee"]),
                        "fees_total": float(buy_fee) + float(leg1["sell_fee"] + leg2["sell_fee"]),
                        "dividends_net": float(leg1["div_net"] + leg2["div_net"]),
                        "dividends_gross": float(leg1["div_gross"] + leg2["div_gross"]),
                        "dividends_tax": float(leg1["div_tax"] + leg2["div_tax"]),
                        "counterfactual_leg1_hold_net": float(cf_net),
                        "leg1_net": float(leg1_net),
                        "leg2_net": float(leg2_net),
                    }
                )

    if not do_partial:
        leg = _leg_econ(int(shares_s0), x_to, float(close_raw[x_to]), False, int(entry_cal), entry_date, cal, fee, actions, basis)
        res["legs"] = [leg]
        net = (leg["proceeds"] - leg["sell_fee"] + leg["div_net"] - cost) / cost
        hd = float(x_to + 1)
        hurdle = CAGR_MAIN * hd / HURDLE_DAYS
        res.update(
            {
                "net": float(net),
                "hurdle": float(hurdle),
                "E": float(net - hurdle),
                "holding_days_weighted": hd,
                "exit_reason": timeout_reason,
                "sell_fee_total": float(leg["sell_fee"]),
                "fees_total": float(buy_fee) + float(leg["sell_fee"]),
                "dividends_net": float(leg["div_net"]),
                "dividends_gross": float(leg["div_gross"]),
                "dividends_tax": float(leg["div_tax"]),
                "leg2_net": float(net),
            }
        )
    return res


def simulate_pool_outcomes(
    df: pd.DataFrame,
    mats: dict[str, np.ndarray],
    meta: dict[str, Any],
    code_arrays: dict[str, dict[str, np.ndarray]],
    cal: np.ndarray,
    actions_by_code: dict[str, pd.DataFrame] | None,
    fee: FeeModel,
    P: float,
    rules: list[dict[str, Any]],
    basis: str = "account",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """对一个信号池（85 或 4,232 笔）逐规则模拟单笔结果。"""
    n = len(df)
    x60, r60 = timeout_exit(mats, 60)
    x75, r75 = timeout_exit(mats, 75)
    sellable_from = _next_true(mats["has_bar"] & ~mats["limit_down_open"])
    p_high60 = compute_prev_high60(code_arrays, df)
    entry_open_raw = meta["entry_open_raw"]
    shares_s0 = (float(P) // (entry_open_raw * 100.0)).astype(int) * 100
    entry_dates = [pd.Timestamp(cal[int(meta["entry_cal"][i])]).normalize() for i in range(n)]
    buy_fee_arr = np.array(
        [float(fee.cost("BUY", float(shares_s0[i]) * float(entry_open_raw[i]), entry_dates[i].date(), "stock").total) for i in range(n)]
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for rule in rules:
        rid = str(rule["id"])
        hmax = 75 if (rule["type"] == "partial" or int(rule.get("h", 60)) == 75) else 60
        res_list: list[dict[str, Any]] = []
        for i in range(n):
            code = str(meta["code"][i])
            acts = actions_by_code.get(code) if (basis == "account" and actions_by_code is not None) else None
            x_to = int(x75[i]) if hmax == 75 else int(x60[i])
            reason_to = str(r75[i]) if hmax == 75 else str(r60[i])
            r = simulate_rule_position(
                mats["has_bar"][i], mats["open_raw"][i], mats["close_raw"][i], mats["adj_close"][i],
                mats["limit_down_open"][i], x_to, reason_to, sellable_from[i],
                int(meta["entry_cal"][i]), float(entry_open_raw[i]), int(shares_s0[i]), float(buy_fee_arr[i]),
                float(p_high60[i]), rule, acts, cal, fee, basis,
            )
            r["code"] = code
            r["shares_s0"] = int(shares_s0[i])
            r["entry_amount"] = float(shares_s0[i]) * float(entry_open_raw[i])
            r["buy_fee"] = float(buy_fee_arr[i])
            res_list.append(r)
        out[rid] = res_list
    info = {
        "shares_s0": shares_s0,
        "buy_fee": buy_fee_arr,
        "p_high60": p_high60,
        "x60": x60,
        "x75": x75,
        "r60": r60,
        "r75": r75,
    }
    return out, info


# ---------------------------------------------------------------------------
# 账户级模拟（真实资金约束，NAV_account 或 NAV_adj）
# ---------------------------------------------------------------------------


def simulate_account_r3(
    df: pd.DataFrame,
    mats: dict[str, np.ndarray],
    meta: dict[str, Any],
    code_arrays: dict[str, dict[str, np.ndarray]],
    cal: np.ndarray,
    actions_by_code: dict[str, pd.DataFrame] | None,
    fee: FeeModel,
    P: float,
    max_positions: int,
    rule: dict[str, Any],
    basis: str = "account",
    initial_cash: float = INITIAL_CASH,
    cagr_main: float = CAGR_MAIN,
    ca_cached: set[str] | None = None,
) -> dict[str, Any]:
    """完整组合回测：C=20万、最多 max_positions 仓、闲置现金 10%/242 日复利。"""
    n_cal = len(cal)
    n = len(df)
    entry_cal_arr = meta["entry_cal"]
    x60, r60 = timeout_exit(mats, 60)
    x75, r75 = timeout_exit(mats, 75)
    sellable_from = _next_true(mats["has_bar"] & ~mats["limit_down_open"])
    p_high60 = compute_prev_high60(code_arrays, df)
    entry_open_raw = meta["entry_open_raw"]
    shares_s0_arr = (float(P) // (entry_open_raw * 100.0)).astype(int) * 100
    hmax = 75 if (rule["type"] == "partial" or int(rule.get("h", 60)) == 75) else 60

    signals: list[dict[str, Any]] = []
    for i in range(n):
        code = str(meta["code"][i])
        entry_cal = int(entry_cal_arr[i])
        entry_date = pd.Timestamp(cal[entry_cal]).normalize()
        s0 = int(shares_s0_arr[i])
        if s0 <= 0:
            signals.append({"status": "LOT_TOO_EXPENSIVE"})
            continue
        amount = float(s0) * float(entry_open_raw[i])
        buy_fee = float(fee.cost("BUY", amount, entry_date.date(), "stock").total)
        acts = actions_by_code.get(code) if (basis == "account" and actions_by_code is not None) else None
        x_to = int(x75[i]) if hmax == 75 else int(x60[i])
        reason_to = str(r75[i]) if hmax == 75 else str(r60[i])
        out = simulate_rule_position(
            mats["has_bar"][i], mats["open_raw"][i], mats["close_raw"][i], mats["adj_close"][i],
            mats["limit_down_open"][i], x_to, reason_to, sellable_from[i],
            entry_cal, float(entry_open_raw[i]), s0, buy_fee, float(p_high60[i]), rule, acts, cal, fee, basis,
        )
        if out["status"] != "OK":
            signals.append({"status": "DATA_END"})
            continue
        legs = []
        for lg in out["legs"]:
            legs.append(
                {
                    "init_shares": int(lg["init_shares"]),
                    "shares": int(lg["init_shares"]),
                    "shares_final_planned": int(lg["shares_final"]),
                    "exit_cal": int(lg["exit_cal"]),
                    "exit_at_open": bool(lg["exit_at_open"]),
                    "proceeds": float(lg["proceeds"]),
                    "sell_fee": float(lg["sell_fee"]),
                    "div_net": float(lg["div_net"]),
                    "div_gross": float(lg["div_gross"]),
                    "div_tax": float(lg["div_tax"]),
                    "ca_plan": [dict(a) for a in lg["ca_plan"]],
                    "ca_idx": 0,
                    "active": True,
                    "sold_shares": None,
                }
            )
        signals.append(
            {
                "status": "OK",
                "idx": i,
                "code": code,
                "entry_cal": entry_cal,
                "entry_date": entry_date,
                "entry_open_raw": float(entry_open_raw[i]),
                "entry_open_adj": float(meta["entry_open_adj"][i]),
                "shares_s0": s0,
                "entry_amount": amount,
                "buy_fee": buy_fee,
                "out": out,
                "legs": legs,
                "week_id": str(meta["week_id"][i]),
                "week_idx": int(meta["week_idx"][i]),
                "signal_date": pd.Timestamp(meta["signal_date"][i]).date().isoformat(),
                "float_mcap": float(meta["float_mcap"][i]),
                "last_raw": float(entry_open_raw[i]),
                "last_adj": float(meta["entry_open_adj"][i]),
            }
        )

    by_entry: dict[int, list[dict[str, Any]]] = {}
    for s in signals:
        if s.get("status") == "OK":
            by_entry.setdefault(int(s["entry_cal"]), []).append(s)
    for d in by_entry:
        by_entry[d].sort(key=lambda s: (s["float_mcap"], s["code"]))

    skip: Counter = Counter()
    for s in signals:
        if s.get("status") != "OK":
            skip[str(s.get("status"))] += 1
    cash = float(initial_cash)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    nav_arr = np.zeros(n_cal, dtype=float)
    cash_arr = np.zeros(n_cal, dtype=float)
    inv_arr = np.zeros(n_cal, dtype=float)
    npos_arr = np.zeros(n_cal, dtype=int)
    cum_interest = 0.0
    total_fees = 0.0
    max_concurrent = 0
    r_daily = float(cagr_main) / float(TRADING_DAYS)
    day_ts_arr = [pd.Timestamp(d).normalize() for d in cal]

    for d in range(n_cal):
        day_ts = day_ts_arr[d]
        # 1) 除权除息（开盘前）：现金分红净额入账、送转调股
        if basis == "account":
            for code, pos in positions.items():
                for leg in pos["legs"]:
                    if not leg["active"]:
                        continue
                    while leg["ca_idx"] < len(leg["ca_plan"]) and leg["ca_plan"][leg["ca_idx"]]["ex_date"] <= day_ts:
                        a = leg["ca_plan"][leg["ca_idx"]]
                        leg["ca_idx"] += 1
                        if a["ex_date"] < day_ts:
                            continue
                        if a["net"] != 0.0:
                            cash += float(a["net"])
                        leg["shares"] = int(a["shares_after"])
        # 2) 开盘：待卖出的部分止盈腿成交（现金立即回池）
        for code in list(positions.keys()):
            pos = positions[code]
            for leg in pos["legs"]:
                if leg["active"] and leg["exit_at_open"] and leg["exit_cal"] == d:
                    cash += leg["proceeds"] - leg["sell_fee"]
                    total_fees += leg["sell_fee"]
                    leg["sold_shares"] = int(leg["shares"])
                    leg["active"] = False
        # 3) 开盘：新信号买入（按流通市值从小到大、同市值按代码）
        for s in by_entry.get(d, []):
            code = s["code"]
            if code in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if len(positions) >= int(max_positions):
                skip["MAX_POSITIONS"] += 1
                continue
            need = float(s["entry_amount"]) + float(s["buy_fee"])
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            total_fees += float(s["buy_fee"])
            positions[code] = s
            max_concurrent = max(max_concurrent, len(positions))
        # 4) 收盘：到期腿卖出（含跌停顺延后的到期日）
        for code in list(positions.keys()):
            pos = positions[code]
            for leg in pos["legs"]:
                if leg["active"] and (not leg["exit_at_open"]) and leg["exit_cal"] == d:
                    cash += leg["proceeds"] - leg["sell_fee"]
                    total_fees += leg["sell_fee"]
                    leg["sold_shares"] = int(leg["shares"])
                    leg["active"] = False
            if all(not lg["active"] for lg in pos["legs"]):
                out = pos["out"]
                proceeds_total = sum(lg["proceeds"] for lg in pos["legs"])
                sell_fee_total = sum(lg["sell_fee"] for lg in pos["legs"])
                div_net = sum(lg["div_net"] for lg in pos["legs"])
                div_gross = sum(lg["div_gross"] for lg in pos["legs"])
                div_tax = sum(lg["div_tax"] for lg in pos["legs"])
                pnl = proceeds_total - sell_fee_total + div_net - pos["entry_amount"] - pos["buy_fee"]
                base = pos["entry_amount"] + pos["buy_fee"]
                net_ret = pnl / base
                E = net_ret - float(out["hurdle"])
                last_exit_cal = max(lg["exit_cal"] for lg in pos["legs"])
                trades.append(
                    {
                        "code": code,
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"].date().isoformat(),
                        "exit_date": pd.Timestamp(cal[last_exit_cal]).date().isoformat(),
                        "exit_dates": ",".join(pd.Timestamp(cal[lg["exit_cal"]]).date().isoformat() for lg in pos["legs"]),
                        "week_id": pos["week_id"],
                        "week_idx": pos["week_idx"],
                        "shares_s0": int(pos["shares_s0"]),
                        "entry_amount": float(pos["entry_amount"]),
                        "buy_fee": float(pos["buy_fee"]),
                        "sell_fee": float(sell_fee_total),
                        "fees_total": float(pos["buy_fee"] + sell_fee_total),
                        "pnl": float(pnl),
                        "net_return": float(net_ret),
                        "hurdle": float(out["hurdle"]),
                        "E_hurdle": float(E),
                        "holding_days": float(out["holding_days_weighted"]),
                        "holding_days_leg1": float(pos["legs"][0]["exit_cal"] - pos["entry_cal"] + 1),
                        "holding_days_leg2": float(pos["legs"][-1]["exit_cal"] - pos["entry_cal"] + 1),
                        "dividends_net": float(div_net),
                        "dividends_gross": float(div_gross),
                        "dividends_tax": float(div_tax),
                        "triggered": bool(out["triggered"]),
                        "trigger_h": out["trigger_h"],
                        "partial_executed": bool(out["partial_executed"]),
                        "partial_skipped_lot": bool(out["partial_skipped_lot"]),
                        "merged_into_timeout": bool(out["merged_into_timeout"]),
                        "leg1_shares": int(pos["legs"][0]["sold_shares"]) if len(pos["legs"]) > 1 else None,
                        "leg2_shares": int(pos["legs"][-1]["sold_shares"]) if pos["legs"][-1]["sold_shares"] is not None else None,
                        "exit_reason": out["exit_reason"],
                    }
                )
                del positions[code]
        # 5) 盯市
        invested = 0.0
        for code, pos in positions.items():
            arr = code_arrays.get(code)
            if arr is not None:
                k = int(np.searchsorted(arr["cal"], d))
                if k < len(arr["cal"]) and int(arr["cal"][k]) == d:
                    pos["last_raw"] = float(arr["close"][k])
                    pos["last_adj"] = float(arr["adj_close"][k])
            if basis == "account":
                invested += sum(lg["shares"] * pos["last_raw"] for lg in pos["legs"] if lg["active"])
            else:
                active_w = sum(lg["init_shares"] for lg in pos["legs"] if lg["active"]) / float(pos["shares_s0"])
                invested += pos["entry_amount"] * active_w * (pos["last_adj"] / pos["entry_open_adj"])
        # 6) 闲置现金计息与净值
        interest = cash * r_daily
        cash += interest
        cum_interest += interest
        nav = cash + invested
        nav_arr[d] = nav
        cash_arr[d] = cash
        inv_arr[d] = invested
        npos_arr[d] = len(positions)

    n_days = n_cal - 1
    cagr_nav = float((nav_arr[-1] / nav_arr[0]) ** (TRADING_DAYS / n_days) - 1.0)
    mdd_nav = float(max_drawdown(nav_arr))
    util = inv_arr / float(initial_cash)
    u = float(util.mean())
    u_peak = float(util.max())
    rets = np.array([t["net_return"] for t in trades], dtype=float)
    es = np.array([t["E_hurdle"] for t in trades], dtype=float)
    wins, losses = rets[rets > 0], rets[rets < 0]
    payoff = float(payoff_ratio(rets)) if len(wins) and len(losses) else None
    pf = float(profit_factor(rets)) if len(losses) else None
    n_clusters_signal = len({str(w) for w in meta["week_id"]})
    n_clusters_exec = len({t["week_id"] for t in trades})
    div_net_total = float(sum(t["dividends_net"] for t in trades))
    ca_cov = None
    if ca_cached is not None and trades:
        ca_cov = float(np.mean([t["code"] in ca_cached for t in trades]))
    st: dict[str, Any] = {
        "n_signals": int(n),
        "n_trades": int(len(trades)),
        "n_clusters_signal": int(n_clusters_signal),
        "n_clusters": int(n_clusters_exec),
        "trades_per_year": float(len(trades) / SPAN_YEARS),
        "cagr_nav": cagr_nav,
        "mdd_nav": mdd_nav,
        "mean_net": float(rets.mean()) if len(rets) else None,
        "mean_hurdle": float(np.mean([t["hurdle"] for t in trades])) if trades else None,
        "mean_E_hurdle": float(es.mean()) if len(es) else None,
        "win_hurdle": float((es > 0).mean()) if len(es) else None,
        "win_net": float((rets > 0).mean()) if len(rets) else None,
        "payoff": payoff,
        "profit_factor": pf,
        "mean_holding_days": float(np.mean([t["holding_days"] for t in trades])) if trades else None,
        "u": u,
        "u_peak": u_peak,
        "max_concurrent": int(max_concurrent),
        "final_nav": float(nav_arr[-1]),
        "total_pnl": float(sum(t["pnl"] for t in trades)),
        "total_fees": float(total_fees),
        "dividends_net_total": div_net_total,
        "cum_interest": float(cum_interest),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
        "exit_reasons": {str(k): int(v) for k, v in Counter(t["exit_reason"] for t in trades).items()},
        "n_partial_triggered": int(sum(1 for t in trades if t["triggered"])),
        "n_partial_executed": int(sum(1 for t in trades if t["partial_executed"])),
        "n_partial_skipped_lot": int(sum(1 for t in trades if t["partial_skipped_lot"])),
        "n_merged_into_timeout": int(sum(1 for t in trades if t["merged_into_timeout"])),
        "ca_coverage": ca_cov,
    }
    if basis == "account":
        from .v16_baseline_recalc import judge_v16

        st["verdict"] = judge_v16(st)
    return {"summary": st, "trades": trades, "nav": nav_arr, "invested": inv_arr, "cash": cash_arr}
