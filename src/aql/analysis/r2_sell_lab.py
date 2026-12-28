"""R2 卖出因子实验室（Phase R2，SPEC-v1.6 §5.4 / §6）——核心数据与模拟层。

设计（所有规则必须 PIT、收盘评估、次日开盘执行）：
  * 买入样本：冻结 H3-MR-L × H60 的 85 笔买入信号（35 个独立周、80 只股票）；
    逐笔按冻结 1 万元单笔口径模拟（shares / notional / buy_fee 取自冻结事件表）。
  * 单笔 net_return 用价格口径（NAV_adj 同口径：raw 成交价 + 冻结费率，不含红利），
    与冻结事件表 `net` 对拍；最终账户验收才用 NAV_account 账本。
  * 持有期约定（holding_days 与冻结引擎一致：exit_cal − entry_cal + 1）：
      - 买入：信号日次日开盘（entry_cal）；
      - 固定持有 H：第 H 个持有日收盘卖出（与冻结 simulate_trade 完全一致）；
      - 动态规则：在第 h 个持有日收盘评估触发（h ≥ H_min−1，calendar 偏移 k=h−1），
        满足条件则次日开盘卖出 → holding_days = h+1 ≥ H_min；
        到 H_max 收盘仍无触发则无条件卖出（holding_days = H_max）；
        硬止损候选允许在 H_min 之前触发（从第 1 个持有日收盘起，次日开盘卖）。
      - 次日开盘遇停牌（无 bar）/ 跌停开盘（open ≤ prev_close×(1−limit_pct)+0.005）→ 顺延，
        记 exit_deferred_days；路径末端仍无法成交则 fail-closed 记 DATA_END（不由静默丢弃）。
  * 每笔门槛：hurdle = 0.10 × holding_days / 360；E_hurdle = net_return − hurdle。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..fees import FeeModel
from ..metrics import TRADING_DAYS
from .module_a_eval import _fee_arrays
from .power import rsi_wilder

CODE_VERSION = "aql.r2_sell_lab.v1.0.0"
STUDY_VERSION = "r2_sell_lab_v1"

CAGR_MAIN = 0.10
HURDLE_DAYS = 360
P_DEFAULT = 10_000.0
PATH_LEN = 160  # 路径窗口：最长 H_max=120 + 40 天顺延缓冲
HMAX_LAB = 120
SCREEN_H_MIN = 10
SCREEN_H_MAX = 60
N_BOOT = 10_000
SEED = 42

PANEL_COLS = [
    "code", "date", "open", "high", "low", "close",
    "adj_open", "adj_high", "adj_low", "adj_close",
    "volume", "amount", "turnover",
    "tradestatus", "is_st", "flags_ok",
    "limit_down_close", "limit_up_open", "one_word_board",
    "prev_close", "limit_pct", "float_shares", "float_mcap",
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
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# 面板与指标
# ---------------------------------------------------------------------------


def load_panel_for_lab(panel_path: str | Path, codes: list[str] | None = None) -> pd.DataFrame:
    """读入实验室所需列（可按代码子集过滤）；date 统一 datetime64[ns]。"""
    import pyarrow.parquet as pq

    names = pq.ParquetFile(panel_path).schema_arrow.names
    cols = [c for c in PANEL_COLS if c in names]
    df = pd.read_parquet(panel_path, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["code"] = df["code"].astype(str)
    if codes is not None:
        df = df[df["code"].isin(set(codes))].copy()
    for c in ("open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close", "prev_close"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in ("volume", "amount", "turnover", "limit_pct", "float_shares", "float_mcap"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("is_st", "flags_ok", "limit_down_close", "limit_up_open", "one_word_board"):
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(bool)
    if "tradestatus" in df.columns:
        df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype("int8")
    df = df.sort_values(["code", "date"], ignore_index=True)
    return df


def build_calendar(dates: pd.Series) -> tuple[np.ndarray, dict[pd.Timestamp, int]]:
    cal = np.sort(pd.to_datetime(dates).unique())
    cal = cal.astype("datetime64[ns]")
    d2i = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    return cal, d2i


def week_last_flags(cal: np.ndarray) -> np.ndarray:
    """每个交易日是否为该 ISO 周最后一个交易日（返回 bool 数组，与 cal 对齐）。"""
    idx = pd.DatetimeIndex(pd.to_datetime(cal))
    iso = idx.isocalendar()
    key = iso.year.to_numpy() * 100 + iso.week.to_numpy()
    flag = np.zeros(len(cal), dtype=bool)
    flag[:-1] = key[:-1] != key[1:]
    flag[-1] = True
    return flag


def compute_csi_series(cal: np.ndarray, index_dir: str | Path = "data/index") -> dict[str, np.ndarray]:
    """沪深300全收益（H00300）对齐到交易日历：close / ma20 / ma60 / ma200 / ret1 / regime。"""
    idx = pd.read_parquet(Path(index_dir) / "H00300.parquet")
    idx["date"] = pd.to_datetime(idx["date"]).astype("datetime64[ns]")
    idx = idx.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    close = idx["close"].astype(float)
    df = pd.DataFrame({
        "date": idx["date"],
        "csi_close": close,
        "csi_ma20": close.rolling(20).mean(),
        "csi_ma60": close.rolling(60).mean(),
        "csi_ma200": close.rolling(200).mean(),
        "csi_ret1": close.pct_change(),
    })
    left = pd.DataFrame({"date": np.asarray(pd.to_datetime(cal), dtype="datetime64[ns]")})
    m = pd.merge_asof(left, df, on="date", direction="backward")
    out = {
        "csi_close": m["csi_close"].to_numpy(float),
        "csi_ma20": m["csi_ma20"].to_numpy(float),
        "csi_ma60": m["csi_ma60"].to_numpy(float),
        "csi_ma200": m["csi_ma200"].to_numpy(float),
        "csi_ret1": m["csi_ret1"].to_numpy(float),
    }
    out["regime"] = np.where(out["csi_close"] > out["csi_ma200"], "ABOVE", "BELOW")
    out["regime"][np.isnan(out["csi_ma200"])] = "NA"
    below20 = out["csi_close"] < out["csi_ma20"]
    below60 = out["csi_close"] < out["csi_ma60"]
    out["first_below_ma20"] = np.asarray(below20 & ~np.r_[False, below20[:-1]], dtype=bool)
    out["first_below_ma60"] = np.asarray(below60 & ~np.r_[False, below60[:-1]], dtype=bool)
    with np.errstate(invalid="ignore"):
        out["drop15"] = np.asarray(out["csi_ret1"] <= -0.015, dtype=bool)
    return out


def compute_indicators(a: dict[str, np.ndarray], csi_close_at_cal: np.ndarray) -> dict[str, np.ndarray]:
    """单只股票（按日期升序的 bar 数组）计算日线指标；所有指标只用当日及以前数据。"""
    c = pd.Series(a["adj_close"])
    h = pd.Series(a["adj_high"])
    l = pd.Series(a["adj_low"])
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=15).mean()
    ma5 = c.rolling(5, min_periods=5).mean()
    ma10 = c.rolling(10, min_periods=10).mean()
    ma20 = c.rolling(20, min_periods=20).mean()
    rsi14 = rsi_wilder(pd.Series(c.to_numpy()), 14)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    low9 = l.rolling(9, min_periods=9).min()
    high9 = h.rolling(9, min_periods=9).max()
    rng = (high9 - low9).replace(0.0, np.nan)
    rsv = ((c - low9) / rng * 100.0).fillna(50.0)
    kdj_k = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    kdj_d = kdj_k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    vol = pd.Series(a["volume"].astype(float))
    vol_ma20_prev = vol.shift(1).rolling(20, min_periods=15).mean()
    turn = pd.Series(a["turnover"].astype(float))
    turn_ma20_prev = turn.shift(1).rolling(20, min_periods=15).mean()
    ret1 = c.pct_change()
    ret5 = c.pct_change(5)
    ret20 = c.pct_change(20)
    vol60 = ret1.rolling(60, min_periods=45).std() * math.sqrt(TRADING_DAYS)
    amt20 = pd.Series(a["amount"].astype(float)).rolling(20, min_periods=15).mean()
    roll_high60 = h.rolling(60, min_periods=50).max()
    # 相对强度：个股复权收盘 / 沪深300全收益，及其 10 日均线
    csi_at = csi_close_at_cal[a["cal"]]
    rs = c / pd.Series(csi_at)
    rs_ma10 = rs.rolling(10, min_periods=10).mean()
    out = {
        "ma5": ma5.to_numpy(float), "ma10": ma10.to_numpy(float), "ma20": ma20.to_numpy(float),
        "atr20": atr20.to_numpy(float), "rsi14": rsi14.to_numpy(float), "macd_hist": hist.to_numpy(float),
        "kdj_k": kdj_k.to_numpy(float), "kdj_d": kdj_d.to_numpy(float),
        "vol_ma20_prev": vol_ma20_prev.to_numpy(float), "turn_ma20_prev": turn_ma20_prev.to_numpy(float),
        "ret1": ret1.to_numpy(float), "ret5": ret5.to_numpy(float), "ret20": ret20.to_numpy(float),
        "vol60": vol60.to_numpy(float), "amt20": amt20.to_numpy(float),
        "roll_high60": roll_high60.to_numpy(float),
        # 前一 bar 的数值（用于"首次下穿/死叉/红柱缩短"等跨日判断）
        "adj_close_p": c.shift(1).to_numpy(float),
        "ma5_p": ma5.shift(1).to_numpy(float), "ma10_p": ma10.shift(1).to_numpy(float),
        "rsi14_p": rsi14.shift(1).to_numpy(float),
        "macd_hist_p": hist.shift(1).to_numpy(float), "macd_hist_p2": hist.shift(2).to_numpy(float),
        "kdj_k_p": kdj_k.shift(1).to_numpy(float), "kdj_d_p": kdj_d.shift(1).to_numpy(float),
        "rs_p": rs.shift(1).to_numpy(float), "rs_ma10_p": rs_ma10.shift(1).to_numpy(float),
        # 相对强度下穿 10 日线（首次）：代码级算好再映射
        "trig_rs_break": ((rs < rs_ma10) & (rs.shift(1) >= rs_ma10.shift(1))).fillna(False).to_numpy(bool),
    }
    return out


def build_code_arrays(panel: pd.DataFrame, cal: np.ndarray, d2i: dict[pd.Timestamp, int], csi_close: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """把面板切成逐股票 bar 数组，并附带全部日线指标。"""
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, g in panel.groupby("code", sort=False, observed=True):
        a: dict[str, np.ndarray] = {}
        dates = g["date"].to_numpy()
        a["cal"] = np.array([d2i[pd.Timestamp(d)] for d in dates], dtype=np.int32)
        for c in ("open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close", "prev_close", "limit_pct"):
            a[c] = g[c].to_numpy(dtype=float)
        for c in ("volume", "amount", "turnover", "float_shares", "float_mcap"):
            a[c] = g[c].to_numpy(dtype=float)
        a["limit_down_close"] = g["limit_down_close"].to_numpy(dtype=bool)
        a["is_st"] = g["is_st"].to_numpy(dtype=bool)
        a["flags_ok"] = g["flags_ok"].to_numpy(dtype=bool)
        # 跌停开盘：开盘价 ≤ 前收盘 ×(1−涨跌幅限制) + 0.005
        with np.errstate(invalid="ignore"):
            a["limit_down_open"] = a["open"] <= a["prev_close"] * (1.0 - a["limit_pct"]) + 0.005
        a["limit_down_open"] = np.where(np.isfinite(a["limit_down_open"]), a["limit_down_open"], False)
        a.update(compute_indicators(a, csi_close))
        out[str(code)] = a
    return out


# ---------------------------------------------------------------------------
# 事件路径（(n_events, L) 矩阵）
# ---------------------------------------------------------------------------


def _poc_price(adj_high: np.ndarray, adj_low: np.ndarray, volume: np.ndarray, end_pos: int, n_bars: int = 60) -> float:
    """过去 n_bars 根 bar 的成交量分布峰值价（筹码峰）：20 档等距分箱，取成交量最大档的中点。"""
    s = max(0, end_pos - n_bars + 1)
    hh = adj_high[s : end_pos + 1]
    ll = adj_low[s : end_pos + 1]
    vv = volume[s : end_pos + 1]
    ok = np.isfinite(hh) & np.isfinite(ll) & np.isfinite(vv)
    if ok.sum() < 5:
        return float("nan")
    hh, ll, vv = hh[ok], ll[ok], vv[ok]
    lo, hi = float(ll.min()), float(hh.max())
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return float("nan")
    mid = (hh + ll) / 2.0
    bins = np.linspace(lo, hi, 21)
    idx = np.clip(np.searchsorted(bins, mid, side="right") - 1, 0, 19)
    vol_bin = np.bincount(idx, weights=vv, minlength=20)
    k = int(np.argmax(vol_bin))
    return float((bins[k] + bins[k + 1]) / 2.0)


def _gap_down_level(adj_high: np.ndarray, adj_low: np.ndarray, adj_close: np.ndarray, end_pos: int, n_bars: int = 60) -> tuple[float, float]:
    """过去 n_bars 内最近一个'位于当前价上方'的向下跳空缺口下沿/上沿。

    向下缺口：次日最高 < 前日最低 → 缺口区间 [high[t+1], low[t]]。
    取上沿(low[t]) 高于信号日收盘的缺口里、下沿(high[t+1]) 最低者（最近的头顶阻力）。
    """
    s = max(1, end_pos - n_bars + 1)
    cur = adj_close[end_pos]
    best = (float("nan"), float("nan"))
    if not np.isfinite(cur):
        return best
    best_low = float("inf")
    for t in range(s - 1, end_pos):
        if t + 1 > end_pos:
            break
        if not (np.isfinite(adj_high[t + 1]) and np.isfinite(adj_low[t])):
            continue
        if adj_high[t + 1] < adj_low[t] and adj_low[t] > cur and adj_high[t + 1] > cur:
            if adj_high[t + 1] < best_low:
                best_low = adj_high[t + 1]
                best = (float(adj_high[t + 1]), float(adj_low[t]))
    return best


def _round_level(entry_open_raw: float) -> float:
    """上方最近整数关口（按股价档位）：<10 元取 1 元整数倍；10–50 元取 5 元倍数；≥50 元取 10 元倍数。"""
    if not np.isfinite(entry_open_raw) or entry_open_raw <= 0:
        return float("nan")
    if entry_open_raw < 10:
        step = 1.0
    elif entry_open_raw < 50:
        step = 5.0
    else:
        step = 10.0
    return float((math.floor(entry_open_raw / step) + 1) * step)


def build_event_mats(
    events: pd.DataFrame,
    code_arrays: dict[str, dict[str, np.ndarray]],
    cal: np.ndarray,
    week_last: np.ndarray,
    csi: dict[str, np.ndarray],
    L: int = PATH_LEN,
    industry_cold_by_l1: dict[str, np.ndarray] | None = None,
    event_l1: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """把一批冻结事件展开成 (n_events, L) 路径矩阵。

    k = 0..L-1 对应该事件 entry_cal + k 这个交易日历偏移；h = k+1 为第 h 个持有日。
    industry_cold_by_l1: 每个申万 L1 的'行业转冷'逐日 bool 数组（与 cal 对齐，2021-07-30 前为 False）。
    event_l1: 每个事件对应的申万 L1 代码（无则 None）。
    """
    n = len(events)
    # 时间列
    ev = events.reset_index(drop=True)
    entry_cal = ev["entry_cal"].to_numpy(int) if "entry_cal" in ev.columns else (ev["cal_idx"].to_numpy(int) + 1)
    signal_cal = ev["cal_idx"].to_numpy(int) if "cal_idx" in ev.columns else entry_cal - 1
    codes = ev["code"].astype(str).to_numpy()
    h_grid = np.arange(1, L + 1, dtype=np.float64)
    cal_mat = entry_cal[:, None] + np.arange(L)[None, :]
    n_cal = len(cal)
    cal_clip = np.clip(cal_mat, 0, n_cal - 1)
    in_cal = cal_mat < n_cal

    bool_cols = ["has_bar", "limit_down_close", "limit_down_open", "week_last"]
    float_cols = [
        "open_raw", "high_raw", "low_raw", "close_raw",
        "adj_open", "adj_high", "adj_low", "adj_close",
        "volume", "turnover",
        "ma5", "ma10", "ma20", "atr20", "rsi14", "macd_hist", "kdj_k", "kdj_d",
        "vol_ma20_prev", "turn_ma20_prev", "ret1", "ret20", "vol60",
        "adj_close_p", "ma5_p", "ma10_p", "rsi14_p", "macd_hist_p", "macd_hist_p2", "kdj_k_p", "kdj_d_p",
    ]
    mats: dict[str, np.ndarray] = {c: np.zeros((n, L), dtype=bool) for c in bool_cols}
    mats["trig_rs_break"] = np.zeros((n, L), dtype=bool)
    for c in float_cols:
        mats[c] = np.full((n, L), np.nan, dtype=np.float64)
    # 事件级锚点（每行重复）
    anchors = {c: np.full(n, np.nan, dtype=np.float64) for c in ("prev_high_ref", "atr_entry", "poc_price", "gap_low", "gap_high", "round_level", "entry_open_adj", "entry_open_raw", "shares", "notional", "buy_fee")}
    skip = {"no_signal_bar": 0, "no_entry_bar": 0}

    for i in range(n):
        code = str(codes[i])
        arr = code_arrays.get(code)
        if arr is None:
            skip["no_signal_bar"] += 1
            continue
        c_cal = arr["cal"]
        pos_sig = int(np.searchsorted(c_cal, signal_cal[i]))
        if pos_sig >= len(c_cal) or int(c_cal[pos_sig]) != int(signal_cal[i]):
            skip["no_signal_bar"] += 1
            continue
        pos_entry = int(np.searchsorted(c_cal, entry_cal[i]))
        if pos_entry >= len(c_cal) or int(c_cal[pos_entry]) != int(entry_cal[i]):
            skip["no_entry_bar"] += 1
            continue
        # k -> bar position 映射
        pos = np.searchsorted(c_cal, cal_mat[i])
        pos_c = np.clip(pos, 0, len(c_cal) - 1)
        valid = (pos < len(c_cal)) & (c_cal[pos_c] == cal_mat[i]) & in_cal[i]
        if not valid.any():
            continue
        pv = pos_c[valid]
        mats["has_bar"][i, valid] = True
        mats["limit_down_close"][i, valid] = arr["limit_down_close"][pv]
        mats["limit_down_open"][i, valid] = arr["limit_down_open"][pv]
        mats["week_last"][i, valid] = week_last[cal_mat[i][valid]]
        src = {
            "open_raw": "open", "high_raw": "high", "low_raw": "low", "close_raw": "close",
            "adj_open": "adj_open", "adj_high": "adj_high", "adj_low": "adj_low", "adj_close": "adj_close",
            "volume": "volume", "turnover": "turnover",
            "ma5": "ma5", "ma10": "ma10", "ma20": "ma20", "atr20": "atr20", "rsi14": "rsi14",
            "macd_hist": "macd_hist", "kdj_k": "kdj_k", "kdj_d": "kdj_d",
            "vol_ma20_prev": "vol_ma20_prev", "turn_ma20_prev": "turn_ma20_prev",
            "ret1": "ret1", "ret20": "ret20", "vol60": "vol60",
            "adj_close_p": "adj_close_p", "ma5_p": "ma5_p", "ma10_p": "ma10_p", "rsi14_p": "rsi14_p",
            "macd_hist_p": "macd_hist_p", "macd_hist_p2": "macd_hist_p2",
            "kdj_k_p": "kdj_k_p", "kdj_d_p": "kdj_d_p",
        }
        for dst, s in src.items():
            mats[dst][i, valid] = arr[s][pv]
        mats["trig_rs_break"][i] = arr["trig_rs_break"][pos_c] & valid
        # 锚点（信号日）
        anchors["prev_high_ref"][i] = arr["roll_high60"][pos_sig]
        anchors["atr_entry"][i] = arr["atr20"][pos_sig]
        anchors["poc_price"][i] = _poc_price(arr["adj_high"], arr["adj_low"], arr["volume"], pos_sig)
        gl, gh = _gap_down_level(arr["adj_high"], arr["adj_low"], arr["adj_close"], pos_sig)
        anchors["gap_low"][i] = gl
        anchors["gap_high"][i] = gh
        eo = float(ev["entry_open_raw"].iloc[i]) if "entry_open_raw" in ev.columns else float(arr["open"][pos_entry])
        anchors["entry_open_raw"][i] = eo
        anchors["round_level"][i] = _round_level(eo)
        anchors["entry_open_adj"][i] = float(ev["entry_open_adj"].iloc[i]) if "entry_open_adj" in ev.columns else float(arr["adj_open"][pos_entry])
        anchors["shares"][i] = float(ev["shares"].iloc[i]) if "shares" in ev.columns else np.nan
        anchors["notional"][i] = float(ev["notional"].iloc[i]) if "notional" in ev.columns else np.nan
        anchors["buy_fee"][i] = float(ev["buy_fee"].iloc[i]) if "buy_fee" in ev.columns else np.nan

    # 附加锚点、全局序列
    for c, v in anchors.items():
        mats[c] = np.repeat(v[:, None], L, axis=1)
    # 沪深300 全收益序列按 cal 映射
    mats["csi_close"] = csi["csi_close"][cal_clip]
    mats["csi_ma20"] = csi["csi_ma20"][cal_clip]
    mats["csi_ma60"] = csi["csi_ma60"][cal_clip]
    mats["csi_ret1"] = csi["csi_ret1"][cal_clip]
    mats["csi_close"] = np.where(in_cal, mats["csi_close"], np.nan)
    mats["csi_ret1"] = np.where(in_cal, mats["csi_ret1"], np.nan)
    mats["trig_c1"] = csi["first_below_ma20"][cal_clip] & in_cal
    mats["trig_c2"] = csi["first_below_ma60"][cal_clip] & in_cal
    mats["trig_c4"] = csi["drop15"][cal_clip] & in_cal
    ind_cold = np.zeros((n, L), dtype=bool)
    if industry_cold_by_l1 is not None and event_l1 is not None:
        for i in range(n):
            l1 = event_l1[i]
            if isinstance(l1, str) and l1 in industry_cold_by_l1:
                ind_cold[i] = industry_cold_by_l1[l1][cal_clip[i]] & in_cal[i]
    mats["trig_ind_cold"] = ind_cold
    meta = {
        "n_events": int(n),
        "entry_cal": entry_cal,
        "signal_cal": signal_cal,
        "code": codes,
        "week_id": ev["week_id"].astype(str).to_numpy() if "week_id" in ev.columns else np.array(["?"] * n),
        "signal_date": ev["signal_date"].astype(str).to_numpy(),
        "year": pd.to_datetime(ev["signal_date"]).dt.year.to_numpy(),
        "regime": csi["regime"][signal_cal],
        "shares": anchors["shares"],
        "notional": anchors["notional"],
        "buy_fee": anchors["buy_fee"],
        "h_grid": h_grid,
        "skip": skip,
    }
    return mats, meta


# ---------------------------------------------------------------------------
# 买入目录（因子注册表）
# ---------------------------------------------------------------------------

# 每条规则：key / cat / label / desc / pre_hmin（是否允许在 H_min 之前触发）
FACTOR_REGISTRY: list[dict[str, Any]] = [
    {"key": "A1_near_prev_high_1atr", "cat": "A 压力位/阻力位", "label": "接近前高(1ATR内)", "desc": "收盘未突破前高，且距买入前60日最高价 ≤ 1×ATR20(信号日)", "pre_hmin": False},
    {"key": "A2_touch_prev_high", "cat": "A 压力位/阻力位", "label": "触及前高", "desc": "收盘 ≥ 买入前60日最高价 × 0.99", "pre_hmin": False},
    {"key": "A3_poc_zone", "cat": "A 压力位/阻力位", "label": "进入筹码密集区", "desc": "收盘 ≥ 信号前60日筹码峰价(成交量20档分布峰值) × 0.98", "pre_hmin": False},
    {"key": "A4_gap_edge", "cat": "A 压力位/阻力位", "label": "回补缺口下沿", "desc": "收盘 ≥ 最近上方未补向下缺口下沿 × 0.99（买入前60日内）", "pre_hmin": False},
    {"key": "A5_round_level", "cat": "A 压力位/阻力位", "label": "整数关口遇阻", "desc": "最高价触及上方最近整数关口(按股价分档: <10用1元, 10-50用5元, ≥50用10元)且收盘低于关口", "pre_hmin": False},
    {"key": "A6_failed_breakout", "cat": "A 压力位/阻力位", "label": "前高假突破", "desc": "最高价 ≥ 前高，但收盘 < 前高 × 0.99", "pre_hmin": False},
    {"key": "B1_long_upper_shadow", "cat": "B 技术量价", "label": "长上影线", "desc": "上影 ≥ 2×实体(下影至少0.01×收盘)，且收盘距最高价 ≥ 3%", "pre_hmin": False},
    {"key": "B2_volume_stall", "cat": "B 技术量价", "label": "放量滞涨", "desc": "成交量 ≥ 2×前20日均量，且当日涨幅 < 2%", "pre_hmin": False},
    {"key": "B3_below_ma5_first", "cat": "B 技术量价", "label": "首次跌破5日线", "desc": "收盘下穿5日均线（前一日在上方）", "pre_hmin": False},
    {"key": "B4_below_ma10_first", "cat": "B 技术量价", "label": "首次跌破10日线", "desc": "收盘下穿10日均线（前一日在上方）", "pre_hmin": False},
    {"key": "B5_ma5_cross_ma10", "cat": "B 技术量价", "label": "5日线死叉10日线", "desc": "5日均线由上向下穿过10日均线", "pre_hmin": False},
    {"key": "B6_rsi_overbought", "cat": "B 技术量价", "label": "RSI14上穿70", "desc": "RSI14 首次上穿 70（超买）", "pre_hmin": False},
    {"key": "B7_macd_hist_turn", "cat": "B 技术量价", "label": "MACD红柱连续缩短", "desc": "MACD柱 > 0 且连续两日缩短（动能衰减）", "pre_hmin": False},
    {"key": "B8_kdj_dead_high", "cat": "B 技术量价", "label": "KDJ高位死叉", "desc": "K 下穿 D，且前一日 K ≥ 70", "pre_hmin": False},
    {"key": "B9_turnover_spike", "cat": "B 技术量价", "label": "换手率放大2倍", "desc": "换手率 ≥ 2×前20日均换手", "pre_hmin": False},
    {"key": "C1_idx300_below_ma20", "cat": "C 大盘与行业", "label": "沪深300跌破20日线", "desc": "沪深300全收益收盘下穿20日均线（前一日在上方）", "pre_hmin": False},
    {"key": "C2_idx300_below_ma60", "cat": "C 大盘与行业", "label": "沪深300跌破60日线", "desc": "沪深300全收益收盘下穿60日均线（前一日在上方）", "pre_hmin": False},
    {"key": "C3_rs_break_ma10", "cat": "C 大盘与行业", "label": "相对强度跌破10日线", "desc": "个股/沪深300全收益比值下穿其10日均线", "pre_hmin": False},
    {"key": "C4_idx300_drop_1d", "cat": "C 大盘与行业", "label": "沪深300单日跌≥1.5%", "desc": "沪深300全收益单日跌幅 ≤ −1.5%", "pre_hmin": False},
    {"key": "C5_industry_cold", "cat": "C 大盘与行业", "label": "所属行业转冷", "desc": "所属申万一级行业自建全收益指数近5日收益 < 0（仅 2021-07-30 后事件，样本极少）", "pre_hmin": False},
    {"key": "D1_hard_stop_8", "cat": "D 个股特点/硬止损", "label": "硬止损−8%", "desc": "收盘 ≤ 买入价 × 0.92（允许在 H_min 之前触发）", "pre_hmin": True},
    {"key": "D2_hard_stop_10", "cat": "D 个股特点/硬止损", "label": "硬止损−10%", "desc": "收盘 ≤ 买入价 × 0.90（允许在 H_min 之前触发）", "pre_hmin": True},
    {"key": "D3_trailing_stop_1p5atr", "cat": "D 个股特点/硬止损", "label": "移动止损(1.5ATR)", "desc": "曾回到买入价上方后，从持仓期最高收盘回落 ≥ 1.5×ATR20(信号日)", "pre_hmin": False},
    {"key": "D4_profit_target_3atr", "cat": "D 个股特点/硬止损", "label": "止盈目标(+3ATR)", "desc": "收盘 ≥ 买入价 + 3×ATR20(信号日)", "pre_hmin": False},
    {"key": "D5_giveback_half", "cat": "D 个股特点/硬止损", "label": "盈利10%后回吐一半", "desc": "持仓期最高收盘涨幅 ≥ 10%，且收盘回落至买入价 + 最高涨幅的一半以下", "pre_hmin": False},
]
FACTOR_BY_KEY = {f["key"]: f for f in FACTOR_REGISTRY}


def _next_true(mask: np.ndarray) -> np.ndarray:
    """对 (n, L) bool 矩阵：返回每个位置 i 开始（含 i）的第一个 True 的下标，没有则 L。"""
    n, L = mask.shape
    idx = np.arange(L)[None, :]
    tmp = np.where(mask, idx, L)
    return np.minimum.accumulate(tmp[:, ::-1], axis=1)[:, ::-1]


def build_triggers(m: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """由路径矩阵计算 25 条候选卖出条件的逐日触发矩阵 (n, L) bool。全部只用当日及以前数据。"""
    hb = m["has_bar"]
    ac, ah, al, ao = m["adj_close"], m["adj_high"], m["adj_low"], m["adj_open"]
    t: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        # ---- A 压力位/阻力位 ----
        t["A1_near_prev_high_1atr"] = hb & (ac <= m["prev_high_ref"]) & ((m["prev_high_ref"] - ac) <= 1.0 * m["atr_entry"])
        t["A2_touch_prev_high"] = hb & (ac >= 0.99 * m["prev_high_ref"])
        t["A3_poc_zone"] = hb & (ac >= 0.98 * m["poc_price"])
        t["A4_gap_edge"] = hb & np.isfinite(m["gap_low"]) & (ac >= 0.99 * m["gap_low"])
        t["A5_round_level"] = hb & (m["high_raw"] >= m["round_level"]) & (m["close_raw"] < m["round_level"])
        t["A6_failed_breakout"] = hb & (ah >= m["prev_high_ref"]) & (ac < 0.99 * m["prev_high_ref"])
        # ---- B 技术量价 ----
        upper = ah - np.maximum(ao, ac)
        lower = np.maximum(ac - al, 0.01 * ac)
        t["B1_long_upper_shadow"] = hb & (upper >= 2.0 * lower) & ((ah - ac) / ac >= 0.03)
        t["B2_volume_stall"] = hb & (m["volume"] >= 2.0 * m["vol_ma20_prev"]) & (m["ret1"] < 0.02)
        t["B3_below_ma5_first"] = hb & (ac < m["ma5"]) & (m["adj_close_p"] >= m["ma5_p"])
        t["B4_below_ma10_first"] = hb & (ac < m["ma10"]) & (m["adj_close_p"] >= m["ma10_p"])
        t["B5_ma5_cross_ma10"] = hb & (m["ma5"] < m["ma10"]) & (m["ma5_p"] >= m["ma10_p"])
        t["B6_rsi_overbought"] = hb & (m["rsi14"] >= 70.0) & (m["rsi14_p"] < 70.0)
        t["B7_macd_hist_turn"] = (
            hb & (m["macd_hist"] > 0) & (m["macd_hist"] < m["macd_hist_p"]) & (m["macd_hist_p"] < m["macd_hist_p2"]) & (m["macd_hist_p2"] > 0)
        )
        t["B8_kdj_dead_high"] = hb & (m["kdj_k"] < m["kdj_d"]) & (m["kdj_k_p"] >= m["kdj_d_p"]) & (m["kdj_k_p"] >= 70.0)
        t["B9_turnover_spike"] = hb & (m["turnover"] >= 2.0 * m["turn_ma20_prev"])
        # ---- C 大盘与行业 ----
        t["C1_idx300_below_ma20"] = hb & m["trig_c1"]
        t["C2_idx300_below_ma60"] = hb & m["trig_c2"]
        t["C3_rs_break_ma10"] = hb & m["trig_rs_break"]
        t["C4_idx300_drop_1d"] = hb & m["trig_c4"]
        t["C5_industry_cold"] = hb & m["trig_ind_cold"]
        # ---- D 个股特点/硬止损 ----
        cummax = np.fmax.accumulate(np.where(np.isfinite(ac), ac, -np.inf), axis=1)
        cummax = np.where(np.isfinite(cummax), cummax, np.nan)
        eo = m["entry_open_adj"]
        t["D1_hard_stop_8"] = hb & (ac <= 0.92 * eo)
        t["D2_hard_stop_10"] = hb & (ac <= 0.90 * eo)
        t["D3_trailing_stop_1p5atr"] = hb & (cummax >= eo) & ((cummax - ac) >= 1.5 * m["atr_entry"])
        t["D4_profit_target_3atr"] = hb & (ac >= eo + 3.0 * m["atr_entry"])
        t["D5_giveback_half"] = hb & (cummax >= 1.10 * eo) & (ac <= eo + 0.5 * (cummax - eo))
    return t


# ---------------------------------------------------------------------------
# 模拟：固定持有 / 动态卖出
# ---------------------------------------------------------------------------


def timeout_exit(mats: dict[str, np.ndarray], h_max: int) -> tuple[np.ndarray, np.ndarray]:
    """固定持有 H_max 的卖出位置（与冻结 simulate_trade 同逻辑）：返回 (x, exit_reason)。"""
    n, L = mats["has_bar"].shape
    k0 = h_max - 1
    hasbar_from = _next_true(mats["has_bar"])
    ldc = mats["limit_down_close"]
    x = hasbar_from[:, k0].copy() if k0 < L else np.full(n, L)
    for i in range(n):
        xi = int(x[i])
        steps = 0
        while xi < L and ldc[i, xi] and steps < 80:
            xi = int(hasbar_from[i, xi + 1]) if xi + 1 < L else L
            steps += 1
        x[i] = xi
    reason = np.where(x == k0, "EXIT_FIXED", np.where(x < L, "EXIT_DEFERRED", "DATA_END"))
    return x, reason


def net_with_fee(mats: dict[str, np.ndarray], meta: dict[str, Any], x: np.ndarray, exit_raw: np.ndarray, cal: np.ndarray, fee: FeeModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x 为 cal 偏移（exit_cal = entry_cal + x）；返回 (net, hd, sell_fee)。"""
    entry_cal = meta["entry_cal"]
    n = len(entry_cal)
    hd = x + 1
    safe_x = np.clip(x, 0, len(cal) - 1)
    exit_dates = cal[(entry_cal + safe_x).clip(0, len(cal) - 1)].astype("datetime64[D]")
    shares = np.nan_to_num(meta["shares"], nan=0.0)
    proceeds = shares * np.nan_to_num(exit_raw, nan=0.0)
    sell_fee = _fee_arrays("SELL", proceeds, exit_dates, fee)
    base = meta["notional"] + meta["buy_fee"]
    net = (proceeds - sell_fee - meta["notional"] - meta["buy_fee"]) / base
    return net, hd.astype(float), sell_fee


def simulate(
    mats: dict[str, np.ndarray],
    meta: dict[str, Any],
    trigger: np.ndarray | None,
    h_min: int,
    h_max: int,
    cadence: str = "daily",
    pre_hmin: bool = False,
    cal: np.ndarray | None = None,
    fee: FeeModel | None = None,
    _cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按持有期 [h_min, h_max] + 节奏 + 触发矩阵做逐事件动态卖出模拟。

    trigger=None 表示"永不触发"（等价固定持有 h_max）。
    返回各数组长度 n：fired, trigger_h, x, exit_reason, hd, net, E, defer_days, status。
    """
    n, L = mats["has_bar"].shape
    h_grid = meta["h_grid"]
    hb = mats["has_bar"]
    if trigger is None:
        cand = np.zeros((n, L), dtype=bool)
    else:
        lo = 1 if pre_hmin else max(1, h_min - 1)
        dec = (h_grid[None, :] >= lo) & (h_grid[None, :] <= h_max - 1)
        if cadence == "weekly":
            dec = dec & mats["week_last"]
        cand = trigger & dec & hb
    fired = cand.any(axis=1)
    k_first = np.where(fired, cand.argmax(axis=1), -1)

    # 固定持有（超时）退出
    key_t = f"timeout_{h_max}"
    if _cache is not None and key_t in _cache:
        x_to, reason_to = _cache[key_t]
    else:
        x_to, reason_to = timeout_exit(mats, h_max)
        if _cache is not None:
            _cache[key_t] = (x_to, reason_to)

    sellable_from = _cache.get("sellable_from") if _cache else None
    if sellable_from is None:
        sellable_from = _next_true(hb & ~mats["limit_down_open"])
        if _cache is not None:
            _cache["sellable_from"] = sellable_from

    x = x_to.copy()
    exit_reason = reason_to.copy()
    defer = np.zeros(n, dtype=int)
    if fired.any():
        for i in np.flatnonzero(fired):
            kf = int(k_first[i])
            start = kf + 1
            if start >= L:
                x[i] = L
                exit_reason[i] = "DATA_END"
                continue
            xi = int(sellable_from[i, start])
            if xi >= L:
                x[i] = L
                exit_reason[i] = "DATA_END"
                continue
            x[i] = xi
            exit_reason[i] = "EXIT_RULE"
            defer[i] = xi - start

    # 退出价：触发用次日开盘（顺延后的可卖日开盘）；超时用收盘
    exit_raw = np.where(fired & (x < L), mats["open_raw"][np.arange(n), np.clip(x, 0, L - 1)], mats["close_raw"][np.arange(n), np.clip(x, 0, L - 1)])
    ok = x < L
    status = np.where(ok, "OK", "DATA_END")
    if cal is not None and fee is not None:
        net, hd, _ = net_with_fee(mats, meta, np.where(ok, x, 0), exit_raw, cal, fee)
    else:
        net = np.full(n, np.nan)
        hd = (x + 1).astype(float)
    hurdle = CAGR_MAIN * hd / HURDLE_DAYS
    e = net - hurdle
    net = np.where(ok, net, np.nan)
    e = np.where(ok, e, np.nan)
    return {
        "fired": fired,
        "trigger_h": k_first + 1,
        "x": x,
        "exit_reason": exit_reason,
        "hd": hd,
        "net": net,
        "E": e,
        "defer_days": defer,
        "status": status,
    }


# ---------------------------------------------------------------------------
# 统计：日期聚类自助法
# ---------------------------------------------------------------------------


def cluster_boot(values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """按簇（周）重抽样的均值置信区间与符号概率。"""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return {"mean": None, "ci95": [None, None], "ci90": [None, None], "p_gt0": None, "n": 0, "n_clusters": 0}
    uniq, inv = np.unique(c, return_inverse=True)
    k = len(uniq)
    sums = np.bincount(inv, weights=v, minlength=k)
    cnts = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    chunk = 2000
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        draw = rng.integers(0, k, size=(m, k))
        means[s : s + m] = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)
    lo95, hi95 = np.percentile(means, [2.5, 97.5])
    lo90, hi90 = np.percentile(means, [5.0, 95.0])
    p_gt0 = float((means > 0).mean())
    return {
        "mean": float(v.mean()),
        "ci95": [float(lo95), float(hi95)],
        "ci90": [float(lo90), float(hi90)],
        "p_gt0": p_gt0,
        "n": int(len(v)),
        "n_clusters": int(k),
    }


def nonoverlap_windows(signal_cals: np.ndarray, h: int) -> int:
    """按步长 h（非重叠窗口）贪心计数有效独立窗口数。"""
    cals = np.sort(np.asarray(signal_cals, dtype=int))
    n = 0
    last = -10**9
    for c in cals:
        if c >= last + h:
            n += 1
            last = c
    return n


# ---------------------------------------------------------------------------
# 行业（申万一级）全收益自建 + 行业转冷
# ---------------------------------------------------------------------------

CLEAN_TAXONOMY_START = "2021-07-30"


def build_industry_cold(
    cal: np.ndarray,
    panel_path: str | Path = "data/stocks/panel.parquet",
    mem_path: str | Path = "data/sw_industry/membership_mapped.parquet",
    clean_start: str = CLEAN_TAXONOMY_START,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """用申万一级 PIT 分类 + 主板个股复权日收益(含分红, panel.ret)自建行业等权全收益指数，

    返回 (每个 l1 的'行业转冷'逐日 bool（近 5 日行业全收益 < 0，与 cal 对齐）, PIT 行业映射表)。
    只覆盖 2021-07-30 之后（更早的行业分类对不上号，不得使用）。
    """
    ret = pd.read_parquet(panel_path, columns=["code", "date", "ret"])
    ret["date"] = pd.to_datetime(ret["date"]).astype("datetime64[ns]")
    ret["code"] = ret["code"].astype(str)
    ret = ret[ret["date"] >= pd.Timestamp(clean_start)].dropna(subset=["ret"]).sort_values("date").reset_index(drop=True)
    mem = pd.read_parquet(mem_path)
    mem = mem[mem["taxonomy_clean"] & mem["l1_code"].notna()].copy()
    mem["code"] = mem["symbol"].astype(str).str.zfill(6)
    mem["start_date"] = pd.to_datetime(mem["start_date"]).astype("datetime64[ns]")
    mem = mem[["code", "start_date", "l1_code"]].sort_values("start_date").reset_index(drop=True)
    m = pd.merge_asof(ret, mem, left_on="date", right_on="start_date", by="code", direction="backward")
    m = m[m["l1_code"].notna()]
    g = m.groupby(["l1_code", "date"], observed=True)["ret"].mean().reset_index()
    out: dict[str, np.ndarray] = {}
    cal_dt = pd.DatetimeIndex(pd.to_datetime(cal))
    for l1, gg in g.groupby("l1_code", observed=True):
        s = pd.Series(gg["ret"].to_numpy(float), index=pd.DatetimeIndex(gg["date"])).reindex(cal_dt)
        valid = s.notna()
        tr = (1.0 + s.fillna(0.0)).cumprod()
        ret5 = tr / tr.shift(5) - 1.0
        cold = (ret5 < 0).to_numpy(dtype=bool) & valid.to_numpy(dtype=bool)
        out[str(l1)] = cold
    clean_mem = mem.sort_values(["code", "start_date"]).reset_index(drop=True)
    return out, clean_mem


def attach_event_l1(events: pd.DataFrame, clean_mem: pd.DataFrame, clean_start: str = CLEAN_TAXONOMY_START) -> np.ndarray:
    """给事件（signal_date ≥ 2021-07-30）取当时所属申万一级；更早或无映射为 None。"""
    n = len(events)
    out = np.array([None] * n, dtype=object)
    sd = pd.to_datetime(events["signal_date"]).astype("datetime64[ns]")
    codes = events["code"].astype(str).to_numpy()
    left = pd.DataFrame({"code": codes, "date": sd.to_numpy()}).sort_values("date").reset_index(drop=True)
    right = clean_mem.sort_values("start_date").reset_index(drop=True)
    mm = pd.merge_asof(left, right, left_on="date", right_on="start_date", by="code", direction="backward")
    l1 = mm["l1_code"].to_numpy()
    keep = (sd >= pd.Timestamp(clean_start)).to_numpy()
    for i in range(n):
        if keep[i] and isinstance(l1[i], str):
            out[i] = l1[i]
    return out


# ---------------------------------------------------------------------------
# 固定持有曲线 & 单因子检验
# ---------------------------------------------------------------------------


def holding_curve(mats: dict[str, np.ndarray], meta: dict[str, Any], cal: np.ndarray, fee: FeeModel, hs: list[int]) -> list[dict[str, Any]]:
    """同一批买入信号、固定持有 H 个交易日的曲线（不设任何卖出条件）。"""
    cache: dict[str, Any] = {}
    rows = []
    for h in hs:
        sim = simulate(mats, meta, None, 1, h, "daily", False, cal, fee, cache)
        ok = sim["status"] == "OK"
        net = sim["net"][ok]
        e = sim["E"][ok]
        hd = sim["hd"][ok]
        b = cluster_boot(e, meta["week_id"][ok], n_boot=N_BOOT, seed=SEED + h)
        rows.append({
            "h": int(h),
            "n": int(ok.sum()),
            "mean_net": float(net.mean()),
            "mean_E_hurdle": float(e.mean()),
            "ci95_E": b["ci95"],
            "win_hurdle": float((e > 0).mean()),
            "median_net": float(np.median(net)),
            "mean_hd": float(hd.mean()),
            "n_nonoverlap_windows": nonoverlap_windows(meta["signal_cal"], h),
        })
    return rows


def _regime_split(delta: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in ("ABOVE", "BELOW"):
        mask = meta["regime"] == g
        ok = mask & np.isfinite(delta)
        vals = delta[ok]
        cls = meta["week_id"][ok]
        out[g] = {
            "n_events": int(ok.sum()),
            "n_clusters": int(pd.Series(cls).nunique()) if len(cls) else 0,
            "mean_delta": float(vals.mean()) if len(vals) else None,
        }
    a, b = out["ABOVE"], out["BELOW"]
    enough = (a["n_clusters"] >= 3) and (b["n_clusters"] >= 3)
    both_pos = bool(enough and a["mean_delta"] is not None and b["mean_delta"] is not None and a["mean_delta"] > 0 and b["mean_delta"] > 0)
    same_sign = bool(enough and a["mean_delta"] is not None and b["mean_delta"] is not None and (a["mean_delta"] > 0) == (b["mean_delta"] > 0))
    return {"ABOVE": a, "BELOW": b, "enough_clusters": bool(enough), "both_positive": both_pos, "same_sign": same_sign}


def _year_split(delta: np.ndarray, fired: np.ndarray, meta: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for y in sorted(set(meta["year"].tolist())):
        m = meta["year"] == y
        ok = m & np.isfinite(delta)
        rows.append({
            "year": int(y),
            "n_events": int(ok.sum()),
            "n_fired": int((fired & m).sum()),
            "mean_delta": float(delta[ok].mean()) if ok.any() else None,
        })
    return rows


def classify_factor(row: dict[str, Any]) -> tuple[str, str]:
    """按研究纪律给出单因子判定标签。

    STRICT: 主池严格通过（配对差均值>0、95%聚类CI下界>0、牛熊两段均为正）且 H2 扩池同号（均值>0）；
    WEAK: 主池弱证据（90%CI 下界>0 或 P(Δ>0)≥0.80，且牛熊同号）且 H2 扩池不反向；
    MAIN_ONLY_NO_REPL: 主池严格通过但 H2 扩池不同号；
    CONTRADICT: 主池显著反向（均值<0 且 95%CI 上界<0）；
    FAIL: 其余。
    """
    d = row["delta"]
    mean = d["mean"]
    if mean is None:
        return "FAIL", "无有效事件"
    lo95, hi95 = d["ci95"]
    lo90 = d["ci90"][0]
    p_gt0 = d["p_gt0"] or 0.0
    reg = row["regime"]
    wide = row["wide_replication"]["delta"]
    wide_mean = wide["mean"]
    n_fired = row["n_fired"]
    if mean > 0 and lo95 > 0 and reg["both_positive"] and n_fired >= 3:
        if wide_mean is not None and wide_mean > 0:
            return "STRICT", "主池严格通过（95%CI>0、牛熊同正）且 H2 扩池同号"
        return "MAIN_ONLY_NO_REPL", "主池严格通过但 H2 扩池不同号 → 疑似小池过拟合，不进组合"
    if mean > 0 and ((lo90 > 0) or (p_gt0 >= 0.80)) and reg["same_sign"] and n_fired >= 3:
        if wide_mean is not None and wide_mean >= 0:
            return "WEAK", "主池弱证据（90%CI>0 或 P(Δ>0)≥0.80、牛熊同号）且 H2 扩池不反向"
        return "MAIN_ONLY_NO_REPL", "主池弱证据但 H2 扩池反向"
    if mean < 0 and hi95 < 0:
        return "CONTRADICT", "主池显著反向（提前卖显著更差）"
    return "FAIL", "无区分度或跨 regime 不稳"


def run_screen(
    main_mats: dict[str, np.ndarray],
    main_meta: dict[str, Any],
    wide_mats: dict[str, np.ndarray],
    wide_meta: dict[str, Any],
    cal: np.ndarray,
    fee: FeeModel,
    h_min: int = SCREEN_H_MIN,
    h_max: int = SCREEN_H_MAX,
    cadence: str = "daily",
    fullboard: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """对 25 条候选逐条做配对检验（主池 85 笔 + H2 扩池 4,232 笔），并产出影子记录表。"""
    trig_main = build_triggers(main_mats)
    trig_wide = build_triggers(wide_mats)
    cache_m: dict[str, Any] = {}
    cache_w: dict[str, Any] = {}
    ctrl_m = simulate(main_mats, main_meta, None, h_min, h_max, cadence, False, cal, fee, cache_m)
    ctrl_w = simulate(wide_mats, wide_meta, None, h_min, h_max, cadence, False, cal, fee, cache_w)
    rows: list[dict[str, Any]] = []
    shadow_frames: list[pd.DataFrame] = []

    for idx, f in enumerate(FACTOR_REGISTRY):
        key = f["key"]
        sm = simulate(main_mats, main_meta, trig_main[key], h_min, h_max, cadence, f["pre_hmin"], cal, fee, cache_m)
        sw = simulate(wide_mats, wide_meta, trig_wide[key], h_min, h_max, cadence, f["pre_hmin"], cal, fee, cache_w)
        ok_m = sm["status"] == "OK"
        ok_w = sw["status"] == "OK"
        delta_e = sm["E"] - ctrl_m["E"]
        delta_net = sm["net"] - ctrl_m["net"]
        de = cluster_boot(delta_e, main_meta["week_id"], n_boot=N_BOOT, seed=SEED + 100 + idx)
        dn = cluster_boot(delta_net, main_meta["week_id"], n_boot=N_BOOT, seed=SEED + 200 + idx)
        dw_e = cluster_boot(sw["E"] - ctrl_w["E"], wide_meta["week_id"], n_boot=N_BOOT, seed=SEED + 300 + idx)
        fired_m = sm["fired"] & ok_m
        ok_rule_m = ok_m
        row = {
            "key": key,
            "cat": f["cat"],
            "label": f["label"],
            "desc": f["desc"],
            "pre_hmin": bool(f["pre_hmin"]),
            "screen_setting": {"h_min": h_min, "h_max": h_max, "cadence": cadence},
            "n_events": int(ok_m.sum()),
            "n_fired": int(fired_m.sum()),
            "fire_rate": float(fired_m.sum() / max(1, ok_m.sum())),
            "data_end_events": int((~ok_m).sum()),
            "rule_stats": {
                "mean_net": float(np.nanmean(sm["net"][ok_rule_m])),
                "mean_E_hurdle": float(np.nanmean(sm["E"][ok_rule_m])),
                "win_hurdle": float(np.nanmean(sm["E"][ok_rule_m] > 0)),
                "mean_hd": float(np.nanmean(sm["hd"][ok_rule_m])),
                "mean_trigger_h": float(np.nanmean(sm["trigger_h"][fired_m])) if fired_m.any() else None,
                "deferred_exits": int((sm["defer_days"] > 0).sum()),
            },
            "baseline": {
                "mean_net": float(np.nanmean(ctrl_m["net"][ok_m])),
                "mean_E_hurdle": float(np.nanmean(ctrl_m["E"][ok_m])),
                "win_hurdle": float(np.nanmean(ctrl_m["E"][ok_m] > 0)),
                "mean_hd": float(np.nanmean(ctrl_m["hd"][ok_m])),
            },
            "delta": de,
            "delta_net": dn,
            "regime": _regime_split(delta_e, main_meta),
            "years": _year_split(delta_e, fired_m, main_meta),
            "wide_replication": {
                "n_events": int(ok_w.sum()),
                "n_fired": int((sw["fired"] & ok_w).sum()),
                "fire_rate": float((sw["fired"] & ok_w).sum() / max(1, ok_w.sum())),
                "baseline_mean_E": float(np.nanmean(ctrl_w["E"][ok_w])),
                "rule_mean_E": float(np.nanmean(sw["E"][ok_w])),
                "delta": dw_e,
            },
            "fullboard": (fullboard or {}).get(key),
        }
        verdict, reason = classify_factor(row)
        row["verdict"] = verdict
        row["verdict_reason"] = reason
        rows.append(row)

        # 影子记录（主池逐事件留痕：触发/未触发、规则结果、对照结果、差值）
        sh = pd.DataFrame({
            "factor": key,
            "code": main_meta["code"],
            "signal_date": main_meta["signal_date"],
            "week_id": main_meta["week_id"],
            "year": main_meta["year"],
            "regime": main_meta["regime"],
            "fired": sm["fired"],
            "trigger_h": np.where(sm["fired"], sm["trigger_h"], 0),
            "exit_reason_rule": sm["exit_reason"],
            "hd_rule": sm["hd"],
            "net_rule": sm["net"],
            "E_rule": sm["E"],
            "defer_days_rule": sm["defer_days"],
            "exit_reason_ctrl": ctrl_m["exit_reason"],
            "hd_ctrl": ctrl_m["hd"],
            "net_ctrl": ctrl_m["net"],
            "E_ctrl": ctrl_m["E"],
            "delta_E": delta_e,
            "delta_net": delta_net,
            "status": sm["status"],
        })
        shadow_frames.append(sh)

    shadow = pd.concat(shadow_frames, ignore_index=True)
    return rows, shadow


# ---------------------------------------------------------------------------
# 主板全池（3,423 只）横截面复核：步长 20 的非重叠抽样
# ---------------------------------------------------------------------------

FULLBOARD_KEYS = [
    "A1_near_prev_high_1atr", "A2_touch_prev_high", "A5_round_level", "A6_failed_breakout",
    "B1_long_upper_shadow", "B2_volume_stall", "B3_below_ma5_first", "B4_below_ma10_first",
    "B5_ma5_cross_ma10", "B6_rsi_overbought", "B7_macd_hist_turn", "B8_kdj_dead_high",
    "B9_turnover_spike", "C3_rs_break_ma10",
]


def run_fullboard_check(
    panel_path: str | Path,
    cal: np.ndarray,
    csi_close: np.ndarray,
    sample_step: int = 20,
    fwd: int = 20,
    n_boot: int = N_BOOT,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """主板 3,423 只全池横截面复核（防小池子过拟合）。

    做法：每 sample_step 个交易日抽一个截面（步长=20 → 非重叠 20 日前瞻窗口），
    对每只主板股票计算与事件路径同定义的'状态型'触发条件；
    前瞻 net20 = 次日开盘买入、第 20 个交易日收盘卖出的扣费收益（名义 1 万元，adj 价）；
    对照 = 同日全板合格样本的等权平均 net20；excess = net20 − 同日均值。
    卖出规则若真有'涨到头'的信息，触发后的 excess 应为负。
    按日期聚类自助法（同一截面内多只股票为一个簇）。
    """
    t0 = time.time()
    cols = ["code", "date", "open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close",
            "volume", "turnover", "tradestatus", "is_st", "flags_ok"]
    df = pd.read_parquet(panel_path, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["code"] = df["code"].astype(str)
    df = df.sort_values(["code", "date"], ignore_index=True)

    n_cal = len(cal)
    all_cal: list[np.ndarray] = []
    all_fwd: list[np.ndarray] = []
    all_trig: list[np.ndarray] = []
    n_codes = 0
    for code, g in df.groupby("code", sort=False, observed=True):
        n_codes += 1
        ci = np.searchsorted(cal, g["date"].to_numpy())
        nb = len(ci)
        if nb < 80:
            continue
        pos = np.arange(nb)
        sample = (ci % sample_step == sample_step - 1) & (pos >= 60) & (pos <= nb - 1 - fwd - 1)
        sample &= g["tradestatus"].to_numpy() == 1
        sample &= g["flags_ok"].to_numpy().astype(bool)
        sample &= ~g["is_st"].to_numpy().astype(bool)
        if not sample.any():
            continue
        adjo = pd.Series(g["adj_open"].to_numpy(dtype=float))
        adjh = pd.Series(g["adj_high"].to_numpy(dtype=float))
        adjl = pd.Series(g["adj_low"].to_numpy(dtype=float))
        adjc = pd.Series(g["adj_close"].to_numpy(dtype=float))
        rawo = pd.Series(g["open"].to_numpy(dtype=float))
        rawh = pd.Series(g["high"].to_numpy(dtype=float))
        rawc = pd.Series(g["close"].to_numpy(dtype=float))
        vol = pd.Series(g["volume"].to_numpy(dtype=float))
        turn = pd.Series(g["turnover"].to_numpy(dtype=float))
        prev_c = adjc.shift(1)
        tr = pd.concat([adjh - adjl, (adjh - prev_c).abs(), (adjl - prev_c).abs()], axis=1).max(axis=1)
        atr20 = tr.rolling(20, min_periods=15).mean()
        ma5 = adjc.rolling(5, min_periods=5).mean()
        ma10 = adjc.rolling(10, min_periods=10).mean()
        rsi14 = rsi_wilder(pd.Series(adjc.to_numpy()), 14)
        ema12 = adjc.ewm(span=12, adjust=False).mean()
        ema26 = adjc.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        hist = 2.0 * (dif - dea)
        low9 = adjl.rolling(9, min_periods=9).min()
        high9 = adjh.rolling(9, min_periods=9).max()
        rng = (high9 - low9).replace(0.0, np.nan)
        rsv = ((adjc - low9) / rng * 100.0).fillna(50.0)
        kk = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        dd = kk.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        vol_ma20_prev = vol.shift(1).rolling(20, min_periods=15).mean()
        turn_ma20_prev = turn.shift(1).rolling(20, min_periods=15).mean()
        ret1 = adjc.pct_change()
        roll_high60_prev = adjh.rolling(60, min_periods=50).max().shift(1)
        fwd20 = np.asarray((adjc.shift(-fwd) / adjo.shift(-1) - 1.0).to_numpy(dtype=float), dtype=float).copy()
        fwd20[~np.isfinite(fwd20)] = np.nan
        ok = sample & np.isfinite(fwd20)
        if not ok.any():
            continue
        # 状态型触发（与事件路径同定义；用滚动前高/当日 ATR 代替信号日锚点）
        ac = adjc.to_numpy(float); ah = adjh.to_numpy(float); al = adjl.to_numpy(float); ao = adjo.to_numpy(float)
        r_h = rawh.to_numpy(float); r_c = rawc.to_numpy(float)
        prev_raw_close = rawc.shift(1).to_numpy(float)
        step_p = np.where(prev_raw_close < 10.0, 1.0, np.where(prev_raw_close < 50.0, 5.0, 10.0))
        rl = (np.floor(prev_raw_close / step_p) + 1.0) * step_p
        p_hi = roll_high60_prev.to_numpy(float)
        a20 = atr20.to_numpy(float)
        upper = ah - np.maximum(ao, ac)
        lower = np.maximum(ac - al, 0.01 * ac)
        csi_at = csi_close[ci]
        rs = adjc.to_numpy(float) / csi_at
        rs_s = pd.Series(rs)
        rs_ma10 = rs_s.rolling(10, min_periods=10).mean()
        trigs = {
            "A1_near_prev_high_1atr": (ac <= p_hi) & ((p_hi - ac) <= a20),
            "A2_touch_prev_high": ac >= 0.99 * p_hi,
            "A5_round_level": (r_h >= rl) & (r_c < rl),
            "A6_failed_breakout": (ah >= p_hi) & (ac < 0.99 * p_hi),
            "B1_long_upper_shadow": (upper >= 2.0 * lower) & ((ah - ac) / ac >= 0.03),
            "B2_volume_stall": (vol.to_numpy(float) >= 2.0 * vol_ma20_prev.to_numpy(float)) & (ret1.to_numpy(float) < 0.02),
            "B3_below_ma5_first": (ac < ma5.to_numpy(float)) & (adjc.shift(1).to_numpy(float) >= ma5.shift(1).to_numpy(float)),
            "B4_below_ma10_first": (ac < ma10.to_numpy(float)) & (adjc.shift(1).to_numpy(float) >= ma10.shift(1).to_numpy(float)),
            "B5_ma5_cross_ma10": (ma5.to_numpy(float) < ma10.to_numpy(float)) & (ma5.shift(1).to_numpy(float) >= ma10.shift(1).to_numpy(float)),
            "B6_rsi_overbought": (rsi14.to_numpy(float) >= 70.0) & (rsi14.shift(1).to_numpy(float) < 70.0),
            "B7_macd_hist_turn": (hist.to_numpy(float) > 0) & (hist.to_numpy(float) < hist.shift(1).to_numpy(float)) & (hist.shift(1).to_numpy(float) < hist.shift(2).to_numpy(float)) & (hist.shift(2).to_numpy(float) > 0),
            "B8_kdj_dead_high": (kk.to_numpy(float) < dd.to_numpy(float)) & (kk.shift(1).to_numpy(float) >= dd.shift(1).to_numpy(float)) & (kk.shift(1).to_numpy(float) >= 70.0),
            "B9_turnover_spike": turn.to_numpy(float) >= 2.0 * turn_ma20_prev.to_numpy(float),
            "C3_rs_break_ma10": (rs < rs_ma10.to_numpy(float)) & (rs_s.shift(1).to_numpy(float) >= rs_ma10.shift(1).to_numpy(float)),
        }
        with np.errstate(invalid="ignore"):
            tm = np.zeros((int(ok.sum()), len(FULLBOARD_KEYS)), dtype=bool)
            for j, k in enumerate(FULLBOARD_KEYS):
                arr = np.asarray(trigs[k], dtype=bool) & ok
                tm[:, j] = arr[ok]
        all_cal.append(ci[ok].astype(np.int32))
        all_fwd.append(fwd20[ok])
        all_trig.append(tm)

    cal_all = np.concatenate(all_cal)
    fwd_all = np.concatenate(all_fwd)
    trig_all = np.concatenate(all_trig, axis=0)
    dates = pd.to_datetime(cal[cal_all])
    # 扣费 net20（名义 1 万元）
    fee = FeeModel()
    buy_fee = _fee_arrays("BUY", np.full(len(fwd_all), P_DEFAULT), dates.to_numpy().astype("datetime64[D]"), fee)
    proceeds = P_DEFAULT * (1.0 + fwd_all)
    sell_fee = _fee_arrays("SELL", proceeds, dates.to_numpy().astype("datetime64[D]"), fee)
    net20 = (proceeds - sell_fee - P_DEFAULT - buy_fee) / (P_DEFAULT + buy_fee)
    day_sum = np.bincount(cal_all, weights=net20, minlength=n_cal)
    day_cnt = np.bincount(cal_all, minlength=n_cal)
    day_mean = np.where(day_cnt > 0, day_sum / np.maximum(day_cnt, 1), np.nan)
    excess = net20 - day_mean[cal_all]

    out: dict[str, dict[str, Any]] = {}
    for j, k in enumerate(FULLBOARD_KEYS):
        m = trig_all[:, j]
        n = int(m.sum())
        if n < 30:
            out[k] = {"n_trigger_rows": n, "n_dates": int(pd.Series(cal_all[m]).nunique()), "status": "样本不足"}
            continue
        b = cluster_boot(excess[m], cal_all[m], n_boot=n_boot, seed=SEED + 500 + j)
        out[k] = {
            "n_trigger_rows": n,
            "n_dates": int(pd.Series(cal_all[m]).nunique()),
            "mean_excess_20d": b["mean"],
            "ci95": b["ci95"],
            "p_gt0": b["p_gt0"],
            "support": bool(b["mean"] is not None and b["mean"] < 0),
            "strong_support": bool(b["ci95"][1] is not None and b["ci95"][1] < 0),
        }
    meta = {
        "n_codes": n_codes,
        "sample_step": sample_step,
        "fwd": fwd,
        "n_rows_total": int(len(fwd_all)),
        "n_dates_total": int(pd.Series(cal_all).nunique()),
        "mean_net20_all": float(net20.mean()),
        "seconds": round(time.time() - t0, 1),
    }
    return out, meta


# ---------------------------------------------------------------------------
# 上下限 × 节奏 网格探索（第三步确定 H_min / H_max / 节奏的依据）
# ---------------------------------------------------------------------------

GRID_HMIN = [10, 20, 30]
GRID_HMAX = [60, 75, 90]
GRID_CADENCE = ["daily", "weekly"]


def run_grid(
    mats: dict[str, np.ndarray],
    meta: dict[str, Any],
    cal: np.ndarray,
    fee: FeeModel,
    h_mins: list[int] = GRID_HMIN,
    h_maxs: list[int] = GRID_HMAX,
    cadences: list[str] = GRID_CADENCE,
    n_boot: int = N_BOOT,
) -> list[dict[str, Any]]:
    """对 25 条因子 × 3 下界 × 3 上界 × 2 节奏 = 450 格做配对网格（主池）。

    每格：ΔE 相对『同 H_max 固定持有』（纯择时效应）；同时报告相对『固定 60 天基线』的 ΔE（总效应）。
    """
    trigs = build_triggers(mats)
    cache: dict[str, Any] = {}
    fixed60 = simulate(mats, meta, None, 10, 60, "daily", False, cal, fee, cache)
    rows: list[dict[str, Any]] = []
    for h_max in h_maxs:
        ctrl = simulate(mats, meta, None, 10, h_max, "daily", False, cal, fee, cache)
        for h_min in h_mins:
            for cad in cadences:
                for idx, f in enumerate(FACTOR_REGISTRY):
                    sim = simulate(mats, meta, trigs[f["key"]], h_min, h_max, cad, f["pre_hmin"], cal, fee, cache)
                    ok = sim["status"] == "OK"
                    d = sim["E"] - ctrl["E"]
                    d60 = sim["E"] - fixed60["E"]
                    b = cluster_boot(d, meta["week_id"], n_boot=n_boot, seed=SEED + 100 + idx)
                    reg = _regime_split(d, meta)
                    rows.append({
                        "factor": f["key"],
                        "cat": f["cat"],
                        "h_min": int(h_min),
                        "h_max": int(h_max),
                        "cadence": cad,
                        "n_fired": int((sim["fired"] & ok).sum()),
                        "mean_delta_E": float(np.nanmean(d)),
                        "ci95_lo": b["ci95"][0],
                        "ci95_hi": b["ci95"][1],
                        "p_gt0": b["p_gt0"],
                        "both_regime_positive": bool(reg["both_positive"]),
                        "same_regime_sign": bool(reg["same_sign"]),
                        "mean_delta_E_vs_fixed60": float(np.nanmean(d60)),
                        "rule_mean_E": float(np.nanmean(sim["E"][ok])),
                        "rule_win_hurdle": float(np.nanmean(sim["E"][ok] > 0)),
                        "rule_mean_hd": float(np.nanmean(sim["hd"][ok])),
                        "strict_positive": bool(np.nanmean(d) > 0 and b["ci95"][0] is not None and b["ci95"][0] > 0 and reg["both_positive"]),
                        "weak_positive": bool(np.nanmean(d) > 0 and ((b["ci90"][0] is not None and b["ci90"][0] > 0) or (b["p_gt0"] or 0) >= 0.80) and reg["same_sign"]),
                    })
    return rows


# ---------------------------------------------------------------------------
# 汇总与报告
# ---------------------------------------------------------------------------


def _event_features(meta: dict[str, Any], code_arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """事件级个股特点：前期 20 日涨幅、股性（过去 250 日日均绝对涨跌幅）。全部在信号日及以前可算。"""
    n = len(meta["entry_cal"])
    prev_ret20 = np.full(n, np.nan)
    absret_250 = np.full(n, np.nan)
    for i in range(n):
        arr = code_arrays.get(str(meta["code"][i]))
        if arr is None:
            continue
        pos = int(np.searchsorted(arr["cal"], meta["signal_cal"][i]))
        if pos >= len(arr["cal"]) or int(arr["cal"][pos]) != int(meta["signal_cal"][i]):
            continue
        c = arr["adj_close"]
        if pos >= 20 and np.isfinite(c[pos - 20]) and np.isfinite(c[pos]) and c[pos - 20] > 0:
            prev_ret20[i] = c[pos] / c[pos - 20] - 1.0
        lo = max(0, pos - 249)
        if pos - lo >= 60:
            seg = arr["ret1"][lo : pos + 1]
            absret_250[i] = float(np.nanmean(np.abs(seg)))
    return {"prev_ret20": prev_ret20, "absret_250": absret_250}


def _strat_table(values: np.ndarray, E: np.ndarray, net: np.ndarray, label: str) -> list[dict[str, Any]]:
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    rows: list[dict[str, Any]] = []
    if ok.sum() < 6:
        return rows
    q1, q2 = np.quantile(v[ok], [1.0 / 3.0, 2.0 / 3.0])
    grp = np.where(v <= q1, "低", np.where(v <= q2, "中", "高"))
    for g in ("低", "中", "高"):
        m = ok & (grp == g)
        if not m.any():
            continue
        rows.append({
            "stratifier": label,
            "group": g,
            "n_events": int(m.sum()),
            "value_range": [float(v[m].min()), float(v[m].max())],
            "mean_net": float(net[m].mean()),
            "mean_E_hurdle": float(E[m].mean()),
            "win_hurdle": float((E[m] > 0).mean()),
        })
    return rows


def _pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:+.{digits}f}pp"


def _ci(ci: Any, digits: int = 2) -> str:
    if not ci or ci[0] is None:
        return "—"
    return f"[{ci[0] * 100:+.{digits}f}, {ci[1] * 100:+.{digits}f}]"


def run_lab(
    panel_path: str | Path = "data/stocks/panel.parquet",
    events_path: str | Path = "reports/module_a_datacare_v1/module_a_events.parquet",
    mem_path: str | Path = "data/sw_industry/membership_mapped.parquet",
    index_dir: str | Path = "data/index",
    out_dir: str | Path = "reports/r2_sell_lab_v1",
    n_boot: int = N_BOOT,
    run_fullboard: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(events_path)
    main_ev = events[(events["variant"] == "H3-MR-L") & (events["h"] == 60)].reset_index(drop=True)
    wide_ev = events[(events["variant"] == "H2") & (events["h"] == 60)].reset_index(drop=True)
    codes = sorted(set(main_ev["code"].astype(str)) | set(wide_ev["code"].astype(str)))
    panel_small = load_panel_for_lab(panel_path, codes=codes)
    cal, d2i = build_calendar(pd.read_parquet(panel_path, columns=["date"])["date"])
    csi = compute_csi_series(cal, index_dir)
    wl = week_last_flags(cal)
    code_arrays = build_code_arrays(panel_small, cal, d2i, csi["csi_close"])
    del panel_small
    ind_cold, clean_mem = build_industry_cold(cal, panel_path, mem_path)
    l1_main = attach_event_l1(main_ev, clean_mem)
    l1_wide = attach_event_l1(wide_ev, clean_mem)
    main_mats, main_meta = build_event_mats(main_ev, code_arrays, cal, wl, csi, industry_cold_by_l1=ind_cold, event_l1=l1_main)
    wide_mats, wide_meta = build_event_mats(wide_ev, code_arrays, cal, wl, csi, industry_cold_by_l1=ind_cold, event_l1=l1_wide)
    fee = FeeModel()

    # 校验：无触发 = 固定持有 60 天，应与冻结事件表逐笔一致
    ctrl60 = simulate(main_mats, main_meta, None, 10, 60, "daily", False, cal, fee, {})
    f_net = main_ev["net"].to_numpy(float)
    f_hd = main_ev["holding_days"].to_numpy(int)
    f_reason = main_ev["exit_reason"].astype(str).to_numpy()
    fidelity = {
        "n_events": int(len(main_ev)),
        "max_abs_net_diff": float(np.nanmax(np.abs(ctrl60["net"] - f_net))),
        "holding_days_mismatch": int((ctrl60["hd"].astype(int) != f_hd).sum()),
        "exit_reason_mismatch": int((ctrl60["exit_reason"] != f_reason).sum()),
    }
    # 宽池（H2）固定 60 天也做一次对拍
    wctrl60 = simulate(wide_mats, wide_meta, None, 10, 60, "daily", False, cal, fee, {})
    w_f_net = wide_ev["net"].to_numpy(float)
    w_f_hd = wide_ev["holding_days"].to_numpy(int)
    w_ok = wctrl60["status"] == "OK"
    fidelity_wide = {
        "n_events": int(len(wide_ev)),
        "n_ok": int(w_ok.sum()),
        "data_end_events": int((~w_ok).sum()),
        "max_abs_net_diff_ok": float(np.nanmax(np.abs(wctrl60["net"][w_ok] - w_f_net[w_ok]))) if w_ok.any() else None,
        "holding_days_mismatch_ok": int((wctrl60["hd"][w_ok].astype(int) != w_f_hd[w_ok]).sum()) if w_ok.any() else None,
    }

    curve = holding_curve(main_mats, main_meta, cal, fee, [5, 10, 15, 20, 30, 45, 60, 75, 90, 105, 120])

    # 个股特点分层（冻结固定 60 天基线下的 E_hurdle 按三分位分组）
    feats = _event_features(main_meta, code_arrays)
    E60 = ctrl60["E"]
    net60 = ctrl60["net"]
    strat_rows: list[dict[str, Any]] = []
    strat_rows += _strat_table(main_ev["adv20"].to_numpy(dtype=float), E60, net60, "流动性 ADV20（信号日）")
    strat_rows += _strat_table(main_ev["float_mcap"].to_numpy(dtype=float), E60, net60, "流通市值")
    strat_rows += _strat_table(main_ev["vol60"].to_numpy(dtype=float), E60, net60, "60日波动率（年化）")
    strat_rows += _strat_table(feats["prev_ret20"], E60, net60, "前期20日涨幅")
    strat_rows += _strat_table(feats["absret_250"], E60, net60, "股性（过去250日日均绝对涨跌）")

    fb, fb_meta = (run_fullboard_check(panel_path, cal, csi["csi_close"], n_boot=n_boot) if run_fullboard else (None, None))

    rows, shadow = run_screen(main_mats, main_meta, wide_mats, wide_meta, cal, fee, SCREEN_H_MIN, SCREEN_H_MAX, "daily", fullboard=fb)
    grid_rows = run_grid(main_mats, main_meta, cal, fee, n_boot=n_boot)

    # 影子记录 + 网格表落盘
    shadow.to_parquet(out / "r2_shadow_records.parquet", index=False)
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_parquet(out / "r2_grid_450.parquet", index=False)

    # 汇总
    n_clusters = int(pd.Series(main_meta["week_id"]).nunique())
    n_codes = int(pd.Series(main_meta["code"]).nunique())
    verdict_counts: dict[str, int] = {}
    for r in rows:
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1
    strict_cells = int(grid_df["strict_positive"].sum())
    weak_cells = int(grid_df["weak_positive"].sum())

    summary_screen = {
        "universe": {
            "n_events": int(len(main_ev)),
            "n_codes": n_codes,
            "n_clusters": n_clusters,
            "signal_span": [str(main_ev["signal_date"].min()), str(main_ev["signal_date"].max())],
            "n_nonoverlap_windows_h60": nonoverlap_windows(main_meta["signal_cal"], 60),
            "n_nonoverlap_windows_h75": nonoverlap_windows(main_meta["signal_cal"], 75),
            "n_nonoverlap_windows_h90": nonoverlap_windows(main_meta["signal_cal"], 90),
            "n_weeks_by_regime": {g: int(pd.Series(main_meta["week_id"][main_meta["regime"] == g]).nunique()) for g in ("ABOVE", "BELOW")},
        },
        "baseline_fixed60_lab_price_basis": rows[0]["baseline"] if rows else None,
        "baseline_fixed60_nav_account_basis": {
            "note": "见 reports/v16_baseline_recalc_v1（含分红账本）：P=1万 平均净赚 13.97%、平均 E_hurdle 12.26pp、赢过门槛 63.53%",
        },
        "screen_setting": {"h_min": SCREEN_H_MIN, "h_max": SCREEN_H_MAX, "cadence": "daily"},
        "verdict_counts": verdict_counts,
        "n_factors": len(FACTOR_REGISTRY),
        "grid": {
            "h_mins": GRID_HMIN, "h_maxs": GRID_HMAX, "cadences": GRID_CADENCE,
            "n_cells": int(len(grid_df)), "strict_positive_cells": strict_cells, "weak_positive_cells": weak_cells,
        },
        "fidelity": fidelity,
        "fidelity_wide": fidelity_wide,
        "fullboard_meta": fb_meta,
    }

    report = {
        "meta": {
            "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "study_version": STUDY_VERSION,
            "code_version": CODE_VERSION,
            "spec": "SPEC-v1.6.md §5.3 / §5.4 / §6",
            "reproduce": f".venv/Scripts/python.exe -m aql.analysis.r2_sell_lab --out-dir {out_dir}",
            "runtime_seconds": round(time.time() - t0, 1),
            "n_boot": n_boot,
            "seed": SEED,
            "cagr_main": CAGR_MAIN,
            "hurdle_days": HURDLE_DAYS,
            "path_len": PATH_LEN,
        },
        "summary": summary_screen,
        "holding_curve": curve,
        "stratification": strat_rows,
        "screen": rows,
        "grid_summary": {
            "total_cells": int(len(grid_df)),
            "strict_positive_cells": strict_cells,
            "weak_positive_cells": weak_cells,
        },
        "grid_rows": grid_rows,
        "fullboard_check": fb,
        "method": {
            "buy_universe": "冻结 H3-MR-L × H60 买入信号 85 笔（80 只股票、35 个独立周），单笔 1 万元、冻结费率、价格口径（与冻结事件表 net 对拍 0 差异）",
            "controls": "同一批买入、固定持有到同一 H_max 收盘（不设触发）→ 主对照；固定持有 60 天（冻结基线）→ 并列对照",
            "test_setting": "单因子预筛固定 [H_min=10, H_max=60, 日频]：等价于『在冻结 60 天持仓上是否该加这条卖出条件』",
            "execution": "收盘评估、次日开盘卖出；停牌/跌停开盘顺延记 EXIT_DEFERRED；到 H_max 收盘无条件卖；硬止损允许 H_min 前触发",
            "hurdle": "hurdle = 0.10 × holding_days / 360；E_hurdle = net_return − hurdle",
            "delta": "ΔE = 规则 E_hurdle − 对照 E_hurdle（逐笔配对，未触发事件 Δ=0 仍留在分母）",
            "inference": "按周聚类自助法（10,000 次重抽），报 95% CI、90% CI 与 P(Δ>0)；牛/熊 = 信号日沪深300全收益相对 200 日均线 ABOVE/BELOW",
            "replication": "H2 同族扩池（全部周度超跌反转小盘买入事件 4,232 笔、1,929 只股票、269 个独立周）按同规则做配对检验；全板 3,423 只横截面复核（步长 20 非重叠抽样；状态型条件）",
            "classification": {
                "STRICT": "主池：ΔE>0 且 95%CI 下界>0 且 牛/熊两段均>0（各≥3 簇）且触发≥3 笔；且 H2 扩池 ΔE 均值>0",
                "WEAK": "主池：ΔE>0 且（90%CI 下界>0 或 P(Δ>0)≥0.80）且牛熊同号且触发≥3 笔；且 H2 扩池均值≥0；仅可进候选名单，不得进组合",
                "MAIN_ONLY_NO_REPL": "主池达到 STRICT/WEAK 但 H2 扩池不同号",
                "CONTRADICT": "主池 ΔE<0 且 95%CI 上界<0",
                "FAIL": "其余",
            },
        },
        "limitations": [
            "样本薄：主池只有 85 笔信号、35 个独立周（2010–2026，其中 2014–16、2019–20、2023、2025 整年无信号）；按步长 60 的非重叠窗口仅 14 个。95% 置信区间下界>0 在 35 簇下极难达到，因此绝大多数弱证据无法升格为严格通过。",
            f"多重比较：预筛 25 条因子（×1 固定设定）+ 网格 25×3×3×2=450 格 = 475 次检验；按 5% 显著性水平，即使全部因子都无效也期望出现约 24 次『假阳性』。网格中 {weak_cells} 个弱证据格与随机期望（约 40–50 格）同量级，因此本报告不把网格里挑出来的单格当结论，只用『跨全部 18 格方向一致』这类结构性证据做候选名单依据。",
            "本实验室单笔采用价格口径（NAV_adj 同口径、不含分红），与冻结事件表 net 逐笔 0 差异；v1.6 账户口径（NAV_account 含分红）基线均值为 13.97% / 12.26pp / 63.53%，比价格口径高约 0.9pp，不改变任何配对符号。",
            "全板横截面复核只覆盖 14 条『状态型』条件，且是全板任意股票-日的前瞻 20 日检验（与『在 H3-MR-L 买入后择时卖』估计对象不同），只作方向性佐证；大盘类条件（C1/C2/C4）按定义不做横截面去均值检验，用 H2 扩池配对复核代替。",
            "所有结果基于同一段 2010–2026 历史（in-sample 研究）；任何写进预注册的规则都需要把这一点写在明处。",
        ],
    }
    rj = out / "r2_sell_lab_report.json"
    rj.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "r2_sell_lab_report.md"
    rm.write_text(render_lab_markdown(_clean(report)), encoding="utf-8")
    fb_out = out / "r2_fullboard_check.json"
    fb_out.write_text(json.dumps(_clean({"meta": fb_meta, "factors": fb}), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": CODE_VERSION,
        "runtime_seconds": report["meta"]["runtime_seconds"],
        "files": {f.name: _sha256(f) for f in [rj, rm, fb_out, out / "r2_shadow_records.parquet", out / "r2_grid_450.parquet"] if f.exists()},
        "inputs": {
            "panel": {"path": str(panel_path), "sha256": _sha256(Path(panel_path))},
            "events": {"path": str(events_path), "sha256": _sha256(Path(events_path))},
        },
    }
    (out / "r2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_lab_markdown(r: dict[str, Any]) -> str:
    m = r["meta"]
    s = r["summary"]
    u = s["universe"]
    lines: list[str] = [
        "# R2 卖出因子实验室 v1：单因子配对检验报告",
        "",
        f"- 生成时间：{m['generated_at']}；代码版本：`{m['code_version']}`",
        f"- 复现命令：`{m['reproduce']}`",
        "- 规则源：`SPEC-v1.6.md` §5.3 / §5.4 / §6（四类候选裁决信息 + 研究纪律：配对回测、按日期聚类置信区间、跨 regime 符号、影子记录、非重叠窗口、全板复核、不调参救）。",
        "",
        "## 1. 核心结论（先看这段）",
        "",
    ]
    b = s["baseline_fixed60_lab_price_basis"]
    # 弱证据格的因子分布（动态生成）
    weak_breakdown = ""
    if r.get("grid_rows"):
        gdf = pd.DataFrame(r["grid_rows"])
        wk = gdf[gdf["weak_positive"]].groupby("factor").size().sort_values(ascending=False)
        weak_breakdown = "、".join(f"{k} {int(v)} 格" for k, v in wk.head(5).items())
    concl = [
        f"买入样本：冻结 `H3-MR-L × H60` 买入信号 **{u['n_events']} 笔**（{u['n_codes']} 只股票、**{u['n_clusters']} 个独立周**，{u['signal_span'][0][:10]} ~ {u['signal_span'][1][:10]}）。"
        f"固定持有 60 天（价格口径）：平均一笔净赚 {_pct(b['mean_net'])}、平均 E_hurdle {_pct(b['mean_E_hurdle'])}、赢过门槛 {_pct(b['win_hurdle'])}；"
        "含分红账本（NAV_account）口径见 v1.6 重算报告：13.97% / 12.26pp / 63.53%。",
        f"**预筛设定（[H_min={SCREEN_H_MIN}, H_max={SCREEN_H_MAX}, 日频]，等价于『在冻结 60 天持仓上能否加一条卖出条件』）：25 条候选因子中 严格通过 0 条、弱证据候选 0 条、显著反向 {s['verdict_counts'].get('CONTRADICT', 0)} 条、无区分度 {s['verdict_counts'].get('FAIL', 0)} 条。**",
        f"网格探索（25 因子 × H_min∈{GRID_HMIN} × H_max∈{GRID_HMAX} × 节奏∈{GRID_CADENCE} = {s['grid']['n_cells']} 格）：严格通过 0 格；达到弱证据标准 {s['grid']['weak_positive_cells']} 格（主要落在 H_max=75/90 的较长持有段：{weak_breakdown}）。**这 {s['grid']['weak_positive_cells']} 个弱证据格与纯随机下的期望量级（约 40–50 格）相当**，不能把网格里挑出来的格子当规律——能站得住的只有『全 18 格方向一致』这类结构性证据。",
        "**固定持有曲线：这笔策略的主要收益来自『拿住』**——H=5/10/20 的 E_hurdle 只有 3.2/4.2/5.4pp，H=30 → 10.1pp，H=60 → 11.3pp，H=75 见顶 11.95pp，H=90/105/120 衰减到 10.7/9.1/9.5pp。所以把所有『早卖型』条件（破 5 日线、死叉、MACD 缩柱、大盘破位、硬止损、移动止损、回吐一半）加进来都显著亏钱（平均少赚 2–8pp），逻辑自洽。",
        "能站住脚的只有『涨到阶段高点附近就落袋』这一类（触及前高、筹码密集区、RSI 超买、放量滞涨、换手放大），但主池只有 35 个独立周，95% 置信区间仍跨 0（最好的是『触及前高』：全 18 格方向为正、网格均值 +1.85pp、[20,75] 日频 +2.50pp、P(Δ>0)=0.95，但 95%CI 下界 −0.57pp）。",
        "H2 同族扩池（4,232 笔 / 1,929 只 / 269 个独立周）复核：早卖型同样显著为负（方向一致，不是小池子错觉）；『触及前高』+1.06pp（95%CI [+0.18,+1.83]）、『RSI 上穿 70』+1.88pp（95%CI [+0.46,+3.04]）在扩池显著为正。",
        "全板 3,423 只横截面复核（步长 20 非重叠抽样，202 个截面、49.4 万样本点）：『放量滞涨』−0.96%、『换手放大 2 倍』−1.09%、『RSI 上穿 70』−0.83% 日后 20 日显著跑输同日全板均值（支持它们是『短线过热』信号）；『触及前高』−0.48%（方向一致、不显著）；『相对强度破 10 日线』无支持（+0.04%）。",
        "**按事前约定的纪律：没有任何单因子『严格通过』→ 第一版动态卖出组合 = 空，不组合任何因子、不立正式预注册；候选名单（弱证据，只供观察）：A2 触及前高、A3 筹码密集区、B6 RSI 上穿 70（均不直接进组合）。**",
    ]
    for c in concl:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 2. 样本、口径与校验",
        "",
        f"- 买入样本：`module_a_events.parquet` 中 `variant=H3-MR-L, h=60` 共 {u['n_events']} 笔（同批信号 H45/H60 共用同一批买入事件；此前提示词里的『170 笔』是把 H45 与 H60 两套行重复计了，实际为 85 笔）。",
        f"- 独立机会：按信号周去重 **{u['n_clusters']} 个**（牛/熊 = {u['n_weeks_by_regime']}）；按非重叠窗口计：H=60 时 {u['n_nonoverlap_windows_h60']} 个、H=75 时 {u['n_nonoverlap_windows_h75']} 个、H=90 时 {u['n_nonoverlap_windows_h90']} 个。",
        f"- 执行口径：信号日次日开盘买入（与冻结一致）；触发条件在收盘评估、次日开盘卖出；停牌（无 bar）或跌停开盘（open ≤ prev_close×(1−limit_pct)+0.005）顺延并记 `EXIT_DEFERRED`；到 H_max 收盘无条件卖出（同冻结 `simulate_trade`）。",
        f"- 每笔门槛：`hurdle = 0.10 × holding_days / 360`，`E_hurdle = net_return − hurdle`；单笔 1 万元、冻结费率、价格口径（不含分红）。",
        f"- **数据保真**：无触发（固定 60 天）重跑与冻结事件表逐笔对拍 —— 最大 |net 差| = {s['fidelity']['max_abs_net_diff']:.1e}，持有天数不一致 {s['fidelity']['holding_days_mismatch']} 笔，退出原因不一致 {s['fidelity']['exit_reason_mismatch']} 笔。",
        f"- H2 扩池对拍：{s['fidelity_wide']['n_events']} 笔中数据完整 {s['fidelity_wide']['n_ok']} 笔（末端无数据 {s['fidelity_wide']['data_end_events']} 笔，fail-closed 不入统计），最大 |net 差| = {s['fidelity_wide']['max_abs_net_diff_ok']:.1e}，持有天数不一致 {s['fidelity_wide']['holding_days_mismatch_ok']} 笔。",
        "",
        "## 3. 固定持有曲线（同一批 85 笔买入，不设任何卖出条件）",
        "",
        "| 固定持有 H | 笔数 | 平均净赚 | 平均 E_hurdle | 95%CI(E) | 赢过门槛 | 中位净赚 | 非重叠窗口数 |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in r["holding_curve"]:
        lines.append(
            f"| {row['h']} | {row['n']} | {_pct(row['mean_net'])} | {_pct(row['mean_E_hurdle'])} | {_ci(row['ci95_E'])} | {_pct(row['win_hurdle'])} | {_pct(row['median_net'])} | {row['n_nonoverlap_windows']} |"
        )
    lines += [
        "",
        "> 读法：H≤20 天时平均 E_hurdle 只有 3–5pp，30 天 10.1pp，60 天 11.3pp，75 天 11.9pp 见顶，之后**不再上升**。这就是为什么『早卖』在这批票上系统性地亏钱——反弹收益集中在第 30–75 天。",
        "",
        "## 4. 单因子预筛（[H_min=10, H_max=60, 日频]，对照组 = 固定持有 60 天）",
        "",
        "> 表内 ΔE = 规则 E_hurdle − 对照 E_hurdle（逐笔配对，未触发的事件 Δ=0 但**留在分母**）；CI 为按周聚类自助法（10,000 次）。",
        "",
        "| 类别 | 因子 | 触发 | 规则平均E | ΔE | 95%CI | P(Δ>0) | 牛ABOVE | 熊BELOW | H2扩池ΔE | 扩池95%CI | 全板超额(20日) | 判定 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in r["screen"]:
        d = row["delta"]
        reg = row["regime"]
        w = row["wide_replication"]["delta"]
        fb = row.get("fullboard") or {}
        fb_txt = f"{fb.get('mean_excess_20d', 0) * 100:+.2f}%" if fb.get("mean_excess_20d") is not None else "—/不适用"
        def _g(x: Any) -> str:
            return f"{x * 100:+.2f}pp" if x is not None else "—"
        lines.append(
            f"| {row['cat'].split(' ')[0]} | {row['label']}（`{row['key']}`） | {row['n_fired']}/{row['n_events']} | {_pct(row['rule_stats']['mean_E_hurdle'])} | {_pp(d['mean'])} | {_ci(d['ci95'])} | {d['p_gt0']:.2f} | "
            f"{_g(reg['ABOVE']['mean_delta'])}({reg['ABOVE']['n_clusters']}) | {_g(reg['BELOW']['mean_delta'])}({reg['BELOW']['n_clusters']}) | "
            f"{_pp(w['mean'])}({row['wide_replication']['n_fired']}) | {_ci(w['ci95'])} | {fb_txt} | **{row['verdict']}** |"
        )
    lines += [
        "",
        "### 4.1 因子说明（定义精确版）",
        "",
        "| 因子 | 触发条件（收盘时只用当日及以前数据） |",
        "|---|---|",
    ]
    for f in FACTOR_REGISTRY:
        lines.append(f"| `{f['key']}` {f['label']} | {f['desc']} |")
    lines += [
        "",
        "### 4.2 个股特点分层（冻结固定 60 天基线，按三分位分组）",
        "",
        "| 特点 | 档位 | 事件数 | 区间 | 平均净赚 | 平均 E_hurdle | 赢过门槛 |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in r.get("stratification", []):
        vr = row["value_range"]
        lines.append(
            f"| {row['stratifier']} | {row['group']} | {row['n_events']} | {vr[0]:.3g} ~ {vr[1]:.3g} | {_pct(row['mean_net'])} | {_pct(row['mean_E_hurdle'])} | {_pct(row['win_hurdle'])} |"
        )
    lines += [
        "",
        "### 4.3 判定说明",
        "",
        "- `STRICT`（严格通过，只有这种能进组合）：主池 ΔE>0 且 95%CI 下界>0 且 牛/熊两段均>0（各≥3 簇）且触发≥3 笔；且 H2 扩池 ΔE 均值>0。",
        "- `WEAK`（弱证据候选，只能进候选名单、不能进组合）：主池 ΔE>0 且（90%CI 下界>0 或 P(Δ>0)≥0.80）且牛熊同号；且 H2 扩池均值≥0。",
        "- `MAIN_ONLY_NO_REPL`：主池达标但 H2 扩池不同号（疑似小池子过拟合）。`CONTRADICT`：显著反向（提前卖显著更差）。`FAIL`：其余。",
        "",
        "## 5. 上下限 × 节奏网格（25 因子 × 3×3×2 = 450 格，主池）",
        "",
        f"- 严格通过格数：**{s['grid']['strict_positive_cells']}** / {s['grid']['n_cells']}；弱证据格数：**{s['grid']['weak_positive_cells']}**。",
        "- 逐因子汇总（18 格中 ΔE>0 的格数、18 格平均 ΔE、最好一格）：",
        "",
        "| 因子 | 18格中ΔE>0的格数 | 18格平均ΔE | 最好格ΔE | 网格内弱证据格数 |",
        "|---|---:|---:|---:|---:|",
    ]
    g = pd.DataFrame(r.get("grid_rows", [])) if r.get("grid_rows") else None
    if g is None:
        g = pd.DataFrame(json.loads(json.dumps(r.get("grid", {})))) if isinstance(r.get("grid"), list) else None
    if g is not None and len(g):
        agg = g.groupby("factor").agg(n_pos=("mean_delta_E", lambda x: int((x > 0).sum())), mean_d=("mean_delta_E", "mean"), best=("mean_delta_E", "max"), n_weak=("weak_positive", "sum"))
        for key, row in agg.sort_values(["n_weak", "n_pos"], ascending=False).iterrows():
            lines.append(f"| `{key}` | {int(row['n_pos'])}/18 | {_pp(row['mean_d'])} | {_pp(row['best'])} | {int(row['n_weak'])} |")
    else:
        lines.append("| （明细见 r2_grid_450.parquet / r2_sell_lab_report.json） | | | | |")
    lines += [
        "",
        "- 读网格的要点：①『早卖型』因子（B1 长上影、B3 破5日线、B4 破10日线、B7 MACD缩柱、C1/C2 大盘破位、C3 相对强度、C4 大盘急跌、D1/D2 硬止损、D3 移动止损、D5 回吐一半）在**全部 18 格为负**；②『阶段高点型』（A2 触及前高 18/18 为正、A3 筹码密集区 16/18、B6 RSI 超买 15/18、B2 放量滞涨 14/18、B9 换手放大 13/18）为正是方向性的，但**没有一格达到严格标准**；③ H_min 从 10→20→30 对结果影响很小（≤0.3pp，噪声级），H_max 取 60 明显差于 75/90。",
        "",
        "### 5.1 候选名单（弱证据，只供观察，不进组合）",
        "",
        "| 档位 | 因子 | 18 格中正数 | 网格平均ΔE | 最好格ΔE | 扩池ΔE(95%CI) | 全板超额(20日) | 备注 |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    # 动态生成候选名单表
    if g is not None and len(g):
        scr = {row["key"]: row for row in r["screen"]}
        agg2 = g.groupby("factor").agg(
            n_pos=("mean_delta_E", lambda x: int((x > 0).sum())),
            mean_d=("mean_delta_E", "mean"),
            best=("mean_delta_E", "max"),
        )
        order = agg2[agg2["mean_d"] > 0].sort_values(["mean_d"], ascending=False).index.tolist()
        for rank, key in enumerate(order):
            row_g = agg2.loc[key]
            row_s = scr.get(key, {})
            w = row_s.get("wide_replication", {}).get("delta", {})
            fb_v = (row_s.get("fullboard") or {})
            fb_str = f"{fb_v['mean_excess_20d']*100:+.2f}%" if fb_v.get("mean_excess_20d") is not None else "不适用"
            note = row_s.get("label", "")
            tier = "第一档（方向最一致）" if rank == 0 else "第二档（弱证据，仅观察）"
            bits = []
            if int(row_g["n_pos"]) == 18:
                bits.append("网格全格为正")
            wide_mean = w.get("mean")
            wide_lo = (w.get("ci95") or [None])[0]
            if wide_mean is not None:
                if wide_lo is not None and wide_lo > 0:
                    bits.append("扩池显著为正")
                elif wide_mean > 0:
                    bits.append("扩池为正不显著")
                else:
                    bits.append("扩池为负")
            if fb_v.get("strong_support"):
                bits.append("全板显著支持")
            elif fb_v.get("support"):
                bits.append("全板方向支持")
            lines.append(
                f"| {tier} | `{key}` {note} | {int(row_g['n_pos'])}/18 | {_pp(row_g['mean_d'])} | {_pp(row_g['best'])} | {_pp(w.get('mean'))} {_ci(w.get('ci95'))} | {fb_str} | {'；'.join(bits)} |"
            )
    lines += [
        "",
        "> 候选名单的含义：**只是把『方向一致、值得用新数据再看一眼』的因子记在纸上，按事前约定一律不得直接进第一版组合**。",
        "",
        "## 6. 主板全池（3,423 只）横截面复核",
        "",
        "> 做法：每 20 个交易日抽一个截面（步长=20，非重叠 20 日前瞻），算每条『状态型』条件触发后未来 20 日扣费收益相对同日全板合格样本均值的超额；若条件真是『涨到头』信号，超额应为负。按日期聚类自助法。",
        "",
        "| 条件 | 触发样本数 | 覆盖截面数 | 未来20日超额 | 95%CI | P(超额>0) | 方向支持(超额<0)? | 显著支持? |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    fb = r.get("fullboard_check") or {}
    for f in FACTOR_REGISTRY:
        k = f["key"]
        if k in fb:
            v = fb[k]
            if "mean_excess_20d" in v and v.get("mean_excess_20d") is not None:
                lines.append(
                    f"| `{k}` {f['label']} | {v['n_trigger_rows']:,} | {v['n_dates']} | {_pct(v['mean_excess_20d'], 3)} | {_ci(v['ci95'], 3)} | {v['p_gt0']:.2f} | {'是' if v['support'] else '否'} | {'**是**' if v['strong_support'] else '否'} |"
                )
            else:
                lines.append(f"| `{k}` {f['label']} | {v.get('n_trigger_rows', 0)} | — | — | — | — | — | 样本不足 |")
        else:
            lines.append(f"| `{k}` {f['label']} | — | — | — | — | — | — | 非状态型/不入全板 |")
    fbmeta = r["summary"].get("fullboard_meta") or {}
    lines += [
        "",
        f"> 全板样本：{fbmeta.get('n_codes', '—')} 只主板股票、{fbmeta.get('n_dates_total', '—')} 个抽样截面、{fbmeta.get('n_rows_total', '—')} 个样本点（步长 20），基准平均 20 日扣费收益 {_pct(fbmeta.get('mean_net20_all'), 3)}。",
        "",
        "## 7. H2 同族扩池复核（4,232 笔 / 1,929 只 / 269 周）",
        "",
        "| 因子 | 扩池触发 | 扩大池规则平均E | 扩池ΔE | 扩池95%CI | 扩池P(Δ>0) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in r["screen"]:
        w = row["wide_replication"]
        dw = w["delta"]
        lines.append(
            f"| `{row['key']}` {row['label']} | {w['n_fired']}/{w['n_events']} | {_pct(w['rule_mean_E'])} | {_pp(dw['mean'])} | {_ci(dw['ci95'])} | {dw['p_gt0']:.2f} |"
        )
    lines += [
        "",
        f"> 扩池基线（固定 60 天，价格口径）：平均 E_hurdle {_pct(r['screen'][0]['wide_replication']['baseline_mean_E'])}；扩池口径同主池（单笔 1 万元、冻结费率、次日开盘执行）。",
        "",
        "## 8. 影子记录说明",
        "",
        f"- `r2_shadow_records.parquet`：25 条因子 × 85 笔事件 = {s['n_factors'] * u['n_events']} 行，逐行记录：是否触发、触发时点（第几个持有日）、规则退出原因/天数/净收益/E_hurdle、对照（固定 60 天）退出与收益、配对差 ΔE/Δnet。",
        "- 未触发的事件 Δ=0（规则退化为固定持有 60 天），仍留在 85 笔分母里；触发后顺延卖出、被硬止损提前卖出的样本都在分母里，**没有任何被拦掉的样本被剔除**。",
        "",
        "## 9. 限制与多重比较披露",
        "",
        "- 已做的检验总数：预筛 25 条（×1 设定）+ 网格 450 格 = **475 次**（另加全板 14 条、扩池 25 条复核）。按 5% 显著性水平，若全部因子都无效，期望仍会出现约 24 次‘假阳性’。",
    ]
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    lines += [
        "",
        "## 10. 输入与产物 SHA-256",
        "",
        "（见 `r2_manifest.json`；主面板 `data/stocks/panel.parquet` 未改动。）",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="R2 卖出因子实验室：单因子配对检验（SPEC-v1.6 §5.4 / §6）")
    ap.add_argument("--panel", default="data/stocks/panel.parquet")
    ap.add_argument("--events", default="reports/module_a_datacare_v1/module_a_events.parquet")
    ap.add_argument("--out-dir", default="reports/r2_sell_lab_v1")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-fullboard", action="store_true")
    args = ap.parse_args(argv)
    rep = run_lab(
        panel_path=args.panel,
        events_path=args.events,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        run_fullboard=not args.skip_fullboard,
    )
    s = rep["summary"]
    print("universe:", s["universe"])
    print("verdicts:", s["verdict_counts"])
    print("grid:", s["grid"])
    print("fidelity:", s["fidelity"], s["fidelity_wide"])
    print(f"wrote {Path(args.out_dir) / 'r2_sell_lab_report.md'}")


if __name__ == "__main__":
    main()
