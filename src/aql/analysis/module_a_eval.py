from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..data.loaders import load_cash_rate_shibor_1w, load_total_return_index_cached
from ..data.stock import load_panel
from ..fees import FeeModel
from ..metrics import (
    TRADING_DAYS,
    calmar,
    cagr,
    cagr_cash,
    cluster_bootstrap_ci,
    cvar,
    max_drawdown,
    mde,
    payoff_ratio,
    profit_factor,
    sharpe,
)
from .power import rsi_wilder

CODE_VERSION = "aql.module_a_eval.v1.4.0"


@dataclass(frozen=True)
class EvalParams:
    rsi_w: int = 14
    rsi_w_threshold: float = 30.0
    rsi_d: int = 6
    cap_threshold: float = 3e9
    min_listed_days: int = 365
    min_weekly_bars: int = 20
    min_daily_bars: int = 7
    h_main: int = 60
    h_confirm: int = 45
    h_parallel: int = 20
    h_diag: tuple[int, ...] = (90, 120)
    h3_count: int = 20
    h3_ratio: float = 0.0075
    h3_oversold_ratio: float = 0.10
    h3_reversal_ratio: float = 0.40
    top_n: int = 3
    adv20_drop: float = 0.20
    n_random: int = 1000
    seed: int = 42
    budget: float = 10_000.0
    initial_cash: float = 200_000.0
    max_positions: int = 20
    n_boot: int = 10_000
    adv_min_periods: int = 15


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def build_calendar(dates: pd.Series) -> tuple[np.ndarray, dict[pd.Timestamp, int], np.ndarray, dict[pd.Timestamp, int]]:
    cal_dates = np.array(sorted(pd.to_datetime(pd.Series(dates).unique()).astype("datetime64[ns]")), dtype="datetime64[ns]")
    date_to_cal = {pd.Timestamp(d): i for i, d in enumerate(cal_dates)}
    iso = pd.Series(cal_dates).dt.isocalendar()
    wdf = pd.DataFrame({"date": cal_dates, "iy": iso.year.to_numpy(), "iw": iso.week.to_numpy()})
    week_last = wdf.groupby(["iy", "iw"], as_index=False)["date"].max().sort_values("date").reset_index(drop=True)
    week_last_dates = week_last["date"].to_numpy()
    week_to_idx = {pd.Timestamp(d): i for i, d in enumerate(week_last_dates)}
    return cal_dates, date_to_cal, week_last_dates, week_to_idx


def load_panel_compact(path: str | Path) -> pd.DataFrame:
    """Load only Module A columns with memory-efficient dtypes (full panel ~1GB)."""
    import pyarrow.parquet as pq

    names = pq.ParquetFile(path).schema_arrow.names
    want = [
        "code",
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "amount",
        "float_shares",
        "float_mcap",
        "ipo_date",
        "is_st",
        "flags_ok",
        "tradestatus",
        "ex_div",
        "limit_up_open",
        "one_word_board",
        "limit_down_close",
        "limit_up_close",
        "pct_chg",
        "prev_close",
        "delist_period",
    ]
    cols = [c for c in want if c in names]
    df = pd.read_parquet(path, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    if "ipo_date" in df.columns:
        df["ipo_date"] = pd.to_datetime(df["ipo_date"], errors="coerce").astype("datetime64[ns]")
    f64 = ["open", "close", "adj_open", "adj_close", "adj_low", "adj_high"]
    f32 = ["high", "low", "volume", "amount", "float_shares", "float_mcap", "pct_chg", "prev_close"]
    for c in f64:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in f32:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("is_st", "flags_ok", "ex_div", "limit_up_open", "one_word_board", "limit_down_close", "limit_up_close"):
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(bool)
    if "tradestatus" in df.columns:
        df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype("int8")
    if "code" in df.columns:
        df["code"] = df["code"].astype("category")
    df.sort_values(["code", "date"], inplace=True, ignore_index=True)
    return df


def prepare_daily(
    panel: pd.DataFrame,
    p: EvalParams = EvalParams(),
    assume_sorted: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[pd.Timestamp, int]]:
    """Compute daily/weekly indicators and PIT eligibility (memory-conscious).

    Daily indicators are computed on the daily frame; weekly RSI/eligibility/masks are
    computed only on weekly last bars (wp), avoiding a 10M-row merge of weekly columns.
    Returns (daily_df, weekly_panel, cal_dates, week_last_dates, week_to_idx).
    """
    out = panel
    if not assume_sorted:
        out = out.sort_values(["code", "date"]).reset_index(drop=True)
    elif not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    for col, default in (
        ("is_st", False),
        ("delist_period", False),
        ("tradestatus", 1),
        ("is_main_board", True),
        ("flags_ok", True),
    ):
        if col not in out.columns:
            out[col] = default
    out["delist_period"] = out["delist_period"].fillna(False).astype(bool)
    if "ipo_date" not in out.columns:
        out["ipo_date"] = pd.NaT
    if "flags_ok" not in panel.columns:
        out["flags_ok"] = True
    else:
        out["flags_ok"] = out["flags_ok"].fillna(False).astype(bool)

    cal_dates, date_to_cal, week_last_dates, week_to_idx = build_calendar(out["date"])
    out["cal_idx"] = out["date"].map(date_to_cal).astype("int32")
    out["week_last"] = np.isin(out["date"].to_numpy(), week_last_dates)
    out["code_pos"] = out.groupby("code", sort=False, observed=True).cumcount().astype("int32")

    iso = out["date"].dt.isocalendar()
    out["_iy"] = iso.year.to_numpy()
    out["_iw"] = iso.week.to_numpy()
    next_code = out["code"].shift(-1)
    next_iy = out["_iy"].shift(-1)
    next_iw = out["_iw"].shift(-1)
    is_last = (next_code != out["code"]) | (next_iy != out["_iy"]) | (next_iw != out["_iw"])
    out["_is_last"] = is_last

    out["rsi_d"] = out.groupby("code", observed=True)["adj_close"].transform(lambda s: rsi_wilder(s, p.rsi_d))
    out["rsi_d_prev1"] = out.groupby("code", sort=False, observed=True)["rsi_d"].shift(1)
    out["rsi_d_prev2"] = out.groupby("code", sort=False, observed=True)["rsi_d"].shift(2)
    out["adj_high_prev1"] = out.groupby("code", sort=False, observed=True)["adj_high"].shift(1)
    out["daily_count"] = out.groupby("code", sort=False, observed=True).cumcount() + 1
    out["adv20"] = out.groupby("code", sort=False, observed=True)["amount"].transform(
        lambda s: s.rolling(20, min_periods=p.adv_min_periods).mean()
    )
    out["_dret"] = out.groupby("code", sort=False, observed=True)["adj_close"].pct_change()
    out["vol60"] = out.groupby("code", sort=False, observed=True)["_dret"].transform(
        lambda s: s.rolling(60, min_periods=45).std() * math.sqrt(242)
    )
    out = out.drop(columns=["_dret"])
    out["listed_days"] = (out["date"] - pd.to_datetime(out["ipo_date"], errors="coerce")).dt.days

    wp_cols = [
        "code",
        "date",
        "cal_idx",
        "code_pos",
        "week_last",
        "rsi_d",
        "rsi_d_prev1",
        "rsi_d_prev2",
        "adj_close",
        "adj_high_prev1",
        "float_mcap",
        "float_shares",
        "listed_days",
        "adv20",
        "vol60",
        "daily_count",
        "is_main_board",
        "is_st",
        "delist_period",
        "flags_ok",
        "tradestatus",
        "close",
    ]
    wp = out.loc[is_last, [c for c in wp_cols if c in out.columns]].copy()
    n_weekly_bars_total = int(len(wp))
    wp["weekly_rsi"] = wp.groupby("code", observed=True)["adj_close"].transform(lambda s: rsi_wilder(s, p.rsi_w))
    wp["weekly_count"] = wp.groupby("code", sort=False, observed=True).cumcount() + 1
    n_weekly_rsi_valid = int(wp["weekly_rsi"].notna().sum())
    wp = wp[wp["week_last"] & wp["weekly_rsi"].notna()].copy()
    wp["eligible_base"] = (
        wp["is_main_board"].fillna(True).astype(bool)
        & ~wp["is_st"].fillna(False).astype(bool)
        & ~wp["delist_period"].fillna(False).astype(bool)
        & wp["flags_ok"].astype(bool)
        & (pd.to_numeric(wp["tradestatus"], errors="coerce").fillna(0) == 1)
        & (wp["listed_days"] >= p.min_listed_days)
        & wp["close"].notna()
        & (wp["close"] > 0)
        & wp["float_shares"].notna()
        & (wp["float_shares"] > 0)
        & (wp["weekly_count"] >= p.min_weekly_bars)
        & (wp["daily_count"] >= p.min_daily_bars)
        & wp["weekly_rsi"].notna()
    )
    wp["oversold"] = wp["eligible_base"] & (wp["weekly_rsi"] < p.rsi_w_threshold)
    wp["reversal"] = wp["oversold"] & (wp["rsi_d"] > wp["rsi_d_prev1"])
    wp["h1"] = wp["oversold"] & (wp["float_mcap"] < p.cap_threshold)
    wp["h2"] = wp["reversal"] & (wp["float_mcap"] < p.cap_threshold)
    wp["h2r1"] = wp["h2"] & (wp["rsi_d_prev1"] > wp["rsi_d_prev2"])
    wp["h2r2"] = wp["h2"] & (wp["adj_close"] > wp["adj_high_prev1"])
    funnel = {
        "weekly_bars_total": n_weekly_bars_total,
        "weekly_rsi_valid": n_weekly_rsi_valid,
        "week_last_aligned": int(len(wp)),
        "eligible": int(wp["eligible_base"].sum()),
        "codes_with_eligible_weeks": int(wp.loc[wp["eligible_base"], "code"].nunique()),
        "excluded_st": int(wp["is_st"].fillna(False).astype(bool).sum()),
        "excluded_delist_period": int(wp["delist_period"].fillna(False).astype(bool).sum()),
        "excluded_flags_missing": int((~wp["flags_ok"].fillna(False).astype(bool)).sum()),
        "excluded_listed_lt_365": int((wp["listed_days"] < p.min_listed_days).sum()),
        "excluded_float_shares_missing": int((wp["float_shares"].isna() | (wp["float_shares"] <= 0)).sum()),
        "excluded_daily_lt_7": int((wp["daily_count"] < p.min_daily_bars).sum()),
        "excluded_close_invalid": int((wp["close"].isna() | (wp["close"] <= 0)).sum()),
        "excluded_tradestatus": int((pd.to_numeric(wp["tradestatus"], errors="coerce").fillna(0) != 1).sum()),
    }
    wp.attrs["funnel"] = funnel
    wp["week_idx"] = wp["date"].map(week_to_idx).astype("int32")
    iso_w = wp["date"].dt.isocalendar()
    wp["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(iso_w.year.to_numpy(), iso_w.week.to_numpy())]
    wp = wp.drop(columns=[c for c in ("is_main_board", "is_st", "delist_period", "flags_ok", "tradestatus", "close", "daily_count") if c in wp.columns])
    wp = wp.sort_values(["date", "code"]).reset_index(drop=True)
    wp["wp_id"] = np.arange(len(wp), dtype="int64")
    wp.attrs["funnel"] = funnel

    # free daily indicator columns; by_code/dq only need prices/flags
    drop_cols = ["_iy", "_iw", "_is_last", "rsi_d", "rsi_d_prev1", "rsi_d_prev2", "adj_high_prev1", "daily_count", "adv20", "vol60", "listed_days", "week_last", "code_pos"]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])
    return out, wp, cal_dates, week_last_dates, week_to_idx


def build_code_arrays(daily: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    cols = [
        "cal_idx",
        "open",
        "close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "is_st",
        "delist_period",
        "flags_ok",
        "tradestatus",
        "ex_div",
        "limit_up_open",
        "one_word_board",
        "limit_down_close",
    ]
    present = [c for c in cols if c in daily.columns]
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, g in daily.groupby("code", sort=False, observed=True):
        d: dict[str, np.ndarray] = {}
        for c in present:
            arr = g[c].to_numpy()
            if c in ("is_st", "delist_period", "flags_ok", "ex_div", "limit_up_open", "one_word_board", "limit_down_close"):
                arr = arr.astype(bool)
            elif c == "cal_idx":
                arr = arr.astype(np.int32)
            elif c == "tradestatus":
                arr = arr.astype(np.int8)
            else:
                arr = arr.astype(np.float64)
            d[c] = arr
        out[str(code)] = d
    return out


# ---------------------------------------------------------------------------
# Fees / trade simulation
# ---------------------------------------------------------------------------


def _fee_arrays(side: str, amounts: np.ndarray, dates: np.ndarray, fee: FeeModel) -> np.ndarray:
    """Vectorized stock fee total for arrays of amount and trade dates (datetime64[D])."""
    amt = np.asarray(amounts, dtype=float)
    out = np.zeros(len(amt), dtype=float)
    pos = amt > 0
    if not pos.any():
        return out
    a = amt[pos]
    d = np.asarray(dates)[pos]
    commission = np.maximum(fee.min_commission, fee.commission_rate * a)
    slip = fee.slippage_stock * a
    total = commission + slip
    trans_cut = np.datetime64("2022-04-29")
    transfer = np.where(d < trans_cut, fee.transfer_before, fee.transfer_after) * a
    total = total + transfer
    if side.upper() == "SELL":
        stamp_cut = np.datetime64("2023-08-28")
        stamp = np.where(d < stamp_cut, fee.stamp_before, fee.stamp_after) * a
        total = total + stamp
    out[pos] = total
    return out


def stock_forward_net(
    arr: dict[str, np.ndarray],
    h: int,
    fee: FeeModel,
    budget: float,
    cal_dates: np.ndarray,
    out_date: date | None = None,
) -> np.ndarray:
    """Vectorized forward net return for every bar position (entry next open, exit T+H close).

    Returns NaN when the trade cannot be completed (suspended/ST/limit-up entry, lot too
    expensive, open position at data end). Deferral on close limit-down is applied.
    """
    c = arr["cal_idx"]
    n = len(c)
    net = np.full(n, np.nan, dtype=float)
    if n < 2:
        return net
    n_cal = len(cal_dates)
    p = np.arange(n)
    e = p + 1
    has_e = e < n
    e_safe = np.where(has_e, e, 0)
    entry_cal = c + 1
    dp_arr = arr.get("delist_period")
    dp_ok = ~dp_arr[e_safe] if dp_arr is not None else True
    entry_ok = (
        has_e
        & (c[e_safe] == entry_cal)
        & ~arr["is_st"][e_safe]
        & dp_ok
        & ~arr["limit_up_open"][e_safe]
        & ~arr["one_word_board"][e_safe]
        & arr["flags_ok"][e_safe]
        & (arr["tradestatus"][e_safe] == 1)
        & np.isfinite(arr["adj_open"][e_safe])
        & (arr["adj_open"][e_safe] > 0)
    )
    raw_open = arr["open"][e_safe]
    adj_open = arr["adj_open"][e_safe]
    shares = np.floor(budget / (raw_open * 100.0)) * 100.0
    lot_ok = entry_ok & (shares > 0) & np.isfinite(raw_open)
    if not lot_ok.any():
        return net
    amount = shares * raw_open
    entry_cal_arr = np.where(has_e, c[e_safe], 0)
    buy_fee = _fee_arrays("BUY", amount, cal_dates[entry_cal_arr].astype("datetime64[D]"), fee)

    target = c + h
    in_cal = target <= (n_cal - 1)
    x = np.searchsorted(c, target, side="left").astype(np.int64)
    limit_down = arr["limit_down_close"]
    for _ in range(250):
        active = (x < n) & limit_down[np.minimum(x, n - 1)] & in_cal
        if not active.any():
            break
        x[active] += 1
    exit_ok = in_cal & (x < n)
    delist_exit = np.zeros(n, dtype=bool)
    if out_date is not None:
        delist_exit = (x >= n) & (pd.Timestamp(out_date) <= pd.Timestamp(cal_dates[-1]))
        x = np.where(delist_exit, n - 1, x)
        exit_ok = exit_ok | delist_exit
    x_safe = np.where(exit_ok, np.minimum(x, n - 1), 0)
    exit_close = arr["close"][x_safe]
    exit_adj = arr["adj_close"][x_safe]
    proceeds = shares * exit_close
    exit_cal_arr = np.where(exit_ok, c[x_safe], 0)
    exit_dates = cal_dates[exit_cal_arr].astype("datetime64[D]")
    sell_fee = _fee_arrays("SELL", proceeds, exit_dates, fee)
    valid = lot_ok & exit_ok & np.isfinite(exit_close) & np.isfinite(adj_open)
    net_calc = np.zeros(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        net_calc = (proceeds - sell_fee - amount - buy_fee) / (amount + buy_fee)
    net[valid] = net_calc[valid]
    return net


def simulate_trade(
    code: str,
    sig_cal_idx: int,
    h: int,
    arr: dict[str, np.ndarray],
    fee: FeeModel,
    budget: float,
    cal_dates: np.ndarray,
    out_date: date | None = None,
) -> dict[str, Any]:
    """Detailed single-trade simulation (signal-level, no funding constraints)."""
    c = arr["cal_idx"]
    n = len(c)
    n_cal = len(cal_dates)
    pos = int(np.searchsorted(c, sig_cal_idx))
    if pos >= n or c[pos] != sig_cal_idx:
        return {"status": "NO_SIGNAL_BAR"}
    entry_cal = sig_cal_idx + 1
    if entry_cal >= n_cal:
        return {"status": "OPEN_POSITION"}
    epos = pos + 1
    if epos >= n or c[epos] != entry_cal:
        return {"status": "SUSPENDED_ENTRY"}
    if int(arr["tradestatus"][epos]) != 1:
        return {"status": "SUSPENDED_ENTRY"}
    if not bool(arr["flags_ok"][epos]):
        return {"status": "ST_UNKNOWN"}
    if bool(arr["is_st"][epos]):
        return {"status": "ST_ENTRY"}
    dp_arr = arr.get("delist_period")
    if dp_arr is not None and bool(dp_arr[epos]):
        return {"status": "DELIST_PERIOD_ENTRY"}
    if bool(arr["limit_up_open"][epos]):
        return {"status": "ONE_WORD_BOARD" if bool(arr["one_word_board"][epos]) else "LIMIT_UP_OPEN"}
    raw_open = float(arr["open"][epos])
    adj_open = float(arr["adj_open"][epos])
    if not (np.isfinite(raw_open) and np.isfinite(adj_open) and raw_open > 0 and adj_open > 0):
        return {"status": "BAD_PRICE"}
    shares = int(budget // (raw_open * 100.0)) * 100
    if shares <= 0:
        return {"status": "LOT_TOO_EXPENSIVE"}
    amount = shares * raw_open
    entry_date = pd.Timestamp(cal_dates[entry_cal]).date()
    buy_fee = fee.cost("BUY", amount, entry_date, "stock").total
    target_cal = sig_cal_idx + h
    limit_down_days = 0
    delisted = False
    if target_cal >= n_cal:
        if out_date is not None and pd.Timestamp(out_date) <= pd.Timestamp(cal_dates[-1]) and int(c[-1]) >= entry_cal:
            x = n - 1
            delisted = True
        else:
            return {"status": "OPEN_POSITION"}
    else:
        x = int(np.searchsorted(c, target_cal, side="left"))
        if x >= n:
            if out_date is not None and pd.Timestamp(out_date) <= pd.Timestamp(cal_dates[-1]):
                x = n - 1
                delisted = True
            else:
                return {"status": "OPEN_POSITION"}
        while x < n and bool(arr["limit_down_close"][x]):
            limit_down_days += 1
            x += 1
            if x >= n:
                if out_date is not None and pd.Timestamp(out_date) <= pd.Timestamp(cal_dates[-1]):
                    x = n - 1
                    delisted = True
                    break
                else:
                    return {"status": "OPEN_POSITION"}
    exit_cal = int(c[x])
    exit_date = pd.Timestamp(cal_dates[exit_cal]).date()
    exit_raw = float(arr["close"][x])
    exit_adj = float(arr["adj_close"][x])
    if not (np.isfinite(exit_raw) and np.isfinite(exit_adj)):
        return {"status": "BAD_PRICE"}
    proceeds = shares * exit_raw
    sell_fee = fee.cost("SELL", proceeds, exit_date, "stock").total
    gross_adj = exit_adj / adj_open - 1.0
    net = (proceeds - sell_fee - amount - buy_fee) / (amount + buy_fee)
    pnl = proceeds - sell_fee - amount - buy_fee
    holding_days = exit_cal - entry_cal + 1
    mae_slice = arr["adj_low"][epos : x + 1]
    mae = float(np.nanmin(mae_slice) / adj_open - 1.0) if len(mae_slice) else float("nan")
    st_during = bool(np.any(arr["is_st"][epos : x + 1])) if len(mae_slice) else False
    delist_during = bool(np.any(dp_arr[epos : x + 1])) if dp_arr is not None and len(mae_slice) else False
    if delisted:
        exit_reason = "DELISTED_EXIT"
    elif exit_cal > target_cal:
        exit_reason = "EXIT_DEFERRED"
    else:
        exit_reason = "EXIT_FIXED"
    return {
        "status": "EXECUTED",
        "code": code,
        "signal_cal": int(sig_cal_idx),
        "entry_cal": int(entry_cal),
        "exit_cal": exit_cal,
        "signal_date": pd.Timestamp(cal_dates[sig_cal_idx]).date().isoformat(),
        "entry_date": entry_date.isoformat(),
        "exit_date": exit_date.isoformat(),
        "entry_open_raw": raw_open,
        "entry_open_adj": adj_open,
        "exit_close_raw": exit_raw,
        "exit_close_adj": exit_adj,
        "shares": shares,
        "notional": amount,
        "buy_fee": buy_fee,
        "sell_fee": sell_fee,
        "gross": gross_adj,
        "net": net,
        "pnl": pnl,
        "holding_days": holding_days,
        "exit_reason": exit_reason,
        "exit_deferred_days": max(0, exit_cal - target_cal),
        "limit_down_defer_days": limit_down_days,
        "mae": mae,
        "st_during_hold": st_during,
        "delist_period_during_hold": delist_during,
        "delisted": delisted,
    }


# ---------------------------------------------------------------------------
# Context: calendar, benchmarks, regime, cash rate
# ---------------------------------------------------------------------------


class Context:
    def __init__(
        self,
        panel: pd.DataFrame,
        p: EvalParams = EvalParams(),
        basic_path: str | Path | None = "data/stocks/stock_basic.csv",
        cash_cache: str | Path = "data/cash_rate_shibor_1w.parquet",
        index_cache: str | Path = "data/index",
        verbose: bool = True,
        assume_sorted: bool = False,
    ):
        self.p = p
        self.fee = FeeModel()
        t0 = time.time()
        self.daily, self.wp, self.cal_dates, self.week_last_dates, self.week_to_idx = prepare_daily(panel, p, assume_sorted=assume_sorted)
        self.n_rows = int(len(self.daily))
        self.dq_stats = self._collect_dq_stats(self.daily)
        self.eligibility_funnel = self.wp.attrs.get("funnel", {})
        self.n_weeks = len(self.week_last_dates)
        self.week_dates = pd.to_datetime(self.week_last_dates).astype("datetime64[ns]")
        iso_w = self.week_dates.isocalendar()
        self.week_ids = [f"{y}-W{w:02d}" for y, w in zip(iso_w.year.to_numpy(), iso_w.week.to_numpy())]
        self.by_code = build_code_arrays(self.daily)
        self.daily = None  # free daily frame; by_code + wp + dq_stats hold what is needed
        self.out_dates = self._load_out_dates(basic_path)
        self.cash_rate_daily, self.cash_rate_annual = self._load_cash_rate(cash_cache)
        self.regime_weekly, self.regime_daily = self._load_regime(index_cache)
        self.wp_week = self.wp["week_idx"].to_numpy()
        self.wp_cal = self.wp["cal_idx"].to_numpy()
        self.wp_code = self.wp["code"].to_numpy()
        self.wp_code_pos = self.wp["code_pos"].to_numpy()
        self.wp_mcap = self.wp["float_mcap"].to_numpy(dtype=float)
        self.wp_adv20 = self.wp["adv20"].to_numpy(dtype=float)
        self.wp_vol60 = self.wp["vol60"].to_numpy(dtype=float) if "vol60" in self.wp.columns else np.full(len(self.wp), np.nan)
        self.wp_eligible = self.wp["eligible_base"].to_numpy(dtype=bool)
        self.wp_wrsi = self.wp["weekly_rsi"].to_numpy(dtype=float)
        self.wp_rsi_d = self.wp["rsi_d"].to_numpy(dtype=float)
        self.wp_rsi_d_p1 = self.wp["rsi_d_prev1"].to_numpy(dtype=float)
        self.wp_rsi_d_p2 = self.wp["rsi_d_prev2"].to_numpy(dtype=float)
        self.wp_adj_close = self.wp["adj_close"].to_numpy(dtype=float)
        self.wp_adj_high_p1 = self.wp["adj_high_prev1"].to_numpy(dtype=float)
        self.wp_wp_id = self.wp["wp_id"].to_numpy()
        self.wp_week_id = self.wp["week_id"].to_numpy()
        # week slices on wp (wp sorted by date/code)
        self.week_start = np.searchsorted(self.wp_week, np.arange(self.n_weeks), side="left")
        self.week_end = np.searchsorted(self.wp_week, np.arange(self.n_weeks), side="right")
        self._wp_code_groups = [
            (code, g["wp_id"].to_numpy(), g["code_pos"].to_numpy())
            for code, g in self.wp.groupby("code", sort=False, observed=True)
        ]
        self.n_wp = len(self.wp)
        self.wp = None  # arrays above hold everything needed after init
        self.fwd_net_cache: dict[int, np.ndarray] = {}
        self.b_main_cache: dict[int, np.ndarray] = {}
        self.b_size_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.trade_cache: dict[tuple[str, int, int], dict] = {}
        self.weekly_cash_rates = self._weekly_cash_rate()
        if verbose:
            print(
                f"context ready: rows={self.n_rows} wp={self.n_wp} codes={len(self.by_code)} "
                f"cal={len(self.cal_dates)} weeks={self.n_weeks} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    def _collect_dq_stats(self, d: pd.DataFrame) -> dict[str, Any]:
        n_rows = int(len(d))
        n_codes = int(d["code"].nunique())
        dates = pd.to_datetime(d["date"])
        dmin, dmax = dates.min(), dates.max()
        per_year = {str(int(k)): int(v) for k, v in dates.dt.year.value_counts().sort_index().items()}
        flags_ok = d["flags_ok"].astype(bool) if "flags_ok" in d.columns else pd.Series(True, index=d.index)
        key_cols = [c for c in ("open", "high", "low", "close", "adj_open", "adj_close", "volume", "amount", "float_shares", "float_mcap") if c in d.columns]
        missing = {c: int(d[c].isna().sum()) for c in key_cols}
        dup = int(d.duplicated(subset=["code", "date"]).sum()) if n_rows else 0
        st_rows = int(d["is_st"].astype(bool).sum()) if "is_st" in d.columns else 0
        dp_rows = int(d["delist_period"].fillna(False).astype(bool).sum()) if "delist_period" in d.columns else 0
        dp_codes = int(d.loc[d["delist_period"].fillna(False).astype(bool), "code"].nunique()) if ("delist_period" in d.columns and dp_rows) else 0
        last_by_code = d.groupby("code", observed=True)["date"].max()
        stale = int((last_by_code < pd.Timestamp(dmax) - pd.Timedelta(days=30)).sum())
        return {
            "n_rows": n_rows,
            "n_codes": n_codes,
            "date_start": str(pd.Timestamp(dmin).date()),
            "date_end": str(pd.Timestamp(dmax).date()),
            "per_year_rows": per_year,
            "flags_ok_ratio": float(flags_ok.mean()) if n_rows else None,
            "flags_missing_rows": int((~flags_ok).sum()),
            "is_st_rows": st_rows,
            "is_st_row_ratio": float(st_rows / n_rows) if n_rows else None,
            "delist_period_rows": dp_rows,
            "delist_period_codes": dp_codes,
            "ex_div_rows": int(d["ex_div"].astype(bool).sum()) if "ex_div" in d.columns else None,
            "limit_flag_counts": {
                "limit_up_open": int(d["limit_up_open"].astype(bool).sum()) if "limit_up_open" in d.columns else None,
                "one_word_board": int(d["one_word_board"].astype(bool).sum()) if "one_word_board" in d.columns else None,
                "limit_down_close": int(d["limit_down_close"].astype(bool).sum()) if "limit_down_close" in d.columns else None,
            },
            "missing_counts": missing,
            "duplicate_code_date": dup,
            "stale_codes_last_bar_before_end_30d": stale,
        }

    def _load_out_dates(self, basic_path: str | Path | None) -> dict[str, date | None]:
        out: dict[str, date | None] = {}
        if basic_path and Path(basic_path).exists():
            b = pd.read_csv(basic_path, dtype={"code": str})
            if "out_date" in b.columns:
                for code, val in zip(b["code"], b["out_date"]):
                    out[str(code)] = None if pd.isna(val) else pd.Timestamp(val).date()
        return out

    def _load_cash_rate(self, cache_path: str | Path) -> tuple[np.ndarray, float]:
        cr = load_cash_rate_shibor_1w(
            start=pd.Timestamp(self.cal_dates[0]).strftime("%Y%m%d"),
            end=pd.Timestamp(self.cal_dates[-1]).strftime("%Y%m%d"),
            cache_path=cache_path,
        )
        cr["date"] = pd.to_datetime(cr["date"]).astype("datetime64[ns]")
        left = pd.DataFrame({"date": pd.to_datetime(self.cal_dates).astype("datetime64[ns]")})
        m = pd.merge_asof(left, cr.sort_values("date"), on="date", direction="backward")
        m["rate_1w"] = m["rate_1w"].ffill().fillna(0.0)
        annual = m["rate_1w"].to_numpy(dtype=float)
        daily = annual / TRADING_DAYS
        return daily, float(annual.mean())

    def _load_regime(self, index_cache: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        idx = load_total_return_index_cached("000300", start="20100101", end="20261231", cache_dir=index_cache)
        idx = idx.sort_values("date").reset_index(drop=True)
        idx["date"] = pd.to_datetime(idx["date"]).astype("datetime64[ns]")
        for ma in (120, 200, 250):
            idx[f"ma{ma}"] = idx["close"].rolling(ma, min_periods=ma).mean()
            idx[f"regime_{ma}"] = np.where(idx[f"ma{ma}"].isna(), "NA", np.where(idx["close"] > idx[f"ma{ma}"], "ABOVE", "BELOW"))
        idx["regime"] = idx["regime_200"]
        left = pd.DataFrame({"date": pd.to_datetime(self.week_dates).astype("datetime64[ns]")})
        cols = ["date", "close", "ma120", "ma200", "ma250", "regime_120", "regime_200", "regime_250", "regime"]
        w = pd.merge_asof(left, idx[cols], on="date", direction="backward")
        return w, idx

    def _weekly_cash_rate(self) -> np.ndarray:
        rates = np.zeros(self.n_weeks, dtype=float)
        for i, d in enumerate(self.week_dates):
            ci = int(np.searchsorted(self.cal_dates, np.datetime64(d)))
            rates[i] = self.cash_rate_daily[min(ci, len(self.cash_rate_daily) - 1)]
        return rates

    def get_b_main_daily(self, h: int) -> dict[str, Any]:
        """Equal-weight all-main-board H-day cohort benchmark (buy-and-hold within cohort).

        Each week-end signal date T forms an equal-weight cohort entered at T+1 open and
        held to T+H close (adj_close mark, forward-filled when suspended). 1/K of NAV
        (K=ceil(H/5)) is allocated to each new cohort; cash earns the PIT cash rate.
        Round-trip fees/slippage use the same FeeModel on a P.budget notional.
        """
        if hasattr(self, "_b_main_daily_cache") and h in self._b_main_daily_cache:
            return self._b_main_daily_cache[h]
        n_cal = len(self.cal_dates)
        codes = list(self.by_code.keys())
        n_codes = len(codes)
        code_to_j = {c: j for j, c in enumerate(codes)}
        close_mat = np.full((n_cal, n_codes), np.nan, dtype=np.float32)
        open_mat = np.full((n_cal, n_codes), np.nan, dtype=np.float32)
        for j, code in enumerate(codes):
            arr = self.by_code[code]
            ci = arr["cal_idx"]
            close_mat[ci, j] = arr["adj_close"].astype(np.float32)
            open_mat[ci, j] = arr["adj_open"].astype(np.float32)
        # forward-fill close marks across suspension days
        for i in range(1, n_cal):
            mask = np.isnan(close_mat[i])
            if mask.any():
                close_mat[i, mask] = close_mat[i - 1, mask]

        # map week -> calendar index
        week_cal = np.searchsorted(self.cal_dates, self.week_last_dates)
        cohorts: dict[int, list[tuple]] = {}
        for t in range(self.n_weeks):
            entry_cal = int(week_cal[t]) + 1
            exit_cal = int(week_cal[t]) + h
            if entry_cal >= n_cal or exit_cal >= n_cal:
                continue
            s, e = self.week_start[t], self.week_end[t]
            idx = np.arange(s, e)
            elig_idx = idx[self.wp_eligible[idx]]
            if len(elig_idx) == 0:
                continue
            cols = np.array([code_to_j.get(str(c), -1) for c in self.wp_code[elig_idx]], dtype=np.int32)
            cols = cols[cols >= 0]
            if len(cols) == 0:
                continue
            op = open_mat[entry_cal, cols]
            valid = np.isfinite(op) & (op > 0)
            cols = cols[valid]
            op = op[valid]
            if len(cols) == 0:
                continue
            path = close_mat[entry_cal : exit_cal + 1, cols] / op.reshape(1, -1)
            with np.errstate(invalid="ignore"):
                cohort_path = np.nanmean(path, axis=1).astype(float)
            if not np.isfinite(cohort_path[0]):
                continue
            entry_date = pd.Timestamp(self.cal_dates[entry_cal]).date()
            exit_date = pd.Timestamp(self.cal_dates[exit_cal]).date()
            buy_rate = self.fee.cost("BUY", self.p.budget, entry_date, "stock").total / self.p.budget
            sell_rate = self.fee.cost("SELL", self.p.budget, exit_date, "stock").total / self.p.budget
            cohorts.setdefault(entry_cal, []).append((exit_cal, cohort_path, buy_rate, sell_rate))

        K = max(1, int(math.ceil(h / 5.0)))
        cash = float(self.p.initial_cash)
        active: list[dict] = []
        nav = np.zeros(n_cal, dtype=float)
        for d in range(n_cal):
            nav_open = cash + sum(a["value"] for a in active)
            alloc = nav_open / K
            for exit_cal, path, buy_rate, sell_rate in cohorts.get(d, []):
                if cash + 1e-9 < alloc:
                    alloc = cash
                if alloc <= 0:
                    continue
                cash -= alloc
                active.append(
                    {
                        "entry_cal": d,
                        "exit_cal": exit_cal,
                        "path": path,
                        "alloc": alloc,
                        "buy_rate": buy_rate,
                        "sell_rate": sell_rate,
                        "value": alloc * (1.0 - buy_rate) * path[0],
                    }
                )
            still: list[dict] = []
            for a in active:
                idx = d - a["entry_cal"]
                if idx < 0:
                    still.append(a)
                    continue
                val = a["alloc"] * (1.0 - a["buy_rate"]) * a["path"][min(idx, len(a["path"]) - 1)]
                a["value"] = val
                if d == a["exit_cal"]:
                    cash += val * (1.0 - a["sell_rate"])
                else:
                    still.append(a)
            active = still
            cash += cash * float(self.cash_rate_daily[d])
            nav[d] = cash + sum(a["value"] for a in active)
        n_days = n_cal - 1
        out = {
            "cagr": float(cagr(nav[0], nav[-1], n_days, TRADING_DAYS)),
            "total_return": float(nav[-1] / nav[0] - 1.0),
            "nav": nav,
            "n_cohorts": int(sum(len(v) for v in cohorts.values())),
            "method": "weekly equal-weight all-main-board H-day buy-and-hold cohorts, overlapping 1/K NAV, fees included",
        }
        if not hasattr(self, "_b_main_daily_cache"):
            self._b_main_daily_cache = {}
        self._b_main_daily_cache[h] = out
        return out

    def regime_for_week(self, week_idx: int, window: int = 200) -> str:
        col = f"regime_{window}"
        if col not in self.regime_weekly.columns:
            col = "regime"
        return str(self.regime_weekly[col].iloc[week_idx])

    def get_base_breadth(self) -> dict[str, np.ndarray]:
        if not hasattr(self, "_base_breadth_cache"):
            elig, oversold, reversal, h2 = breadth_masks(self)
            self._base_breadth_cache = _breadth_arrays(self, elig, oversold, reversal, h2)
        return self._base_breadth_cache

    def get_fwd_net(self, h: int) -> np.ndarray:
        if h in self.fwd_net_cache:
            return self.fwd_net_cache[h]
        out = np.full(self.n_wp, np.nan, dtype=float)
        for code, wp_ids, code_pos in self._wp_code_groups:
            arr = self.by_code.get(code)
            if arr is None:
                continue
            net = stock_forward_net(arr, h, self.fee, self.p.budget, self.cal_dates, self.out_dates.get(code))
            out[wp_ids] = net[code_pos]
        self.fwd_net_cache[h] = out
        return out

    def get_b_main(self, h: int) -> np.ndarray:
        if h in self.b_main_cache:
            return self.b_main_cache[h]
        net = self.get_fwd_net(h)
        elig = self.wp_eligible & np.isfinite(net)
        sums = np.bincount(self.wp_week, weights=np.where(elig, net, 0.0), minlength=self.n_weeks)
        cnts = np.bincount(self.wp_week, weights=elig.astype(float), minlength=self.n_weeks)
        bm = np.full(self.n_weeks, np.nan, dtype=float)
        mask = cnts > 0
        bm[mask] = sums[mask] / cnts[mask]
        self.b_main_cache[h] = bm
        return bm

    def get_b_size(self, h: int, week_idx: int, mcap: float) -> float:
        key = (h, week_idx)
        if key not in self.b_size_cache:
            net = self.get_fwd_net(h)
            s, e = self.week_start[week_idx], self.week_end[week_idx]
            idx = np.arange(s, e)
            ok = self.wp_eligible[idx] & np.isfinite(net[idx])
            idx = idx[ok]
            if len(idx) == 0:
                self.b_size_cache[key] = (np.array([], dtype=float), np.full(5, np.nan))
                return float("nan")
            caps = self.wp_mcap[idx]
            nets = net[idx]
            order = np.argsort(caps, kind="mergesort")
            caps_sorted = caps[order]
            nets_sorted = nets[order]
            parts = np.array_split(nets_sorted, 5)
            means = np.array([float(np.mean(x)) if len(x) else np.nan for x in parts])
            self.b_size_cache[key] = (caps_sorted, means)
        caps_sorted, means = self.b_size_cache[key]
        if len(caps_sorted) == 0:
            return float("nan")
        rank = int(np.searchsorted(caps_sorted, mcap, side="right")) - 1
        rank = max(0, min(rank, len(caps_sorted) - 1))
        q = min(4, int(5 * rank / len(caps_sorted)))
        return float(means[q])

    def trade(self, code: str, sig_cal: int, h: int) -> dict:
        key = (code, sig_cal, h)
        if key not in self.trade_cache:
            arr = self.by_code.get(code)
            if arr is None:
                self.trade_cache[key] = {"status": "NO_DATA"}
            else:
                self.trade_cache[key] = simulate_trade(
                    code, sig_cal, h, arr, self.fee, self.p.budget, self.cal_dates, self.out_dates.get(code)
                )
        return self.trade_cache[key]


# ---------------------------------------------------------------------------
# Breadth, triggers, selection
# ---------------------------------------------------------------------------


def breadth_masks(ctx: Context, rsi_thr: float | None = None, cap_thr: float | None = None):
    p = ctx.p
    thr = p.rsi_w_threshold if rsi_thr is None else rsi_thr
    cap = p.cap_threshold if cap_thr is None else cap_thr
    elig = ctx.wp_eligible
    oversold = elig & (ctx.wp_wrsi < thr)
    reversal = oversold & (ctx.wp_rsi_d > ctx.wp_rsi_d_p1)
    h2 = reversal & (ctx.wp_mcap < cap)
    return elig, oversold, reversal, h2


def breadth_frame(ctx: Context, rsi_thr: float | None = None, cap_thr: float | None = None) -> pd.DataFrame:
    elig, oversold, reversal, h2 = breadth_masks(ctx, rsi_thr, cap_thr)
    nw = ctx.n_weeks
    wk = ctx.wp_week
    n_elig = np.bincount(wk, weights=elig.astype(float), minlength=nw).astype(int)
    n_os = np.bincount(wk, weights=oversold.astype(float), minlength=nw).astype(int)
    n_rev = np.bincount(wk, weights=reversal.astype(float), minlength=nw).astype(int)
    n_h2 = np.bincount(wk, weights=h2.astype(float), minlength=nw).astype(int)
    df = pd.DataFrame(
        {
            "date": ctx.week_dates,
            "week_id": ctx.week_ids,
            "n_eligible": n_elig,
            "n_oversold": n_os,
            "n_reversal": n_rev,
            "n_h2": n_h2,
        }
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        df["oversold_ratio"] = np.where(df["n_eligible"] > 0, df["n_oversold"] / df["n_eligible"], np.nan)
        df["reversal_ratio"] = np.where(df["n_oversold"] > 0, df["n_reversal"] / df["n_oversold"], np.nan)
        df["candidate_ratio"] = np.where(df["n_eligible"] > 0, df["n_h2"] / df["n_eligible"], np.nan)
    df["regime"] = ctx.regime_weekly["regime"].to_numpy()
    return df


def trigger_mask(breadth: pd.DataFrame, variant: str, p: EvalParams) -> np.ndarray:
    if variant in ("H3-A", "H3-L"):
        return (breadth["n_h2"].to_numpy() >= p.h3_count)
    if variant == "H3-R":
        return (breadth["candidate_ratio"].to_numpy() >= p.h3_ratio)
    if variant in ("H3-M", "H3-M-L"):
        return (breadth["oversold_ratio"].to_numpy() >= p.h3_oversold_ratio)
    if variant in ("H3-MR", "H3-MR-L"):
        return (
            (breadth["oversold_ratio"].to_numpy() >= p.h3_oversold_ratio)
            & (breadth["reversal_ratio"].to_numpy() >= p.h3_reversal_ratio)
        )
    raise ValueError(f"unknown variant {variant}")


def _liquidity_filter(ctx: Context, cand: np.ndarray, mode: str, p: EvalParams) -> tuple[np.ndarray, int]:
    """Return filtered candidate wp row ids and number dropped for ADV insufficient."""
    if mode == "none" or not mode:
        return cand, 0
    adv = ctx.wp_adv20[cand]
    valid = np.isfinite(adv)
    dropped_insufficient = int((~valid).sum())
    cand = cand[valid]
    adv = adv[valid]
    if len(cand) == 0:
        return cand, dropped_insufficient
    if mode == "exclude_bottom_20pct_adv20":
        n_drop = int(np.floor(p.adv20_drop * len(cand)))
        if n_drop > 0:
            order = np.lexsort((ctx.wp_code[cand], adv))
            cand = cand[order[n_drop:]]
    elif mode == "min_adv20_20m":
        cand = cand[adv >= 2e7]
    elif mode == "min_adv20_50m":
        cand = cand[adv >= 5e7]
    else:
        raise ValueError(f"unknown liquidity mode {mode}")
    return cand, dropped_insufficient


def select_h3_signals(
    ctx: Context,
    h2_mask: np.ndarray,
    trig: np.ndarray,
    variant: str,
    h: int,
    p: EvalParams,
    top_n: int | None = None,
    liquidity: str = "none",
) -> tuple[list[dict], Counter, int]:
    """Select H3 signals week by week. Top-N ranked before holding-window skip; no backfill."""
    top_n = p.top_n if top_n is None else top_n
    skip = Counter()
    signals: list[dict] = []
    last_sig: dict[str, int] = {}
    n_trigger = 0
    for t in np.flatnonzero(trig):
        n_trigger += 1
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand = idx[h2_mask[idx]]
        if len(cand) == 0:
            skip["NO_CANDIDATE"] += 1
            continue
        cand, adv_insufficient = _liquidity_filter(ctx, cand, liquidity, p)
        if adv_insufficient:
            skip["ADV_INSUFFICIENT"] += adv_insufficient
        if len(cand) == 0:
            skip["NO_CANDIDATE"] += 1
            continue
        order = np.lexsort((ctx.wp_code[cand], ctx.wp_mcap[cand]))
        ranked = cand[order[:top_n]]
        for row in ranked:
            code = str(ctx.wp_code[row])
            cal = int(ctx.wp_cal[row])
            if code in last_sig and cal <= last_sig[code] + h:
                skip["HOLDING_WINDOW"] += 1
                continue
            last_sig[code] = cal
            signals.append(
                {
                    "variant": variant,
                    "code": code,
                    "signal_date": pd.Timestamp(ctx.week_dates[t]).date().isoformat(),
                    "cal_idx": cal,
                    "week_idx": int(t),
                    "week_id": ctx.week_ids[t],
                    "wp_id": int(row),
                    "float_mcap": float(ctx.wp_mcap[row]),
                    "adv20": float(ctx.wp_adv20[row]) if np.isfinite(ctx.wp_adv20[row]) else None,
                    "vol60": float(ctx.wp_vol60[row]) if np.isfinite(ctx.wp_vol60[row]) else None,
                    "signal_source": "H3",
                }
            )
    return signals, skip, n_trigger


def generate_full_signals(
    ctx: Context,
    variant: str,
    h: int,
    p: EvalParams,
    rsi_thr: float | None = None,
    cap_thr: float | None = None,
) -> tuple[list[dict], Counter, int]:
    """H1/H2/H2-R full signals with per-stock j_next >= j + H + 1 dedup."""
    thr = p.rsi_w_threshold if rsi_thr is None else rsi_thr
    cap = p.cap_threshold if cap_thr is None else cap_thr
    oversold = ctx.wp_eligible & (ctx.wp_wrsi < thr)
    rev = oversold & (ctx.wp_rsi_d > ctx.wp_rsi_d_p1)
    if variant == "H1":
        base = oversold & (ctx.wp_mcap < cap)
    elif variant == "H2":
        base = rev & (ctx.wp_mcap < cap)
    elif variant == "H2-R1":
        base = rev & (ctx.wp_mcap < cap) & (ctx.wp_rsi_d_p1 > ctx.wp_rsi_d_p2)
    elif variant == "H2-R2":
        base = rev & (ctx.wp_mcap < cap) & (ctx.wp_adj_close > ctx.wp_adj_high_p1)
    else:
        raise ValueError(variant)
    raw_idx = np.flatnonzero(base)
    if len(raw_idx) == 0:
        return [], Counter(), 0
    order = np.lexsort((ctx.wp_cal[raw_idx], ctx.wp_code[raw_idx]))
    raw_idx = raw_idx[order]
    skip = Counter()
    signals: list[dict] = []
    last_sig: dict[str, int] = {}
    for row in raw_idx:
        code = str(ctx.wp_code[row])
        cal = int(ctx.wp_cal[row])
        if code in last_sig and cal <= last_sig[code] + h:
            skip["SUPPRESSED_IN_POSITION"] += 1
            continue
        last_sig[code] = cal
        signals.append(
            {
                "variant": variant,
                "code": code,
                "signal_date": pd.Timestamp(ctx.week_dates[int(ctx.wp_week[row])]).date().isoformat(),
                "cal_idx": cal,
                "week_idx": int(ctx.wp_week[row]),
                "week_id": ctx.week_ids[int(ctx.wp_week[row])],
                "wp_id": int(row),
                "float_mcap": float(ctx.wp_mcap[row]),
                "adv20": float(ctx.wp_adv20[row]) if np.isfinite(ctx.wp_adv20[row]) else None,
                "vol60": float(ctx.wp_vol60[row]) if np.isfinite(ctx.wp_vol60[row]) else None,
                "signal_source": variant,
            }
        )
    return signals, skip, int(base.sum())


def execute_signals(
    ctx: Context,
    signals: list[dict],
    h: int,
    fast: bool = False,
    need_size: bool = True,
) -> tuple[list[dict], Counter]:
    events: list[dict] = []
    skip = Counter()
    bm = ctx.get_b_main(h)
    fnet = ctx.get_fwd_net(h) if fast else None
    for s in signals:
        week_idx = s["week_idx"]
        b_main = float(bm[week_idx]) if np.isfinite(bm[week_idx]) else float("nan")
        if fast:
            net = float(fnet[s["wp_id"]]) if fnet is not None else float("nan")
            if not np.isfinite(net):
                skip["NOT_EXECUTED"] += 1
                continue
            b_size = ctx.get_b_size(h, week_idx, s["float_mcap"]) if need_size else float("nan")
            events.append(
                {
                    **s,
                    "status": "EXECUTED",
                    "net": net,
                    "gross": float("nan"),
                    "E_main": net - b_main,
                    "E_size": net - b_size,
                    "b_main": b_main,
                    "b_size": b_size,
                    "mae": float("nan"),
                    "exit_reason": "FAST",
                    "exit_deferred_days": 0,
                    "limit_down_defer_days": 0,
                    "st_during_hold": False,
                    "delist_period_during_hold": False,
                    "delisted": False,
                    "pnl": float("nan"),
                    "holding_days": h,
                }
            )
            continue
        res = ctx.trade(s["code"], s["cal_idx"], h)
        status = res.get("status", "UNKNOWN")
        if status != "EXECUTED":
            skip[status] += 1
            continue
        b_size = ctx.get_b_size(h, week_idx, s["float_mcap"]) if need_size else float("nan")
        ev = {**s, **res}
        ev["E_main"] = res["net"] - b_main
        ev["E_size"] = res["net"] - b_size
        ev["b_main"] = b_main
        ev["b_size"] = b_size
        events.append(ev)
    return events, skip


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def fast_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    """Cluster bootstrap CI for a mean using cluster sums/counts (fast)."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    k = len(uniq)
    boot_means = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        draw = rng.integers(0, k, size=(m, k))
        num = sums[draw].sum(axis=1)
        den = cnts[draw].sum(axis=1)
        boot_means[start : start + m] = num / den
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def fast_bootstrap_diff(values: np.ndarray, groups: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    """Cluster bootstrap CI for mean(group=1) - mean(group=0)."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    c = np.asarray(clusters)
    ok = np.isfinite(v) & np.isin(g, [0, 1])
    v, g, c = v[ok], g[ok], c[ok]
    if len(v) == 0 or (g == 1).sum() == 0 or (g == 0).sum() == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inv = np.unique(c, return_inverse=True)
    k = len(uniq)
    sums1 = np.bincount(inv, weights=v * (g == 1), minlength=k)
    cnts1 = np.bincount(inv, weights=(g == 1).astype(float), minlength=k)
    sums0 = np.bincount(inv, weights=v * (g == 0), minlength=k)
    cnts0 = np.bincount(inv, weights=(g == 0).astype(float), minlength=k)
    point = v[g == 1].mean() - v[g == 0].mean()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        draw = rng.integers(0, k, size=(m, k))
        m1 = sums1[draw].sum(axis=1) / np.maximum(cnts1[draw].sum(axis=1), 1e-12)
        m0 = sums0[draw].sum(axis=1) / np.maximum(cnts0[draw].sum(axis=1), 1e-12)
        diffs[start : start + m] = m1 - m0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _mde(sigma: float, n_clusters: int) -> float:
    if not np.isfinite(sigma) or n_clusters <= 1:
        return float("nan")
    return float(2.8016 * sigma / math.sqrt(n_clusters))


def tier_for(n_clusters: int, mde_value: float) -> str:
    if n_clusters >= 30 and np.isfinite(mde_value) and mde_value <= 0.15:
        return "Tier A"
    if n_clusters >= 10 and np.isfinite(mde_value) and mde_value <= 0.25:
        return "Tier B"
    return "Tier C"


def summarize_events(
    ctx: Context,
    events: list[dict],
    variant: str,
    h: int,
    p: EvalParams,
    n_trigger_weeks: int | None = None,
    n_signals: int | None = None,
    skip: Counter | None = None,
    n_boot: int | None = None,
) -> dict[str, Any]:
    n_boot = p.n_boot if n_boot is None else n_boot
    skip = skip or Counter()
    if not events:
        return {
            "variant": variant,
            "h": h,
            "n_trigger_weeks": n_trigger_weeks,
            "n_signals": n_signals,
            "n_events": 0,
            "n_clusters": 0,
            "skip_reasons": dict(skip),
            "tier": "Tier C",
            "mde": None,
        }
    df = pd.DataFrame(events)
    df["year"] = pd.to_datetime(df["signal_date"]).dt.year
    df["regime"] = [ctx.regime_for_week(int(w)) for w in df["week_idx"]]
    nets = df["net"].to_numpy(dtype=float)
    e_main = df["E_main"].to_numpy(dtype=float)
    e_size = df["E_size"].to_numpy(dtype=float)
    clusters = df["week_id"].to_numpy()
    n_events = len(df)
    n_clusters = int(df["week_id"].nunique())
    sigma_e = float(np.std(e_main, ddof=1)) if n_events > 1 else float("nan")
    mde_v = _mde(sigma_e, n_clusters)
    tier = tier_for(n_clusters, mde_v)
    # cluster-mean sigma / MDE diagnostic
    cl_means = df.groupby("week_id")["E_main"].mean()
    sigma_cl = float(cl_means.std(ddof=1)) if len(cl_means) > 1 else float("nan")

    mean_net, net_lo, net_hi = fast_bootstrap_mean(nets, clusters, n_boot, p.seed)
    mean_e, e_lo, e_hi = fast_bootstrap_mean(e_main, clusters, n_boot, p.seed + 1)
    win_h = float(np.mean(nets > 0))
    win_ex = float(np.mean(e_main > 0))
    _, win_h_lo, win_h_hi = fast_bootstrap_mean((nets > 0).astype(float), clusters, n_boot, p.seed + 2)
    _, win_ex_lo, win_ex_hi = fast_bootstrap_mean((e_main > 0).astype(float), clusters, n_boot, p.seed + 3)

    # yearly table
    by_year = []
    for year, g in df.groupby("year"):
        by_year.append(
            {
                "year": int(year),
                "n_events": int(len(g)),
                "n_clusters": int(g["week_id"].nunique()),
                "mean_net": float(g["net"].mean()),
                "mean_E_main": float(g["E_main"].mean()),
                "win_H": float((g["net"] > 0).mean()),
                "win_excess": float((g["E_main"] > 0).mean()),
                "sum_E_main": float(g["E_main"].sum()),
            }
        )
    years_df = pd.DataFrame(by_year)
    active_years = int(len(years_df))
    positive_years = int((years_df["mean_E_main"] > 0).sum()) if active_years else 0
    total_sum = float(years_df["sum_E_main"].sum()) if active_years else float("nan")
    max_year_sum = float(years_df["sum_E_main"].max()) if active_years else float("nan")
    single_year_contrib = float(max_year_sum / total_sum) if active_years and total_sum > 0 else None
    ex_2024 = df[df["year"] != 2024]
    best_year = int(years_df.loc[years_df["sum_E_main"].idxmax(), "year"]) if active_years else None
    ex_best = df[df["year"] != best_year] if best_year is not None else df
    hist = df[df["year"] <= 2020]
    dev = df[df["year"] >= 2021]

    # regime tables (MA120/200/250) + interaction
    regime_grid = {}
    for window in (120, 200, 250):
        reg_col = np.array([ctx.regime_for_week(int(w), window) for w in df["week_idx"]])
        rows = []
        for reg in ("ABOVE", "BELOW", "NA"):
            mask = reg_col == reg
            if not mask.any():
                continue
            g = df.loc[mask]
            rows.append(
                {
                    "regime": reg,
                    "n_events": int(len(g)),
                    "n_clusters": int(g["week_id"].nunique()),
                    "mean_net": float(g["net"].mean()),
                    "mean_E_main": float(g["E_main"].mean()),
                    "win_H": float((g["net"] > 0).mean()),
                    "win_excess": float((g["E_main"] > 0).mean()),
                }
            )
        groups = np.where(reg_col == "ABOVE", 1, np.where(reg_col == "BELOW", 0, -1))
        d_ab, d_lo, d_hi = fast_bootstrap_diff(e_main, groups, clusters, n_boot, p.seed + 4 + window)
        regime_grid[f"ma{window}"] = {
            "rows": rows,
            "diff_above_minus_below": d_ab,
            "diff_ci": [d_lo, d_hi],
        }
    regime_rows = regime_grid["ma200"]["rows"]
    diff_ab = regime_grid["ma200"]["diff_above_minus_below"]
    diff_lo, diff_hi = regime_grid["ma200"]["diff_ci"]

    # breadth lookup for stratification
    bb = ctx.get_base_breadth()
    wk_idx = df["week_idx"].to_numpy(dtype=int)
    df["n_h2"] = bb["n_h2"][wk_idx]
    df["candidate_ratio"] = bb["candidate_ratio"][wk_idx]
    df["oversold_ratio"] = bb["oversold_ratio"][wk_idx]

    def _quintile_table(col: str, label: str) -> list[dict]:
        s = pd.to_numeric(df[col], errors="coerce")
        out_rows = []
        valid = s.notna()
        if valid.sum() >= 10:
            try:
                q = pd.qcut(s[valid], 5, labels=False, duplicates="drop")
                for b in sorted(q.unique()):
                    idx = q.index[q == b]
                    g = df.loc[idx]
                    out_rows.append(
                        {
                            label: int(b),
                            "n_events": int(len(g)),
                            "mean_E_main": float(g["E_main"].mean()),
                            "mean_net": float(g["net"].mean()),
                            "win_H": float((g["net"] > 0).mean()),
                            "win_excess": float((g["E_main"] > 0).mean()),
                            "mean_float_mcap": float(pd.to_numeric(g["float_mcap"], errors="coerce").mean()),
                        }
                    )
            except Exception:
                pass
        if (~valid).any():
            g = df.loc[~valid]
            out_rows.append(
                {
                    label: "NA",
                    "n_events": int(len(g)),
                    "mean_E_main": float(g["E_main"].mean()),
                    "mean_net": float(g["net"].mean()),
                    "win_H": float((g["net"] > 0).mean()),
                    "win_excess": float((g["E_main"] > 0).mean()),
                    "mean_float_mcap": float(pd.to_numeric(g["float_mcap"], errors="coerce").mean()),
                }
            )
        return out_rows

    strat = {
        "float_mcap_quintile": _quintile_table("float_mcap", "quintile"),
        "adv20_quintile": _quintile_table("adv20", "quintile"),
        "vol60_quintile": _quintile_table("vol60", "quintile"),
        "candidate_ratio_quintile": _quintile_table("candidate_ratio", "quintile"),
        "oversold_ratio_quintile": _quintile_table("oversold_ratio", "quintile"),
    }

    # week-level for H3 (trigger-week portfolios)
    week_stats = None
    if "signal_source" in df.columns and (df["signal_source"] == "H3").any():
        wk_rows = []
        bm = ctx.get_b_main(h)
        for wid, g in df.groupby("week_id"):
            wret = float(g["net"].mean())
            wbench = float(bm[int(g["week_idx"].iloc[0])])
            wk_rows.append(
                {
                    "week_id": wid,
                    "week_idx": int(g["week_idx"].iloc[0]),
                    "n_stocks": int(len(g)),
                    "week_return": wret,
                    "week_bench": wbench,
                    "week_excess": wret - wbench,
                    "year": int(pd.to_datetime(g["signal_date"].iloc[0]).year),
                }
            )
        wdf = pd.DataFrame(wk_rows).sort_values("week_idx")
        w_ex = wdf["week_excess"].to_numpy(dtype=float)
        w_ret = wdf["week_return"].to_numpy(dtype=float)
        w_clusters = wdf["week_id"].to_numpy()
        w_mean, w_lo, w_hi = fast_bootstrap_mean(w_ex, w_clusters, n_boot, p.seed + 5)
        week_stats = {
            "n_weeks": int(len(wdf)),
            "week_return_mean": float(w_ret.mean()),
            "week_return_median": float(np.median(w_ret)),
            "week_win_rate": float(np.mean(w_ret > 0)),
            "week_excess_mean": w_mean,
            "week_excess_ci": [w_lo, w_hi],
            "week_excess_win_rate": float(np.mean(w_ex > 0)),
            "week_cvar5": float(cvar(w_ret, 0.05)),
            "week_worst": float(w_ret.min()),
            "week_worst_excess": float(w_ex.min()),
            "weeks": wk_rows,
        }

    mae = df["mae"].to_numpy(dtype=float)
    mae_finite = mae[np.isfinite(mae)]
    mae_stats = None
    if len(mae_finite):
        k = max(1, int(math.ceil(0.05 * len(mae_finite))))
        mae_stats = {
            "n": int(len(mae_finite)),
            "median": float(np.median(mae_finite)),
            "p05": float(np.percentile(mae_finite, 5)),
            "worst": float(mae_finite.min()),
            "mean_worst_5pct": float(np.sort(mae_finite)[:k].mean()),
        }
    exit_counts = df["exit_reason"].value_counts().to_dict() if "exit_reason" in df.columns else {}
    fee_stats = None
    if "buy_fee" in df.columns and "sell_fee" in df.columns and "notional" in df.columns:
        ff = pd.to_numeric(df["buy_fee"], errors="coerce") + pd.to_numeric(df["sell_fee"], errors="coerce")
        nn = pd.to_numeric(df["notional"], errors="coerce")
        ok_fee = ff.notna() & nn.notna() & (nn > 0)
        if ok_fee.any():
            rt = (ff[ok_fee] / nn[ok_fee]).to_numpy(dtype=float)
            fee_stats = {
                "n": int(len(rt)),
                "mean_round_trip_rate": float(rt.mean()),
                "median_round_trip_rate": float(np.median(rt)),
                "p95_round_trip_rate": float(np.percentile(rt, 95)),
                "median_round_trip_cny": float(ff[ok_fee].median()),
            }
    risk = {
        "cvar5": float(cvar(nets, 0.05)),
        "max_loss": float(nets.min()),
        "mae": mae_stats,
        "exit_reason_counts": {str(k): int(v) for k, v in exit_counts.items()},
        "st_during_hold_rate": float(df["st_during_hold"].mean()) if "st_during_hold" in df.columns else None,
        "delist_period_during_hold_rate": float(df["delist_period_during_hold"].mean()) if "delist_period_during_hold" in df.columns else None,
        "delisted_rate": float(df["delisted"].mean()) if "delisted" in df.columns else None,
        "exit_deferred_rate": float((df["exit_deferred_days"] > 0).mean()) if "exit_deferred_days" in df.columns else None,
        "limit_down_defer_rate": float((df["limit_down_defer_days"] > 0).mean()) if "limit_down_defer_days" in df.columns else None,
        "max_exit_deferred_days": int(df["exit_deferred_days"].max()) if "exit_deferred_days" in df.columns else None,
        "fee_stats": fee_stats,
    }
    if "st_during_hold" in df.columns:
        st_m = df["st_during_hold"].fillna(False).astype(bool)
        ld_m = df["limit_down_defer_days"].fillna(0) > 0 if "limit_down_defer_days" in df.columns else pd.Series(False, index=df.index)
        def_m = df["exit_deferred_days"].fillna(0) > 0 if "exit_deferred_days" in df.columns else pd.Series(False, index=df.index)
        del_m = df["delisted"].fillna(False).astype(bool) if "delisted" in df.columns else pd.Series(False, index=df.index)
        dp_m = df["delist_period_during_hold"].fillna(False).astype(bool) if "delist_period_during_hold" in df.columns else pd.Series(False, index=df.index)
        risk["st_or_limit_down_or_delisted_rate"] = float((st_m | ld_m | del_m).mean())
        risk["st_or_deferred_or_delisted_rate"] = float((st_m | def_m | del_m).mean())
        risk["st_or_limit_down_delisted_delistperiod_rate"] = float((st_m | ld_m | del_m | dp_m).mean())
    return {
        "variant": variant,
        "h": h,
        "n_trigger_weeks": n_trigger_weeks,
        "n_signals": n_signals,
        "n_events": int(n_events),
        "n_clusters": n_clusters,
        "n_suppressed_or_skipped": int(sum(skip.values())),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
        "sigma_E_main": sigma_e,
        "mde": mde_v,
        "mde_cluster_mean_sigma": _mde(sigma_cl, n_clusters),
        "tier": tier,
        "mean_net": mean_net,
        "median_net": float(np.median(nets)),
        "mean_net_ci": [net_lo, net_hi],
        "mean_E_main": mean_e,
        "median_E_main": float(np.median(e_main)),
        "mean_E_main_ci": [e_lo, e_hi],
        "mean_E_size": float(np.nanmean(e_size)) if np.isfinite(e_size).any() else None,
        "win_H": win_h,
        "win_H_ci": [win_h_lo, win_h_hi],
        "win_excess": win_ex,
        "win_excess_ci": [win_ex_lo, win_ex_hi],
        "profit_factor": float(profit_factor(nets)),
        "payoff_ratio": (
            float(nets[nets > 0].mean() / abs(nets[nets < 0].mean()))
            if (nets > 0).any() and (nets < 0).any()
            else (float("inf") if (nets > 0).any() else float("nan"))
        ),
        "by_year": by_year,
        "active_years": active_years,
        "positive_years": positive_years,
        "positive_year_ratio": float(positive_years / active_years) if active_years else None,
        "single_year_contribution": single_year_contrib,
        "best_year": best_year,
        "ex_2024_mean_E_main": float(ex_2024["E_main"].mean()) if len(ex_2024) else None,
        "ex_best_year_mean_E_main": float(ex_best["E_main"].mean()) if len(ex_best) else None,
        "hist_2010_2020_mean_E_main": float(hist["E_main"].mean()) if len(hist) else None,
        "dev_2021_2026_mean_E_main": float(dev["E_main"].mean()) if len(dev) else None,
        "by_regime": regime_rows,
        "by_regime_grid": regime_grid,
        "regime_diff_above_minus_below": diff_ab,
        "regime_diff_ci": [diff_lo, diff_hi],
        "stratification": strat,
        "week_stats": week_stats,
        "risk": risk,
    }


# ---------------------------------------------------------------------------
# Variant runners
# ---------------------------------------------------------------------------


def _breadth_arrays(ctx: Context, elig: np.ndarray, oversold: np.ndarray, reversal: np.ndarray, h2: np.ndarray) -> dict[str, np.ndarray]:
    nw = ctx.n_weeks
    wk = ctx.wp_week
    n_elig = np.bincount(wk, weights=elig.astype(float), minlength=nw)
    n_os = np.bincount(wk, weights=oversold.astype(float), minlength=nw)
    n_rev = np.bincount(wk, weights=reversal.astype(float), minlength=nw)
    n_h2 = np.bincount(wk, weights=h2.astype(float), minlength=nw)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "n_eligible": n_elig,
            "n_oversold": n_os,
            "n_reversal": n_rev,
            "n_h2": n_h2,
            "oversold_ratio": np.where(n_elig > 0, n_os / n_elig, np.nan),
            "reversal_ratio": np.where(n_os > 0, n_rev / n_os, np.nan),
            "candidate_ratio": np.where(n_elig > 0, n_h2 / n_elig, np.nan),
        }


def _trigger_from_arrays(
    variant: str,
    ba: dict[str, np.ndarray],
    p: EvalParams,
    h3_count: int | None = None,
    h3_ratio: float | None = None,
    oversold_ratio: float | None = None,
    reversal_ratio: float | None = None,
) -> np.ndarray:
    cnt = p.h3_count if h3_count is None else h3_count
    rat = p.h3_ratio if h3_ratio is None else h3_ratio
    osr = p.h3_oversold_ratio if oversold_ratio is None else oversold_ratio
    rvr = p.h3_reversal_ratio if reversal_ratio is None else reversal_ratio
    if variant in ("H3-A", "H3-L"):
        return ba["n_h2"] >= cnt
    if variant == "H3-R":
        return ba["candidate_ratio"] >= rat
    if variant in ("H3-M", "H3-M-L"):
        return ba["oversold_ratio"] >= osr
    if variant in ("H3-MR", "H3-MR-L"):
        return (ba["oversold_ratio"] >= osr) & (ba["reversal_ratio"] >= rvr)
    raise ValueError(variant)


def run_h3_config(
    ctx: Context,
    variant: str,
    h: int,
    p: EvalParams,
    rsi_thr: float | None = None,
    cap_thr: float | None = None,
    h3_count: int | None = None,
    h3_ratio: float | None = None,
    oversold_ratio: float | None = None,
    reversal_ratio: float | None = None,
    top_n: int | None = None,
    liquidity: str | None = None,
    fast: bool = False,
    light: bool = False,
    n_boot: int | None = None,
) -> dict[str, Any]:
    elig, oversold, reversal, h2 = breadth_masks(ctx, rsi_thr, cap_thr)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig = _trigger_from_arrays(variant, ba, p, h3_count, h3_ratio, oversold_ratio, reversal_ratio)
    if liquidity is None:
        liquidity = "exclude_bottom_20pct_adv20" if variant in ("H3-L", "H3-M-L", "H3-MR-L") else "none"
    signals, skip, n_trigger = select_h3_signals(ctx, h2, trig, variant, h, p, top_n=top_n, liquidity=liquidity)
    events, exec_skip = execute_signals(ctx, signals, h, fast=fast, need_size=not light)
    skip_all = skip + exec_skip
    cfg = {
        "variant": variant,
        "h": h,
        "rsi_thr": p.rsi_w_threshold if rsi_thr is None else rsi_thr,
        "cap_thr": p.cap_threshold if cap_thr is None else cap_thr,
        "h3_count": p.h3_count if h3_count is None else h3_count,
        "h3_ratio": p.h3_ratio if h3_ratio is None else h3_ratio,
        "oversold_ratio": p.h3_oversold_ratio if oversold_ratio is None else oversold_ratio,
        "reversal_ratio": p.h3_reversal_ratio if reversal_ratio is None else reversal_ratio,
        "top_n": p.top_n if top_n is None else top_n,
        "liquidity": liquidity,
    }
    if light:
        nets = np.array([e["net"] for e in events], dtype=float)
        em = np.array([e["E_main"] for e in events], dtype=float)
        summary = {
            "variant": variant,
            "h": h,
            "n_trigger_weeks": int(n_trigger),
            "n_signals": int(len(signals)),
            "n_events": int(len(events)),
            "n_clusters": int(len({e["week_id"] for e in events})),
            "mean_net": float(nets.mean()) if len(nets) else None,
            "mean_E_main": float(em.mean()) if len(em) else None,
            "win_H": float((nets > 0).mean()) if len(nets) else None,
            "win_excess": float((em > 0).mean()) if len(em) else None,
            "skip_reasons": {str(k): int(v) for k, v in skip_all.items()},
        }
    else:
        summary = summarize_events(
            ctx, events, variant, h, p, n_trigger_weeks=int(n_trigger), n_signals=len(signals), skip=skip_all, n_boot=n_boot
        )
    return {
        "config": cfg,
        "summary": summary,
        "signals": signals,
        "events": events,
        "skip": skip_all,
        "selection_skip": skip,
        "exec_skip": exec_skip,
        "breadth_arrays": ba,
    }


def run_full_variant(
    ctx: Context,
    variant: str,
    h: int,
    p: EvalParams,
    rsi_thr: float | None = None,
    cap_thr: float | None = None,
    fast: bool = False,
    light: bool = False,
    n_boot: int | None = None,
) -> dict[str, Any]:
    signals, skip, n_raw = generate_full_signals(ctx, variant, h, p, rsi_thr=rsi_thr, cap_thr=cap_thr)
    events, exec_skip = execute_signals(ctx, signals, h, fast=fast, need_size=not light)
    skip_all = skip + exec_skip
    n_trigger = len({s["week_idx"] for s in signals})
    if light:
        nets = np.array([e["net"] for e in events], dtype=float)
        em = np.array([e["E_main"] for e in events], dtype=float)
        summary = {
            "variant": variant,
            "h": h,
            "n_trigger_weeks": int(n_trigger),
            "n_signals": int(len(signals)),
            "n_raw_signals": int(n_raw),
            "n_events": int(len(events)),
            "n_clusters": int(len({e["week_id"] for e in events})),
            "mean_net": float(nets.mean()) if len(nets) else None,
            "mean_E_main": float(em.mean()) if len(em) else None,
            "win_H": float((nets > 0).mean()) if len(nets) else None,
            "win_excess": float((em > 0).mean()) if len(em) else None,
            "skip_reasons": {str(k): int(v) for k, v in skip_all.items()},
        }
    else:
        summary = summarize_events(
            ctx, events, variant, h, p, n_trigger_weeks=int(n_trigger), n_signals=len(signals), skip=skip_all, n_boot=n_boot
        )
        summary["n_raw_signals"] = int(n_raw)
    return {
        "summary": summary,
        "signals": signals,
        "events": events,
        "skip": skip_all,
    }


# ---------------------------------------------------------------------------
# Random controls (C1-A / C1-L / C2)
# ---------------------------------------------------------------------------


def build_control_pools(ctx: Context, trigger_mask_arr: np.ndarray, p: EvalParams) -> tuple[np.ndarray, dict[str, dict[int, np.ndarray]]]:
    elig, oversold, reversal, h2 = breadth_masks(ctx)
    trig_weeks = np.flatnonzero(trigger_mask_arr)
    pools: dict[str, dict[int, np.ndarray]] = {"C1-A": {}, "C1-L": {}, "C2": {}}
    for t in trig_weeks:
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand_a = idx[h2[idx]]
        cand_l, _ = _liquidity_filter(ctx, cand_a, "exclude_bottom_20pct_adv20", p)
        pools["C1-A"][int(t)] = cand_a
        pools["C1-L"][int(t)] = cand_l
        pools["C2"][int(t)] = idx[elig[idx]]
    return trig_weeks, pools


def run_random_control(
    ctx: Context,
    control: str,
    h: int,
    p: EvalParams,
    trig_weeks: np.ndarray,
    pools: dict[int, np.ndarray],
    n_draws: int | None = None,
    store_details: bool = True,
) -> dict[str, Any]:
    n_draws = p.n_random if n_draws is None else n_draws
    fnet = ctx.get_fwd_net(h)
    bm = ctx.get_b_main(h)
    cid = {"C1-A": 1, "C1-L": 2, "C2": 3}.get(control, 9)
    draw_means = np.full(n_draws, np.nan, dtype=float)
    draw_trades = np.zeros(n_draws, dtype=int)
    draw_win = np.full(n_draws, np.nan, dtype=float)
    detail_rows: list[tuple] = []
    skip_totals = Counter()
    for draw in range(n_draws):
        rng = np.random.default_rng([p.seed, cid, draw])
        last_sig: dict[str, int] = {}
        e_list: list[float] = []
        skips = Counter()
        for t in trig_weeks:
            t = int(t)
            pool = pools.get(t)
            if pool is None or len(pool) == 0:
                skips["NO_CANDIDATE"] += 1
                continue
            n = len(pool)
            k = min(p.top_n, n)
            chosen = rng.choice(n, size=k, replace=False)
            for pos in chosen:
                row = int(pool[int(pos)])
                code = str(ctx.wp_code[row])
                cal = int(ctx.wp_cal[row])
                if code in last_sig and cal <= last_sig[code] + h:
                    skips["HOLDING_WINDOW"] += 1
                    if store_details:
                        detail_rows.append((control, draw, t, code, "HOLDING_WINDOW", np.nan, np.nan))
                    continue
                last_sig[code] = cal
                net = float(fnet[row])
                if not np.isfinite(net):
                    skips["NOT_EXECUTED"] += 1
                    if store_details:
                        detail_rows.append((control, draw, t, code, "NOT_EXECUTED", np.nan, np.nan))
                    continue
                e = net - float(bm[t]) if np.isfinite(bm[t]) else np.nan
                e_list.append(e)
                if store_details:
                    detail_rows.append((control, draw, t, code, "EXECUTED", net, e))
        if e_list:
            arr = np.asarray(e_list, dtype=float)
            draw_means[draw] = float(np.nanmean(arr))
            draw_trades[draw] = int(len(arr))
            draw_win[draw] = float(np.nanmean(arr > 0))
        skip_totals.update(skips)
    valid = draw_means[np.isfinite(draw_means)]
    summary = {
        "control": control,
        "n_draws": int(n_draws),
        "n_trigger_weeks": int(len(trig_weeks)),
        "seed": p.seed,
        "code_version": CODE_VERSION,
        "n_valid_draws": int(len(valid)),
        "mean_E_main_mean": float(valid.mean()) if len(valid) else None,
        "mean_E_main_std": float(valid.std(ddof=1)) if len(valid) > 1 else None,
        "p05": float(np.percentile(valid, 5)) if len(valid) else None,
        "p25": float(np.percentile(valid, 25)) if len(valid) else None,
        "p50": float(np.percentile(valid, 50)) if len(valid) else None,
        "p75": float(np.percentile(valid, 75)) if len(valid) else None,
        "p95": float(np.percentile(valid, 95)) if len(valid) else None,
        "min": float(valid.min()) if len(valid) else None,
        "max": float(valid.max()) if len(valid) else None,
        "draw_trades_mean": float(draw_trades.mean()),
        "draw_trades_min": int(draw_trades.min()),
        "draw_trades_max": int(draw_trades.max()),
        "skip_totals": {str(k): int(v) for k, v in skip_totals.items()},
    }
    details = None
    if store_details and detail_rows:
        details = pd.DataFrame(detail_rows, columns=["control", "draw", "week_idx", "code", "status", "net", "E_main"])
    return {"summary": summary, "draw_means": draw_means, "draw_trades": draw_trades, "details": details}


def compare_to_control(h3_mean: float, draw_means: np.ndarray) -> dict[str, Any]:
    d = np.asarray(draw_means, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or not np.isfinite(h3_mean):
        return {"h3_mean": h3_mean, "n_draws": int(len(d)), "percentile_rank": None, "above_p95": None, "above_p50": None}
    p50 = float(np.percentile(d, 50))
    p95 = float(np.percentile(d, 95))
    return {
        "h3_mean": float(h3_mean),
        "n_draws": int(len(d)),
        "p50": p50,
        "p95": p95,
        "percentile_rank": float(np.mean(d < h3_mean)),
        "above_p95": bool(h3_mean > p95),
        "above_p50": bool(h3_mean > p50),
    }


# ---------------------------------------------------------------------------
# Portfolio simulation (C=200k, P=10k, max positions 20, PIT cash rate)
# ---------------------------------------------------------------------------


def simulate_portfolio(
    ctx: Context,
    signals: list[dict],
    h: int,
    p: EvalParams,
    selection_skip: Counter | None = None,
    variant: str = "H3-A",
    keep_nav: bool = True,
) -> dict[str, Any]:
    n_cal = len(ctx.cal_dates)
    skip = Counter(selection_skip or {})
    # resolve trade details and group by entry day
    by_entry: dict[int, list[tuple[dict, dict]]] = {}
    for s in signals:
        res = ctx.trade(s["code"], s["cal_idx"], h)
        entry_cal = int(s["cal_idx"]) + 1
        by_entry.setdefault(entry_cal, []).append((s, res))
    for d in by_entry:
        by_entry[d].sort(key=lambda x: (x[0]["float_mcap"], x[0]["code"]))

    cash = float(p.initial_cash)
    positions: dict[str, dict] = {}
    realized_pnl = 0.0
    cum_interest = 0.0
    trades: list[dict] = []
    nav_arr = np.zeros(n_cal, dtype=float)
    cash_arr = np.zeros(n_cal, dtype=float)
    inv_arr = np.zeros(n_cal, dtype=float)
    npos_arr = np.zeros(n_cal, dtype=int)
    exp_arr = np.zeros(n_cal, dtype=float)
    pnl_arr = np.zeros(n_cal, dtype=float)
    int_arr = np.zeros(n_cal, dtype=float)
    max_positions = int(p.max_positions)
    max_concurrent = 0

    for d in range(n_cal):
        # entries at open
        for s, res in by_entry.get(d, []):
            status = res.get("status", "UNKNOWN")
            if status != "EXECUTED":
                skip[status] += 1
                continue
            code = s["code"]
            if code in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if len(positions) >= max_positions:
                skip["MAX_POSITIONS"] += 1
                continue
            need = float(res["notional"]) + float(res["buy_fee"])
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            positions[code] = {
                "code": code,
                "shares": int(res["shares"]),
                "entry_amount": float(res["notional"]),
                "entry_adj": float(res["entry_open_adj"]),
                "entry_cal": int(res["entry_cal"]),
                "exit_cal": int(res["exit_cal"]),
                "exit_raw": float(res["exit_close_raw"]),
                "sell_fee": float(res["sell_fee"]),
                "buy_fee": float(res["buy_fee"]),
                "pnl": float(res["pnl"]),
                "last_adj": float(res["entry_open_adj"]),
                "holding_days": int(res["holding_days"]),
                "exit_reason": res["exit_reason"],
                "signal_date": res["signal_date"],
                "entry_date": res["entry_date"],
                "exit_date": res["exit_date"],
                "mae": res["mae"],
                "exit_deferred_days": res["exit_deferred_days"],
                "limit_down_defer_days": res["limit_down_defer_days"],
                "st_during_hold": res["st_during_hold"],
                "delist_period_during_hold": res.get("delist_period_during_hold", False),
                "delisted": res["delisted"],
            }
            max_concurrent = max(max_concurrent, len(positions))
        # exits at close
        for code in list(positions.keys()):
            pos = positions[code]
            if d == pos["exit_cal"]:
                proceeds = pos["shares"] * pos["exit_raw"]
                cash += proceeds - pos["sell_fee"]
                realized_pnl += pos["pnl"]
                trades.append(
                    {
                        "code": code,
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": pos["exit_date"],
                        "entry_amount": pos["entry_amount"],
                        "buy_fee": pos["buy_fee"],
                        "sell_fee": pos["sell_fee"],
                        "pnl": pos["pnl"],
                        "holding_days": pos["holding_days"],
                        "exit_reason": pos["exit_reason"],
                        "exit_deferred_days": pos["exit_deferred_days"],
                        "limit_down_defer_days": pos["limit_down_defer_days"],
                        "mae": pos["mae"],
                        "st_during_hold": pos["st_during_hold"],
                        "delist_period_during_hold": pos.get("delist_period_during_hold", False),
                        "delisted": pos["delisted"],
                    }
                )
                del positions[code]
        # mark remaining positions
        for code, pos in positions.items():
            arr = ctx.by_code.get(code)
            if arr is not None:
                c = arr["cal_idx"]
                k = int(np.searchsorted(c, d))
                if k < len(c) and int(c[k]) == d:
                    pos["last_adj"] = float(arr["adj_close"][k])
        invested = sum(pos["entry_amount"] * pos["last_adj"] / pos["entry_adj"] for pos in positions.values())
        rate = float(ctx.cash_rate_daily[d])
        interest = cash * rate
        cash += interest
        cum_interest += interest
        nav = cash + invested
        nav_arr[d] = nav
        cash_arr[d] = cash
        inv_arr[d] = invested
        npos_arr[d] = len(positions)
        exp_arr[d] = invested / nav if nav > 0 else 0.0
        pnl_arr[d] = nav - p.initial_cash - cum_interest
        int_arr[d] = cum_interest

    n_days = n_cal - 1
    navs = nav_arr
    daily_ret = np.diff(navs) / navs[:-1]
    cagr_nav = float(cagr(navs[0], navs[-1], n_days, TRADING_DAYS))
    cash_daily = ctx.cash_rate_daily[1:]
    cagr_cash_v = float(cagr_cash(cash_daily, TRADING_DAYS))
    mdd_nav = float(max_drawdown(navs))
    util = inv_arr / p.initial_cash
    u = float(util.mean())
    u_peak = float(util.max())
    c_strategy = max_concurrent * p.budget if max_concurrent > 0 else p.budget
    strategy_equity = c_strategy + pnl_arr
    mdd_strategy = float(max_drawdown(strategy_equity))
    total_pnl = float(sum(t["pnl"] for t in trades))
    capital_days = float(sum(t["entry_amount"] * t["holding_days"] for t in trades))
    roic_ann = float(total_pnl / capital_days * TRADING_DAYS) if capital_days > 0 else float("nan")
    calmar_v = float(calmar(cagr_nav, mdd_nav))
    sharpe_v = float(sharpe(daily_ret, cagr_cash_v, TRADING_DAYS))
    cagr_excess = cagr_nav - cagr_cash_v

    # yearly returns
    years = pd.to_datetime(ctx.cal_dates).year.to_numpy()
    yearly: dict[int, float] = {}
    prev = float(p.initial_cash)
    for yr in sorted(set(years)):
        idx = np.flatnonzero(years == yr)
        end_nav = float(navs[idx[-1]])
        yearly[int(yr)] = end_nav / prev - 1.0
        prev = end_nav
    positive_years = int(sum(1 for r in yearly.values() if r > 0))
    best_year = max(yearly, key=yearly.get) if yearly else None
    worst_year = min(yearly, key=yearly.get) if yearly else None

    def chain_cagr(skip_year: int | None = None) -> float:
        rs = [r for y, r in yearly.items() if y != skip_year]
        if not rs:
            return float("nan")
        prod = float(np.prod([1.0 + r for r in rs]))
        return prod ** (1.0 / len(rs)) - 1.0

    # benchmark
    bm_daily = ctx.get_b_main_daily(h)
    b_main_cagr = bm_daily["cagr"]
    b_cash_matched = u * b_main_cagr + (1.0 - u) * cagr_cash_v
    cagr_excess_bcm = cagr_nav - b_cash_matched

    # required edge table
    n_years = max(1.0, n_days / TRADING_DAYS)
    n_per_year = len(trades) / n_years
    required = []
    for pos_size in (10_000.0, 20_000.0, 30_000.0, 50_000.0):
        for r_cash in (cagr_cash_v, 0.015):
            u_th = n_per_year * pos_size * h / (TRADING_DAYS * p.initial_cash)
            e_req = (0.05 - (1.0 - u_th) * r_cash) / (u_th * TRADING_DAYS / h) if u_th > 0 else float("nan")
            required.append(
                {
                    "P": pos_size,
                    "r_cash": r_cash,
                    "events_per_year": n_per_year,
                    "u_theoretical": u_th,
                    "required_edge": e_req,
                }
            )

    # yearly trade counts
    trade_years = Counter(pd.to_datetime([t["signal_date"] for t in trades]).year.tolist()) if trades else Counter()
    out = {
        "variant": variant,
        "h": h,
        "params": {
            "initial_cash": p.initial_cash,
            "budget": p.budget,
            "max_positions": max_positions,
            "n_cal_days": n_cal,
        },
        "n_signals": len(signals),
        "n_trades": len(trades),
        "n_days": n_days,
        "final_nav": float(navs[-1]),
        "total_return": float(navs[-1] / navs[0] - 1.0),
        "cagr_nav": cagr_nav,
        "cagr_cash": cagr_cash_v,
        "cagr_excess": cagr_excess,
        "b_main_cagr": float(b_main_cagr),
        "b_cash_matched_cagr": float(b_cash_matched),
        "cagr_excess_bcm": float(cagr_excess_bcm),
        "mdd_nav": mdd_nav,
        "mdd_strategy": mdd_strategy,
        "c_strategy": float(c_strategy),
        "calmar": calmar_v,
        "sharpe": sharpe_v,
        "u": u,
        "u_peak": u_peak,
        "max_concurrent": int(max_concurrent),
        "roic_ann": roic_ann,
        "total_pnl": total_pnl,
        "total_interest": float(cum_interest),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
        "yearly_returns": {str(k): float(v) for k, v in yearly.items()},
        "positive_years": positive_years,
        "n_years": len(yearly),
        "best_year": int(best_year) if best_year is not None else None,
        "worst_year": int(worst_year) if worst_year is not None else None,
        "ex_2024_cagr": chain_cagr(2024),
        "ex_best_year_cagr": chain_cagr(best_year),
        "yearly_trades": {str(k): int(v) for k, v in sorted(trade_years.items())},
        "required_edge": required,
        "capital_idle": bool(u < 0.25),
        "risk": {
            "cvar5": float(cvar([t["pnl"] / t["entry_amount"] for t in trades], 0.05)) if trades else None,
            "max_loss": float(min(t["pnl"] / t["entry_amount"] for t in trades)) if trades else None,
            "exit_reason_counts": dict(Counter(t["exit_reason"] for t in trades)),
            "st_during_hold_rate": float(np.mean([t["st_during_hold"] for t in trades])) if trades else None,
            "delist_period_during_hold_rate": float(np.mean([t.get("delist_period_during_hold", False) for t in trades])) if trades else None,
            "delisted_rate": float(np.mean([t["delisted"] for t in trades])) if trades else None,
            "exit_deferred_rate": float(np.mean([t["exit_deferred_days"] > 0 for t in trades])) if trades else None,
            "limit_down_defer_rate": float(np.mean([t["limit_down_defer_days"] > 0 for t in trades])) if trades else None,
            "max_exit_deferred_days": int(max((t["exit_deferred_days"] for t in trades), default=0)),
            "mae_median": float(np.nanmedian([t["mae"] for t in trades])) if trades else None,
            "mae_worst": float(np.nanmin([t["mae"] for t in trades])) if trades else None,
        },
        "trades": trades,
    }
    if keep_nav:
        out["nav"] = pd.DataFrame(
            {
                "date": pd.to_datetime(ctx.cal_dates).strftime("%Y-%m-%d"),
                "nav_adj": nav_arr,
                "cash": cash_arr,
                "invested": inv_arr,
                "n_positions": npos_arr,
                "exposure": exp_arr,
                "trading_pnl": pnl_arr,
                "cash_interest_cum": int_arr,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Grid / sensitivity
# ---------------------------------------------------------------------------


def run_neighborhood(ctx: Context, p: EvalParams, h: int | None = None, verbose: bool = True) -> dict[str, Any]:
    h = p.h_main if h is None else h
    rows = []
    t0 = time.time()
    for wrsi in (25.0, 30.0, 35.0):
        for cap in (2e9, 3e9, 5e9):
            for cnt in (15, 20, 30):
                for topn in (3, 5):
                    for liq in ("none", "exclude_bottom_20pct_adv20"):
                        variant = "H3-A" if liq == "none" else "H3-L"
                        r = run_h3_config(
                            ctx,
                            variant,
                            h,
                            p,
                            rsi_thr=wrsi,
                            cap_thr=cap,
                            h3_count=cnt,
                            top_n=topn,
                            liquidity=liq,
                            fast=True,
                            light=True,
                        )
                        s = r["summary"]
                        rows.append(
                            {
                                "variant": variant,
                                "h": h,
                                "rsi_thr": wrsi,
                                "cap_thr": cap,
                                "h3_count": cnt,
                                "top_n": topn,
                                "liquidity": liq,
                                "n_trigger_weeks": s["n_trigger_weeks"],
                                "n_events": s["n_events"],
                                "mean_E_main": s["mean_E_main"],
                                "win_excess": s["win_excess"],
                                "positive": bool(s["mean_E_main"] is not None and s["mean_E_main"] > 0),
                            }
                        )
        if verbose:
            print(f"  neighborhood wrsi={wrsi} done ({time.time() - t0:.1f}s)", flush=True)
    n = len(rows)
    n_pos = sum(1 for r in rows if r["positive"])
    with_events = [r for r in rows if r["n_events"] > 0]
    n_pos_ev = sum(1 for r in with_events if r["positive"])
    return {
        "h": h,
        "n_configs": n,
        "n_positive": n_pos,
        "positive_ratio": n_pos / n if n else None,
        "n_with_events": len(with_events),
        "n_positive_with_events": n_pos_ev,
        "positive_ratio_with_events": n_pos_ev / len(with_events) if with_events else None,
        "rows": rows,
    }


def run_sensitivity(ctx: Context, p: EvalParams) -> list[dict[str, Any]]:
    h = p.h_main
    rows: list[dict[str, Any]] = []

    def add_h3(label: str, variant: str, **kw):
        r = run_h3_config(ctx, variant, h, p, fast=True, light=True, **kw)
        s = r["summary"]
        rows.append({"group": label, "variant": variant, **{k: v for k, v in kw.items()}, "n_events": s["n_events"], "n_trigger_weeks": s["n_trigger_weeks"], "mean_E_main": s["mean_E_main"], "win_excess": s["win_excess"], "mean_net": s["mean_net"]})

    for thr in (20.0, 25.0, 30.0, 35.0):
        add_h3("rsi_thr", "H3-A", rsi_thr=thr)
    for cap in (1.5e9, 2e9, 3e9, 5e9):
        add_h3("cap_thr", "H3-A", cap_thr=cap)
    for cnt in (10, 15, 20, 30):
        add_h3("h3_count", "H3-A", h3_count=cnt)
    for rat in (0.005, 0.0075, 0.01, 0.015):
        add_h3("h3_ratio", "H3-R", h3_ratio=rat)
    for osr in (0.05, 0.10, 0.15, 0.20):
        add_h3("oversold_ratio", "H3-M", oversold_ratio=osr)
    for rvr in (0.30, 0.40, 0.50, 0.60):
        add_h3("reversal_ratio", "H3-MR", oversold_ratio=0.10, reversal_ratio=rvr)
    for topn in (3, 5, 10):
        add_h3("top_n", "H3-A", top_n=topn)
    for liq in ("none", "exclude_bottom_20pct_adv20", "min_adv20_20m", "min_adv20_50m"):
        add_h3("liquidity", "H3-A", liquidity=liq)
    for hh in (20, 45, 60, 90, 120):
        r = run_h3_config(ctx, "H3-A", hh, p, fast=(hh not in (45, 60)), light=True)
        s = r["summary"]
        rows.append({"group": "H", "variant": "H3-A", "h": hh, "n_events": s["n_events"], "n_trigger_weeks": s["n_trigger_weeks"], "mean_E_main": s["mean_E_main"], "win_excess": s["win_excess"], "mean_net": s["mean_net"]})
    for var in ("H1", "H2", "H2-R1", "H2-R2"):
        r = run_full_variant(ctx, var, h, p, fast=True, light=True)
        s = r["summary"]
        rows.append({"group": "confirm", "variant": var, "n_events": s["n_events"], "n_trigger_weeks": s["n_trigger_weeks"], "mean_E_main": s["mean_E_main"], "win_excess": s["win_excess"], "mean_net": s["mean_net"]})
    return rows


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------


def data_quality_report(ctx: Context, panel: pd.DataFrame | None = None, manifest_path: str | Path = "data/stocks/manifest.json") -> dict[str, Any]:
    s = ctx.dq_stats
    n_rows = s["n_rows"]
    n_codes = s["n_codes"]
    dmin = pd.Timestamp(s["date_start"])
    dmax = pd.Timestamp(s["date_end"])
    delisted_with_data = int(sum(1 for c in ctx.by_code.keys() if ctx.out_dates.get(str(c)) is not None))
    manifest = {}
    if Path(manifest_path).exists():
        try:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    codes_requested = manifest.get("codes_requested")
    g0_checks = {
        "codes_with_data_ge_3000": n_codes >= 3000,
        "flags_ok_ratio_ge_0_99": (s["flags_ok_ratio"] is not None and s["flags_ok_ratio"] >= 0.99),
        "no_duplicate_code_date": s["duplicate_code_date"] == 0,
        "start_2010": dmin <= pd.Timestamp("2010-01-15"),
        "end_2026": dmax >= pd.Timestamp("2026-12-01"),
        "delisted_included": delisted_with_data > 0,
    }
    dp_rows = int(s.get("delist_period_rows", 0) or 0)
    dp_codes = int(s.get("delist_period_codes", 0) or 0)
    dp_row_ratio = float(dp_rows / n_rows) if n_rows else 0.0
    caveats = (
        [
            f"special-treatment overlay applied: delist_period rows={dp_rows} ({dp_codes} codes) from special_treatment_v1; excluded from eligibility and entry",
            "SZ name-derived ST flag vs baostock isST: 0 mismatches on 5.2M matched rows; SH ST/*ST still relies on baostock isST (SH historical name-change table not available at row level); SH delisting-period start verified by CNINFO announcements + 15/30 trading-day count",
            "230 delisted codes use baostock turn-derived float shares (verified vs Sina shares on active codes, median ratio 1.0)",
        ]
        if dp_rows > 0
        else [
            "historical name series (ST/*ST/退 cross-check per SPEC v1.1 §3.2.4) is not available; baostock isST is the only ST flag",
            "delisting-period (退市整理期) stocks whose name no longer carries ST are not flagged by baostock isST and can pass eligibility",
            "230 delisted codes use baostock turn-derived float shares (verified vs Sina shares on active codes, median ratio 1.0)",
        ]
    )
    notes = (
        [
            "amount proxied by volume*(high+low+close)/3; only used for ADV20 ranking (H3-L)",
            "preclose/pct_chg derived from raw close; ex-div days excluded from limit flags",
            "is_st from baostock daily isST; missing flags rows fail-closed (excluded from eligible pool)",
            "delist_period from special_treatment_v1 overlay; excluded from eligibility and rejected at entry as DELIST_PERIOD_ENTRY",
            "adj prices from Sina qfq factor; corporate-action cash ledger not built -> CA_coverage=0, NAV_account not published",
        ]
        if dp_rows > 0
        else [
            "amount proxied by volume*(high+low+close)/3; only used for ADV20 ranking (H3-L)",
            "preclose/pct_chg derived from raw close; ex-div days excluded from limit flags",
            "is_st from baostock daily isST; missing flags rows fail-closed (excluded from eligible pool)",
            "adj prices from Sina qfq factor; corporate-action cash ledger not built -> CA_coverage=0, NAV_account not published",
            "historical name cross-check (ST/*ST/退) not available -> delisting-period stocks may remain eligible; see risk_special_review",
        ]
    )
    return {
        "n_rows": n_rows,
        "n_codes": n_codes,
        "date_start": s["date_start"],
        "date_end": s["date_end"],
        "n_cal_days": len(ctx.cal_dates),
        "n_weeks": ctx.n_weeks,
        "per_year_rows": s["per_year_rows"],
        "flags_ok_ratio": s["flags_ok_ratio"],
        "flags_missing_rows": s["flags_missing_rows"],
        "is_st_rows": s["is_st_rows"],
        "is_st_row_ratio": s["is_st_row_ratio"],
        "delist_period_row_ratio": dp_row_ratio,
        "delist_period_rows": dp_rows,
        "delist_period_codes": dp_codes,
        "ex_div_rows": s["ex_div_rows"],
        "limit_flag_counts": s["limit_flag_counts"],
        "missing_counts": s["missing_counts"],
        "duplicate_code_date": s["duplicate_code_date"],
        "delisted_codes_with_data": delisted_with_data,
        "stale_codes_last_bar_before_end_30d": s["stale_codes_last_bar_before_end_30d"],
        "eligibility_funnel": ctx.eligibility_funnel,
        "manifest": manifest,
        "codes_requested": codes_requested,
        "g0_checks": g0_checks,
        "g0_pass": bool(all(g0_checks.values())),
        "g0_caveats": caveats,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Gates (SPEC-v1.4 §6.4)
# ---------------------------------------------------------------------------


def _g(status: str, value: Any = None, threshold: Any = None, note: str = "") -> dict[str, Any]:
    return {"status": status, "value": value, "threshold": threshold, "note": note}


def evaluate_variant_gates(
    variant: str,
    summaries: dict[str, dict[int, dict]],
    portfolios: dict[tuple[str, int], dict],
    controls_cmp: dict[str, dict],
    grid: dict[str, Any] | None,
    dq: dict[str, Any],
    p: EvalParams,
    n_years_total: int,
) -> dict[str, Any]:
    s60 = summaries.get(variant, {}).get(p.h_main)
    s45 = summaries.get(variant, {}).get(p.h_confirm)
    if not s60:
        return {"variant": variant, "gates": {}, "conclusion": "Inconclusive", "note": "no H=60 result"}
    gates: dict[str, dict] = {}
    gates["G0"] = _g(
        "PASS" if dq.get("g0_pass") else "FAIL",
        dq.get("g0_checks"),
        "full-market panel + PIT flags + delisted + no duplicates",
        "data gate",
    )
    tier = s60.get("tier", "Tier C")
    gates["G-P"] = _g(
        "PASS" if tier in ("Tier A", "Tier B") else "N/A",
        {"tier": tier, "n_clusters": s60.get("n_clusters"), "mde": s60.get("mde")},
        "Tier A: n_clusters>=30 & MDE<=15%; Tier B: n_clusters>=10 & MDE<=25%",
        "Tier C = descriptive only",
    )
    is_h3 = variant.startswith("H3")
    mean60 = s60.get("mean_E_main")
    ci60 = s60.get("mean_E_main_ci") or [None, None]
    mean45 = s45.get("mean_E_main") if s45 else None
    # G1
    if tier == "Tier C":
        gates["G1"] = _g("N/A", None, "Tier A/B only", "Tier C: no confirmatory test")
    else:
        same_sign = bool(mean60 is not None and mean45 is not None and mean60 > 0 and mean45 > 0)
        pf = s60.get("profit_factor")
        payoff = s60.get("payoff_ratio")
        e_size = s60.get("mean_E_size")
        pf_ok = pf is not None and (not np.isfinite(pf) or pf >= 1.3)
        payoff_ok = payoff is not None and (not np.isfinite(payoff) or payoff >= 1.0)
        esize_ok = e_size is not None and np.isfinite(e_size) and e_size > 0
        if tier == "Tier A":
            ok = same_sign and ci60[0] is not None and ci60[0] > 0 and pf_ok and payoff_ok and esize_ok
            note = "Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign"
        else:
            ok = same_sign and mean60 is not None and mean60 > 0
            note = "Tier B: point estimate>0 at H=60 and H=45 (CI reported, not confirmatory)"
        gates["G1"] = _g(
            "PASS" if ok else "FAIL",
            {"mean_E_main_60": mean60, "ci60": ci60, "mean_E_main_45": mean45, "profit_factor": pf, "payoff": payoff, "E_size": e_size},
            "see note",
            note,
        )
    # G2
    if tier == "Tier C":
        gates["G2"] = _g("N/A", None, "Tier A/B only", "Tier C")
    else:
        win_ex60 = s60.get("win_excess")
        win_ex45 = s45.get("win_excess") if s45 else None
        ci_we = (s60.get("win_excess_ci") or [None, None])[0]
        ci_ok = (ci_we is not None and ci_we > 0.50) if tier == "Tier A" else True
        if is_h3:
            win_h60 = s60.get("win_H")
            win_h45 = s45.get("win_H") if s45 else None
            week_ex = (s60.get("week_stats") or {}).get("week_excess_mean")
            ok = (
                win_h60 is not None
                and win_h60 >= 0.70
                and win_h45 is not None
                and win_h45 >= 0.70
                and win_ex60 is not None
                and win_ex60 >= 0.55
                and win_ex45 is not None
                and win_ex45 >= 0.55
                and week_ex is not None
                and week_ex > 0
                and ci_ok
            )
            note = "H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%"
            val = {"win_H_60": win_h60, "win_H_45": win_h45, "win_excess_60": win_ex60, "win_excess_45": win_ex45, "week_excess_mean": week_ex, "win_excess_ci60": s60.get("win_excess_ci")}
        else:
            ok = (
                win_ex60 is not None
                and win_ex60 >= 0.55
                and win_ex45 is not None
                and win_ex45 >= 0.55
                and ci_ok
            )
            note = "H2/H1 signal study: win_excess>=55% (H60/H45); 70% absolute win threshold not applied (v1.4 footnote)"
            val = {"win_H_60": s60.get("win_H"), "win_excess_60": win_ex60, "win_excess_45": win_ex45, "win_excess_ci60": s60.get("win_excess_ci")}
        gates["G2"] = _g("PASS" if ok else "FAIL", val, "see note", note)
    # G3
    ex24 = s60.get("ex_2024_mean_E_main")
    hist = s60.get("hist_2010_2020_mean_E_main")
    pos_ratio = s60.get("positive_year_ratio")
    single = s60.get("single_year_contribution")
    ok3 = (
        ex24 is not None
        and ex24 > 0
        and hist is not None
        and hist > 0
        and pos_ratio is not None
        and pos_ratio >= 0.60
        and single is not None
        and single <= 0.70
    )
    gates["G3"] = _g(
        "PASS" if ok3 else "FAIL",
        {"ex_2024": ex24, "hist_2010_2020": hist, "positive_year_ratio": pos_ratio, "single_year_contribution": single},
        "ex-2024>0; 2010-2020>0; positive active years>=60%; single-year contribution<=70%",
        "0-signal years excluded from denominator",
    )
    # G4
    if is_h3 and tier in ("Tier A", "Tier B") and grid is not None:
        ratio = grid.get("positive_ratio")
        gates["G4"] = _g(
            "PASS" if ratio is not None and ratio >= 0.70 else "FAIL",
            {"positive_ratio": ratio, "n_configs": grid.get("n_configs"), "n_positive": grid.get("n_positive")},
            ">=70% of 108 baseline-neighborhood configs mean(E_main)>0",
            "neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct",
        )
    else:
        gates["G4"] = _g("N/A", None, "H3 Tier A/B only", "not applicable / Tier C")
    # G5
    gates["G5"] = _g(
        "PASS",
        {"hist_2010_2020": hist, "dev_2021_2026": s60.get("dev_2021_2026_mean_E_main")},
        "report 2010-2020 vs 2021-2026 separately; 2021-2026 is not OOS",
        "reporting honesty gate",
    )
    # G6
    gates["G6"] = _g("MERGED", None, "merged into G-P", "v1.4 removed duplicate n>=30 gate")
    # G7
    pf_res = portfolios.get((variant, p.h_main))
    cvar5 = (s60.get("risk") or {}).get("cvar5")
    max_loss = (s60.get("risk") or {}).get("max_loss")
    cvar_ok = cvar5 is not None and cvar5 >= -0.25
    maxloss_ok = max_loss is not None and max_loss >= -0.50
    if pf_res is not None:
        u = pf_res.get("u", 0.0)
        mdd_nav = pf_res.get("mdd_nav")
        mdd_str = pf_res.get("mdd_strategy")
        mdd_ok = (mdd_str is not None and mdd_str <= 0.40) if u < 0.25 else (mdd_nav is not None and mdd_nav <= 0.20)
        maxpos_ok = pf_res.get("max_concurrent", 0) <= int(p.initial_cash // p.budget)
        risk_sum = (s60.get("risk") or {}).get("st_or_limit_down_or_delisted_rate")
        if risk_sum is None:
            risk_sum = sum(
                x for x in [
                    (s60.get("risk") or {}).get("st_during_hold_rate"),
                    (s60.get("risk") or {}).get("limit_down_defer_rate"),
                    (s60.get("risk") or {}).get("delisted_rate"),
                ] if x is not None
            )
        ok7 = mdd_ok and cvar_ok and maxloss_ok and maxpos_ok
        gates["G7"] = _g(
            "PASS" if ok7 else "FAIL",
            {
                "u": u,
                "mdd_nav": mdd_nav,
                "mdd_strategy": mdd_str,
                "binding_mdd": "MDD_strategy<=40% (u<25%)" if u < 0.25 else "MDD_NAV<=20%",
                "cvar5": cvar5,
                "max_loss": max_loss,
                "max_concurrent": pf_res.get("max_concurrent"),
                "st_limit_down_delisted_union_rate": risk_sum,
                "st_deferred_delisted_union_rate": (s60.get("risk") or {}).get("st_or_deferred_or_delisted_rate"),
                "st_during_hold_rate": (s60.get("risk") or {}).get("st_during_hold_rate"),
                "delist_period_during_hold_rate": (s60.get("risk") or {}).get("delist_period_during_hold_rate"),
                "st_limit_down_delisted_delistperiod_union_rate": (s60.get("risk") or {}).get("st_or_limit_down_delisted_delistperiod_rate"),
                "limit_down_defer_rate": (s60.get("risk") or {}).get("limit_down_defer_rate"),
                "delisted_rate": (s60.get("risk") or {}).get("delisted_rate"),
            },
            "MDD_NAV<=20% (or MDD_strategy<=40% if u<25%); CVaR5>=-25%; max single loss>=-50%; max concurrent<=20",
            "ST+deferred+delisted ratio reported; if >5% explain",
        )
    else:
        ok7 = cvar_ok and maxloss_ok
        gates["G7"] = _g(
            "PASS" if ok7 else "FAIL",
            {"cvar5": cvar5, "max_loss": max_loss, "portfolio": "N/A (not simulated)"},
            "CVaR5>=-25%; max single loss>=-50% (portfolio gates N/A)",
            "signal-level risk only",
        )
    # G8
    if is_h3:
        n_trig = s60.get("n_trigger_weeks")
        avg_trig = (n_trig / n_years_total) if n_trig is not None and n_years_total else None
        max_year_trades = max((r["n_events"] for r in s60.get("by_year", [])), default=0)
        ok8 = avg_trig is not None and avg_trig <= 10 and max_year_trades <= 25
        gates["G8"] = _g(
            "PASS" if ok8 else "FAIL",
            {"trigger_weeks_per_year": avg_trig, "max_year_trades": max_year_trades, "n_years_total": n_years_total},
            "<=10 trigger weeks/year and single-year trades<=25",
            "Module A H3 frequency cap",
        )
    else:
        gates["G8"] = _g("N/A", None, "H3 only", "H1/H2 full signals have no frequency cap")
    # G9
    if variant in ("H3-A", "H3-L"):
        ctrl = "C1-A" if variant == "H3-A" else "C1-L"
        cmp = controls_cmp.get(ctrl, {})
        above95 = cmp.get("above_p95")
        above50 = cmp.get("above_p50")
        status9 = "PASS" if above95 else "FAIL"
        note9 = "above C1 95th percentile" if above95 else ("only above median -> weak evidence" if above50 else "not above median")
        gates["G9"] = _g(
            status9,
            cmp,
            "H3 mean(E_main_60) > C1 95th percentile",
            note9,
        )
    else:
        gates["G9"] = _g("N/A", None, "Module A H3-A/H3-L only", "not applicable")
    # G10
    if pf_res is not None:
        cagr_nav = pf_res.get("cagr_nav")
        cagr_ex = pf_res.get("cagr_excess")
        cagr_bcm = pf_res.get("cagr_excess_bcm")
        calm = pf_res.get("calmar")
        mdd_nav = pf_res.get("mdd_nav")
        u = pf_res.get("u", 0.0)
        roic = pf_res.get("roic_ann")
        conds = {
            "cagr_nav>=5%": cagr_nav is not None and cagr_nav >= 0.05,
            "cagr_excess>=3.5%": cagr_ex is not None and cagr_ex >= 0.035,
            "cagr_excess_bcm>0": cagr_bcm is not None and cagr_bcm > 0,
            "calmar>=0.5": calm is not None and calm >= 0.5,
            "mdd_nav<=20%": mdd_nav is not None and mdd_nav <= 0.20,
            "roic_if_u<25%": True if u >= 0.25 else (roic is not None and roic >= 0.05),
        }
        ok10 = all(conds.values())
        gates["G10"] = _g(
            "PASS" if ok10 else "FAIL",
            {
                "cagr_nav": cagr_nav,
                "cagr_excess": cagr_ex,
                "cagr_excess_bcm": cagr_bcm,
                "calmar": calm,
                "mdd_nav": mdd_nav,
                "u": u,
                "roic_ann": roic,
                "capital_idle": bool(u < 0.25),
                "conds": conds,
                "b_ivw": "not available; B_ivw reference only, not a gate",
            },
            "CAGR_NAV>=5%, CAGR_excess>=3.5%, CAGR_excess_bcm>0, Calmar>=0.5, MDD_NAV<=20%, ROIC_ann>=5% if u<25%",
            "5% target; B_ivw not a gate",
        )
    else:
        gates["G10"] = _g("N/A", None, "executable portfolio only", "not simulated")
    # decision tree (§2.4)
    if gates["G0"]["status"] != "PASS":
        conclusion = "Untestable (Data)"
    elif tier == "Tier C":
        conclusion = "Underpowered (Descriptive Only)"
    else:
        ci_hi = ci60[1]
        mde_v = s60.get("mde")
        if mean60 is not None and mean60 <= 0 and ci_hi is not None and mde_v is not None and ci_hi < mde_v:
            conclusion = "Not Supported / Refuted"
        else:
            core = ["G1", "G2", "G3", "G4", "G5", "G7", "G8"]
            core_pass = all(gates[g]["status"] in ("PASS", "N/A") for g in core)
            g10s = gates["G10"]["status"]
            if tier == "Tier A" and core_pass and g10s == "PASS":
                conclusion = "Supported"
            elif tier == "Tier A" and core_pass and g10s == "FAIL":
                conclusion = "Not Worth Executing"
            elif tier == "Tier A" and core_pass and g10s == "N/A":
                conclusion = "Supported (signal-level only; G10 N/A)"
            elif tier in ("Tier A", "Tier B") and mean60 is not None and mean60 > 0 and ci60[0] is not None and ci60[0] <= 0 <= ci_hi:
                conclusion = "Directionally Consistent"
            elif tier == "Tier B" and mean60 is not None and mean60 > 0:
                conclusion = "Weak Evidence"
            else:
                conclusion = "Inconclusive"
    return {"variant": variant, "gates": gates, "conclusion": conclusion}


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat() if hasattr(obj, "isoformat") else str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _fmt(v: Any, pct: bool = True, digits: int = 2) -> str:
    if v is None:
        return "NA"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(f):
        return "inf" if f > 0 else ("nan" if math.isnan(f) else "-inf")
    if pct:
        return f"{f * 100:.{digits}f}%"
    return f"{f:.{digits}f}"


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Module A 个股截面反转 — 全市场正式报告（SPEC-v1.4）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}")
    lines.append(f"- 数据：`{report['meta']['panel_path']}`（SHA-256 `{report['meta'].get('panel_sha256')}`）")
    lines.append(f"- 代码版本：`{report['meta']['code_version']}`；种子：{report['meta']['params']['seed']}")
    lines.append(f"- 复现命令：`{report['meta']['reproduce']}`")
    lines.append("")
    dq = report["data_quality"]
    lines.append("## 1. 数据质量（G0）")
    lines.append("")
    lines.append(f"- 股票数：{dq['n_codes']}；行数：{dq['n_rows']:,}；区间：{dq['date_start']} ~ {dq['date_end']}；交易日 {dq['n_cal_days']}；周 {dq['n_weeks']}")
    lines.append(f"- isST flags 覆盖率：{_fmt(dq['flags_ok_ratio'])}；ST 行占比：{_fmt(dq['is_st_row_ratio'])}；退市/停牌末 bar 提前股票：{dq['stale_codes_last_bar_before_end_30d']}；含退市股：{dq['delisted_codes_with_data']}")
    if dq.get("delist_period_rows"):
        lines.append(f"- 数据修复 overlay（special_treatment_v1）：退市整理期剔除 {dq['delist_period_rows']} 行 / {dq['delist_period_codes']} 只（start_date~last_bar 区间，15/30 交易日校验通过）")
    lines.append(f"- 重复 code-date：{dq['duplicate_code_date']}；G0：{'PASS' if dq['g0_pass'] else 'FAIL'}；检查项：{json.dumps(dq['g0_checks'], ensure_ascii=False)}")
    if dq.get("g0_caveats"):
        lines.append(f"- G0 caveats：{json.dumps(dq['g0_caveats'], ensure_ascii=False)}")
    lines.append("")
    lines.append("## 2. 基线变体总览（H=60 主口径 / H=45 确认）")
    lines.append("")
    lines.append("| 变体 | H | 触发周 | 信号 | 事件 | 簇 | mean(R_H) | mean(E_main) | CI 95% | win_H | win_excess | PF | payoff | E_size | MDE | Tier | 结论 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|")
    for var in report["variant_order"]:
        for h in (report["meta"]["params"]["h_main"], report["meta"]["params"]["h_confirm"]):
            s = report["variants"].get(var, {}).get(str(h))
            if not s:
                continue
            ci = s.get("mean_E_main_ci") or [None, None]
            lines.append(
                f"| {var} | {h} | {s.get('n_trigger_weeks')} | {s.get('n_signals')} | {s.get('n_events')} | {s.get('n_clusters')} | "
                f"{_fmt(s.get('mean_net'))} | {_fmt(s.get('mean_E_main'))} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                f"{_fmt(s.get('win_H'))} | {_fmt(s.get('win_excess'))} | {_fmt(s.get('profit_factor'), False)} | "
                f"{_fmt(s.get('payoff_ratio'), False)} | {_fmt(s.get('mean_E_size'))} | {_fmt(s.get('mde'))} | {s.get('tier')} | {report['conclusions'].get(var)} |"
            )
    lines.append("")
    lines.append("## 3. Gate 核验（SPEC-v1.4 §6.4）")
    lines.append("")
    main_vars = [v for v in ("H2", "H3-A", "H3-L", "H3-R", "H3-M", "H3-MR") if v in report["gates"]]
    lines.append("| Gate | " + " | ".join(main_vars) + " |")
    lines.append("|---|" + "---|" * len(main_vars))
    gate_names = ["G0", "G-P", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"]
    for gname in gate_names:
        row = [gname]
        for v in main_vars:
            g = report["gates"][v]["gates"].get(gname, {})
            row.append(str(g.get("status", "NA")))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    for v in main_vars:
        lines.append(f"### {v}：{report['conclusions'].get(v)}")
        for gname in gate_names:
            g = report["gates"][v]["gates"].get(gname, {})
            if gname in ("G0", "G5", "G6"):
                continue
            lines.append(f"- {gname}: **{g.get('status')}** — {g.get('note','')}；值={json.dumps(_jsonable(g.get('value')), ensure_ascii=False)}")
        lines.append("")
    lines.append("## 4. 随机对照（G9）")
    lines.append("")
    lines.append("| 对照 | n_draws | p50 | p95 | 策略 mean(E_main) | 百分位 | >p95 | >p50 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for ctrl, cmp in report["controls_comparison"].items():
        lines.append(
            f"| {ctrl} | {cmp.get('n_draws')} | {_fmt(cmp.get('p50'))} | {_fmt(cmp.get('p95'))} | {_fmt(cmp.get('h3_mean'))} | {_fmt(cmp.get('percentile_rank'), False, 3)} | {cmp.get('above_p95')} | {cmp.get('above_p50')} |"
        )
    lines.append("")
    lines.append("## 5. 组合级（C=20 万，P=1 万，并发≤20，PIT 现金利率）")
    lines.append("")
    lines.append("| 变体 | H | 交易 | 期末 NAV | CAGR_NAV | CAGR_cash | CAGR_excess | B_main CAGR | B_cash_matched | CAGR_excess_bcm | u | ROIC_ann | MDD_NAV | MDD_strategy | Calmar | Sharpe |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, pf in report["portfolios"].items():
        lines.append(
            f"| {pf['variant']} | {pf['h']} | {pf['n_trades']} | {pf['final_nav']:,.0f} | {_fmt(pf['cagr_nav'])} | {_fmt(pf['cagr_cash'])} | {_fmt(pf['cagr_excess'])} | "
            f"{_fmt(pf['b_main_cagr'])} | {_fmt(pf['b_cash_matched_cagr'])} | {_fmt(pf['cagr_excess_bcm'])} | {_fmt(pf['u'])} | {_fmt(pf['roic_ann'])} | "
            f"{_fmt(pf['mdd_nav'])} | {_fmt(pf['mdd_strategy'])} | {_fmt(pf['calmar'], False)} | {_fmt(pf['sharpe'], False)} |"
        )
    lines.append("")
    lines.append("## 6. 参数邻域（G4）与敏感性")
    lines.append("")
    if report.get("grid"):
        g = report["grid"]
        lines.append(f"- 108 邻域组合：mean(E_main_60)>0 比例 {g['n_positive']}/{g['n_configs']} = {_fmt(g['positive_ratio'])}（有事件组合 {g['n_positive_with_events']}/{g['n_with_events']} = {_fmt(g['positive_ratio_with_events'])}）")
    lines.append(f"- 1D 敏感性 / 持有期 / 确认分支共 {len(report.get('sensitivity', []))} 行，详见 JSON `sensitivity`。")
    lines.append("")
    lines.append("## 7. 持有期表（H=20/45/60/90/120）")
    lines.append("")
    lines.append("| 变体 | H | 事件 | mean(R_H) | mean(E_main) | win_H | win_excess | PF | CVaR5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var in ("H3-A", "H3-L", "H2", "H1"):
        for h in (20, 45, 60, 90, 120):
            s = report["variants"].get(var, {}).get(str(h))
            if not s:
                continue
            risk = s.get("risk") or {}
            lines.append(
                f"| {var} | {h} | {s.get('n_events')} | {_fmt(s.get('mean_net'))} | {_fmt(s.get('mean_E_main'))} | "
                f"{_fmt(s.get('win_H'))} | {_fmt(s.get('win_excess'))} | {_fmt(s.get('profit_factor'), False)} | {_fmt(risk.get('cvar5'))} |"
            )
    lines.append("")
    lines.append("## 8. 分年表（H3-A H=60）")
    lines.append("")
    lines.append("| 年份 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for row in (report["variants"].get("H3-A", {}).get("60", {}) or {}).get("by_year", []):
        lines.append(f"| {row['year']} | {row['n_events']} | {_fmt(row['mean_net'])} | {_fmt(row['mean_E_main'])} | {_fmt(row['win_H'])} | {_fmt(row['win_excess'])} |")
    lines.append("")
    lines.append("## 9. 跳过原因 / 费用敏感性")
    lines.append("")
    for var in ("H3-A", "H3-L"):
        s = report["variants"].get(var, {}).get("60", {})
        lines.append(f"- {var} H=60 跳过原因：{json.dumps(s.get('skip_reasons', {}), ensure_ascii=False)}")
    lines.append("")
    lines.append("| 变体 | 费用情景 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for key, rows in (report.get("fee_sensitivity") or {}).items():
        for r in rows:
            lines.append(f"| {key} | {r['variant']} | {r['n_events']} | {_fmt(r['mean_net'])} | {_fmt(r['mean_E_main'])} | {_fmt(r['win_H'])} | {_fmt(r['win_excess'])} |")
    lines.append("")
    lines.append("- 红利低波风格控制：" + json.dumps(report.get("style_control_dividend_lowvol", {}), ensure_ascii=False))
    lines.append("")
    rs = report.get("risk_special_review") or {}
    if rs:
        lines.append("### 风险专项说明（ST+跌停+退市 >5%）")
        lines.append("")
        for var, r in rs.items():
            lines.append(
                f"- {var} H={r['h']}：事件 {r['n_events']}；ST_DURING_HOLD {r['st_during_hold']}；跌停顺延 {r['limit_down_defer']}；"
                f"退出顺延 {r['exit_deferred']}；退市退出 {r['delisted_exit']}；ST/跌停/退市并集 {r['union_st_limit_down_delisted']} "
                f"({_fmt(r['union_rate'])})；ST/顺延/退市并集 {_fmt(r['union_st_deferred_delisted_rate'])}。{r['note']}"
            )
        lines.append("")
    lines.append("## 10. 冻结配置与 2027 前瞻")
    lines.append("")
    fc = report.get("frozen_config", {})
    lines.append(f"- 参数哈希：`{fc.get('params_hash')}`；冻结配置：`{report['meta'].get('frozen_config_path')}`")
    lines.append(f"- 前瞻计划：{fc.get('forward_plan_2027')}")
    lines.append("")
    lines.append("## 11. 限制与口径说明")
    lines.append("")
    for n in report["limitations"]:
        lines.append(f"- {n}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestration / CLI
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def style_control_dividend(ctx: Context, events: list[dict]) -> dict[str, Any]:
    """Regress Module A net returns on H30269 (dividend low-vol) same-window return.

    If alpha disappears after controlling for dividend low-vol, flag 'dividend low-vol beta'.
    """
    try:
        lv = load_total_return_index_cached("H30269", start="20131219", end="20261231")
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    lv["date"] = pd.to_datetime(lv["date"]).astype("datetime64[ns]")
    lv = lv.sort_values("date").reset_index(drop=True)
    lv_idx = lv.set_index("date")["close"]
    rows = []
    for e in events:
        if e.get("status") != "EXECUTED":
            continue
        try:
            ed = pd.Timestamp(e["entry_date"])
            xd = pd.Timestamp(e["exit_date"])
        except Exception:
            continue
        if ed in lv_idx.index and xd in lv_idx.index:
            r = float(lv_idx.loc[xd] / lv_idx.loc[ed] - 1.0)
            rows.append({"net": float(e["net"]), "lowvol": r, "week_id": e.get("week_id", ""), "year": pd.Timestamp(e["signal_date"]).year})
    if len(rows) < 10:
        return {"status": "insufficient", "n_overlap": len(rows), "note": "H30269 starts 2013-12-19; fewer than 10 overlapping events"}
    df = pd.DataFrame(rows)
    y = df["net"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df)), df["lowvol"].to_numpy(dtype=float)])
    clusters = df["week_id"].to_numpy()
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    scores = np.column_stack([np.bincount(inv, weights=X[:, j] * resid, minlength=G) for j in range(2)])
    V = XtX_inv @ (scores.T @ scores) @ XtX_inv * (G / max(G - 1, 1)) * ((len(df) - 1) / max(len(df) - 2, 1))
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_alpha = float(beta[0] / se[0]) if se[0] > 0 else float("nan")
    p_alpha = float(2.0 * (1.0 - NormalDist().cdf(abs(t_alpha)))) if np.isfinite(t_alpha) else float("nan")
    alpha_disappears = bool(beta[0] <= 0 or (np.isfinite(p_alpha) and p_alpha > 0.10))
    return {
        "status": "ok",
        "n_overlap": int(len(df)),
        "mean_net": float(y.mean()),
        "mean_lowvol_ret": float(df["lowvol"].mean()),
        "alpha": float(beta[0]),
        "beta_lowvol": float(beta[1]),
        "se_alpha": float(se[0]),
        "se_beta": float(se[1]),
        "t_alpha": t_alpha,
        "p_alpha": p_alpha,
        "alpha_disappears": alpha_disappears,
        "flag": "红利低波 beta" if alpha_disappears else None,
        "note": "OLS net ~ alpha + beta*H30269 same-window return, cluster-robust by week; events before 2013-12-19 excluded",
    }


def fee_sensitivity(events: list[dict], p: EvalParams) -> list[dict]:
    """Event-level cost sensitivity (benchmark B_main held at baseline cost; strategy costs vary)."""
    variants = [
        ("base_comm0.025_slip0.05", 0.00025, 0.0005),
        ("slip0.10", 0.00025, 0.001),
        ("slip0.20", 0.00025, 0.002),
        ("comm0.05_slip0.05", 0.0005, 0.0005),
        ("comm0.10_slip0.05", 0.001, 0.0005),
        ("comm0.05_slip0.20", 0.0005, 0.002),
    ]
    rows = []
    exec_events = [e for e in events if e.get("status") == "EXECUTED" and "shares" in e]
    for name, comm, slip in variants:
        fee = FeeModel(commission_rate=comm, slippage_stock=slip)
        nets, ems = [], []
        for e in exec_events:
            notional = float(e["notional"])
            proceeds = float(e["shares"]) * float(e["exit_close_raw"])
            buy_fee = fee.cost("BUY", notional, date.fromisoformat(e["entry_date"]), "stock").total
            sell_fee = fee.cost("SELL", proceeds, date.fromisoformat(e["exit_date"]), "stock").total
            net = (proceeds - sell_fee - notional - buy_fee) / (notional + buy_fee)
            nets.append(net)
            ems.append(net - float(e["b_main"]))
        arr = np.asarray(nets, dtype=float)
        em = np.asarray(ems, dtype=float)
        rows.append(
            {
                "variant": name,
                "commission_rate": comm,
                "slippage_per_side": slip,
                "n_events": int(len(arr)),
                "mean_net": float(arr.mean()) if len(arr) else None,
                "mean_E_main": float(em.mean()) if len(em) else None,
                "win_H": float((arr > 0).mean()) if len(arr) else None,
                "win_excess": float((em > 0).mean()) if len(em) else None,
            }
        )
    return rows


def run_all(
    panel_path: str = "data/stocks/panel.parquet",
    out_json: str = "reports/module_a_full.json",
    out_dir: str = "reports",
    p: EvalParams = EvalParams(),
    do_grid: bool = True,
    verbose: bool = True,
    delist_period_path: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    panel = load_panel_compact(panel_path)
    overlay_meta = None
    if delist_period_path:
        from ..data.special_treatment import apply_delist_overlay, load_intervals

        iv = load_intervals(delist_period_path)
        panel, overlay_stats = apply_delist_overlay(panel, iv)
        overlay_meta = {
            "name": "special_treatment_v1",
            "path": str(delist_period_path),
            "sha256": _sha256_file(Path(delist_period_path)),
            **overlay_stats,
        }
        if verbose:
            print(f"delist_period overlay applied: {overlay_stats}", flush=True)
    ctx = Context(panel, p, verbose=verbose, assume_sorted=True)
    del panel
    dq = data_quality_report(ctx, manifest_path=Path(panel_path).parent / "manifest.json")
    if verbose:
        print(f"data quality: codes={dq['n_codes']} rows={dq['n_rows']} flags_ok={dq['flags_ok_ratio']:.4f} g0={dq['g0_pass']}", flush=True)

    breadth = breadth_frame(ctx)
    breadth.to_csv(out_dir_p / "module_a_breadth.csv", index=False)

    h3_variants = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
    full_variants = ["H1", "H2", "H2-R1", "H2-R2"]
    variant_order = ["H1", "H2", "H2-R1", "H2-R2", "H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
    variants_summary: dict[str, dict[int, dict]] = {v: {} for v in variant_order}
    events_by: dict[tuple[str, int], list[dict]] = {}
    signals_by: dict[tuple[str, int], list[dict]] = {}
    selection_skips: dict[tuple[str, int], Counter] = {}

    for var in h3_variants:
        for h in (p.h_main, p.h_confirm):
            r = run_h3_config(ctx, var, h, p, fast=False, light=False)
            variants_summary[var][h] = r["summary"]
            events_by[(var, h)] = r["events"]
            signals_by[(var, h)] = r["signals"]
            selection_skips[(var, h)] = r["selection_skip"]
            if verbose:
                s = r["summary"]
                print(f"  {var} H={h}: trig={s.get('n_trigger_weeks')} sig={s.get('n_signals')} ev={s.get('n_events')} meanE={_fmt(s.get('mean_E_main'))} tier={s.get('tier')}", flush=True)
    for var in full_variants:
        for h in (p.h_main, p.h_confirm):
            r = run_full_variant(ctx, var, h, p, fast=False, light=False)
            variants_summary[var][h] = r["summary"]
            events_by[(var, h)] = r["events"]
            if verbose:
                s = r["summary"]
                print(f"  {var} H={h}: sig={s.get('n_signals')} ev={s.get('n_events')} meanE={_fmt(s.get('mean_E_main'))} tier={s.get('tier')}", flush=True)
    # H=20 parallel / 90,120 diagnostic for key variants
    for var in ("H3-A", "H3-L", "H2", "H1"):
        for h in (p.h_parallel, *p.h_diag):
            if var.startswith("H3"):
                r = run_h3_config(ctx, var, h, p, fast=True, light=False)
            else:
                r = run_full_variant(ctx, var, h, p, fast=True, light=False)
            variants_summary[var][h] = r["summary"]
            if verbose:
                s = r["summary"]
                print(f"  {var} H={h} (diag): ev={s.get('n_events')} meanE={_fmt(s.get('mean_E_main'))}", flush=True)

    # random controls
    elig, oversold, reversal, h2 = breadth_masks(ctx)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig_a = _trigger_from_arrays("H3-A", ba, p)
    trig_weeks, pools = build_control_pools(ctx, trig_a, p)
    controls: dict[str, dict] = {}
    for ctrl in ("C1-A", "C1-L", "C2"):
        if verbose:
            print(f"  control {ctrl}: trigger_weeks={len(trig_weeks)} draws={p.n_random} ...", flush=True)
        controls[ctrl] = run_random_control(ctx, ctrl, p.h_main, p, trig_weeks, pools[ctrl], n_draws=p.n_random)
    controls_cmp = {
        "C1-A": compare_to_control(variants_summary["H3-A"][p.h_main].get("mean_E_main"), controls["C1-A"]["draw_means"]),
        "C1-L": compare_to_control(variants_summary["H3-L"][p.h_main].get("mean_E_main"), controls["C1-L"]["draw_means"]),
        "C2": compare_to_control(variants_summary["H3-A"][p.h_main].get("mean_E_main"), controls["C2"]["draw_means"]),
    }

    # portfolio simulations
    portfolios: dict[tuple[str, int], dict] = {}
    for var in ("H3-A", "H3-L"):
        for h in (p.h_main, p.h_confirm):
            pf = simulate_portfolio(
                ctx,
                signals_by[(var, h)],
                h,
                p,
                selection_skip=selection_skips[(var, h)],
                variant=var,
                keep_nav=True,
            )
            portfolios[(var, h)] = pf
            if verbose:
                print(
                    f"  portfolio {var} H={h}: trades={pf['n_trades']} CAGR_NAV={_fmt(pf['cagr_nav'])} "
                    f"excess={_fmt(pf['cagr_excess'])} u={_fmt(pf['u'])} MDD={_fmt(pf['mdd_nav'])}",
                    flush=True,
                )

    # grid / sensitivity
    grid = run_neighborhood(ctx, p, h=p.h_main, verbose=verbose) if do_grid else None
    sensitivity = run_sensitivity(ctx, p)
    if verbose:
        if grid is not None:
            print(f"  grid done: {grid['n_positive']}/{grid['n_configs']} positive; sensitivity rows={len(sensitivity)}", flush=True)
        else:
            print(f"  sensitivity rows={len(sensitivity)} (grid skipped)", flush=True)

    n_years_total = len(set(pd.to_datetime(ctx.cal_dates).year))
    gates = {
        var: evaluate_variant_gates(var, variants_summary, portfolios, controls_cmp, grid, dq, p, n_years_total)
        for var in variant_order
    }
    fee_sens = {
        "H3-A_H60": fee_sensitivity(events_by.get(("H3-A", p.h_main), []), p),
        "H3-L_H60": fee_sensitivity(events_by.get(("H3-L", p.h_main), []), p),
    }
    style_ctrl = {
        "H3-A_H60": style_control_dividend(ctx, events_by.get(("H3-A", p.h_main), [])),
        "H3-L_H60": style_control_dividend(ctx, events_by.get(("H3-L", p.h_main), [])),
    }
    risk_special = {}
    for var in ("H3-A", "H3-L"):
        evs = events_by.get((var, p.h_main), [])
        if not evs:
            continue
        edf = pd.DataFrame(evs)
        st_m = edf["st_during_hold"].fillna(False).astype(bool)
        ld_m = edf["limit_down_defer_days"].fillna(0) > 0
        def_m = edf["exit_deferred_days"].fillna(0) > 0
        del_m = edf["delisted"].fillna(False).astype(bool)
        dp_m = edf["delist_period_during_hold"].fillna(False).astype(bool) if "delist_period_during_hold" in edf.columns else pd.Series(False, index=edf.index)
        union = st_m | ld_m | del_m
        union_all = union | dp_m
        del_rows = edf[del_m][["code", "signal_date", "entry_date", "exit_date", "net", "exit_reason"]].copy()
        del_rows["out_date"] = [str(ctx.out_dates.get(str(c))) if ctx.out_dates.get(str(c)) is not None else None for c in del_rows["code"]]
        if overlay_meta is not None:
            dp_note = (
                "special_treatment overlay applied ex ante: delist_period rows excluded from eligibility/entry and the 退市整理期 window of "
                f"{overlay_meta.get('n_intervals')} delisted codes ({overlay_meta.get('rows_flagged')} stock-days) is removed. "
                "Remaining ST/deferred/delisted risk belongs to stocks that entered before the delisting-period window; no post-hoc rule change."
            )
        else:
            dp_note = (
                "SPEC v1.4 G7 requires special explanation when ST+limit-down+delisted >5%. "
                "baostock isST does not flag delisting-period (退市整理期) stocks whose name dropped ST, and historical daily names are unavailable; "
                "these stocks were not excluded ex ante (no post-hoc rule change to rescue results). "
                "Manual review recommended before any execution."
            )
        risk_special[var] = {
            "h": p.h_main,
            "n_events": int(len(edf)),
            "st_during_hold": int(st_m.sum()),
            "limit_down_defer": int(ld_m.sum()),
            "exit_deferred": int(def_m.sum()),
            "delisted_exit": int(del_m.sum()),
            "delist_period_during_hold": int(dp_m.sum()),
            "union_st_limit_down_delisted": int(union.sum()),
            "union_rate": float(union.mean()),
            "union_st_deferred_delisted_rate": float((st_m | def_m | del_m).mean()),
            "union_st_limit_down_delisted_delistperiod_rate": float(union_all.mean()),
            "delisted_events": _jsonable(del_rows.to_dict("records")),
            "note": dp_note if union.mean() > 0.05 or overlay_meta is not None else "below 5% threshold",
        }
    fee_assumptions = {
        "commission_rate": ctx.fee.commission_rate,
        "min_commission": ctx.fee.min_commission,
        "stamp_before_2023_08_28": ctx.fee.stamp_before,
        "stamp_after_2023_08_28": ctx.fee.stamp_after,
        "transfer_before_2022_04_29": ctx.fee.transfer_before,
        "transfer_after_2022_04_29": ctx.fee.transfer_after,
        "slippage_stock_per_side": ctx.fee.slippage_stock,
        "dividend_tax": "not applied in NAV_adj; NAV_account not published (CA coverage 0%)",
    }

    # benchmark references
    idx_daily = ctx.regime_daily[["date", "close"]].copy()
    idx_daily["ret"] = idx_daily["close"].pct_change().fillna(0.0)
    idx_daily = idx_daily.set_index(pd.to_datetime(idx_daily["date"])).reindex(pd.to_datetime(ctx.cal_dates)).ffill()
    idx_ret = idx_daily["ret"].fillna(0.0).to_numpy()
    idx_nav = np.cumprod(1.0 + idx_ret)
    idx_cagr = float(cagr(1.0, idx_nav[-1], len(ctx.cal_dates) - 1, TRADING_DAYS))
    mix_ret = 0.6 * idx_ret[1:] + 0.4 * ctx.cash_rate_daily[1:]
    mix_nav = float(np.prod(1.0 + mix_ret))
    mix_cagr = float(cagr(1.0, mix_nav, len(ctx.cal_dates) - 1, TRADING_DAYS))

    # write event/control/nav artifacts
    event_frames = []
    for (var, h), evs in events_by.items():
        if evs:
            df = pd.DataFrame(evs)
            df["h"] = h
            event_frames.append(df)
    if event_frames:
        pd.concat(event_frames, ignore_index=True).to_parquet(out_dir_p / "module_a_events.parquet", index=False)
    for var in ("H3-A", "H3-L"):
        evs = events_by.get((var, p.h_main), [])
        if evs:
            pd.DataFrame(evs).to_csv(out_dir_p / f"module_a_trades_{var.replace('-', '')}_H{p.h_main}.csv", index=False)
    ctrl_details = [c["details"] for c in controls.values() if c.get("details") is not None]
    if ctrl_details:
        pd.concat(ctrl_details, ignore_index=True).to_parquet(out_dir_p / "module_a_c1_draws.parquet", index=False)
    for var in ("H3-A", "H3-L"):
        pf = portfolios.get((var, p.h_main))
        if pf is not None and "nav" in pf:
            pf["nav"].to_csv(out_dir_p / f"module_a_nav_{var.replace('-', '')}_H{p.h_main}.csv", index=False)
    pf_trades = []
    for (var, h), pf in portfolios.items():
        for t in pf.get("trades", []):
            pf_trades.append({"variant": var, "h": h, **t})
    if pf_trades:
        pd.DataFrame(pf_trades).to_parquet(out_dir_p / "module_a_portfolio_trades.parquet", index=False)

    # build JSON (strip heavy fields)
    pf_json = {}
    for (var, h), pf in portfolios.items():
        pf_json[f"{var}_H{h}"] = {k: v for k, v in pf.items() if k not in ("nav", "trades")}
    panel_sha = dq.get("manifest", {}).get("panel_sha256") or (_sha256_file(Path(panel_path)) if Path(panel_path).exists() else None)
    frozen_config = {
        "spec": "SPEC-v1.4.md",
        "code_version": CODE_VERSION,
        "panel_path": str(panel_path),
        "panel_sha256": panel_sha,
        "params": {**asdict(p), "h_diag": list(p.h_diag)},
        "cash_rate_source": "Shibor 1W (EM) as 7-day MMF proxy (O-9 pending)",
        "fee_assumptions": fee_assumptions,
        "ca_coverage": 0.0,
        "nav_account_published": False,
        "forward_plan_2027": "Freeze rules/params; 2027-01-01 onward forward record, >=24 months and >=5 independent trigger weeks or >=15 trades; no tuning; Implementation Validation vs Statistical Validation kept separate.",
    }
    if overlay_meta is not None:
        frozen_config["data_fix"] = overlay_meta
    frozen_config["params_hash"] = hashlib.sha256(json.dumps(frozen_config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    (out_dir_p / "module_a_frozen_config.json").write_text(json.dumps(_jsonable(frozen_config), ensure_ascii=False, indent=2), encoding="utf-8")
    forward_plan = {
        "spec": "SPEC-v1.4.md",
        "start": "2027-01-01",
        "min_months": 24,
        "min_independent_trigger_weeks_or_trades": ">=5 independent trigger weeks or >=15 trades",
        "frozen_module_a_config": str(out_dir_p / "module_a_frozen_config.json"),
        "params_hash": frozen_config["params_hash"],
        "no_tuning": True,
        "change_rule": "any parameter/rule change is a new strategy and restarts validation",
        "tracks": {
            "Implementation Validation": "signal timeliness, candidate/breadth correctness, tradability (limit/suspension), costs, ledger, NAV_adj reproducibility",
            "Statistical Validation": "accumulate independent market events; report CI/effect size/regime/ex-2024/drawdown; may end as Implementation Validated / Statistical Evidence Insufficient",
        },
        "module_status": {
            "Module A": "full-sample historical evaluation in reports/module_a_full.json",
            "Module B": "descriptive Tier C; regime/benchmark service only",
            "Module C": "pooled panel exploratory; IDX-1/2/2R untestable (PIT constituents unavailable)",
            "Module D": "descriptive Tier C",
            "P4 ETF": "not triggered until an index-level signal passes G-P; audit in reports/etf_execution_audit.json",
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir_p / "forward_2027_plan.json").write_text(json.dumps(_jsonable(forward_plan), ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": CODE_VERSION,
            "panel_path": str(panel_path),
            "panel_sha256": panel_sha,
            "params": {**asdict(p), "h_diag": list(p.h_diag)},
            "params_hash": frozen_config["params_hash"],
            "frozen_config_path": str(out_dir_p / "module_a_frozen_config.json"),
            "fee_assumptions": fee_assumptions,
            "reproduce": (
                f".venv/Scripts/python.exe -m aql.analysis.module_a_eval --panel {panel_path} --out {out_json} --out-dir {out_dir}"
                + (f" --delist-period {delist_period_path}" if delist_period_path else "")
            ),
            "data_fix": overlay_meta,
            "cash_rate_source": "Shibor 1W (EM, full history) as 7-day MMF proxy (O-9 pending); annual mean=" + f"{ctx.cash_rate_annual:.4f}",
            "ca_coverage": 0.0,
            "nav_account_published": False,
            "nav_account_note": "Corporate-action cash ledger not built (CA_coverage=0%<90%); only NAV_adj (price-continuous, total-return-like qfq) is published per SPEC-v1.2 §2.2",
            "benchmarks_reference": {
                "b_main_cohort_cagr": ctx.get_b_main_daily(p.h_main)["cagr"],
                "b_main_method": ctx.get_b_main_daily(p.h_main)["method"],
                "csi300_total_cagr": idx_cagr,
                "csi300_60_40_proxy_cagr": mix_cagr,
                "b_ivw": "not available; B_ivw is reference only per SPEC-v1.4 O-5",
            },
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "data_quality": dq,
        "breadth_summary": {
            "n_weeks": int(len(breadth)),
            "trigger_weeks": {v: int(_trigger_from_arrays(v, ba, p).sum()) for v in ("H3-A", "H3-R", "H3-M", "H3-MR")},
            "n_h2_total": int(breadth["n_h2"].sum()),
            "n_oversold_total": int(breadth["n_oversold"].sum()),
            "n_eligible_total": int(breadth["n_eligible"].sum()),
        },
        "variants": {v: {str(h): s for h, s in variants_summary[v].items()} for v in variant_order},
        "portfolios": pf_json,
        "controls": {k: v["summary"] for k, v in controls.items()},
        "controls_comparison": controls_cmp,
        "grid": grid,
        "sensitivity": sensitivity,
        "fee_sensitivity": fee_sens,
        "style_control_dividend_lowvol": style_ctrl,
        "risk_special_review": risk_special,
        "frozen_config": frozen_config,
        "forward_2027_plan": forward_plan,
        "gates": gates,
        "conclusions": {v: gates[v]["conclusion"] for v in variant_order},
        "variant_order": variant_order,
        "limitations": [
            "Full-market panel uses Sina raw OHLC + qfq adj + daily outstanding shares; amount is proxied by volume*typical price (ADV20 ranking only).",
            "Historical isST from baostock (date,isST); rows without flags fail-closed (excluded from eligible pool).",
            "Corporate-action cash ledger not built: CA_coverage=0%, NAV_account not published; NAV_adj is price-continuous qfq total-return-like, not real account cash dividends.",
            "Cash rate uses Shibor 1W as 7-day MMF proxy (O-9 pending); cash interest accrues daily on end-of-day cash.",
            "B_main benchmark uses overlapping weekly equal-weight all-main-board H-day buy-and-hold cohorts (1/K NAV per cohort) with fees; it is an approximation of same-day-entry same-H all-main-board equal-weight.",
            "C1-A/C1-L/C2 use 1000 independent draws; details persisted in reports/module_a_c1_draws.parquet.",
            "2021-2026 is a known development sample, not out-of-sample; 2027 forward record is separate.",
            "No parameter tuning after seeing results; all tested configurations are persisted in JSON.",
            "Fee sensitivity re-prices strategy costs only; benchmark B_main held at baseline cost.",
        ],
    }
    report_jsonable = _jsonable(report)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report_jsonable, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(Path(out_dir_p) / "module_a_full.md", report_jsonable)
    if verbose:
        print("conclusions:", json.dumps(report["conclusions"], ensure_ascii=False), flush=True)
        print(f"wrote {out_json} and {out_dir_p / 'module_a_full.md'} ({time.time() - t0:.1f}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Module A formal evaluation (SPEC-v1.4)")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--out", default="reports/module_a_full.json")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-random", type=int, default=1000)
    parser.add_argument("--no-grid", action="store_true")
    parser.add_argument("--h-main", type=int, default=60)
    parser.add_argument("--h-confirm", type=int, default=45)
    parser.add_argument("--budget", type=float, default=10_000.0)
    parser.add_argument("--initial-cash", type=float, default=200_000.0)
    parser.add_argument("--delist-period", default=None, help="optional special_treatment_intervals.parquet overlay (data fix v1)")
    args = parser.parse_args()
    p = EvalParams(
        n_boot=args.n_boot,
        n_random=args.n_random,
        h_main=args.h_main,
        h_confirm=args.h_confirm,
        budget=args.budget,
        initial_cash=args.initial_cash,
    )
    run_all(panel_path=args.panel, out_json=args.out, out_dir=args.out_dir, p=p, do_grid=not args.no_grid, delist_period_path=args.delist_period)


if __name__ == "__main__":
    main()
