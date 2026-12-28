"""2027 forward record framework (SPEC-v1.4 Phase 5 / P5).

Records the frozen Module A baseline rules on data after the frozen start date
(default 2027-01-01) with no parameter tuning:

  * weekly signal generation from the frozen config (reports/module_a_frozen_config.json)
  * signal_log / event_log / trade_ledger / nav_daily (+ breadth_log) persisted per run
  * tradability checks, skip-reason distribution, fees, NAV_adj only (CA_coverage=0)
  * two strictly separated validation tracks:
      - Implementation Validation: timeliness / PIT / ledger / NAV reproducibility
      - Statistical Validation: accumulating independent forward events; may end as
        Implementation Validated / Statistical Evidence Insufficient

The engine reuses the frozen historical evaluation primitives (prepare_daily,
signal selection / trade simulation rules) so that forward records are produced
by the same semantics as reports/module_a_full.md.  It never changes parameters;
the frozen config hash is verified (fail-closed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import asdict, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..fees import FeeModel
from ..metrics import TRADING_DAYS, cagr, cvar, max_drawdown, mde, payoff_ratio, profit_factor
from .module_a_eval import (
    EvalParams,
    _breadth_arrays,
    _jsonable,
    _liquidity_filter,
    _trigger_from_arrays,
    build_code_arrays,
    fast_bootstrap_mean,
    load_panel_compact,
    prepare_daily,
    stock_forward_net,
    tier_for,
)

FORWARD_CODE_VERSION = "aql.forward_2027.v1.0.0"

H3_VARIANTS = ["H3-A", "H3-L", "H3-R", "H3-M", "H3-MR", "H3-M-L", "H3-MR-L"]
H3_LIQUIDITY_VARIANTS = {"H3-L", "H3-M-L", "H3-MR-L"}
FULL_VARIANTS = ["H1", "H2", "H2-R1", "H2-R2"]
ALL_VARIANTS = FULL_VARIANTS + H3_VARIANTS
PORTFOLIO_VARIANTS = list(H3_VARIANTS)
PRIMARY_BASELINES = [("H3-A", "h_main"), ("H3-L", "h_main")]

SKIP_STATUSES = {
    "SUSPENDED_ENTRY",
    "ST_ENTRY",
    "ST_UNKNOWN",
    "LIMIT_UP_OPEN",
    "ONE_WORD_BOARD",
    "LOT_TOO_EXPENSIVE",
    "BAD_PRICE",
    "NO_DATA",
    "NO_SIGNAL_BAR",
    "HOLDING_WINDOW",
    "SUPPRESSED_IN_POSITION",
    "NO_CANDIDATE",
}
OPEN_STATUSES = {"OPEN_POSITION"}
ALL_STATUSES = {"EXECUTED"} | SKIP_STATUSES | OPEN_STATUSES

SIGNAL_COLUMNS = [
    "signal_id",
    "module",
    "variant",
    "H",
    "rule_id",
    "params_hash",
    "underlying",
    "signal_date",
    "week_id",
    "cluster_week",
    "trigger",
    "status",
    "skip_reason",
    "exit_stage",
    "entry_date",
    "entry_price",
    "exit_date",
    "exit_price",
    "exit_reason",
    "shares",
    "entry_amount",
    "buy_fee",
    "sell_fee",
    "gross",
    "net",
    "pnl",
    "exit_deferred_days",
    "limit_down_defer_days",
    "mae",
    "st_during_hold",
    "delisted",
    "float_mcap",
    "adv20",
    "vol60",
]

EVENT_COLUMNS = [
    "event_id",
    "signal_id",
    "module",
    "variant",
    "H",
    "underlying",
    "signal_date",
    "entry_date",
    "exit_date",
    "exit_reason",
    "return_net",
    "return_bench",
    "E_main",
    "cluster_week",
    "week_id",
    "regime",
    "gross",
    "pnl",
    "entry_amount",
    "shares",
    "buy_fee",
    "sell_fee",
    "holding_days",
    "exit_deferred_days",
    "limit_down_defer_days",
    "mae",
    "st_during_hold",
    "delisted",
    "float_mcap",
]

TRADE_COLUMNS = [
    "trade_id",
    "signal_id",
    "variant",
    "H",
    "code",
    "side",
    "date",
    "price",
    "shares",
    "amount",
    "commission",
    "stamp",
    "transfer",
    "slippage",
    "fees_total",
    "cash_flow",
    "exit_reason",
    "pnl",
]

NAV_COLUMNS = [
    "variant",
    "H",
    "date",
    "nav_adj",
    "nav_account",
    "cash",
    "invested",
    "exposure",
    "n_positions",
    "trading_pnl",
    "cash_interest_cum",
    "cum_return",
]

BREADTH_COLUMNS = (
    [
        "week_id",
        "date",
        "n_eligible",
        "n_oversold",
        "n_reversal",
        "n_h2",
        "oversold_ratio",
        "reversal_ratio",
        "candidate_ratio",
    ]
    + [f"trigger_{v}" for v in H3_VARIANTS]
    + ["regime", "week_complete_for_evaluation"]
)

REQUIRED_PANEL_COLUMNS = [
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
    "limit_up_open",
    "one_word_board",
    "limit_down_close",
]


# ---------------------------------------------------------------------------
# Frozen config / small utilities
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_config(config_path: str | Path) -> tuple[dict[str, Any], EvalParams, str]:
    """Load frozen config, verify params_hash (fail-closed), build EvalParams."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"frozen config not found: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    recorded = cfg.get("params_hash")
    body = {k: v for k, v in cfg.items() if k != "params_hash"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if not recorded or recorded != recomputed:
        raise ValueError(
            "frozen config params_hash mismatch (fail-closed): "
            f"recorded={recorded!r} recomputed={recomputed!r}"
        )
    params_cfg = dict(cfg.get("params") or {})
    valid = {f.name for f in fields(EvalParams)}
    unknown = sorted(set(params_cfg) - valid)
    if unknown:
        raise ValueError(f"frozen config has unknown EvalParams fields: {unknown}")
    if "h_diag" in params_cfg:
        params_cfg["h_diag"] = tuple(int(x) for x in params_cfg["h_diag"])
    p = EvalParams(**params_cfg)
    return cfg, p, recomputed


# ---------------------------------------------------------------------------
# Calendar / completeness
# ---------------------------------------------------------------------------


def week_is_complete(week_date: pd.Timestamp, data_max: pd.Timestamp) -> bool:
    """Conservative completed-week rule (no lookahead, no exchange holiday calendar).

    A week ending on ``week_date`` is considered complete when either
      * a later ISO week already has data (next week's bars exist), or
      * ``week_date`` is a Friday and its bar is present in the data.
    A holiday-shortened week (last trading day Thu) that equals data_max is
    conservatively deferred until the next week's bars arrive.
    """
    wd = pd.Timestamp(week_date).normalize()
    dm = pd.Timestamp(data_max).normalize()
    if wd > dm:
        return False
    wd_iso = (wd.isocalendar().year, wd.isocalendar().week)
    dm_iso = (dm.isocalendar().year, dm.isocalendar().week)
    if wd_iso < dm_iso:
        return True
    if wd_iso == dm_iso:
        return wd.weekday() == 4  # Friday bar present (wd <= dm)
    return False


def load_cash_rate(cal_dates: np.ndarray, cache_path: str | Path) -> dict[str, Any]:
    """PIT cash rate on the exchange calendar (backward merge_asof, ffill only)."""
    path = Path(cache_path)
    cr = pd.read_parquet(path, columns=["date", "rate_1w"])
    cr["date"] = pd.to_datetime(cr["date"]).astype("datetime64[ns]")
    cr = cr.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    last_rate_date = pd.Timestamp(cr["date"].max())
    left = pd.DataFrame({"date": pd.to_datetime(cal_dates).astype("datetime64[ns]")})
    m = pd.merge_asof(left, cr, on="date", direction="backward")
    n_missing_before_first = int(m["rate_1w"].isna().sum())
    m["rate_1w"] = m["rate_1w"].ffill().fillna(0.0)
    n_ffill = int((m["date"] > last_rate_date).sum())
    annual = m["rate_1w"].to_numpy(dtype=float)
    return {
        "daily": annual / TRADING_DAYS,
        "annual": annual,
        "source": "Shibor 1W (EM) as 7-day MMF proxy (O-9 pending)",
        "last_rate_date": str(last_rate_date.date()),
        "source_rows": int(len(cr)),
        "n_missing_before_first": n_missing_before_first,
        "n_ffill_days": n_ffill,
    }


def load_regime_weekly(week_dates: pd.DatetimeIndex, index_cache: str | Path) -> dict[str, Any]:
    """000300 total-return close vs MA200, PIT as of each week date. 'NA' if index is stale."""
    path = Path(index_cache) / "H00300.parquet"
    n = len(week_dates)
    if not path.exists():
        return {"regime": np.array(["NA"] * n, dtype=object), "index_rows": 0, "index_last": None, "note": "H00300 cache missing"}
    idx = pd.read_parquet(path)
    idx["date"] = pd.to_datetime(idx["date"]).astype("datetime64[ns]")
    idx = idx.sort_values("date").reset_index(drop=True)
    idx["ma200"] = idx["close"].rolling(200, min_periods=200).mean()
    dates = idx["date"].to_numpy()
    close = idx["close"].to_numpy(dtype=float)
    ma200 = idx["ma200"].to_numpy(dtype=float)
    out = np.full(n, "NA", dtype=object)
    for i, wd in enumerate(pd.to_datetime(week_dates)):
        k = int(np.searchsorted(dates, np.datetime64(wd), side="right")) - 1
        if k < 0:
            continue
        stale_days = (pd.Timestamp(wd) - pd.Timestamp(dates[k])).days
        if stale_days > 7 or not np.isfinite(ma200[k]):
            continue
        out[i] = "ABOVE" if close[k] > ma200[k] else "BELOW"
    return {
        "regime": out,
        "index_rows": int(len(idx)),
        "index_last": str(pd.Timestamp(dates[-1]).date()),
        "note": "000300 total-return close vs MA200; 'NA' when index cache is >7 days stale at week date",
    }


# ---------------------------------------------------------------------------
# Forward context (PIT indicators, arrays, cash rate, regime)
# ---------------------------------------------------------------------------


class ForwardContext:
    def __init__(
        self,
        panel: pd.DataFrame,
        p: EvalParams,
        start: pd.Timestamp,
        asof: pd.Timestamp,
        basic_path: str | Path | None = "data/stocks/stock_basic.csv",
        cash_cache: str | Path = "data/cash_rate_shibor_1w.parquet",
        index_cache: str | Path = "data/index",
        verbose: bool = False,
    ):
        self.p = p
        self.fee = FeeModel()
        self.start = pd.Timestamp(start).normalize()
        self.asof = pd.Timestamp(asof).normalize()
        t0 = time.time()
        daily, wp, cal_dates, week_last_dates, _week_to_idx = prepare_daily(
            panel, p, assume_sorted=True
        )
        self.cal_dates = cal_dates
        self.n_cal = len(cal_dates)
        self.data_max = pd.Timestamp(cal_dates[-1]) if self.n_cal else pd.NaT
        self.week_last_dates = week_last_dates
        self.week_dates = pd.to_datetime(week_last_dates).astype("datetime64[ns]")
        iso = pd.Series(self.week_dates).dt.isocalendar()
        self.week_ids = [f"{y}-W{w:02d}" for y, w in zip(iso.year.to_numpy(), iso.week.to_numpy())]
        self.n_weeks = len(self.week_dates)
        self.n_rows = int(len(daily))

        # forward-window data quality (computed before freeing daily frame)
        dmask = daily["date"].to_numpy() >= np.datetime64(self.start)
        self.forward_rows = int(dmask.sum())
        if self.forward_rows:
            self.forward_codes = int(daily.loc[dmask, "code"].nunique())
            self.forward_flags_ok_ratio = float(daily.loc[dmask, "flags_ok"].astype(bool).mean())
        else:
            self.forward_codes = 0
            self.forward_flags_ok_ratio = None

        self.by_code = build_code_arrays(daily)
        self.daily = None

        # weekly panel arrays (same layout as module_a_eval.Context)
        self.wp_week = wp["week_idx"].to_numpy()
        self.wp_cal = wp["cal_idx"].to_numpy()
        self.wp_code = wp["code"].to_numpy()
        self.wp_code_pos = wp["code_pos"].to_numpy()
        self.wp_mcap = wp["float_mcap"].to_numpy(dtype=float)
        self.wp_adv20 = wp["adv20"].to_numpy(dtype=float)
        self.wp_vol60 = wp["vol60"].to_numpy(dtype=float) if "vol60" in wp.columns else np.full(len(wp), np.nan)
        self.wp_eligible = wp["eligible_base"].to_numpy(dtype=bool)
        self.wp_wrsi = wp["weekly_rsi"].to_numpy(dtype=float)
        self.wp_rsi_d = wp["rsi_d"].to_numpy(dtype=float)
        self.wp_rsi_d_p1 = wp["rsi_d_prev1"].to_numpy(dtype=float)
        self.wp_rsi_d_p2 = wp["rsi_d_prev2"].to_numpy(dtype=float)
        self.wp_adj_close = wp["adj_close"].to_numpy(dtype=float)
        self.wp_adj_high_p1 = wp["adj_high_prev1"].to_numpy(dtype=float)
        self.wp_id = wp["wp_id"].to_numpy()
        self.week_start = np.searchsorted(self.wp_week, np.arange(self.n_weeks), side="left")
        self.week_end = np.searchsorted(self.wp_week, np.arange(self.n_weeks), side="right")
        self._wp_groups = [
            (str(code), g["wp_id"].to_numpy(), g["code_pos"].to_numpy())
            for code, g in wp.groupby("code", sort=False, observed=True)
        ]
        self.n_wp = int(len(wp))
        self.wp = None

        # out dates (delisting) from stock_basic
        self.out_dates: dict[str, date | None] = {}
        if basic_path and Path(basic_path).exists():
            b = pd.read_csv(basic_path, dtype={"code": str})
            if "out_date" in b.columns:
                for code, val in zip(b["code"], b["out_date"]):
                    self.out_dates[str(code)] = None if pd.isna(val) else pd.Timestamp(val).date()

        self.cash_info = load_cash_rate(self.cal_dates, cash_cache)
        self.cash_rate_daily = self.cash_info["daily"]
        self.regime_info = load_regime_weekly(self.week_dates, index_cache)
        self.regime_weekly = self.regime_info["regime"]

    def trade(self, code: str, sig_cal: int, h: int) -> dict[str, Any]:
        arr = self.by_code.get(code)
        if arr is None:
            return {"status": "NO_DATA"}
        return forward_trade_outcome(
            arr,
            sig_cal,
            h,
            self.fee,
            self.p.budget,
            self.cal_dates,
            self.out_dates.get(code),
        )


# ---------------------------------------------------------------------------
# Trade outcome (entry T+1 open -> exit T+H close, forward-safe open positions)
# ---------------------------------------------------------------------------


def forward_trade_outcome(
    arr: dict[str, np.ndarray],
    sig_cal: int,
    h: int,
    fee: FeeModel,
    budget: float,
    cal_dates: np.ndarray,
    out_date: date | None = None,
) -> dict[str, Any]:
    """Simulate entry/exit under frozen rules; returns OPEN_POSITION when not yet due.

    Identical to module_a_eval.simulate_trade for completed trades. When the trade
    is not yet observable at the data end, returns
      - OPEN_POSITION / stage=AWAIT_ENTRY  (entry bar not yet in data)
      - OPEN_POSITION / stage=IN_POSITION  (entry executed, exit not yet due)
    """
    c = arr["cal_idx"]
    n = len(c)
    n_cal = len(cal_dates)
    last_date = pd.Timestamp(cal_dates[-1]) if n_cal else None
    pos = int(np.searchsorted(c, sig_cal))
    if pos >= n or int(c[pos]) != int(sig_cal):
        return {"status": "NO_SIGNAL_BAR"}
    entry_cal = int(sig_cal) + 1
    if entry_cal >= n_cal:
        return {"status": "OPEN_POSITION", "stage": "AWAIT_ENTRY"}
    epos = pos + 1
    if epos >= n or int(c[epos]) != entry_cal:
        return {"status": "SUSPENDED_ENTRY"}
    if int(arr["tradestatus"][epos]) != 1:
        return {"status": "SUSPENDED_ENTRY"}
    if not bool(arr["flags_ok"][epos]):
        return {"status": "ST_UNKNOWN"}
    if bool(arr["is_st"][epos]):
        return {"status": "ST_ENTRY"}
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
    buy_detail = fee.cost("BUY", amount, entry_date, "stock")
    buy_fee = buy_detail.total

    target_cal = int(sig_cal) + h
    limit_down_days = 0
    delisted = False
    holding = False
    x = None
    if target_cal >= n_cal:
        if out_date is not None and pd.Timestamp(out_date) <= last_date and int(c[-1]) >= entry_cal:
            x = n - 1
            delisted = True
        else:
            holding = True
    else:
        x = int(np.searchsorted(c, target_cal, side="left"))
        if x >= n:
            if out_date is not None and pd.Timestamp(out_date) <= last_date:
                x = n - 1
                delisted = True
            else:
                holding = True
        if not holding:
            # identical to module_a_eval.simulate_trade: deferral loop also runs after a
            # delisted fallback to the last bar (counts a limit-down last bar once)
            while x < n and bool(arr["limit_down_close"][x]):
                limit_down_days += 1
                x += 1
                if x >= n:
                    if out_date is not None and pd.Timestamp(out_date) <= last_date:
                        x = n - 1
                        delisted = True
                        break
                    else:
                        holding = True
                        break

    if holding:
        return {
            "status": "OPEN_POSITION",
            "stage": "IN_POSITION",
            "code": None,
            "signal_cal": int(sig_cal),
            "entry_cal": int(entry_cal),
            "entry_date": entry_date.isoformat(),
            "entry_open_raw": raw_open,
            "entry_open_adj": adj_open,
            "shares": shares,
            "notional": amount,
            "buy_fee": buy_fee,
            "buy_fee_detail": asdict(buy_detail),
        }

    exit_cal = int(c[x])
    exit_date = pd.Timestamp(cal_dates[exit_cal]).date()
    exit_raw = float(arr["close"][x])
    exit_adj = float(arr["adj_close"][x])
    if not (np.isfinite(exit_raw) and np.isfinite(exit_adj)):
        return {"status": "BAD_PRICE"}
    proceeds = shares * exit_raw
    sell_detail = fee.cost("SELL", proceeds, exit_date, "stock")
    sell_fee = sell_detail.total
    gross = exit_adj / adj_open - 1.0
    net = (proceeds - sell_fee - amount - buy_fee) / (amount + buy_fee)
    pnl = proceeds - sell_fee - amount - buy_fee
    holding_days = exit_cal - entry_cal + 1
    mae_slice = arr["adj_low"][epos : x + 1]
    mae = float(np.nanmin(mae_slice) / adj_open - 1.0) if len(mae_slice) else float("nan")
    st_during = bool(np.any(arr["is_st"][epos : x + 1])) if len(mae_slice) else False
    if delisted:
        exit_reason = "DELISTED_EXIT"
    elif exit_cal > target_cal:
        exit_reason = "EXIT_DEFERRED"
    else:
        exit_reason = "EXIT_FIXED"
    return {
        "status": "EXECUTED",
        "code": None,
        "signal_cal": int(sig_cal),
        "entry_cal": int(entry_cal),
        "exit_cal": exit_cal,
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
        "buy_fee_detail": asdict(buy_detail),
        "sell_fee_detail": asdict(sell_detail),
        "gross": gross,
        "net": net,
        "pnl": pnl,
        "holding_days": holding_days,
        "exit_reason": exit_reason,
        "exit_deferred_days": max(0, exit_cal - target_cal),
        "limit_down_defer_days": limit_down_days,
        "mae": mae,
        "st_during_hold": st_during,
        "delisted": delisted,
    }


# ---------------------------------------------------------------------------
# Benchmarks (same construction as module_a_eval.Context.get_b_main)
# ---------------------------------------------------------------------------


def compute_fwd_net_by_wp(ctx: ForwardContext, h: int) -> np.ndarray:
    out = np.full(ctx.n_wp, np.nan, dtype=float)
    for code, wp_ids, code_pos in ctx._wp_groups:
        arr = ctx.by_code.get(code)
        if arr is None:
            continue
        net = stock_forward_net(arr, h, ctx.fee, ctx.p.budget, ctx.cal_dates, ctx.out_dates.get(code))
        out[wp_ids] = net[code_pos]
    return out


def compute_b_main(ctx: ForwardContext, h: int) -> np.ndarray:
    net = compute_fwd_net_by_wp(ctx, h)
    elig = ctx.wp_eligible & np.isfinite(net)
    sums = np.bincount(ctx.wp_week, weights=np.where(elig, net, 0.0), minlength=ctx.n_weeks)
    cnts = np.bincount(ctx.wp_week, weights=elig.astype(float), minlength=ctx.n_weeks)
    bm = np.full(ctx.n_weeks, np.nan, dtype=float)
    mask = cnts > 0
    bm[mask] = sums[mask] / cnts[mask]
    return bm


# ---------------------------------------------------------------------------
# Signal generation (mirrors frozen selection rules; records skipped rows too)
# ---------------------------------------------------------------------------


def _new_signal_row(
    variant: str,
    h: int,
    params_hash: str,
    code: str | None,
    signal_date: str,
    week_id: str,
    float_mcap: float | None,
    adv20: float | None,
    vol60: float | None,
) -> dict[str, Any]:
    underlying = code if code is not None else "NO_CANDIDATE"
    return {
        "signal_id": f"{variant}|H{h}|{signal_date}|{underlying}",
        "module": "Module A",
        "variant": variant,
        "H": int(h),
        "rule_id": variant,
        "params_hash": params_hash,
        "underlying": code,
        "signal_date": signal_date,
        "week_id": week_id,
        "cluster_week": week_id,
        "trigger": True,
        "status": None,
        "skip_reason": None,
        "exit_stage": None,
        "entry_date": None,
        "entry_price": None,
        "exit_date": None,
        "exit_price": None,
        "exit_reason": None,
        "shares": None,
        "entry_amount": None,
        "buy_fee": None,
        "sell_fee": None,
        "gross": None,
        "net": None,
        "pnl": None,
        "exit_deferred_days": None,
        "limit_down_defer_days": None,
        "mae": None,
        "st_during_hold": None,
        "delisted": None,
        "float_mcap": float_mcap,
        "adv20": adv20,
        "vol60": vol60,
    }


def _apply_outcome(row: dict[str, Any], oc: dict[str, Any]) -> None:
    st = oc.get("status", "UNKNOWN")
    if st == "EXECUTED":
        row.update(
            {
                "status": "EXECUTED",
                "exit_stage": "CLOSED",
                "entry_date": oc["entry_date"],
                "entry_price": oc["entry_open_raw"],
                "exit_date": oc["exit_date"],
                "exit_price": oc["exit_close_raw"],
                "exit_reason": oc["exit_reason"],
                "shares": oc["shares"],
                "entry_amount": oc["notional"],
                "buy_fee": oc["buy_fee"],
                "sell_fee": oc["sell_fee"],
                "gross": oc["gross"],
                "net": oc["net"],
                "pnl": oc["pnl"],
                "exit_deferred_days": oc["exit_deferred_days"],
                "limit_down_defer_days": oc["limit_down_defer_days"],
                "mae": oc["mae"],
                "st_during_hold": oc["st_during_hold"],
                "delisted": oc["delisted"],
            }
        )
    elif st == "OPEN_POSITION":
        row["status"] = "OPEN_POSITION"
        row["exit_stage"] = oc.get("stage")
        if oc.get("stage") == "IN_POSITION":
            row.update(
                {
                    "entry_date": oc["entry_date"],
                    "entry_price": oc["entry_open_raw"],
                    "shares": oc["shares"],
                    "entry_amount": oc["notional"],
                    "buy_fee": oc["buy_fee"],
                }
            )
    else:
        row["status"] = st
        row["skip_reason"] = st


def _generate_h3_series(
    ctx: ForwardContext,
    variant: str,
    h: int,
    p: EvalParams,
    params_hash: str,
    scope_weeks: list[int],
    ba: dict[str, np.ndarray],
    trig: np.ndarray,
    outcome_cache: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    liquidity = "exclude_bottom_20pct_adv20" if variant in H3_LIQUIDITY_VARIANTS else "none"
    h2 = ctx.wp_eligible & (ctx.wp_wrsi < p.rsi_w_threshold) & (ctx.wp_rsi_d > ctx.wp_rsi_d_p1) & (
        ctx.wp_mcap < p.cap_threshold
    )
    last_sig: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    outcomes: dict[str, dict[str, Any]] = {}
    sel_skip: Counter = Counter()
    n_trigger_weeks = 0
    for t in scope_weeks:
        if not bool(trig[t]):
            continue
        n_trigger_weeks += 1
        wdate = pd.Timestamp(ctx.week_dates[t])
        signal_date = wdate.date().isoformat()
        week_id = ctx.week_ids[t]
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand = idx[h2[idx]]
        if len(cand) == 0:
            sel_skip["NO_CANDIDATE"] += 1
            row = _new_signal_row(variant, h, params_hash, None, signal_date, week_id, None, None, None)
            row["status"] = "NO_CANDIDATE"
            row["skip_reason"] = "NO_CANDIDATE"
            rows.append(row)
            continue
        cand_f, adv_insuff = _liquidity_filter(ctx, cand, liquidity, p)
        if adv_insuff:
            sel_skip["ADV_INSUFFICIENT"] += int(adv_insuff)
        if len(cand_f) == 0:
            sel_skip["NO_CANDIDATE"] += 1
            row = _new_signal_row(variant, h, params_hash, None, signal_date, week_id, None, None, None)
            row["status"] = "NO_CANDIDATE"
            row["skip_reason"] = "NO_CANDIDATE"
            rows.append(row)
            continue
        order = np.lexsort((ctx.wp_code[cand_f], ctx.wp_mcap[cand_f]))
        ranked = cand_f[order[: p.top_n]]
        for wp_row in ranked:
            code = str(ctx.wp_code[wp_row])
            cal = int(ctx.wp_cal[wp_row])
            row = _new_signal_row(
                variant,
                h,
                params_hash,
                code,
                signal_date,
                week_id,
                float(ctx.wp_mcap[wp_row]),
                float(ctx.wp_adv20[wp_row]) if np.isfinite(ctx.wp_adv20[wp_row]) else None,
                float(ctx.wp_vol60[wp_row]) if np.isfinite(ctx.wp_vol60[wp_row]) else None,
            )
            if code in last_sig and cal <= last_sig[code] + h:
                sel_skip["HOLDING_WINDOW"] += 1
                row["status"] = "HOLDING_WINDOW"
                row["skip_reason"] = "HOLDING_WINDOW"
                rows.append(row)
                continue
            last_sig[code] = cal
            key = (code, cal, h)
            oc = outcome_cache.get(key)
            if oc is None:
                oc = ctx.trade(code, cal, h)
                outcome_cache[key] = oc
            _apply_outcome(row, oc)
            rows.append(row)
            outcomes[row["signal_id"]] = oc
    return {
        "rows": rows,
        "outcomes": outcomes,
        "selection_skip": dict(sel_skip),
        "n_trigger_weeks": n_trigger_weeks,
    }


def _generate_full_series(
    ctx: ForwardContext,
    variant: str,
    h: int,
    p: EvalParams,
    params_hash: str,
    scope_weeks: list[int],
    scope_mask: np.ndarray,
    outcome_cache: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    oversold = ctx.wp_eligible & (ctx.wp_wrsi < p.rsi_w_threshold)
    rev = oversold & (ctx.wp_rsi_d > ctx.wp_rsi_d_p1)
    if variant == "H1":
        base = oversold & (ctx.wp_mcap < p.cap_threshold)
    elif variant == "H2":
        base = rev & (ctx.wp_mcap < p.cap_threshold)
    elif variant == "H2-R1":
        base = rev & (ctx.wp_mcap < p.cap_threshold) & (ctx.wp_rsi_d_p1 > ctx.wp_rsi_d_p2)
    elif variant == "H2-R2":
        base = rev & (ctx.wp_mcap < p.cap_threshold) & (ctx.wp_adj_close > ctx.wp_adj_high_p1)
    else:
        raise ValueError(variant)
    raw_idx = np.flatnonzero(base & scope_mask[ctx.wp_week])
    rows: list[dict[str, Any]] = []
    outcomes: dict[str, dict[str, Any]] = {}
    sel_skip: Counter = Counter()
    signal_weeks: set[int] = set()
    if len(raw_idx) == 0:
        return {"rows": rows, "outcomes": outcomes, "selection_skip": {}, "n_trigger_weeks": 0}
    order = np.lexsort((ctx.wp_cal[raw_idx], ctx.wp_code[raw_idx]))
    raw_idx = raw_idx[order]
    last_sig: dict[str, int] = {}
    for wp_row in raw_idx:
        code = str(ctx.wp_code[wp_row])
        cal = int(ctx.wp_cal[wp_row])
        t = int(ctx.wp_week[wp_row])
        signal_weeks.add(t)
        row = _new_signal_row(
            variant,
            h,
            params_hash,
            code,
            pd.Timestamp(ctx.week_dates[t]).date().isoformat(),
            ctx.week_ids[t],
            float(ctx.wp_mcap[wp_row]),
            float(ctx.wp_adv20[wp_row]) if np.isfinite(ctx.wp_adv20[wp_row]) else None,
            float(ctx.wp_vol60[wp_row]) if np.isfinite(ctx.wp_vol60[wp_row]) else None,
        )
        if code in last_sig and cal <= last_sig[code] + h:
            sel_skip["SUPPRESSED_IN_POSITION"] += 1
            row["status"] = "SUPPRESSED_IN_POSITION"
            row["skip_reason"] = "SUPPRESSED_IN_POSITION"
            rows.append(row)
            continue
        last_sig[code] = cal
        key = (code, cal, h)
        oc = outcome_cache.get(key)
        if oc is None:
            oc = ctx.trade(code, cal, h)
            outcome_cache[key] = oc
        _apply_outcome(row, oc)
        rows.append(row)
        outcomes[row["signal_id"]] = oc
    return {
        "rows": rows,
        "outcomes": outcomes,
        "selection_skip": dict(sel_skip),
        "n_trigger_weeks": len(signal_weeks),
    }


# ---------------------------------------------------------------------------
# Forward portfolio simulation (account NAV_adj, C, P, max positions, PIT cash)
# ---------------------------------------------------------------------------


def simulate_forward_portfolio(
    ctx: ForwardContext,
    variant: str,
    h: int,
    p: EvalParams,
    signal_rows: list[dict[str, Any]],
    outcomes_by_signal: dict[str, dict[str, Any]],
    start_cal: int,
    cash_rate_daily: np.ndarray,
) -> dict[str, Any]:
    skip: Counter = Counter()
    by_entry: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    n_pending_entry = 0
    for row in signal_rows:
        st = row["status"]
        oc = outcomes_by_signal.get(row["signal_id"])
        if st == "EXECUTED" or (st == "OPEN_POSITION" and row.get("exit_stage") == "IN_POSITION"):
            ec = int(oc["entry_cal"])
            if start_cal <= ec <= ctx.n_cal - 1:
                by_entry.setdefault(ec, []).append((row, oc))
        elif st == "OPEN_POSITION" and row.get("exit_stage") == "AWAIT_ENTRY":
            n_pending_entry += 1
        else:
            skip[st] += 1
    for d in by_entry:
        by_entry[d].sort(
            key=lambda x: (
                x[0]["float_mcap"] if x[0]["float_mcap"] is not None else float("inf"),
                x[0]["underlying"] or "",
            )
        )

    cash = float(p.initial_cash)
    positions: dict[str, dict[str, Any]] = {}
    realized_pnl = 0.0
    cum_interest = 0.0
    trades: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = []
    max_concurrent = 0
    trade_seq = 0
    n_closed = 0
    for d in range(start_cal, ctx.n_cal):
        for row, oc in by_entry.get(d, []):
            code = str(row["underlying"])
            if code in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if len(positions) >= p.max_positions:
                skip["MAX_POSITIONS"] += 1
                continue
            need = float(oc["notional"]) + float(oc["buy_fee"])
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            max_concurrent = max(max_concurrent, len(positions) + 1)
            trade_seq += 1
            bd = oc.get("buy_fee_detail") or {}
            trades.append(
                {
                    "trade_id": f"{variant}|H{h}|T{trade_seq:06d}",
                    "signal_id": row["signal_id"],
                    "variant": variant,
                    "H": int(h),
                    "code": code,
                    "side": "BUY",
                    "date": oc["entry_date"],
                    "price": float(oc["entry_open_raw"]),
                    "shares": int(oc["shares"]),
                    "amount": float(oc["notional"]),
                    "commission": float(bd.get("commission", 0.0)),
                    "stamp": float(bd.get("stamp", 0.0)),
                    "transfer": float(bd.get("transfer", 0.0)),
                    "slippage": float(bd.get("slippage", 0.0)),
                    "fees_total": float(oc["buy_fee"]),
                    "cash_flow": -need,
                    "exit_reason": None,
                    "pnl": None,
                }
            )
            positions[code] = {
                "code": code,
                "signal_id": row["signal_id"],
                "shares": int(oc["shares"]),
                "entry_amount": float(oc["notional"]),
                "entry_adj": float(oc["entry_open_adj"]),
                "entry_cal": int(oc["entry_cal"]),
                "exit_cal": int(oc["exit_cal"]) if row["status"] == "EXECUTED" else None,
                "exit_raw": float(oc["exit_close_raw"]) if row["status"] == "EXECUTED" else None,
                "sell_fee": float(oc["sell_fee"]) if row["status"] == "EXECUTED" else None,
                "pnl": float(oc["pnl"]) if row["status"] == "EXECUTED" else None,
                "exit_reason": oc.get("exit_reason") if row["status"] == "EXECUTED" else None,
                "last_adj": float(oc["entry_open_adj"]),
                "entry_date": row["entry_date"],
                "exit_date": row.get("exit_date"),
                "buy_fee": float(oc["buy_fee"]),
            }
        # exits at close
        for code in list(positions.keys()):
            pos = positions[code]
            if pos["exit_cal"] is not None and d == pos["exit_cal"]:
                proceeds = pos["shares"] * pos["exit_raw"]
                cash += proceeds - pos["sell_fee"]
                realized_pnl += pos["pnl"]
                n_closed += 1
                trade_seq += 1
                oc = outcomes_by_signal[pos["signal_id"]]
                sd = oc.get("sell_fee_detail") or {}
                trades.append(
                    {
                        "trade_id": f"{variant}|H{h}|T{trade_seq:06d}",
                        "signal_id": pos["signal_id"],
                        "variant": variant,
                        "H": int(h),
                        "code": code,
                        "side": "SELL",
                        "date": pos["exit_date"],
                        "price": pos["exit_raw"],
                        "shares": pos["shares"],
                        "amount": proceeds,
                        "commission": float(sd.get("commission", 0.0)),
                        "stamp": float(sd.get("stamp", 0.0)),
                        "transfer": float(sd.get("transfer", 0.0)),
                        "slippage": float(sd.get("slippage", 0.0)),
                        "fees_total": float(pos["sell_fee"]),
                        "cash_flow": proceeds - pos["sell_fee"],
                        "exit_reason": pos["exit_reason"],
                        "pnl": pos["pnl"],
                    }
                )
                del positions[code]
        # mark remaining positions at latest known adj close (forward-filled on suspension)
        for code, pos in positions.items():
            arr = ctx.by_code.get(code)
            if arr is not None:
                c = arr["cal_idx"]
                k = int(np.searchsorted(c, d))
                if k < len(c) and int(c[k]) == d:
                    pos["last_adj"] = float(arr["adj_close"][k])
        invested = sum(pos["entry_amount"] * pos["last_adj"] / pos["entry_adj"] for pos in positions.values())
        rate = float(cash_rate_daily[d]) if d < len(cash_rate_daily) else 0.0
        interest = cash * rate
        cash += interest
        cum_interest += interest
        nav = cash + invested
        nav_rows.append(
            {
                "variant": variant,
                "H": int(h),
                "date": pd.Timestamp(ctx.cal_dates[d]).date().isoformat(),
                "nav_adj": nav,
                "nav_account": None,
                "cash": cash,
                "invested": invested,
                "exposure": invested / nav if nav > 0 else 0.0,
                "n_positions": len(positions),
                "trading_pnl": nav - p.initial_cash - cum_interest,
                "cash_interest_cum": cum_interest,
                "cum_return": nav / p.initial_cash - 1.0,
            }
        )
    summary = summarize_forward_nav(nav_rows, p, max_concurrent, len(positions), realized_pnl, skip, n_closed)
    return {"trades": trades, "nav_rows": nav_rows, "skip": skip, "summary": summary, "pending_entry_signals": n_pending_entry}


def summarize_forward_nav(
    nav_rows: list[dict[str, Any]],
    p: EvalParams,
    max_concurrent: int,
    n_open: int,
    realized_pnl: float,
    skip: Counter,
    n_closed: int = 0,
) -> dict[str, Any]:
    if not nav_rows:
        return {
            "n_days": 0,
            "nav_start": None,
            "final_nav": None,
            "total_return": None,
            "cagr_nav": None,
            "cagr_reference_only": True,
            "mdd_nav": None,
            "calmar": None,
            "u": None,
            "max_concurrent": 0,
            "n_closed_trades": int(n_closed),
            "n_open_positions": 0,
            "realized_pnl": 0.0,
            "skip_reasons": {},
        }
    navs = np.asarray([r["nav_adj"] for r in nav_rows], dtype=float)
    invested = np.asarray([r["invested"] for r in nav_rows], dtype=float)
    n_days = len(navs) - 1
    total_return = float(navs[-1] / navs[0] - 1.0)
    cagr_v = float(cagr(navs[0], navs[-1], n_days, TRADING_DAYS)) if n_days > 0 and navs[0] > 0 else None
    mdd = float(max_drawdown(navs))
    calmar_v = float(cagr_v / abs(mdd)) if cagr_v is not None and mdd != 0 else None
    u = float((invested / p.initial_cash).mean())
    return {
        "n_days": int(n_days),
        "nav_start": float(navs[0]),
        "final_nav": float(navs[-1]),
        "total_return": total_return,
        "cagr_nav": cagr_v,
        "cagr_reference_only": bool(n_days < TRADING_DAYS),
        "mdd_nav": mdd,
        "calmar": calmar_v,
        "u": u,
        "max_concurrent": int(max_concurrent),
        "n_closed_trades": int(n_closed),
        "n_open_positions": int(n_open),
        "realized_pnl": float(realized_pnl),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
    }


# ---------------------------------------------------------------------------
# Statistical summarization (descriptive forward evidence only)
# ---------------------------------------------------------------------------


def summarize_forward_events(sub: pd.DataFrame, p: EvalParams, n_boot: int | None = None) -> dict[str, Any]:
    empty = {
        "n_events": 0,
        "n_clusters": 0,
        "mean_return_net": None,
        "mean_E_main": None,
        "E_main_ci95": [None, None],
        "win_H": None,
        "win_excess": None,
        "profit_factor": None,
        "payoff": None,
        "cvar5": None,
        "max_loss": None,
        "mde": None,
        "tier": "Tier C",
    }
    if sub is None or len(sub) == 0:
        return empty
    nets = pd.to_numeric(sub["return_net"], errors="coerce").to_numpy(dtype=float)
    em = pd.to_numeric(sub["E_main"], errors="coerce").to_numpy(dtype=float)
    cw = sub["cluster_week"].astype(str).to_numpy()
    ok_net = np.isfinite(nets)
    ok_e = np.isfinite(em)
    n_events = int(len(sub))
    n_clusters = int(len(set(cw.tolist())))
    mean_net = float(nets[ok_net].mean()) if ok_net.any() else None
    mean_e = float(em[ok_e].mean()) if ok_e.any() else None
    ci_lo = ci_hi = None
    if ok_e.any():
        _m, ci_lo, ci_hi = fast_bootstrap_mean(em[ok_e], cw[ok_e], n_boot=n_boot or p.n_boot, seed=p.seed)
    sigma = float(np.std(em[ok_e], ddof=1)) if ok_e.sum() > 1 else float("nan")
    mde_v = float(mde(sigma, n_clusters)) if n_clusters > 0 and np.isfinite(sigma) else None
    tier = tier_for(n_clusters, mde_v) if mde_v is not None else ("Tier C" if n_clusters < 10 else None)
    return {
        "n_events": n_events,
        "n_clusters": n_clusters,
        "mean_return_net": mean_net,
        "mean_E_main": mean_e,
        "E_main_ci95": [ci_lo, ci_hi],
        "win_H": float((nets[ok_net] > 0).mean()) if ok_net.any() else None,
        "win_excess": float((em[ok_e] > 0).mean()) if ok_e.any() else None,
        "profit_factor": float(profit_factor(nets[ok_net])) if ok_net.any() else None,
        "payoff": float(payoff_ratio(nets[ok_net])) if ok_net.any() else None,
        "cvar5": float(cvar(nets[ok_net], 0.05)) if ok_net.any() else None,
        "max_loss": float(nets[ok_net].min()) if ok_net.any() else None,
        "mde": mde_v,
        "tier": tier,
    }


# ---------------------------------------------------------------------------
# Implementation Validation checks
# ---------------------------------------------------------------------------


def _chk(name: str, status: str, detail: Any = None) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": _jsonable(detail)}


def _run_impl_checks(
    ctx: ForwardContext,
    p: EvalParams,
    params_hash_recomputed: str,
    config_meta: dict[str, Any],
    signal_df: pd.DataFrame,
    event_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    nav_df: pd.DataFrame,
    breadth_df: pd.DataFrame,
    dq: dict[str, Any],
    scope_info: dict[str, Any],
    start_ts: pd.Timestamp,
    asof_ts: pd.Timestamp,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    fw_cols = ["code", "date", "open", "close", "adj_open", "adj_close", "float_shares", "float_mcap", "ipo_date", "is_st", "flags_ok", "tradestatus", "limit_up_open", "one_word_board", "limit_down_close"]
    checks.append(
        _chk(
            "frozen_config_hash",
            "PASS" if config_meta.get("params_hash_verified") else "FAIL",
            {
                "recorded": config_meta.get("params_hash_recorded", config_meta.get("params_hash")),
                "recomputed": params_hash_recomputed,
                "spec": config_meta.get("spec"),
                "rule_code_version": config_meta.get("code_version"),
            },
        )
    )
    checks.append(
        _chk(
            "panel_columns_complete",
            "PASS" if not dq.get("missing_columns") else "FAIL",
            {"missing_columns": dq.get("missing_columns"), "required": REQUIRED_PANEL_COLUMNS},
        )
    )
    checks.append(
        _chk(
            "no_duplicate_code_date",
            "PASS" if dq.get("duplicate_code_date", 1) == 0 else "FAIL",
            {"duplicate_code_date": dq.get("duplicate_code_date")},
        )
    )
    staleness = int((asof_ts - ctx.data_max).days) if pd.notna(ctx.data_max) else None
    checks.append(
        _chk(
            "data_freshness",
            "PASS" if staleness is not None and 0 <= staleness <= 12 else "FAIL",
            {"asof": str(asof_ts.date()), "data_max": str(ctx.data_max.date()) if pd.notna(ctx.data_max) else None, "staleness_days": staleness, "max_allowed_days": 12},
        )
    )
    if ctx.forward_rows > 0:
        checks.append(
            _chk(
                "flags_ok_coverage_forward",
                "PASS" if (ctx.forward_flags_ok_ratio is not None and ctx.forward_flags_ok_ratio >= 0.99) else "FAIL",
                {"forward_rows": ctx.forward_rows, "forward_codes": ctx.forward_codes, "flags_ok_ratio": ctx.forward_flags_ok_ratio, "threshold": 0.99},
            )
        )
    else:
        checks.append(_chk("flags_ok_coverage_forward", "NA", {"reason": "no forward rows (data_max < start)"}))

    # breadth invariants (only if scope weeks exist)
    if len(breadth_df):
        b = breadth_df
        inv_ok = bool(
            ((b["n_oversold"] >= 0) & (b["n_oversold"] <= b["n_eligible"])).all()
            and ((b["n_reversal"] >= 0) & (b["n_reversal"] <= b["n_oversold"])).all()
            and ((b["n_h2"] >= 0) & (b["n_h2"] <= b["n_reversal"])).all()
        )
        trig_ok = (
            (b["trigger_H3-A"].to_numpy(bool) == (b["n_h2"].to_numpy() >= p.h3_count)).all()
            and (b["trigger_H3-R"].to_numpy(bool) == (b["candidate_ratio"].to_numpy() >= p.h3_ratio)).all()
            and (b["trigger_H3-M"].to_numpy(bool) == (b["oversold_ratio"].to_numpy() >= p.h3_oversold_ratio)).all()
            and (
                b["trigger_H3-MR"].to_numpy(bool)
                == ((b["oversold_ratio"].to_numpy() >= p.h3_oversold_ratio) & (b["reversal_ratio"].to_numpy() >= p.h3_reversal_ratio))
            ).all()
        )
        checks.append(
            _chk(
                "breadth_and_trigger_consistency",
                "PASS" if (inv_ok and trig_ok) else "FAIL",
                {"n_weeks": int(len(b)), "count_invariants_ok": inv_ok, "trigger_thresholds_ok": trig_ok},
            )
        )
    else:
        checks.append(_chk("breadth_and_trigger_consistency", "NA", {"reason": "no completed forward weeks"}))

    # signals
    if len(signal_df) or len(breadth_df):
        status_ok = bool(signal_df["status"].isin(ALL_STATUSES).all()) if len(signal_df) else True
        no_null = bool(signal_df["status"].notna().all()) if len(signal_df) else True
        dup_sid = int(signal_df["signal_id"].duplicated().sum()) if len(signal_df) else 0
        checks.append(
            _chk(
                "signal_log_status_complete",
                "PASS" if (status_ok and no_null and dup_sid == 0) else "FAIL",
                {"n_rows": int(len(signal_df)), "status_valid": status_ok, "status_not_null": no_null, "duplicate_signal_id": dup_sid, "status_counts": signal_df["status"].value_counts().to_dict() if len(signal_df) else {}},
            )
        )
        executed_ids = set(signal_df.loc[signal_df["status"] == "EXECUTED", "signal_id"]) if len(signal_df) else set()
        event_ids = set(event_df["signal_id"]) if len(event_df) else set()
        checks.append(
            _chk(
                "executed_signals_match_event_log",
                "PASS" if executed_ids == event_ids else "FAIL",
                {"n_executed_signals": len(executed_ids), "n_events": len(event_ids), "missing_events": len(executed_ids - event_ids), "orphan_events": len(event_ids - executed_ids)},
            )
        )
        # entry price / shares / fee / net identities (traded rows only)
        traded = signal_df[signal_df["status"].isin(["EXECUTED", "OPEN_POSITION"]) & signal_df["entry_price"].notna()] if len(signal_df) else signal_df
        if len(traded):
            ep = pd.to_numeric(traded["entry_price"], errors="coerce").to_numpy(float)
            sh = pd.to_numeric(traded["shares"], errors="coerce").to_numpy(float)
            amt = pd.to_numeric(traded["entry_amount"], errors="coerce").to_numpy(float)
            shares_ok = bool(np.isfinite(ep).all() and (ep > 0).all()) and bool(
                (sh == np.floor(p.budget / (ep * 100.0)) * 100).all()
            ) and bool((sh >= 100).all()) and bool((sh.astype(np.int64) % 100 == 0).all())
            amount_ok = bool(np.allclose(amt, sh * ep, atol=1e-6))
            ex_rows = signal_df[signal_df["status"] == "EXECUTED"] if len(signal_df) else signal_df
            net_ok = True
            if len(ex_rows):
                xp = pd.to_numeric(ex_rows["exit_price"], errors="coerce").to_numpy(float)
                sh2 = pd.to_numeric(ex_rows["shares"], errors="coerce").to_numpy(float)
                amt2 = pd.to_numeric(ex_rows["entry_amount"], errors="coerce").to_numpy(float)
                bf2 = pd.to_numeric(ex_rows["buy_fee"], errors="coerce").to_numpy(float)
                sf2 = pd.to_numeric(ex_rows["sell_fee"], errors="coerce").to_numpy(float)
                net2 = pd.to_numeric(ex_rows["net"], errors="coerce").to_numpy(float)
                rec = (sh2 * xp - sf2 - amt2 - bf2) / (amt2 + bf2)
                net_ok = bool(np.allclose(rec, net2, atol=1e-9, rtol=1e-9))
            checks.append(
                _chk(
                    "trade_arithmetic_identities",
                    "PASS" if (shares_ok and amount_ok and net_ok) else "FAIL",
                    {"n_traded_rows": int(len(traded)), "n_executed_rows": int(len(ex_rows)), "shares_from_budget_ok": shares_ok, "entry_amount_eq_shares_price": amount_ok, "net_recompute_ok": net_ok},
                )
            )
        else:
            checks.append(_chk("trade_arithmetic_identities", "NA", {"reason": "no traded rows yet"}))
    else:
        checks.append(_chk("signal_log_status_complete", "NA", {"reason": "no forward signals"}))
        checks.append(_chk("executed_signals_match_event_log", "NA", {"reason": "no forward signals"}))
        checks.append(_chk("trade_arithmetic_identities", "NA", {"reason": "no forward signals"}))

    # timeliness / no-lookahead (only rows that exist)
    if len(signal_df):
        cal = ctx.cal_dates
        sig_ts = pd.to_datetime(signal_df["signal_date"]).to_numpy("datetime64[ns]")
        date_ok = bool((sig_ts >= np.datetime64(start_ts)) .all() and (sig_ts <= np.datetime64(asof_ts)).all())
        week_ok = set(signal_df["signal_date"]).issubset(set(pd.Series(ctx.week_dates).dt.date.astype(str).tolist()))
        ex_rows = signal_df[signal_df["entry_date"].notna()]
        entry_ok = True
        if len(ex_rows):
            for sd, ed in zip(ex_rows["signal_date"], ex_rows["entry_date"]):
                i = int(np.searchsorted(cal, np.datetime64(sd)))
                next_day = pd.Timestamp(cal[i + 1]).date().isoformat() if i + 1 < len(cal) else None
                if next_day != ed:
                    entry_ok = False
                    break
        exit_ok = True
        ex = signal_df[signal_df["status"] == "EXECUTED"]
        if len(ex):
            ed = pd.to_datetime(ex["exit_date"])
            en = pd.to_datetime(ex["entry_date"])
            delisted_mask = ex["delisted"].fillna(False).astype(bool)
            exit_ok = bool(
                (ed >= en).all()
                and (ed <= ctx.data_max).all()
                and ((ed > en) | delisted_mask).all()
            )
        checks.append(
            _chk(
                "timeliness_no_lookahead",
                "PASS" if (date_ok and week_ok and entry_ok and exit_ok) else "FAIL",
                {"signal_dates_in_forward_window": date_ok, "signal_dates_are_week_last": week_ok, "entry_is_next_trading_day": entry_ok, "exit_after_entry_and_known": exit_ok, "signal_date_min": str(signal_df["signal_date"].min()), "signal_date_max": str(signal_df["signal_date"].max())},
            )
        )
    else:
        checks.append(_chk("timeliness_no_lookahead", "NA", {"reason": "no forward signals"}))

    # portfolio ledger / nav reconciliation
    if len(nav_df):
        recon_ok = True
        details = []
        for (variant, hh), g in nav_df.groupby(["variant", "H"], sort=True):
            g = g.sort_values("date")
            nav_ok = bool(np.allclose(g["nav_adj"].to_numpy(float), g["cash"].to_numpy(float) + g["invested"].to_numpy(float), atol=1e-6))
            tl = trade_df[(trade_df["variant"] == variant) & (trade_df["H"] == hh)] if len(trade_df) else trade_df
            cash_flow_sum = float(pd.to_numeric(tl["cash_flow"], errors="coerce").sum()) if len(tl) else 0.0
            final_cash = float(g["cash"].iloc[-1])
            interest = float(g["cash_interest_cum"].iloc[-1])
            expected_cash = float(p.initial_cash) + cash_flow_sum + interest
            cash_ok = abs(final_cash - expected_cash) <= 1e-4
            # contiguity: every trading day from start date to data_max present once
            if len(g) != len(ctx.cal_dates) - int(np.searchsorted(ctx.cal_dates, np.datetime64(g["date"].iloc[0]))):
                contig_ok = False
            else:
                contig_ok = True
            series_ok = nav_ok and cash_ok and contig_ok
            recon_ok = recon_ok and series_ok
            details.append({"variant": variant, "H": int(hh), "n_days": int(len(g)), "nav_eq_cash_plus_invested": nav_ok, "cash_reconciles_ledger_and_interest": cash_ok, "calendar_contiguous": contig_ok})
        checks.append(
            _chk(
                "nav_ledger_reconciliation",
                "PASS" if recon_ok else "FAIL",
                {"n_series": len(details), "all_ok": recon_ok, "series": details},
            )
        )
    else:
        checks.append(_chk("nav_ledger_reconciliation", "NA", {"reason": "no forward nav rows"}))

    checks.append(
        _chk(
            "cash_rate_pit",
            "PASS" if ctx.cash_info.get("n_missing_before_first", 1) == 0 else "FAIL",
            {
                "source": ctx.cash_info.get("source"),
                "last_rate_date_in_cache": ctx.cash_info.get("last_rate_date"),
                "ffill_days_on_full_calendar": ctx.cash_info.get("n_ffill_days"),
                "note": "backward merge_asof only; ffill after cache end is disclosed and O-9 pending",
            },
        )
    )
    return checks


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "NA"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(f):
        return "NA"
    return f"{f * 100:.{digits}f}%"


def _write_report_md(path: Path, report: dict[str, Any]) -> None:
    meta = report["meta"]
    st = report["status"]
    lines: list[str] = []
    lines.append("# 2027 前瞻记录报告（SPEC-v1.4 Phase 5 / P5）")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(f"- 代码版本：`{meta['code_version']}`；复现命令：`{meta['reproduce']}`")
    lines.append(f"- 前瞻起点：{meta['start']}；评估截点 asof：{meta['asof']}；数据末日：{meta['data_max']}")
    lines.append(f"- 冻结配置：`{meta['config_path']}`；params_hash：`{meta['params_hash']}`（校验通过={report['frozen_config']['params_hash_verified']}）")
    lines.append("")
    lines.append("## 1. 状态总览（两条验证轨道严格分离）")
    lines.append("")
    lines.append(f"- **Implementation Validation**：`{st['implementation_status']}`")
    lines.append(f"- **Statistical Validation**：`{st['statistical_status']}`（已观察 {st['elapsed_months']:.1f} 月；独立触发周 {st['independent_trigger_weeks']}，已完成交易 {st['n_closed_events_primary']}；阈值：≥24 月且（≥5 独立触发周 或 ≥15 交易））")
    lines.append(f"- 综合状态：`{st['overall']}`")
    lines.append("")
    lines.append("## 2. 冻结配置校验")
    lines.append("")
    fc = report["frozen_config"]
    lines.append(f"- spec：{fc['spec']}；规则代码版本：{fc['code_version']}；记录 hash：`{fc['params_hash']}`；重算 hash：`{fc['recomputed_params_hash']}`")
    key_params = {k: fc["params"].get(k) for k in ("rsi_w", "rsi_w_threshold", "rsi_d", "cap_threshold", "h_main", "h_confirm", "h3_count", "h3_ratio", "h3_oversold_ratio", "h3_reversal_ratio", "top_n", "adv20_drop", "budget", "initial_cash", "max_positions")}
    lines.append(f"- 关键参数（冻结，不得因结果修改）：`{json.dumps(key_params, ensure_ascii=False)}`")
    lines.append("")
    lines.append("## 3. 数据与时间边界（fail-closed）")
    lines.append("")
    w = report["forward_window"]
    lines.append(f"- 面板：{meta['panel_path']}（SHA-256 `{meta['panel_sha256']}`）；行数 {w['panel_rows']:,}；区间 {w['panel_date_start']} ~ {w['panel_date_end']}")
    lines.append(f"- 前瞻窗口内行数：{w['forward_rows']:,}；已完成可评估周：{w['n_evaluated_weeks']}（{w['evaluated_week_first']} ~ {w['evaluated_week_last']}）；未确认完整周：{w['n_pending_incomplete_weeks']}")
    if w["pending_incomplete_weeks"]:
        lines.append(f"- 待确认周（保守不顺延判定）：{json.dumps(w['pending_incomplete_weeks'], ensure_ascii=False)}")
    lines.append(f"- 现金利率：{report['cash_rate']['source']}；缓存最后利率日 {report['cash_rate']['last_rate_date']}；前瞻窗口内沿用（ffill）天数 {report['cash_rate']['ffill_days_in_window']}")
    lines.append(f"- regime：{report['regime']['note']}；前瞻周覆盖率 {_pct(report['regime']['coverage_in_window'])}")
    lines.append("")
    lines.append("## 4. Implementation Validation（逐项检查）")
    lines.append("")
    lines.append("| 检查 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for c in report["implementation_validation"]["checks"]:
        detail = c.get("detail")
        if isinstance(detail, (dict, list)):
            detail_s = json.dumps(detail, ensure_ascii=False)
            if len(detail_s) > 220:
                detail_s = detail_s[:217] + "..."
        else:
            detail_s = "" if detail is None else str(detail)
        lines.append(f"| {c['check']} | {c['status']} | {detail_s.replace('|', '/')} |")
    lines.append("")
    lines.append("## 5. 信号与跳过原因分布（按 variant/H）")
    lines.append("")
    lines.append("| 变体 | H | 触发周 | 信号行 | EXECUTED | OPEN | 跳过合计 | 跳过原因分布 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for key, s in report["signal_summary"].items():
        var, hh = key.split("|H")
        skip_dist = {k: v for k, v in s["status_counts"].items() if k in SKIP_STATUSES}
        lines.append(
            f"| {var} | {hh} | {s['n_trigger_weeks']} | {s['n_rows']} | {s['status_counts'].get('EXECUTED', 0)} | {s['status_counts'].get('OPEN_POSITION', 0)} | {sum(skip_dist.values())} | {json.dumps(skip_dist, ensure_ascii=False)} |"
        )
    lines.append("")
    lines.append("## 6. 事件汇总（信号级、已完成事件，H=60 主口径 / H=45 确认口径）")
    lines.append("")
    lines.append("| 变体 | H | 事件 | 簇 | mean(net) | mean(E_main) | E_main 95% CI | win_H | win_excess | PF | payoff | CVaR5 | MDE | Tier |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for key, s in report["event_summary"].items():
        var, hh = key.split("|H")
        ci = s.get("E_main_ci95") or [None, None]
        lines.append(
            f"| {var} | {hh} | {s['n_events']} | {s['n_clusters']} | {_pct(s['mean_return_net'])} | {_pct(s['mean_E_main'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | {_pct(s['win_H'])} | {_pct(s['win_excess'])} | {s['profit_factor'] if s['profit_factor'] is not None else 'NA'} | {s['payoff'] if s['payoff'] is not None else 'NA'} | {_pct(s['cvar5'])} | {_pct(s['mde'])} | {s['tier']} |"
        )
    lines.append("")
    lines.append("## 7. 组合 NAV（NAV_adj only；C=20 万，P=1 万，并发≤20，PIT 现金利率）")
    lines.append("")
    lines.append("| 变体 | H | 已完成交易 | 未平仓 | 期末 NAV | 累计收益 | CAGR_NAV | MDD_NAV | u | 并发峰值 | 备注 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for key, s in report["portfolio_summary"].items():
        var, hh = key.split("|H")
        if s["n_days"] == 0:
            lines.append(f"| {var} | {hh} | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |")
            continue
        note = "不足 1 年，年化仅参考" if s["cagr_reference_only"] else ""
        lines.append(
            f"| {var} | {hh} | {s.get('n_closed_trades', 0)} | {s['n_open_positions']} | {s['final_nav']:.2f} | {_pct(s['total_return'])} | {_pct(s['cagr_nav'])} | {_pct(s['mdd_nav'])} | {_pct(s['u'])} | {s['max_concurrent']} | {note} |"
        )
    lines.append("")
    lines.append("## 8. Statistical Validation")
    lines.append("")
    sv = report["statistical_validation"]
    lines.append(f"- 状态：`{sv['status']}`；已观察 {sv['elapsed_months']:.2f} 月；主基线（{sv['primary_baseline']}）独立触发周 {sv['independent_trigger_weeks']}，已完成交易 {sv['n_closed_events_primary']}")
    lines.append(f"- 阈值：{json.dumps(sv['thresholds'], ensure_ascii=False)}；达标：{sv['threshold_met']}")
    lines.append(f"- 说明：{sv['note']}")
    if sv.get("evaluable_summaries"):
        lines.append("")
        lines.append("| 变体 | H | 事件 | 簇 | mean(E_main) | 95% CI | win_H | win_excess | MDE | Tier |")
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---|")
        for key, s in sv["evaluable_summaries"].items():
            var, hh = key.split("|H")
            ci = s.get("E_main_ci95") or [None, None]
            lines.append(
                f"| {var} | {hh} | {s['n_events']} | {s['n_clusters']} | {_pct(s['mean_E_main'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | {_pct(s['win_H'])} | {_pct(s['win_excess'])} | {_pct(s['mde'])} | {s['tier']} |"
            )
    lines.append("")
    lines.append("## 9. 产物与复现")
    lines.append("")
    lines.append("| 文件 | 行数 | SHA-256 |")
    lines.append("|---|---:|---|")
    for o in report["outputs"]:
        lines.append(f"| `{o['file']}` | {o['rows']} | `{o['sha256']}` |")
    lines.append("")
    lines.append("## 10. 限制与口径")
    lines.append("")
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------


def record_forward(
    panel: pd.DataFrame,
    p: EvalParams,
    params_hash: str,
    config_meta: dict[str, Any] | None = None,
    start: str | pd.Timestamp = "2027-01-01",
    asof: str | pd.Timestamp | None = None,
    out_dir: str | Path | None = None,
    variants: list[str] | None = None,
    hs: list[int] | None = None,
    n_boot: int | None = None,
    panel_sha: str | None = None,
    panel_path: str | None = None,
    panel_rows_raw: int | None = None,
    duplicate_code_date: int | None = None,
    missing_columns: list[str] | None = None,
    assume_sorted: bool = False,
    write: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    variants = list(variants) if variants else list(ALL_VARIANTS)
    hs = list(hs) if hs is not None else [int(p.h_main), int(p.h_confirm)]
    start_ts = pd.Timestamp(start).normalize()
    asof_ts = pd.Timestamp(asof).normalize() if asof is not None else pd.Timestamp(date.today())

    if not pd.api.types.is_datetime64_any_dtype(panel["date"]):
        panel = panel.assign(date=pd.to_datetime(panel["date"]))
    if not assume_sorted:
        panel = panel.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    if panel["date"].max() > asof_ts:
        panel = panel[panel["date"] <= asof_ts].reset_index(drop=True)
    if duplicate_code_date is None:
        duplicate_code_date = int(panel.duplicated(subset=["code", "date"]).sum())
    if panel_rows_raw is None:
        panel_rows_raw = int(len(panel))
    if missing_columns is None:
        missing_columns = [c for c in REQUIRED_PANEL_COLUMNS if c not in panel.columns]

    ctx = ForwardContext(panel, p, start_ts, asof_ts, verbose=verbose)
    del panel
    if verbose:
        print(
            f"forward context ready: rows={ctx.n_rows} codes={len(ctx.by_code)} cal={ctx.n_cal} "
            f"weeks={ctx.n_weeks} data_max={ctx.data_max.date()} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    data_max = ctx.data_max
    complete_flags = np.array([week_is_complete(wd, data_max) for wd in ctx.week_dates], dtype=bool)
    in_window_dates = (ctx.week_dates >= np.datetime64(start_ts)) & (ctx.week_dates <= np.datetime64(asof_ts))
    scope_mask = in_window_dates & complete_flags
    scope_weeks = np.flatnonzero(scope_mask).tolist()
    pending_weeks = [
        {"week_id": ctx.week_ids[i], "week_last_date": pd.Timestamp(ctx.week_dates[i]).date().isoformat(), "reason": "awaiting_next_week_or_friday_bar"}
        for i in np.flatnonzero(in_window_dates & ~complete_flags).tolist()
    ]

    # breadth (whole panel arrays; log only evaluated forward weeks)
    elig = ctx.wp_eligible
    oversold = elig & (ctx.wp_wrsi < p.rsi_w_threshold)
    reversal = oversold & (ctx.wp_rsi_d > ctx.wp_rsi_d_p1)
    h2 = reversal & (ctx.wp_mcap < p.cap_threshold)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    triggers = {v: _trigger_from_arrays(v, ba, p) for v in H3_VARIANTS}
    breadth_rows: list[dict[str, Any]] = []
    for t in scope_weeks:
        row = {
            "week_id": ctx.week_ids[t],
            "date": pd.Timestamp(ctx.week_dates[t]).date().isoformat(),
            "n_eligible": int(ba["n_eligible"][t]),
            "n_oversold": int(ba["n_oversold"][t]),
            "n_reversal": int(ba["n_reversal"][t]),
            "n_h2": int(ba["n_h2"][t]),
            "oversold_ratio": float(ba["oversold_ratio"][t]) if np.isfinite(ba["oversold_ratio"][t]) else None,
            "reversal_ratio": float(ba["reversal_ratio"][t]) if np.isfinite(ba["reversal_ratio"][t]) else None,
            "candidate_ratio": float(ba["candidate_ratio"][t]) if np.isfinite(ba["candidate_ratio"][t]) else None,
            "regime": str(ctx.regime_weekly[t]),
            "week_complete_for_evaluation": True,
        }
        for v in H3_VARIANTS:
            row[f"trigger_{v}"] = bool(triggers[v][t])
        breadth_rows.append(row)
    breadth_df = pd.DataFrame(breadth_rows, columns=BREADTH_COLUMNS)

    # signals & events
    b_main_by_h: dict[int, np.ndarray] = {}
    outcome_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
    signal_rows_all: list[dict[str, Any]] = []
    event_rows_all: list[dict[str, Any]] = []
    outcomes_by_signal: dict[str, dict[str, Any]] = {}
    series_rows: dict[str, list[dict[str, Any]]] = {}
    series_stats: dict[str, dict[str, Any]] = {}
    if scope_weeks:
        for h in hs:
            if h not in b_main_by_h:
                b_main_by_h[h] = compute_b_main(ctx, h)
                if verbose:
                    print(f"  b_main H={h} computed ({time.time() - t0:.1f}s)", flush=True)
        for variant in variants:
            for h in hs:
                key = f"{variant}|H{h}"
                if variant in H3_VARIANTS:
                    res = _generate_h3_series(ctx, variant, h, p, params_hash, scope_weeks, ba, triggers[variant], outcome_cache)
                elif variant in FULL_VARIANTS:
                    res = _generate_full_series(ctx, variant, h, p, params_hash, scope_weeks, scope_mask, outcome_cache)
                else:
                    raise ValueError(f"unknown variant {variant}")
                rows = res["rows"]
                series_rows[key] = rows
                signal_rows_all.extend(rows)
                outcomes_by_signal.update(res["outcomes"])
                series_stats[key] = {
                    "n_trigger_weeks": res["n_trigger_weeks"],
                    "selection_skip": res["selection_skip"],
                }
                bm = b_main_by_h.get(h)
                for row in rows:
                    if row["status"] != "EXECUTED":
                        continue
                    oc = outcomes_by_signal[row["signal_id"]]
                    w_idx = int(np.searchsorted(ctx.week_dates.to_numpy(), np.datetime64(row["signal_date"])))
                    bench = float(bm[w_idx]) if bm is not None and 0 <= w_idx < len(bm) and np.isfinite(bm[w_idx]) else None
                    e_main = (float(row["net"]) - bench) if bench is not None else None
                    regime = str(ctx.regime_weekly[w_idx]) if 0 <= w_idx < len(ctx.regime_weekly) else "NA"
                    event_rows_all.append(
                        {
                            "event_id": f"E|{row['signal_id']}",
                            "signal_id": row["signal_id"],
                            "module": "Module A",
                            "variant": variant,
                            "H": int(h),
                            "underlying": row["underlying"],
                            "signal_date": row["signal_date"],
                            "entry_date": row["entry_date"],
                            "exit_date": row["exit_date"],
                            "exit_reason": row["exit_reason"],
                            "return_net": float(row["net"]),
                            "return_bench": bench,
                            "E_main": e_main,
                            "cluster_week": row["cluster_week"],
                            "week_id": row["week_id"],
                            "regime": regime,
                            "gross": float(row["gross"]),
                            "pnl": float(row["pnl"]),
                            "entry_amount": float(row["entry_amount"]),
                            "shares": int(row["shares"]),
                            "buy_fee": float(row["buy_fee"]),
                            "sell_fee": float(row["sell_fee"]),
                            "holding_days": int(oc["holding_days"]),
                            "exit_deferred_days": int(row["exit_deferred_days"]),
                            "limit_down_defer_days": int(row["limit_down_defer_days"]),
                            "mae": float(row["mae"]) if row["mae"] is not None else None,
                            "st_during_hold": bool(row["st_during_hold"]),
                            "delisted": bool(row["delisted"]),
                            "float_mcap": row["float_mcap"],
                        }
                    )
    else:
        for variant in variants:
            for h in hs:
                key = f"{variant}|H{h}"
                series_rows[key] = []
                series_stats[key] = {"n_trigger_weeks": 0, "selection_skip": {}}

    signal_df = pd.DataFrame(signal_rows_all, columns=SIGNAL_COLUMNS)
    event_df = pd.DataFrame(event_rows_all, columns=EVENT_COLUMNS)

    # portfolio simulation for H3 variants
    start_cal = int(np.searchsorted(ctx.cal_dates, np.datetime64(start_ts))) if ctx.n_cal else 0
    trade_rows_all: list[dict[str, Any]] = []
    nav_rows_all: list[dict[str, Any]] = []
    portfolio_summary: dict[str, Any] = {}
    if scope_weeks:
        for variant in PORTFOLIO_VARIANTS:
            if variant not in variants:
                continue
            for h in hs:
                key = f"{variant}|H{h}"
                rows = series_rows.get(key, [])
                res = simulate_forward_portfolio(
                    ctx, variant, h, p, rows, outcomes_by_signal, start_cal, ctx.cash_rate_daily
                )
                trade_rows_all.extend(res["trades"])
                nav_rows_all.extend(res["nav_rows"])
                portfolio_summary[key] = res["summary"]
                if verbose:
                    print(f"  portfolio {key}: trades={len(res['trades'])} open={res['summary']['n_open_positions']} ({time.time() - t0:.1f}s)", flush=True)
    else:
        for variant in PORTFOLIO_VARIANTS:
            if variant not in variants:
                continue
            for h in hs:
                portfolio_summary[f"{variant}|H{h}"] = summarize_forward_nav([], p, 0, 0, 0.0, Counter())

    trade_df = pd.DataFrame(trade_rows_all, columns=TRADE_COLUMNS)
    nav_df = pd.DataFrame(nav_rows_all, columns=NAV_COLUMNS)

    # signal summary per series
    signal_summary: dict[str, Any] = {}
    for variant in variants:
        for h in hs:
            key = f"{variant}|H{h}"
            rows = series_rows[key]
            counts = Counter(r["status"] for r in rows)
            signal_summary[key] = {
                "n_trigger_weeks": int(series_stats[key]["n_trigger_weeks"]),
                "n_rows": len(rows),
                "status_counts": {str(k): int(v) for k, v in sorted(counts.items())},
                "selection_skip": series_stats[key]["selection_skip"],
            }

    # event summary per series
    event_summary: dict[str, Any] = {}
    for variant in variants:
        for h in hs:
            key = f"{variant}|H{h}"
            if len(event_df):
                sub = event_df[(event_df["variant"] == variant) & (event_df["H"] == h)]
            else:
                sub = event_df
            event_summary[key] = summarize_forward_events(sub, p, n_boot=n_boot)

    # forward window / data info
    panel_date_start = str(pd.Timestamp(ctx.cal_dates[0]).date()) if ctx.n_cal else None
    panel_date_end = str(pd.Timestamp(ctx.cal_dates[-1]).date()) if ctx.n_cal else None
    evaluated_week_dates = [str(pd.Timestamp(ctx.week_dates[t]).date()) for t in scope_weeks]
    fw_cal_mask = ctx.cal_dates >= np.datetime64(start_ts)
    fw_n_days = int(fw_cal_mask.sum())
    ffill_in_window = int(ctx.cash_info.get("n_ffill_days", 0))
    # restrict ffill info to forward window: derive from dates
    try:
        last_rate = pd.Timestamp(ctx.cash_info["last_rate_date"])
        ffill_in_window = int((pd.to_datetime(ctx.cal_dates[fw_cal_mask]) > last_rate).sum()) if fw_n_days else 0
    except Exception:
        pass
    regime_cov = None
    if scope_weeks:
        regs = [str(ctx.regime_weekly[t]) for t in scope_weeks]
        regime_cov = float(np.mean([r in ("ABOVE", "BELOW") for r in regs]))
    cash_rate_out = {
        "source": ctx.cash_info["source"],
        "last_rate_date": ctx.cash_info["last_rate_date"],
        "ffill_days_in_window": ffill_in_window,
        "ffill_days_on_full_calendar": ctx.cash_info["n_ffill_days"],
        "n_missing_before_first": ctx.cash_info["n_missing_before_first"],
    }

    # implementation checks
    config_meta_full = dict(config_meta or {})
    config_meta_full.setdefault("params_hash", params_hash)
    config_meta_full.setdefault("params_hash_verified", True)
    dq = {
        "missing_columns": missing_columns,
        "duplicate_code_date": duplicate_code_date,
        "panel_rows_raw": panel_rows_raw,
    }
    checks = _run_impl_checks(
        ctx,
        p,
        params_hash,
        config_meta_full,
        signal_df,
        event_df,
        trade_df,
        nav_df,
        breadth_df,
        dq,
        {"n_scope_weeks": len(scope_weeks)},
        start_ts,
        asof_ts,
    )
    mandatory = [c for c in checks if c["status"] != "NA"]
    if any(c["status"] == "FAIL" for c in mandatory):
        impl_status = "FAIL"
    elif len(scope_weeks) == 0:
        impl_status = "PENDING_DATA"
    else:
        impl_status = "PASS"

    # statistical validation
    elapsed_months = max(0.0, (ctx.data_max - start_ts).days / 30.4375) if pd.notna(ctx.data_max) else 0.0
    primary_key = f"H3-A|H{int(p.h_main)}"
    prim = signal_summary.get(primary_key, {"n_trigger_weeks": 0})
    prim_events = event_summary.get(primary_key, {"n_events": 0, "n_clusters": 0})
    indep_trigger_weeks = int(prim["n_trigger_weeks"])
    n_closed_primary = int(prim_events["n_events"])
    threshold_met = bool(elapsed_months >= 24.0 and (indep_trigger_weeks >= 5 or n_closed_primary >= 15))
    if len(scope_weeks) == 0 or elapsed_months <= 0:
        stat_status = "NOT_STARTED"
    elif threshold_met:
        stat_status = "EVALUABLE"
    else:
        stat_status = "ACCUMULATING"
    evaluable_summaries: dict[str, Any] = {}
    if stat_status == "EVALUABLE":
        for v in ("H3-A", "H3-L"):
            for hh in hs:
                k = f"{v}|H{hh}"
                sub = event_df[(event_df["variant"] == v) & (event_df["H"] == hh)] if len(event_df) else event_df
                evaluable_summaries[k] = summarize_forward_events(sub, p, n_boot=n_boot)
    statistical_validation = {
        "status": stat_status,
        "elapsed_months": elapsed_months,
        "primary_baseline": primary_key,
        "independent_trigger_weeks": indep_trigger_weeks,
        "n_closed_events_primary": n_closed_primary,
        "thresholds": {"min_months": 24, "min_independent_trigger_weeks_or_trades": ">=5 independent trigger weeks or >=15 trades"},
        "threshold_met": threshold_met,
        "evaluable_summaries": evaluable_summaries,
        "note": (
            "Forward record only; rules frozen 2027-01-01, no tuning. "
            "Implementation Validation and Statistical Validation are separate tracks. "
            "Descriptive forward evidence does not change the historical conclusion and may end as "
            "Implementation Validated / Statistical Evidence Insufficient."
        ),
    }
    if impl_status == "FAIL":
        overall = "IMPLEMENTATION_FAILED"
    elif stat_status == "NOT_STARTED":
        overall = "NOT_STARTED"
    elif stat_status == "ACCUMULATING":
        overall = "ACCUMULATING"
    elif impl_status == "PENDING_DATA":
        overall = "PENDING_DATA"
    elif elapsed_months >= 24.0 and impl_status == "PASS":
        overall = "IMPLEMENTATION_VALIDATED / STATISTICAL_EVALUABLE (descriptive)"
    else:
        overall = "EVALUABLE (descriptive)"

    # write artifacts
    out_path = Path(out_dir) if out_dir else None
    outputs: list[dict[str, Any]] = []
    if write and out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        tables = {
            "signal_log.parquet": signal_df,
            "event_log.parquet": event_df,
            "trade_ledger.parquet": trade_df,
            "nav_daily.parquet": nav_df,
            "breadth_log.parquet": breadth_df,
        }
        for fname, df in tables.items():
            fpath = out_path / fname
            df.to_parquet(fpath, index=False)
            outputs.append({"file": fname, "rows": int(len(df)), "sha256": _sha256_file(fpath)})

    report: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": FORWARD_CODE_VERSION,
            "config_path": str(config_meta_full.get("config_path", "")),
            "params_hash": params_hash,
            "panel_path": str(panel_path or ""),
            "panel_sha256": panel_sha,
            "start": str(start_ts.date()),
            "asof": str(asof_ts.date()),
            "data_max": str(ctx.data_max.date()) if pd.notna(ctx.data_max) else None,
            "reproduce": config_meta_full.get("reproduce") or "",
            "runtime_seconds": None,
        },
        "status": {
            "implementation_status": impl_status,
            "statistical_status": stat_status,
            "overall": overall,
            "elapsed_months": elapsed_months,
            "independent_trigger_weeks": indep_trigger_weeks,
            "n_closed_events_primary": n_closed_primary,
        },
        "frozen_config": {
            "spec": config_meta_full.get("spec"),
            "code_version": config_meta_full.get("code_version"),
            "params_hash": params_hash,
            "recorded_params_hash": config_meta_full.get("params_hash_recorded", params_hash),
            "recomputed_params_hash": params_hash,
            "params_hash_verified": bool(config_meta_full.get("params_hash_verified", True)),
            "params": _jsonable(asdict(p)),
            "fee_assumptions": config_meta_full.get("fee_assumptions"),
            "ca_coverage": config_meta_full.get("ca_coverage", 0.0),
        },
        "forward_window": {
            "start": str(start_ts.date()),
            "asof": str(asof_ts.date()),
            "panel_rows": int(panel_rows_raw),
            "panel_date_start": panel_date_start,
            "panel_date_end": panel_date_end,
            "forward_rows": int(ctx.forward_rows),
            "forward_codes": int(ctx.forward_codes),
            "flags_ok_ratio_forward": ctx.forward_flags_ok_ratio,
            "n_forward_cal_days": fw_n_days,
            "n_evaluated_weeks": len(scope_weeks),
            "evaluated_week_first": evaluated_week_dates[0] if evaluated_week_dates else None,
            "evaluated_week_last": evaluated_week_dates[-1] if evaluated_week_dates else None,
            "n_pending_incomplete_weeks": len(pending_weeks),
            "pending_incomplete_weeks": pending_weeks,
        },
        "cash_rate": cash_rate_out,
        "regime": {
            "note": ctx.regime_info.get("note"),
            "index_rows": ctx.regime_info.get("index_rows"),
            "index_last": ctx.regime_info.get("index_last"),
            "coverage_in_window": regime_cov,
        },
        "implementation_validation": {"status": impl_status, "checks": checks},
        "statistical_validation": statistical_validation,
        "signal_summary": signal_summary,
        "event_summary": event_summary,
        "portfolio_summary": portfolio_summary,
        "outputs": outputs,
        "limitations": [
            "Corporate-action cash ledger not built (CA_coverage=0%): only NAV_adj (price-continuous qfq) is published; nav_account is intentionally null (SPEC v1.2 §2.2).",
            "Cash rate uses Shibor 1W as 7-day MMF proxy (O-9 pending); if the cache ends before a forward date the last rate is carried forward (no lookahead) and disclosed above.",
            "amount is proxied by volume*typical price; used only for ADV20 ranking (H3-L variants).",
            "Historical isST from baostock only; delisting-period stocks whose name dropped ST are not flagged and can pass eligibility (known G7 caveat, no post-hoc rule change).",
            "regime uses 000300 total return vs MA200; 'NA' when the index cache is stale at the week date; regime is a stratification variable, not a filter.",
            "The forward record starts flat at the forward start date: no positions or per-stock dedup state are carried over from before 2027-01-01.",
            "Completed-week rule is conservative: a holiday-shortened week whose last trading day equals data_max is evaluated only after next week's bars arrive.",
            "Delisting exit is recognised only once out_date <= data_max (same condition as frozen simulate_trade); until then the stock is carried at its last known close as OPEN_POSITION. A later run with more data may revise it to DELISTED_EXIT at the last bar; runs are deterministic given the data snapshot and the snapshot SHA-256 is recorded.",
            "Data refresh is a prerequisite for 2027 runs: the panel, isST flags, index cache and cash-rate cache must be extended past 2026-12-25; missing flags fail-closed (excluded from eligibility and reported by flags_ok_coverage_forward).",
            "No tuning: any parameter/rule change is a new strategy and restarts validation; all baseline variants (not only the best) are recorded.",
            "2021-2026 remains a development sample; forward records from 2027-01-01 are a separate record track, not a historical confirmation.",
        ],
    }

    if write and out_path is not None:
        # report json/md (write after outputs so hashes included)
        rj = out_path / "forward_report.json"
        rm = out_path / "forward_report.md"
        # manifest with file hashes for json/md computed after writing
        report_jsonable = _jsonable(report)
        rj.write_text(json.dumps(report_jsonable, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_report_md(rm, report_jsonable)
        manifest = {
            "generated_at": report["meta"]["generated_at"],
            "spec": "SPEC-v1.4.md",
            "code_version": FORWARD_CODE_VERSION,
            "config_path": report["meta"]["config_path"],
            "params_hash": params_hash,
            "start": report["meta"]["start"],
            "asof": report["meta"]["asof"],
            "data_max": report["meta"]["data_max"],
            "panel_path": report["meta"]["panel_path"],
            "panel_sha256": panel_sha,
            "status": report["status"],
            "outputs": report["outputs"]
            + [
                {"file": "forward_report.json", "rows": 1, "sha256": _sha256_file(rj)},
                {"file": "forward_report.md", "rows": 1, "sha256": _sha256_file(rm)},
            ],
        }
        (out_path / "forward_manifest.json").write_text(
            json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        hist = {
            "generated_at": report["meta"]["generated_at"],
            "asof": report["meta"]["asof"],
            "data_max": report["meta"]["data_max"],
            "panel_sha256": panel_sha,
            "params_hash": params_hash,
            "implementation_status": impl_status,
            "statistical_status": stat_status,
            "overall": overall,
            "n_rows": {"signal": int(len(signal_df)), "event": int(len(event_df)), "trade": int(len(trade_df)), "nav": int(len(nav_df)), "breadth": int(len(breadth_df))},
            "table_sha256": {o["file"]: o["sha256"] for o in report["outputs"]},
        }
        with (out_path / "run_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_jsonable(hist), ensure_ascii=False) + "\n")

    report["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(
            f"forward record: impl={impl_status} stat={stat_status} overall={overall} "
            f"signals={len(signal_df)} events={len(event_df)} trades={len(trade_df)} nav={len(nav_df)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return {
        "report": report,
        "tables": {
            "signal_log": signal_df,
            "event_log": event_df,
            "trade_ledger": trade_df,
            "nav_daily": nav_df,
            "breadth_log": breadth_df,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def run_forward(
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_frozen_config.json",
    out_dir: str | Path = "reports/forward_2027",
    start: str | None = None,
    asof: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    config_path = Path(config_path)
    panel_path = Path(panel_path)
    cfg, p, recomputed = verify_frozen_config(config_path)
    if start is None:
        start = str(cfg.get("forward_start") or "2027-01-01")
    asof_ts = pd.Timestamp(asof).normalize() if asof else pd.Timestamp(date.today())
    # check schema before loading compact
    import pyarrow.parquet as pq

    names = pq.ParquetFile(panel_path).schema_arrow.names
    missing = [c for c in REQUIRED_PANEL_COLUMNS if c not in names]
    panel = load_panel_compact(panel_path)
    panel_sha = _sha256_file(panel_path)
    panel_rows_raw = int(len(panel))
    dup = int(panel.duplicated(subset=["code", "date"]).sum())
    config_meta = {
        "spec": cfg.get("spec"),
        "code_version": cfg.get("code_version"),
        "params_hash": recomputed,
        "params_hash_recorded": cfg.get("params_hash"),
        "params_hash_verified": True,
        "config_path": str(config_path),
        "fee_assumptions": cfg.get("fee_assumptions"),
        "ca_coverage": cfg.get("ca_coverage", 0.0),
        "reproduce": (
            f".venv/Scripts/python.exe -m aql.analysis.forward_2027 --panel {panel_path} --config {config_path} "
            f"--out-dir {out_dir} --start {start}" + (f" --asof {asof}" if asof else "")
        ),
    }
    return record_forward(
        panel,
        p,
        recomputed,
        config_meta=config_meta,
        start=start,
        asof=asof_ts,
        out_dir=out_dir,
        panel_sha=panel_sha,
        panel_path=str(panel_path),
        panel_rows_raw=panel_rows_raw,
        duplicate_code_date=dup,
        missing_columns=missing,
        assume_sorted=True,
        write=True,
        verbose=verbose,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="2027 forward record framework (SPEC-v1.4 Phase 5)")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--config", default="reports/module_a_frozen_config.json")
    parser.add_argument("--out-dir", default="reports/forward_2027")
    parser.add_argument("--start", default="2027-01-01")
    parser.add_argument("--asof", default=None, help="evaluation cutoff date (default: today); never sees data after asof")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    res = run_forward(
        panel_path=args.panel,
        config_path=args.config,
        out_dir=args.out_dir,
        start=args.start,
        asof=args.asof,
        verbose=not args.quiet,
    )
    status = res["report"]["status"]
    if status["implementation_status"] == "FAIL":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
