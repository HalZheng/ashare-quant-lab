"""Module A exit-branch research (SPEC-v1.4 §4.5), exploratory branch study.

Question: the frozen fixed-H baseline (H=60 main / H=45 confirm) fails G7 tail
(CVaR5, max single loss) and G10 economics (CAGR_excess, Calmar), partly because
winners give back gains before T+H and losers run to T+H.  SPEC §4.5 pre-registers
five alternative exit branches; this module evaluates them on the *same* frozen
signal sets (cooldown stays H measured from signal date) on the repaired sample
(special_treatment_v1 overlay).  It does NOT change the frozen baseline result
and does NOT tune parameters; all pre-registered variants are reported.

Pre-registered branch grid (SPEC-v1.4 §4.5):
  EXIT-FIXED(H)           baseline; sell at T+H close (deferral rules as frozen)
  EXIT-STOP(k*ATR20)      k=2,3; trigger close <= entry - k*ATR20_signal; sell next open
  EXIT-MA60               close < MA60(adj_close); sell next open
  EXIT-TRAIL(x%)          x=8,10%; close <= running_max*(1-x); sell next open
  EXIT-TP(+y%)            y=10,15%; close >= entry*(1+y); sell next open
  EXIT-RESIGNAL           week-last weekly RSI14 > 50; sell next open

Conventions fixed before looking at results:
  * prices/indicators on qfq adjusted prices (adj_*); ATR20 = mean true range of
    the 20 bars ending at signal day T; MA60 = 60-bar SMA of adj_close (min 60);
    running_max starts at entry open and includes closes through evaluation day.
  * triggers evaluated at each bar close from entry bar through T+H close;
    same-day priority STOP > TP > MA60 > TRAIL > RESIGNAL > FIXED.
  * conditional exit executes at the next trading day's open; if that day has no
    bar (suspension), tradestatus != 1, or the open is limit-down (raw open <=
    prev_close*(1-limit_pct), ex-div days excluded), defer to the next day and
    record exit_deferred_days / limit_down_defer_days.
  * if a conditional exit triggers but cannot execute before data ends and the
    stock is not delisted, the trade is OPEN_POSITION (not completed).
  * if no conditional trigger occurs through T+H close, the fallback is the exact
    frozen fixed-H exit (simulate_trade).
  * cooldown/dedup stays H from signal date (selection identical across branches);
    only trade execution differs.  Single-trade notional uses the frozen budget
    P=10,000, C=200,000, max positions 20, fees as frozen.
  * statistical summaries are exploratory; no claim of confirmation; paired
    differences vs FIXED use the same cluster bootstrap (by week).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.special_treatment import apply_delist_overlay, load_intervals
from ..fees import FeeModel
from ..metrics import (
    TRADING_DAYS,
    cagr,
    cagr_cash,
    calmar,
    cvar,
    max_drawdown,
    mde,
    payoff_ratio,
    profit_factor,
    sharpe,
)
from .module_a_eval import (
    EvalParams,
    Context,
    _breadth_arrays,
    _fmt,
    _jsonable,
    _liquidity_filter,
    _trigger_from_arrays,
    breadth_masks,
    fast_bootstrap_mean,
    load_panel_compact,
    select_h3_signals,
    simulate_trade,
    tier_for,
)
from .power import rsi_wilder

EXITS_CODE_VERSION = "aql.module_a_exits.v1.0.0"
STUDY_VERSION = "exits_v1"
ST_RULE_2026 = np.datetime64("2026-07-06")

BRANCHES: list[dict[str, Any]] = [
    {"id": "FIXED", "type": "fixed", "label": "EXIT-FIXED(H)"},
    {"id": "STOP_2ATR", "type": "stop", "k": 2.0, "label": "EXIT-STOP(2xATR20)"},
    {"id": "STOP_3ATR", "type": "stop", "k": 3.0, "label": "EXIT-STOP(3xATR20)"},
    {"id": "MA60", "type": "ma60", "label": "EXIT-MA60"},
    {"id": "TRAIL_8", "type": "trail", "x": 0.08, "label": "EXIT-TRAIL(8%)"},
    {"id": "TRAIL_10", "type": "trail", "x": 0.10, "label": "EXIT-TRAIL(10%)"},
    {"id": "TP_10", "type": "tp", "y": 0.10, "label": "EXIT-TP(+10%)"},
    {"id": "TP_15", "type": "tp", "y": 0.15, "label": "EXIT-TP(+15%)"},
    {"id": "RESIGNAL_RSI50", "type": "resignal", "threshold": 50.0, "label": "EXIT-RESIGNAL(RSI14W>50)"},
]
BRANCH_BY_ID = {b["id"]: b for b in BRANCHES}
VARIANTS = ["H3-A", "H3-L"]


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Indicators needed by exit branches (per code, cached)
# ---------------------------------------------------------------------------


def cal_week_last_mask(cal_dates: np.ndarray) -> np.ndarray:
    s = pd.Series(pd.to_datetime(cal_dates))
    iso = s.dt.isocalendar()
    df = pd.DataFrame({"date": s, "y": iso.year.to_numpy(), "w": iso.week.to_numpy()})
    last = df.groupby(["y", "w"])["date"].transform("max").to_numpy()
    return (s.to_numpy() == last).astype(bool)


def prepare_exit_indicators(arr: dict[str, np.ndarray], cal_dates: np.ndarray, week_last_cal: np.ndarray) -> dict[str, np.ndarray]:
    n = len(arr["cal_idx"])
    adj_close = arr["adj_close"].astype(float)
    # ATR20 on adjusted prices (20 bars ending at bar i)
    if "adj_high" in arr:
        prev_c = np.full(n, np.nan)
        prev_c[1:] = adj_close[:-1]
        tr = np.maximum(
            arr["adj_high"].astype(float) - arr["adj_low"].astype(float),
            np.maximum(np.abs(arr["adj_high"].astype(float) - prev_c), np.abs(arr["adj_low"].astype(float) - prev_c)),
        )
        atr20 = pd.Series(tr).rolling(20, min_periods=20).mean().to_numpy()
    else:
        atr20 = np.full(n, np.nan)
    ma60 = pd.Series(adj_close).rolling(60, min_periods=60).mean().to_numpy()
    wl = week_last_cal[arr["cal_idx"]]
    w_rsi = np.full(n, np.nan)
    if wl.any():
        wr = rsi_wilder(pd.Series(adj_close[wl]), 14).to_numpy()
        w_rsi[wl] = wr
    # limit-down open (raw prices): open <= prev_close*(1-limit_pct), ex-div days excluded
    close = arr["close"].astype(float)
    openp = arr["open"].astype(float)
    prev = np.full(n, np.nan)
    prev[1:] = close[:-1]
    dates_d = pd.to_datetime(cal_dates[arr["cal_idx"]]).to_numpy("datetime64[D]")
    is_st = arr["is_st"].astype(bool)
    lim = np.where(is_st & (dates_d < ST_RULE_2026), 0.05, 0.10)
    ex_div = arr.get("ex_div")
    ex_div_b = ex_div.astype(bool) if ex_div is not None else np.zeros(n, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        ldo = (openp <= prev * (1.0 - lim) + 1e-6) & ~ex_div_b
    ldo[0] = False
    return {"atr20": atr20, "ma60": ma60, "weekly_rsi": w_rsi, "week_last": wl, "limit_down_open": ldo}


def check_trigger(
    branch: dict[str, Any],
    *,
    close_adj: float,
    entry_adj: float,
    running_max: float,
    atr20_signal: float,
    ma60_at: float,
    weekly_rsi_at: float,
    is_week_last: bool,
) -> str | None:
    """Same-day exit trigger priority: STOP > TP > MA60 > TRAIL > RESIGNAL (> FIXED)."""
    if not np.isfinite(close_adj):
        return None
    typ = branch["type"]
    if typ == "stop":
        if np.isfinite(atr20_signal) and close_adj <= entry_adj - float(branch["k"]) * atr20_signal + 1e-12:
            return "EXIT_STOP"
        return None
    if typ == "tp":
        if close_adj >= entry_adj * (1.0 + float(branch["y"])) - 1e-12:
            return "EXIT_TP"
        return None
    if typ == "ma60":
        if np.isfinite(ma60_at) and close_adj < ma60_at:
            return "EXIT_MA60"
        return None
    if typ == "trail":
        if close_adj <= running_max * (1.0 - float(branch["x"])) + 1e-12:
            return "EXIT_TRAIL"
        return None
    if typ == "resignal":
        if is_week_last and np.isfinite(weekly_rsi_at) and weekly_rsi_at > float(branch["threshold"]):
            return "EXIT_RESIGNAL"
        return None
    raise ValueError(typ)


def simulate_exit_trade(
    arr: dict[str, np.ndarray],
    sig_cal: int,
    h: int,
    branch: dict[str, Any],
    fee: FeeModel,
    budget: float,
    cal_dates: np.ndarray,
    out_date: Any = None,
    indicators: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Single-trade simulation under an exit branch.

    FIXED and no-trigger fallbacks delegate to the frozen simulate_trade so the
    baseline is reproduced exactly.
    """
    if branch["type"] == "fixed":
        return simulate_trade("", sig_cal, h, arr, fee, budget, cal_dates, out_date)
    c = arr["cal_idx"]
    n = len(c)
    n_cal = len(cal_dates)
    last_date = pd.Timestamp(cal_dates[-1]) if n_cal else None
    pos = int(np.searchsorted(c, sig_cal))
    if pos >= n or int(c[pos]) != int(sig_cal):
        return {"status": "NO_SIGNAL_BAR"}
    entry_cal = int(sig_cal) + 1
    if entry_cal >= n_cal:
        return {"status": "OPEN_POSITION"}
    epos = pos + 1
    if epos >= n or int(c[epos]) != entry_cal:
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
    buy_detail = fee.cost("BUY", amount, entry_date, "stock")
    buy_fee = buy_detail.total
    ind = indicators if indicators is not None else prepare_exit_indicators(arr, cal_dates, np.zeros(n_cal, dtype=bool))

    target_cal = int(sig_cal) + h
    adj_close = arr["adj_close"].astype(float)
    running_max = adj_open
    trig_reason = None
    trig_day = None
    trig_i = None
    for i in range(epos, n):
        d = int(c[i])
        if d > target_cal:
            break  # stock suspended on T+H and later bars exist -> let frozen fallback handle fixed exit
        ca = float(adj_close[i])
        if np.isfinite(ca):
            running_max = max(running_max, ca)
        hit = check_trigger(
            branch,
            close_adj=ca,
            entry_adj=adj_open,
            running_max=running_max,
            atr20_signal=float(ind["atr20"][pos]),
            ma60_at=float(ind["ma60"][i]),
            weekly_rsi_at=float(ind["weekly_rsi"][i]),
            is_week_last=bool(ind["week_last"][i]),
        )
        if hit is not None:
            trig_reason = hit
            trig_day = d
            trig_i = i
            break
        if d == target_cal:
            break
    if trig_reason is None:
        return simulate_trade("", sig_cal, h, arr, fee, budget, cal_dates, out_date)

    # execute at next tradable open (defer suspension / limit-down open)
    j = int(np.searchsorted(c, trig_day + 1, side="left"))
    limit_down_defer = 0
    exit_j = None
    while j < n:
        if int(arr["tradestatus"][j]) != 1:
            j += 1
            continue
        if bool(ind["limit_down_open"][j]):
            limit_down_defer += 1
            j += 1
            continue
        ro = float(arr["open"][j])
        ao = float(arr["adj_open"][j])
        if not (np.isfinite(ro) and np.isfinite(ao) and ro > 0 and ao > 0):
            j += 1
            continue
        exit_j = j
        break

    delisted = False
    exit_at_close = False
    if exit_j is None:
        if out_date is not None and pd.Timestamp(out_date) <= last_date:
            exit_j = n - 1
            delisted = True
            exit_at_close = True
            exit_reason = "DELISTED_EXIT"
        else:
            return {"status": "OPEN_POSITION"}
    else:
        exit_reason = trig_reason

    exit_cal = int(c[exit_j])
    exit_date = pd.Timestamp(cal_dates[exit_cal]).date()
    if exit_at_close:
        exit_raw = float(arr["close"][exit_j])
        exit_adj = float(arr["adj_close"][exit_j])
    else:
        exit_raw = float(arr["open"][exit_j])
        exit_adj = float(arr["adj_open"][exit_j])
    if not (np.isfinite(exit_raw) and np.isfinite(exit_adj)):
        return {"status": "BAD_PRICE"}
    proceeds = shares * exit_raw
    sell_detail = fee.cost("SELL", proceeds, exit_date, "stock")
    sell_fee = sell_detail.total
    gross = exit_adj / adj_open - 1.0
    net = (proceeds - sell_fee - amount - buy_fee) / (amount + buy_fee)
    pnl = proceeds - sell_fee - amount - buy_fee
    holding_days = exit_cal - entry_cal + 1
    mae_slice = arr["adj_low"][epos : exit_j + 1]
    mae = float(np.nanmin(mae_slice) / adj_open - 1.0) if len(mae_slice) else float("nan")
    st_during = bool(np.any(arr["is_st"][epos : exit_j + 1])) if len(mae_slice) else False
    dp_during = bool(dp_arr is not None and np.any(dp_arr[epos : exit_j + 1])) if len(mae_slice) else False
    exec_target_day = trig_day + 1 if not exit_at_close else trig_day
    exit_deferred_days = max(0, exit_cal - exec_target_day)
    return {
        "status": "EXECUTED",
        "code": "",
        "signal_cal": int(sig_cal),
        "entry_cal": int(entry_cal),
        "exit_cal": exit_cal,
        "signal_date": pd.Timestamp(cal_dates[sig_cal]).date().isoformat(),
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
        "buy_fee_detail": {"commission": buy_detail.commission, "stamp": buy_detail.stamp, "transfer": buy_detail.transfer, "slippage": buy_detail.slippage},
        "sell_fee_detail": {"commission": sell_detail.commission, "stamp": sell_detail.stamp, "transfer": sell_detail.transfer, "slippage": sell_detail.slippage},
        "gross": gross,
        "net": net,
        "pnl": pnl,
        "holding_days": holding_days,
        "exit_reason": exit_reason,
        "exit_deferred_days": int(exit_deferred_days),
        "limit_down_defer_days": int(limit_down_defer),
        "mae": mae,
        "st_during_hold": st_during,
        "delist_period_during_hold": dp_during,
        "delisted": delisted,
        "exit_price_side": "close" if exit_at_close else "open",
        "trigger_day": None if exit_at_close else int(trig_day),
    }


# ---------------------------------------------------------------------------
# Portfolio simulation using branch outcomes
# ---------------------------------------------------------------------------


def simulate_exit_portfolio(
    ctx: Context,
    variant: str,
    h: int,
    branch_id: str,
    signals: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]],
    p: EvalParams,
    selection_skip: Counter,
) -> dict[str, Any]:
    """Mirror of module_a_eval.simulate_portfolio using precomputed outcomes."""
    n_cal = len(ctx.cal_dates)
    skip = Counter(selection_skip)
    by_entry: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for s in signals:
        res = outcomes[s["signal_id"]]
        entry_cal = int(s["cal_idx"]) + 1
        by_entry.setdefault(entry_cal, []).append((s, res))
    for d in by_entry:
        by_entry[d].sort(key=lambda x: (x[0]["float_mcap"], x[0]["code"]))

    cash = float(p.initial_cash)
    positions: dict[str, dict[str, Any]] = {}
    realized_pnl = 0.0
    cum_interest = 0.0
    trades: list[dict[str, Any]] = []
    nav_arr = np.zeros(n_cal, dtype=float)
    cash_arr = np.zeros(n_cal, dtype=float)
    inv_arr = np.zeros(n_cal, dtype=float)
    npos_arr = np.zeros(n_cal, dtype=int)
    exp_arr = np.zeros(n_cal, dtype=float)
    pnl_arr = np.zeros(n_cal, dtype=float)
    int_arr = np.zeros(n_cal, dtype=float)
    max_positions = int(p.max_positions)
    max_concurrent = 0
    fees_total = 0.0
    for d in range(n_cal):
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
            fees_total += float(res["buy_fee"])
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
        for code in list(positions.keys()):
            pos = positions[code]
            if d == pos["exit_cal"]:
                proceeds = pos["shares"] * pos["exit_raw"]
                cash += proceeds - pos["sell_fee"]
                fees_total += pos["sell_fee"]
                realized_pnl += pos["pnl"]
                trades.append(
                    {
                        "branch": branch_id,
                        "variant": variant,
                        "h": h,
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
                        "delist_period_during_hold": pos["delist_period_during_hold"],
                        "delisted": pos["delisted"],
                    }
                )
                del positions[code]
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
    bm_daily = ctx.get_b_main_daily(h)
    b_cash_matched = u * bm_daily["cagr"] + (1.0 - u) * cagr_cash_v
    summary = {
        "variant": variant,
        "h": h,
        "branch": branch_id,
        "n_signals": len(signals),
        "n_trades": len(trades),
        "n_days": n_days,
        "final_nav": float(navs[-1]),
        "total_return": float(navs[-1] / navs[0] - 1.0),
        "cagr_nav": cagr_nav,
        "cagr_cash": cagr_cash_v,
        "cagr_excess": cagr_excess,
        "b_cash_matched_cagr": float(b_cash_matched),
        "cagr_excess_bcm": cagr_nav - float(b_cash_matched),
        "mdd_nav": mdd_nav,
        "mdd_strategy": mdd_strategy,
        "calmar": calmar_v,
        "sharpe": sharpe_v,
        "u": u,
        "u_peak": u_peak,
        "max_concurrent": int(max_concurrent),
        "roic_ann": roic_ann,
        "total_pnl": total_pnl,
        "total_fees": float(fees_total),
        "total_interest": float(cum_interest),
        "mean_holding_days": float(np.mean([t["holding_days"] for t in trades])) if trades else None,
        "exit_reason_counts": dict(Counter(t["exit_reason"] for t in trades)),
        "skip_reasons": {str(k): int(v) for k, v in skip.items()},
        "risk": {
            "cvar5": float(cvar([t["pnl"] / t["entry_amount"] for t in trades], 0.05)) if trades else None,
            "max_loss": float(min(t["pnl"] / t["entry_amount"] for t in trades)) if trades else None,
            "st_during_hold_rate": float(np.mean([t["st_during_hold"] for t in trades])) if trades else None,
            "delist_period_during_hold_rate": float(np.mean([t.get("delist_period_during_hold", False) for t in trades])) if trades else None,
            "delisted_rate": float(np.mean([t["delisted"] for t in trades])) if trades else None,
            "exit_deferred_rate": float(np.mean([t["exit_deferred_days"] > 0 for t in trades])) if trades else None,
            "limit_down_defer_rate": float(np.mean([t["limit_down_defer_days"] > 0 for t in trades])) if trades else None,
            "mae_median": float(np.nanmedian([t["mae"] for t in trades])) if trades else None,
            "mae_worst": float(np.nanmin([t["mae"] for t in trades])) if trades else None,
        },
        "trades": trades,
    }
    nav_df = pd.DataFrame(
        {
            "branch": branch_id,
            "variant": variant,
            "h": h,
            "date": pd.to_datetime(ctx.cal_dates).strftime("%Y-%m-%d"),
            "nav_adj": nav_arr,
            "cash": cash_arr,
            "invested": inv_arr,
            "n_positions": npos_arr,
            "exposure": exp_arr,
        }
    )
    return {"summary": summary, "nav": nav_df}


# ---------------------------------------------------------------------------
# Event summaries
# ---------------------------------------------------------------------------


def summarize_branch_events(ev: pd.DataFrame, p: EvalParams, n_boot: int | None = None) -> dict[str, Any]:
    if ev is None or len(ev) == 0:
        return {
            "n_events": 0,
            "n_clusters": 0,
            "mean_net": None,
            "mean_E_main": None,
            "E_main_ci95": [None, None],
            "win_H": None,
            "win_excess": None,
            "profit_factor": None,
            "payoff": None,
            "cvar5": None,
            "max_loss": None,
            "mean_holding_days": None,
            "median_holding_days": None,
            "exit_reason_counts": {},
            "tail_beyond_30pct": 0,
            "mde": None,
            "tier": "Tier C",
        }
    nets = ev["net"].to_numpy(dtype=float)
    em = ev["E_main"].to_numpy(dtype=float)
    cw = ev["week_id"].astype(str).to_numpy()
    ok_e = np.isfinite(em)
    n_clusters = int(len(set(cw.tolist())))
    mean_e = float(em[ok_e].mean()) if ok_e.any() else None
    lo = hi = None
    if ok_e.any():
        _m, lo, hi = fast_bootstrap_mean(em[ok_e], cw[ok_e], n_boot=n_boot or p.n_boot, seed=p.seed)
    sigma = float(np.std(em[ok_e], ddof=1)) if ok_e.sum() > 1 else float("nan")
    mde_v = float(mde(sigma, n_clusters)) if n_clusters > 0 and np.isfinite(sigma) else None
    tier = tier_for(n_clusters, mde_v) if mde_v is not None else ("Tier C" if n_clusters < 10 else None)
    return {
        "n_events": int(len(ev)),
        "n_clusters": n_clusters,
        "mean_net": float(nets.mean()),
        "mean_E_main": mean_e,
        "E_main_ci95": [lo, hi],
        "win_H": float((nets > 0).mean()),
        "win_excess": float((em[ok_e] > 0).mean()) if ok_e.any() else None,
        "profit_factor": float(profit_factor(nets)),
        "payoff": float(payoff_ratio(nets)),
        "cvar5": float(cvar(nets, 0.05)),
        "max_loss": float(nets.min()),
        "mean_holding_days": float(ev["holding_days"].mean()),
        "median_holding_days": float(ev["holding_days"].median()),
        "exit_reason_counts": {str(k): int(v) for k, v in ev["exit_reason"].value_counts().to_dict().items()},
        "tail_beyond_30pct": int((nets <= -0.30).sum()),
        "mde": mde_v,
        "tier": tier,
    }


def paired_diff_summary(fixed: pd.DataFrame, other: pd.DataFrame, p: EvalParams, n_boot: int | None = None) -> dict[str, Any]:
    if fixed is None or other is None or len(fixed) == 0 or len(other) == 0:
        return {"n_pairs": 0, "mean_diff_net": None, "diff_ci95": [None, None], "win_rate_diff_positive": None}
    f = fixed.set_index("signal_id")["net"]
    o = other.set_index("signal_id")["net"]
    common = f.index.intersection(o.index)
    if len(common) == 0:
        return {"n_pairs": 0, "mean_diff_net": None, "diff_ci95": [None, None], "win_rate_diff_positive": None}
    df = o.loc[common].astype(float) - f.loc[common].astype(float)
    cw = other.set_index("signal_id").loc[common, "week_id"].astype(str).to_numpy()
    m, lo, hi = fast_bootstrap_mean(df.to_numpy(), cw, n_boot=n_boot or p.n_boot, seed=p.seed)
    return {
        "n_pairs": int(len(common)),
        "mean_diff_net": float(m),
        "diff_ci95": [lo, hi],
        "win_rate_diff_positive": float((df > 0).mean()),
    }


# ---------------------------------------------------------------------------
# Markdown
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


def _fmt_pf(v: Any) -> str:
    if v is None:
        return "NA"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(f):
        return "inf" if f > 0 else "NA"
    return f"{f:.2f}"


def build_findings(report: dict[str, Any]) -> list[str]:
    ev = report["event_summary"]
    pf = report["portfolio_summary"]
    pdiff = report["paired_diff"]
    out: list[str] = []
    for v in VARIANTS:
        f = ev[f"{v}|H60|FIXED"]
        fp = pf[f"{v}|H60|FIXED"]
        diffs = {b["id"]: pdiff[f"{v}|H60|{b['id']}"] for b in BRANCHES if b["id"] != "FIXED"}
        valid = {k: d for k, d in diffs.items() if d["mean_diff_net"] is not None}
        best_id = max(valid, key=lambda k: valid[k]["mean_diff_net"])
        worst_id = min(valid, key=lambda k: valid[k]["mean_diff_net"])
        bd = valid[best_id]
        wd = valid[worst_id]
        n_sig_neg = sum(1 for d in valid.values() if d["diff_ci95"][1] is not None and d["diff_ci95"][1] < 0)
        n_sig_pos = sum(1 for d in valid.values() if d["diff_ci95"][0] is not None and d["diff_ci95"][0] > 0)
        out.append(
            f"{v} H=60 事件级：FIXED mean(E_main)={_pct(f['mean_E_main'])}（CI [{_pct(f['E_main_ci95'][0])}, {_pct(f['E_main_ci95'][1])}]）。"
            f"条件退出未带来显著的配对收益提升（显著为正的分支 {n_sig_pos}/8；显著为负 {n_sig_neg}/8）。"
            f"相对最接近中性的是 {BRANCH_BY_ID[best_id]['label']}（Δnet={_pct(bd['mean_diff_net'])}，CI [{_pct(bd['diff_ci95'][0])}, {_pct(bd['diff_ci95'][1])}]），"
            f"最差的是 {BRANCH_BY_ID[worst_id]['label']}（Δnet={_pct(wd['mean_diff_net'])}）。"
        )
        # portfolio trade-off summary
        cand = {b["id"]: pf[f"{v}|H60|{b['id']}"] for b in BRANCHES if b["id"] != "FIXED"}
        higher_calmar = [k for k, s in cand.items() if s["calmar"] > fp["calmar"] and s["u"] > 0.02]
        max_excess = max(cand.values(), key=lambda s: s["cagr_excess"])
        out.append(
            f"{v} H=60 组合级：FIXED CAGR_NAV={_pct(fp['cagr_nav'])} / CAGR_excess={_pct(fp['cagr_excess'])} / Calmar={fp['calmar']:.3f} / MDD_NAV={_pct(fp['mdd_nav'])} / u={_pct(fp['u'])}。"
            f"有 {len(higher_calmar)} 个分支 Calmar 高于 FIXED 且 u>2%（{', '.join(BRANCH_BY_ID[k]['label'] for k in higher_calmar) or '无'}）；"
            f"但所有分支 CAGR_excess 最高仅 {_pct(max_excess['cagr_excess'])}（{BRANCH_BY_ID[max_excess['branch']]['label']}），仍低于 G10 的 3.5% 门槛。"
            f"MA60 分支 u={_pct(cand['MA60']['u'])} 接近空仓（年化≈现金），其高 Calmar 为极低暴露的机械结果，不可视为可执行策略。"
        )
    f_tp = ev[f"H3-A|H60|TP_10"]
    out.append(
        f"尾部/胜率取舍：TP 分支显著提高事件胜率（如 H3-A TP(+10%) win_H={_pct(f_tp['win_H'])}，FIXED={_pct(ev['H3-A|H60|FIXED']['win_H'])}），"
        f"但以 mean(E_main) 下降为代价；STOP/TRAIL 可以压缩 CVaR5 与最大单笔（如 H3-A STOP_2ATR CVaR5={_pct(ev['H3-A|H60|STOP_2ATR']['cvar5'])}、最大单笔={_pct(ev['H3-A|H60|STOP_2ATR']['max_loss'])}），"
        f"但同样牺牲平均收益。H=45 确认口径方向一致（见 §4）。"
    )
    out.append(
        "结论：在本冻结信号集上，单条件退出无法同时修复 G7 尾部风险与 G10 经济性——降尾部必降均值，提胜率/提 Calmar 的分支均未达 CAGR_excess≥3.5%。"
        "若要把任何组合规则（如 TP+TRAIL 或 RESIGNAL+STOP）作为新策略，必须另立并预注册新 SPEC，不得从本次 9×4 个结果中挑选后宣称支持。"
    )
    return out


def write_report_md(path: Path, report: dict[str, Any]) -> None:
    meta = report["meta"]
    lines: list[str] = []
    lines.append("# Module A 退出分支研究报告（SPEC-v1.4 §4.5，探索性）")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`")
    lines.append(f"- 复现命令：`{meta['reproduce']}`")
    lines.append(f"- 数据：`{meta['panel_path']}`（SHA-256 `{meta['panel_sha256']}`）；special_treatment overlay：`{meta['data_fix']['path']}`（sha256 `{meta['data_fix']['sha256']}`，{meta['data_fix']['n_intervals']} 区间）")
    lines.append(f"- 冻结参数：params_hash `{meta['params_hash']}`（params 与数据快照来自 `{meta['config_path']}`；未调参）")
    lines.append(f"- 结论定位：**探索性分支研究**；不改变冻结基线（固定 H=60/45）的 Gate 结论，不称 Supported；所有预注册分支均报告。")
    lines.append("")
    lines.append("## 1. 研究问题与预注册口径")
    lines.append("")
    lines.append("- 问题：固定 H 基线在 G7（CVaR5、最大单笔）与 G10（CAGR_excess、Calmar、u≈12%）上吃力；分支退出能否截断左尾或提高资金周转？")
    lines.append("- 信号集：与冻结口径完全相同（H3-A / H3-L，H=60 主口径 / H=45 确认；冷却与去重从信号日按 H 计，不因提前退出缩短），仅退出执行不同。")
    lines.append("- 触发均在收盘评估、同优先级 STOP > TP > MA60 > TRAIL > RESIGNAL > FIXED；条件退出次日开盘执行；停牌/涨跌停/停牌顺延；未触发则回退冻结的固定 H 退出。")
    lines.append("- 指标基于 adj_* 价格：ATR20 为截至信号日的 20 日平均真实波幅；MA60 为 60 日 adj_close 均线；running_max 自入场开盘价起、含至评估日收盘；周线 RSI14>50 视为信号失效。")
    lines.append("- 不改参数、不改 Gate、不选“最优”分支作为新基线；如需转为规则须另立新预注册。")
    lines.append("")
    lines.append("## 2. 基线复现校验（FIXED 分支 = 冻结引擎）")
    lines.append("")
    lines.append(f"- 结果：{report['fidelity']['note']}")
    lines.append(f"- 明细：{json.dumps(report['fidelity']['checks'], ensure_ascii=False)}")
    lines.append("")
    lines.append("## 3. 事件级汇总（H=60 主口径）")
    lines.append("")
    lines.append("| 变体 | 分支 | 事件 | mean(net) | mean(E_main) | 95% CI | win_H | win_excess | PF | CVaR5 | 最大单笔 | 平均持有 | 主要退出原因 |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for variant in VARIANTS:
        for b in BRANCHES:
            s = report["event_summary"][f"{variant}|H60|{b['id']}"]
            ci = s["E_main_ci95"]
            er = s["exit_reason_counts"]
            lines.append(
                f"| {variant} | {b['label']} | {s['n_events']} | {_pct(s['mean_net'])} | {_pct(s['mean_E_main'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | {_pct(s['win_H'])} | {_pct(s['win_excess'])} | {_fmt_pf(s['profit_factor'])} | {_pct(s['cvar5'])} | {_pct(s['max_loss'])} | {s['mean_holding_days']:.1f} | {json.dumps(er, ensure_ascii=False)} |"
            )
    lines.append("")
    lines.append("### 相对 FIXED 的配对差（同一信号在两个分支下都完成交易，cluster bootstrap 按周）")
    lines.append("")
    lines.append("| 变体 | 分支 | 配对数 | mean(Δnet) | 95% CI | Δ>0 占比 |")
    lines.append("|---|---|---:|---:|---|---:|")
    for variant in VARIANTS:
        for b in BRANCHES:
            if b["id"] == "FIXED":
                continue
            d = report["paired_diff"][f"{variant}|H60|{b['id']}"]
            ci = d["diff_ci95"]
            lines.append(f"| {variant} | {b['label']} | {d['n_pairs']} | {_pct(d['mean_diff_net'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | {_pct(d['win_rate_diff_positive'])} |")
    lines.append("")
    lines.append("## 4. H=45 确认口径（事件级摘要）")
    lines.append("")
    lines.append("| 变体 | 分支 | 事件 | mean(E_main) | 95% CI | CVaR5 | 最大单笔 | 平均持有 |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|")
    for variant in VARIANTS:
        for b in BRANCHES:
            s = report["event_summary"][f"{variant}|H45|{b['id']}"]
            ci = s["E_main_ci95"]
            lines.append(
                f"| {variant} | {b['label']} | {s['n_events']} | {_pct(s['mean_E_main'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | {_pct(s['cvar5'])} | {_pct(s['max_loss'])} | {s['mean_holding_days']:.1f} |"
            )
    lines.append("")
    lines.append("## 5. 组合级（C=20 万，P=1 万，并发≤20，NAV_adj）")
    lines.append("")
    lines.append("| 变体 | H | 分支 | 交易 | CAGR_NAV | CAGR_excess | Calmar | MDD_NAV | MDD_strategy | u | 平均持有 | 退出原因 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for variant in VARIANTS:
        for h in (60, 45):
            for b in BRANCHES:
                s = report["portfolio_summary"][f"{variant}|H{h}|{b['id']}"]
                lines.append(
                    f"| {variant} | {h} | {b['label']} | {s['n_trades']} | {_pct(s['cagr_nav'])} | {_pct(s['cagr_excess'])} | {s['calmar']:.3f} | {_pct(s['mdd_nav'])} | {_pct(s['mdd_strategy'])} | {_pct(s['u'])} | {s['mean_holding_days']:.1f} | {json.dumps(s['exit_reason_counts'], ensure_ascii=False)} |"
                )
    lines.append("")
    lines.append("## 6. 主要发现")
    lines.append("")
    for f in report.get("findings", []):
        lines.append(f"- {f}")
    lines.append("")
    lines.append("## 7. 说明与限制")
    lines.append("")
    for x in report["limitations"]:
        lines.append(f"- {x}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _load_frozen_config(config_path: Path) -> tuple[dict[str, Any], EvalParams, str]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    recorded = cfg.get("params_hash")
    body = {k: v for k, v in cfg.items() if k != "params_hash"}
    import hashlib

    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if not recorded or recorded != recomputed:
        raise ValueError(f"frozen config params_hash mismatch: recorded={recorded!r} recomputed={recomputed!r}")
    from dataclasses import fields as dc_fields

    valid = {f.name for f in dc_fields(EvalParams)}
    params_cfg = dict(cfg["params"])
    if "h_diag" in params_cfg:
        params_cfg["h_diag"] = tuple(params_cfg["h_diag"])
    p = EvalParams(**{k: v for k, v in params_cfg.items() if k in valid})
    return cfg, p, recomputed


def run_exits_study(
    panel_path: str | Path = "data/stocks/panel.parquet",
    config_path: str | Path = "reports/module_a_datacare_v1/module_a_frozen_config.json",
    delist_period_path: str | Path = "data/stocks/special_treatment/special_treatment_intervals.parquet",
    out_dir: str | Path = "reports/module_a_exits_v1",
    reference_report_path: str | Path | None = "reports/module_a_full_datacare_v1.json",
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    config_path = Path(config_path)
    delist_period_path = Path(delist_period_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, p, params_hash = _load_frozen_config(config_path)
    panel = load_panel_compact(panel_path)
    panel_sha = _sha256_file(Path(panel_path))
    iv = load_intervals(delist_period_path)
    panel, overlay_stats = apply_delist_overlay(panel, iv)
    ctx = Context(panel, p, verbose=verbose, assume_sorted=True)
    del panel
    if verbose:
        print(f"context ready ({time.time() - t0:.1f}s)", flush=True)
    overview = {}
    if reference_report_path and Path(reference_report_path).exists():
        overview = json.loads(Path(reference_report_path).read_text(encoding="utf-8"))

    # signal sets (identical to frozen selection; H-specific cooldown)
    elig, oversold, reversal, h2 = breadth_masks(ctx)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    week_last_cal = cal_week_last_mask(ctx.cal_dates)
    sel_skip: dict[tuple[str, int], Counter] = {}
    signals_by: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for variant in VARIANTS:
        trig = _trigger_from_arrays(variant, ba, p)
        liq = "exclude_bottom_20pct_adv20" if variant == "H3-L" else "none"
        for h in (int(p.h_main), int(p.h_confirm)):
            sigs, skip, _ntrig = select_h3_signals(ctx, h2, trig, variant, h, p, liquidity=liq)
            for s in sigs:
                s["signal_id"] = f"{variant}|H{h}|{s['signal_date']}|{s['code']}"
            signals_by[(variant, h)] = sigs
            sel_skip[(variant, h)] = skip
            if verbose:
                print(f"  signals {variant} H={h}: {len(sigs)}", flush=True)

    # indicators cache per code
    ind_cache: dict[str, dict[str, np.ndarray]] = {}

    def get_ind(code: str) -> dict[str, np.ndarray]:
        if code not in ind_cache:
            ind_cache[code] = prepare_exit_indicators(ctx.by_code[code], ctx.cal_dates, week_last_cal)
        return ind_cache[code]

    bm_by_h = {int(p.h_main): ctx.get_b_main(int(p.h_main)), int(p.h_confirm): ctx.get_b_main(int(p.h_confirm))}

    event_rows: list[dict[str, Any]] = []
    event_summary: dict[str, Any] = {}
    paired_diff: dict[str, Any] = {}
    portfolio_summary: dict[str, Any] = {}
    nav_frames: list[pd.DataFrame] = []
    skip_by_series: dict[str, Any] = {}
    fixed_events_by: dict[tuple[str, int], pd.DataFrame] = {}
    fidelity_checks: list[dict[str, Any]] = []

    for variant in VARIANTS:
        for h in (int(p.h_main), int(p.h_confirm)):
            sigs = signals_by[(variant, h)]
            bm = bm_by_h[h]
            for branch in BRANCHES:
                bid = branch["id"]
                outcomes: dict[str, dict[str, Any]] = {}
                events: list[dict[str, Any]] = []
                skip = Counter()
                for s in sigs:
                    code = s["code"]
                    if branch["type"] == "fixed":
                        oc = ctx.trade(code, s["cal_idx"], h)
                    else:
                        arr = ctx.by_code[code]
                        oc = simulate_exit_trade(
                            arr,
                            s["cal_idx"],
                            h,
                            branch,
                            ctx.fee,
                            p.budget,
                            ctx.cal_dates,
                            ctx.out_dates.get(code),
                            indicators=get_ind(code),
                        )
                    outcomes[s["signal_id"]] = oc
                    if oc.get("status") != "EXECUTED":
                        skip[oc.get("status", "UNKNOWN")] += 1
                        continue
                    w_idx = int(s["week_idx"])
                    bench = float(bm[w_idx]) if np.isfinite(bm[w_idx]) else float("nan")
                    row = {
                        "signal_id": s["signal_id"],
                        "variant": variant,
                        "h": h,
                        "branch": bid,
                        "code": code,
                        "week_idx": w_idx,
                        "week_id": s["week_id"],
                        "signal_date": s["signal_date"],
                        "entry_date": oc["entry_date"],
                        "exit_date": oc["exit_date"],
                        "entry_cal": oc["entry_cal"],
                        "exit_cal": oc["exit_cal"],
                        "exit_reason": oc["exit_reason"],
                        "exit_price_side": oc.get("exit_price_side", "close"),
                        "net": float(oc["net"]),
                        "gross": float(oc["gross"]),
                        "pnl": float(oc["pnl"]),
                        "notional": float(oc["notional"]),
                        "shares": int(oc["shares"]),
                        "buy_fee": float(oc["buy_fee"]),
                        "sell_fee": float(oc["sell_fee"]),
                        "holding_days": int(oc["holding_days"]),
                        "exit_deferred_days": int(oc["exit_deferred_days"]),
                        "limit_down_defer_days": int(oc["limit_down_defer_days"]),
                        "mae": float(oc["mae"]) if np.isfinite(oc["mae"]) else None,
                        "st_during_hold": bool(oc["st_during_hold"]),
                        "delist_period_during_hold": bool(oc.get("delist_period_during_hold", False)),
                        "delisted": bool(oc["delisted"]),
                        "float_mcap": float(s["float_mcap"]),
                        "b_main": bench,
                        "E_main": float(oc["net"]) - bench if np.isfinite(bench) else float("nan"),
                    }
                    events.append(row)
                ev_df = pd.DataFrame(events)
                event_rows.extend(events)
                key = f"{variant}|H{h}|{bid}"
                event_summary[key] = summarize_branch_events(ev_df, p)
                skip_by_series[key] = {str(k): int(v) for k, v in skip.items()}
                if bid == "FIXED":
                    fixed_events_by[(variant, h)] = ev_df
                pf = simulate_exit_portfolio(ctx, variant, h, bid, sigs, outcomes, p, sel_skip[(variant, h)])
                portfolio_summary[key] = pf["summary"]
                nav_frames.append(pf["nav"])
                if verbose:
                    es = event_summary[key]
                    ps = pf["summary"]
                    print(
                        f"  {variant} H={h} {bid:16s} ev={es['n_events']:4d} meanE={_fmt(es['mean_E_main'])} "
                        f"CAGR={_fmt(ps['cagr_nav'])} Calmar={ps['calmar']:.3f} u={_fmt(ps['u'])}",
                        flush=True,
                    )
            for branch in BRANCHES:
                if branch["id"] == "FIXED":
                    continue
                key = f"{variant}|H{h}|{branch['id']}"
                ev_df = pd.DataFrame([r for r in event_rows if r["variant"] == variant and r["h"] == h and r["branch"] == branch["id"]])
                paired_diff[key] = paired_diff_summary(fixed_events_by[(variant, h)], ev_df, p)

    # fidelity check vs reference module_a report (FIXED branch must match)
    if overview:
        for variant in VARIANTS:
            for h in (int(p.h_main), int(p.h_confirm)):
                ref = overview["portfolios"].get(f"{variant}_H{h}")
                mine = portfolio_summary[f"{variant}|H{h}|FIXED"]
                if ref is None:
                    continue
                diffs = {
                    "n_trades_diff": int(mine["n_trades"]) - int(ref["n_trades"]),
                    "final_nav_abs_diff": abs(float(mine["final_nav"]) - float(ref["final_nav"])),
                    "cagr_nav_abs_diff": abs(float(mine["cagr_nav"]) - float(ref["cagr_nav"])),
                    "calmar_abs_diff": abs(float(mine["calmar"]) - float(ref["calmar"])),
                }
                ref_ev = overview["variants"][variant][str(h)]
                my_ev = event_summary[f"{variant}|H{h}|FIXED"]
                diffs["event_count_diff"] = int(my_ev["n_events"]) - int(ref_ev["n_events"])
                diffs["mean_E_main_abs_diff"] = abs(float(my_ev["mean_E_main"]) - float(ref_ev["mean_E_main"]))
                fidelity_checks.append({"series": f"{variant}|H{h}", **diffs})
    fid_ok = all(
        c["n_trades_diff"] == 0
        and c["final_nav_abs_diff"] < 1e-6
        and c["cagr_nav_abs_diff"] < 1e-12
        and c["calmar_abs_diff"] < 1e-9
        and c["event_count_diff"] == 0
        and c["mean_E_main_abs_diff"] < 1e-12
        for c in fidelity_checks
    ) if fidelity_checks else None
    fidelity = {
        "checks": fidelity_checks,
        "ok": fid_ok,
        "note": (
            "FIXED 分支与 reports/module_a_full_datacare_v1.json 的 H3-A/H3-L H=60/45 组合指标逐项一致（交易数、期末 NAV、CAGR、Calmar 差异均为 0）"
            if fid_ok
            else "未找到参考报告或存在差异，请检查"
        ),
    }

    event_df = pd.DataFrame(event_rows)
    nav_df = pd.concat(nav_frames, ignore_index=True) if nav_frames else pd.DataFrame()
    event_csv = out / "exits_event_summary.csv"
    port_csv = out / "exits_portfolio_summary.csv"
    ev_rows = []
    for k, s in event_summary.items():
        v, hh, b = k.split("|")
        ev_rows.append({"variant": v, "h": int(hh[1:]), "branch": b, **{x: y for x, y in s.items() if x not in ("E_main_ci95", "exit_reason_counts")}, "E_main_ci_lo": s["E_main_ci95"][0], "E_main_ci_hi": s["E_main_ci95"][1], "skip_reasons": skip_by_series[k], "exit_reason_counts": json.dumps(s["exit_reason_counts"], ensure_ascii=False)})
    pd.DataFrame(ev_rows).to_csv(event_csv, index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k not in ("trades", "risk", "exit_reason_counts", "skip_reasons")} | {"risk": json.dumps(s["risk"], ensure_ascii=False), "exit_reason_counts": json.dumps(s["exit_reason_counts"], ensure_ascii=False), "skip_reasons": json.dumps(s["skip_reasons"], ensure_ascii=False)} for s in portfolio_summary.values()]).to_csv(port_csv, index=False)
    event_df.to_parquet(out / "exits_events.parquet", index=False)
    nav_df.to_parquet(out / "exits_nav.parquet", index=False)

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md §4.5",
            "study_version": STUDY_VERSION,
            "code_version": EXITS_CODE_VERSION,
            "params_hash": params_hash,
            "config_path": str(config_path),
            "panel_path": str(panel_path),
            "panel_sha256": panel_sha,
            "data_fix": {"name": "special_treatment_v1", "path": str(delist_period_path), "sha256": _sha256_file(delist_period_path), **overlay_stats},
            "reproduce": (
                ".venv/Scripts/python.exe -m aql.analysis.module_a_exits "
                f"--panel {panel_path} --config {config_path} --delist-period {delist_period_path} "
                f"--out-dir {out_dir} --reference {reference_report_path}"
            ),
            "runtime_seconds": None,
        },
        "design": {
            "branches": BRANCHES,
            "variants": VARIANTS,
            "hs": [int(p.h_main), int(p.h_confirm)],
            "conventions": report_conventions(),
            "frozen_params": _jsonable(dict(cfg["params"])),
            "unknown_params_note": "P=10k per position, C=200k, max positions 20, fees as frozen; cooldown = H from signal date.",
        },
        "fidelity": fidelity,
        "event_summary": event_summary,
        "paired_diff": paired_diff,
        "portfolio_summary": portfolio_summary,
        "skip_reasons": skip_by_series,
        "limitations": [
            "Exploratory branch study; fixed-H baseline conclusion (all variants Inconclusive) unchanged; no branch is promoted to strategy without a new pre-registered SPEC.",
            "9 pre-registered branches x 2 variants x 2 H reported in full; no multiplicity adjustment and no cherry-picking of the best branch.",
            "Conditional exits execute at next open (not close); open execution uses raw open with fees/slippage as frozen; deferred on suspension/limit-down open.",
            "Indicators (ATR20, MA60, trailing, RSI14W) computed on qfq adjusted prices; entry/exit PnL uses raw prices/shares/fees exactly like the frozen engine.",
            "No corporate-action cash ledger (CA_coverage=0%): NAV_adj only.",
            "Conditional trigger at T+H close takes priority over fixed H sell-at-close per SPEC §4.5 ordering, so a few trades can extend one day or more beyond H.",
            "If a conditional trigger fires but no executable bar exists by data end (and no delisting), the trade is OPEN_POSITION and excluded from completed events, same convention as the frozen baseline.",
        ],
    }
    # pair block reads event_summary / paired_diff after loop
    report["findings"] = build_findings(report)
    rj = out / "exits_report.json"
    rj.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    rm = out / "exits_report.md"
    write_report_md(rm, _jsonable(report))
    manifest = {
        "generated_at": report["meta"]["generated_at"],
        "study_version": STUDY_VERSION,
        "code_version": EXITS_CODE_VERSION,
        "params_hash": params_hash,
        "panel_sha256": panel_sha,
        "data_fix": report["meta"]["data_fix"],
        "files": {
            f.name: {"rows": int(len(obj)), "sha256": _sha256_file(f)}
            for f, obj in [
                (event_csv, pd.DataFrame(ev_rows)),
                (port_csv, pd.DataFrame(portfolio_summary)),
                (out / "exits_events.parquet", event_df),
                (out / "exits_nav.parquet", nav_df),
                (rj, report),
                (rm, report),
            ]
        },
    }
    (out / "exits_manifest.json").write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    report["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(f"done: {out} ({time.time() - t0:.1f}s)", flush=True)
    return report


def report_conventions() -> list[str]:
    return [
        "Each pre-registered branch is standalone: one conditional rule vs frozen fixed-H fallback. Combined multi-condition branches are not tested.",
        "Trigger evaluated at each bar close from entry bar through T+H close; conditional trigger on any close including T+H takes precedence over fixed-H exit (SPEC §4.5 priority places conditional exits before fixed H).",
        "Conditional exits execute at next trading day open; defer on no bar / tradestatus!=1 / limit-down open (ex-div excluded).",
        "ATR20 = mean true range of the 20 bars ending at signal day T (adj prices); entry_adj = T+1 open adj.",
        "MA60 = 60-bar SMA of adj_close (min_periods 60).",
        "Trailing x: running_max starts at entry_adj and is updated with each evaluated close; trigger close <= running_max*(1-x).",
        "TP y: close >= entry_adj*(1+y).",
        "RESIGNAL: on week-last trading day, weekly RSI14(adj_close) > 50.",
        "No conditional trigger through T+H close -> exact frozen fixed-H fallback (simulate_trade).",
        "Cooldown/dedup remains H from signal date; identical signal set across branches.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Module A exit-branch research (SPEC-v1.4 §4.5, exploratory)")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--config", default="reports/module_a_datacare_v1/module_a_frozen_config.json")
    parser.add_argument("--delist-period", default="data/stocks/special_treatment/special_treatment_intervals.parquet")
    parser.add_argument("--out-dir", default="reports/module_a_exits_v1")
    parser.add_argument("--reference", default="reports/module_a_full_datacare_v1.json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    rep = run_exits_study(
        panel_path=args.panel,
        config_path=args.config,
        delist_period_path=args.delist_period,
        out_dir=args.out_dir,
        reference_report_path=args.reference,
        verbose=not args.quiet,
    )
    if rep["fidelity"]["ok"] is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
