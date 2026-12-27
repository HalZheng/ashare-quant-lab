from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from ..analysis.power import rsi_wilder
from ..fees import FeeModel


@dataclass(frozen=True)
class ModuleAParams:
    rsi_w: int = 14
    rsi_w_threshold: float = 30.0
    rsi_d: int = 6
    confirm: str = "1d"  # 1d / 2d / reclaim
    cap_threshold: float = 3e9  # 30 亿流通市值
    min_listed_days: int = 365
    min_weekly_bars: int = 20
    min_daily_bars: int = 7
    h: int = 60
    h3_count: int = 20
    h3_ratio: float = 0.0075
    h3_oversold_ratio: float = 0.10
    h3_reversal_ratio: float = 0.40
    top_n: int = 3
    adv20_drop: float = 0.20
    n_random: int = 1000
    seed: int = 42
    budget: float = 10_000.0


def prepare(panel: pd.DataFrame, params: ModuleAParams = ModuleAParams()) -> pd.DataFrame:
    """Compute weekly/monthly-independent indicators and PIT eligibility flags."""
    out = panel.sort_values(["code", "date"]).copy()
    if "is_st" not in out.columns:
        out["is_st"] = False
    if "tradestatus" not in out.columns:
        out["tradestatus"] = 1
    if "is_main_board" not in out.columns:
        out["is_main_board"] = True
    if "ipo_date" not in out.columns:
        out["ipo_date"] = pd.NaT

    iso = out["date"].dt.isocalendar()
    out["_iy"] = iso.year.to_numpy()
    out["_iw"] = iso.week.to_numpy()
    weekly = out.groupby(["code", "_iy", "_iw"], as_index=False).tail(1)[["code", "date", "adj_close"]]
    weekly = weekly.sort_values(["code", "date"])
    weekly["weekly_rsi"] = weekly.groupby("code")["adj_close"].transform(
        lambda s: rsi_wilder(s, params.rsi_w)
    )
    weekly["weekly_count"] = weekly.groupby("code").cumcount() + 1
    out = out.merge(
        weekly[["code", "date", "weekly_rsi", "weekly_count"]],
        on=["code", "date"],
        how="left",
    )

    out["rsi_d"] = out.groupby("code")["adj_close"].transform(
        lambda s: rsi_wilder(s, params.rsi_d)
    )
    out["rsi_d_prev1"] = out.groupby("code")["rsi_d"].shift(1)
    out["rsi_d_prev2"] = out.groupby("code")["rsi_d"].shift(2)
    out["high_prev1"] = out.groupby("code")["high"].shift(1)
    out["daily_count"] = out.groupby("code").cumcount() + 1
    out["adv20"] = out.groupby("code")["amount"].transform(
        lambda s: s.rolling(20, min_periods=15).mean()
    )
    out["listed_days"] = (out["date"] - pd.to_datetime(out["ipo_date"], errors="coerce")).dt.days

    out["eligible"] = (
        out["is_main_board"].fillna(True).astype(bool)
        & ~out["is_st"].fillna(False).astype(bool)
        & (pd.to_numeric(out["tradestatus"], errors="coerce").fillna(1) == 1)
        & (out["listed_days"] >= params.min_listed_days)
        & out["close"].notna()
        & (out["close"] > 0)
        & out["float_shares"].notna()
        & (out["float_shares"] > 0)
        & (out["weekly_count"] >= params.min_weekly_bars)
        & (out["daily_count"] >= params.min_daily_bars)
        & out["weekly_rsi"].notna()
    )
    out["oversold"] = out["eligible"] & (out["weekly_rsi"] < params.rsi_w_threshold)
    if params.confirm == "2d":
        confirmed = (out["rsi_d"] > out["rsi_d_prev1"]) & (out["rsi_d_prev1"] > out["rsi_d_prev2"])
    elif params.confirm == "reclaim":
        confirmed = out["close"] > out["high_prev1"]
    else:
        confirmed = out["rsi_d"] > out["rsi_d_prev1"]
    out["reversal"] = out["oversold"] & confirmed
    out["h1"] = out["oversold"] & (out["float_mcap"] < params.cap_threshold)
    out["h2"] = out["reversal"] & (out["float_mcap"] < params.cap_threshold)
    out = out.drop(columns=["_iy", "_iw"])
    return out


def compute_breadth(prepared: pd.DataFrame) -> pd.DataFrame:
    g = prepared.groupby("date")
    breadth = pd.DataFrame(
        {
            "n_eligible": g["eligible"].sum(),
            "n_oversold": g["oversold"].sum(),
            "n_reversal": g["reversal"].sum(),
            "n_h2": g["h2"].sum(),
        }
    )
    weekly_dates = prepared.loc[prepared["weekly_rsi"].notna(), "date"].unique()
    breadth = breadth.loc[breadth.index.isin(weekly_dates)].sort_index()
    breadth["oversold_ratio"] = breadth["n_oversold"] / breadth["n_eligible"].replace(0, np.nan)
    breadth["reversal_ratio"] = breadth["n_reversal"] / breadth["n_oversold"].replace(0, np.nan)
    breadth["candidate_ratio"] = breadth["n_h2"] / breadth["n_eligible"].replace(0, np.nan)
    return breadth


def h3_triggers(row: pd.Series, params: ModuleAParams = ModuleAParams()) -> dict[str, bool]:
    return {
        "H3-A": bool(row["n_h2"] >= params.h3_count),
        "H3-R": bool(row["candidate_ratio"] >= params.h3_ratio),
        "H3-M": bool(row["oversold_ratio"] >= params.h3_oversold_ratio),
        "H3-MR": bool(
            row["oversold_ratio"] >= params.h3_oversold_ratio
            and row["reversal_ratio"] >= params.h3_reversal_ratio
        ),
        "H3-L": bool(row["n_h2"] >= params.h3_count),
    }


def select_candidates(
    prepared: pd.DataFrame,
    signal_date: pd.Timestamp,
    variant: str = "H3-A",
    params: ModuleAParams = ModuleAParams(),
) -> pd.DataFrame:
    rows = prepared[(prepared["date"] == signal_date) & prepared["h2"]].copy()
    if rows.empty:
        return rows
    if variant == "H3-L":
        cut = rows["adv20"].quantile(params.adv20_drop)
        rows = rows[rows["adv20"].fillna(0) >= cut] if pd.notna(cut) else rows
    return rows.sort_values("float_mcap").reset_index(drop=True)


def _index_by_code(prepared: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {code: df.reset_index(drop=True) for code, df in prepared.groupby("code", sort=False)}


def forward_return(
    code_df: pd.DataFrame,
    signal_date: pd.Timestamp,
    h: int = 60,
    params: ModuleAParams = ModuleAParams(),
    max_defer: int = 5,
) -> dict | None:
    dates = code_df["date"].to_numpy()
    idx = int(np.searchsorted(dates, np.datetime64(signal_date)))
    if idx >= len(dates) or dates[idx] != np.datetime64(signal_date):
        return None
    entry_idx = idx + 1
    exit_idx = idx + h
    if entry_idx >= len(dates) or exit_idx >= len(dates):
        return None
    if bool(code_df.at[entry_idx, "limit_up_open"]) or bool(code_df.at[entry_idx, "one_word_board"]):
        return {"status": "LIMIT_UP_OPEN"}
    orig_exit = exit_idx
    while exit_idx < len(dates) and bool(code_df.at[exit_idx, "limit_down_close"]) and exit_idx - orig_exit < max_defer:
        exit_idx += 1
    if exit_idx >= len(dates):
        return {"status": "OPEN_POSITION"}
    entry_open = float(code_df.at[entry_idx, "adj_open"])
    exit_close = float(code_df.at[exit_idx, "adj_close"])
    entry_raw = float(code_df.at[entry_idx, "open"])
    exit_raw = float(code_df.at[exit_idx, "close"])
    if not np.isfinite(entry_open) or not np.isfinite(exit_close) or entry_open <= 0:
        return {"status": "BAD_PRICE"}
    shares = int(params.budget // (entry_raw * 100)) * 100
    if shares <= 0:
        return {"status": "LOT_TOO_EXPENSIVE"}
    amount = shares * entry_raw
    fee = FeeModel()
    buy_fee = fee.cost("BUY", amount, code_df.at[entry_idx, "date"].date(), "stock").total
    sell_fee = fee.cost("SELL", shares * exit_raw, code_df.at[exit_idx, "date"].date(), "stock").total
    gross = exit_close / entry_open - 1.0
    net = (shares * exit_raw - sell_fee - amount - buy_fee) / (amount + buy_fee)
    return {
        "status": "EXECUTED",
        "signal_date": pd.Timestamp(signal_date).date(),
        "entry_date": code_df.at[entry_idx, "date"].date(),
        "exit_date": code_df.at[exit_idx, "date"].date(),
        "exit_deferred": exit_idx - orig_exit,
        "gross": gross,
        "net": net,
        "entry_open": entry_open,
        "exit_close": exit_close,
    }


def c1_distribution(
    pool_returns: Iterable[float],
    k: int = 3,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict:
    arr = np.asarray(list(pool_returns), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n_pool": 0, "mean": float("nan"), "p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
    k = min(k, len(arr))
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(arr, size=k, replace=False).mean() for _ in range(n_draws)])
    return {
        "n_pool": int(len(arr)),
        "n_draws": int(n_draws),
        "mean": float(draws.mean()),
        "p05": float(np.percentile(draws, 5)),
        "p50": float(np.percentile(draws, 50)),
        "p95": float(np.percentile(draws, 95)),
    }


def run(
    panel: pd.DataFrame,
    params: ModuleAParams = ModuleAParams(),
    start: str | None = None,
    end: str | None = None,
) -> dict:
    prepared = prepare(panel, params)
    breadth = compute_breadth(prepared)
    if start:
        breadth = breadth[breadth.index >= pd.Timestamp(start)]
    if end:
        breadth = breadth[breadth.index <= pd.Timestamp(end)]
    by_code = _index_by_code(prepared)
    last_blocked: dict[str, int] = {}
    signals: list[dict] = []
    events: list[dict] = []
    controls: dict[str, list[dict]] = {"C1-A": [], "C1-L": []}

    for sig_date, row in breadth.iterrows():
        trig = h3_triggers(row, params)
        if not any(trig.values()):
            continue
        date_str = str(sig_date.date())
        variants = ["H3-A", "H3-R", "H3-M", "H3-MR", "H3-L"]
        h2_pool = prepared[(prepared["date"] == sig_date) & prepared["h2"]]
        pool_returns: dict[str, list[float]] = {}
        for variant in variants:
            if not trig[variant]:
                continue
            cand = select_candidates(prepared, sig_date, variant, params)
            selected = []
            for _, c in cand.iterrows():
                code = c["code"]
                code_df = by_code[code]
                idx = int(np.searchsorted(code_df["date"].to_numpy(), np.datetime64(sig_date)))
                if code in last_blocked and idx <= last_blocked[code]:
                    continue
                selected.append(code)
                if len(selected) >= params.top_n:
                    break
            for code in selected:
                res = forward_return(by_code[code], sig_date, params.h, params)
                status = res["status"] if res else "NO_DATA"
                rec = {
                    "variant": variant,
                    "code": code,
                    "signal_date": date_str,
                    "status": status,
                }
                if res and status == "EXECUTED":
                    rec.update({k: res[k] for k in ("entry_date", "exit_date", "gross", "net", "exit_deferred")})
                    events.append(rec)
                signals.append(rec)
                code_df = by_code[code]
                idx = int(np.searchsorted(code_df["date"].to_numpy(), np.datetime64(sig_date)))
                last_blocked[code] = idx + params.h
            # C1 candidate pool forward returns (all h2 candidates, no holding-window skip)
            if variant in ("H3-A", "H3-L"):
                key = "C1-A" if variant == "H3-A" else "C1-L"
                if key not in pool_returns:
                    pool = h2_pool if variant == "H3-A" else select_candidates(prepared, sig_date, "H3-L", params)
                    rets = []
                    for _, c in pool.iterrows():
                        r = forward_return(by_code[c["code"]], sig_date, params.h, params)
                        if r and r["status"] == "EXECUTED":
                            rets.append(r["net"])
                    pool_returns[key] = rets
                    dist = c1_distribution(rets, k=params.top_n, n_draws=params.n_random, seed=params.seed)
                    controls[key].append({"signal_date": date_str, **dist})

    return {
        "params": params.__dict__,
        "n_weekly_dates": int(len(breadth)),
        "breadth": breadth,
        "signals": signals,
        "events": events,
        "controls": controls,
    }
