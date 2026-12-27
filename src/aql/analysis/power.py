from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.loaders import load_total_return_index
from ..metrics import mde as mde_fn

TRADING_DAYS = 242


def _to_datetime(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


def weekly_close(df: pd.DataFrame) -> pd.DataFrame:
    d = _to_datetime(df)
    iso = d["date"].dt.isocalendar()
    d["iso_year"] = iso.year.to_numpy()
    d["iso_week"] = iso.week.to_numpy()
    weekly = d.groupby(["iso_year", "iso_week"], as_index=False).tail(1)
    return weekly[["date", "close"]].reset_index(drop=True)


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    out = _to_datetime(df)
    out[f"rsi{period}"] = rsi_wilder(out["close"], period)
    return out


def add_ma(df: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    out = _to_datetime(df)
    out[f"ma{window}"] = out["close"].rolling(window, min_periods=window).mean()
    return out


def build_events(
    index_daily: pd.DataFrame,
    regime_daily: pd.DataFrame | None = None,
    rsi_threshold: float = 30.0,
    h: int = 60,
    cooling: int | None = None,
    ma_window: int = 200,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Count weekly RSI<threshold events with T+H forward returns.

    Entry proxy: T+1 close (total-return index has no reliable open).
    Exit: T+1+H close. This is an H-trading-day forward return from entry.
    """
    daily = _to_datetime(index_daily)
    if start:
        daily = daily[daily["date"] >= pd.Timestamp(start)]
    if end:
        daily = daily[daily["date"] <= pd.Timestamp(end)]
    daily = daily.reset_index(drop=True)
    if len(daily) <= h + 2:
        return {"n_events": 0, "error": "not enough data"}

    weekly = weekly_close(daily)
    weekly["rsi14"] = rsi_wilder(weekly["close"], 14)
    signals = weekly[weekly["rsi14"] < rsi_threshold].copy()
    if cooling is None:
        cooling = h

    regime = None
    if regime_daily is not None:
        regime = add_ma(regime_daily, ma_window)
        regime = regime.set_index("date")

    dates = daily["date"].to_numpy()
    close = daily["close"].to_numpy()
    events = []
    last_idx = -10**9
    for sig_date in signals["date"]:
        idx = int(np.searchsorted(dates, np.datetime64(sig_date)))
        if idx >= len(dates) or dates[idx] != np.datetime64(sig_date):
            continue
        if idx - last_idx < cooling:
            continue
        entry_idx = idx + 1
        exit_idx = idx + 1 + h
        if exit_idx >= len(dates):
            continue
        fwd = close[exit_idx] / close[entry_idx] - 1.0
        regime_state = "NA"
        if regime is not None and sig_date in regime.index:
            row = regime.loc[sig_date]
            if pd.notna(row[f"ma{ma_window}"]):
                regime_state = "ABOVE" if row["close"] > row[f"ma{ma_window}"] else "BELOW"
        events.append(
            {
                "signal_date": str(pd.Timestamp(sig_date).date()),
                "rsi14": float(signals.loc[signals["date"] == sig_date, "rsi14"].iloc[0]),
                "forward_return": float(fwd),
                "regime": regime_state,
                "cluster_week": f"{pd.Timestamp(sig_date).isocalendar().year}-W{pd.Timestamp(sig_date).isocalendar().week:02d}",
            }
        )
        last_idx = idx

    rets = np.asarray([e["forward_return"] for e in events], dtype=float)
    n = len(rets)
    sigma = float(rets.std(ddof=1)) if n > 1 else float("nan")
    return {
        "n_events": n,
        "n_clusters": len({e["cluster_week"] for e in events}),
        "n_above": sum(e["regime"] == "ABOVE" for e in events),
        "n_below": sum(e["regime"] == "BELOW" for e in events),
        "sigma": sigma,
        "mde": float(mde_fn(sigma, n)) if n > 1 else float("nan"),
        "mean_forward": float(rets.mean()) if n else float("nan"),
        "events": events,
    }


def run_power_check() -> dict:
    regime = load_total_return_index("000300", start="20100101", end="20261231")
    specs = {
        "000300": "2010-01-01",
        "000905": "2010-01-01",
        "000852": "2014-10-17",
    }
    out: dict = {"spec": "SPEC-v1.4.md", "regime": "000300 total return > MA200", "results": []}
    for code, start in specs.items():
        try:
            daily = load_total_return_index(code, start="20100101", end="20261231")
        except Exception as exc:
            out["results"].append({"code": code, "start": start, "error": f"{type(exc).__name__}: {exc}"})
            continue
        time.sleep(1.0)
        for h in (20, 45, 60):
            for thr in (25, 30, 35):
                res = build_events(daily, regime, rsi_threshold=thr, h=h, start=start)
                out["results"].append(
                    {
                        "code": code,
                        "start": start,
                        "h": h,
                        "rsi_threshold": thr,
                        **{k: v for k, v in res.items() if k != "events"},
                    }
                )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0-C power check")
    parser.add_argument("--out", default="reports/phase0_power_check.json")
    args = parser.parse_args()
    report = run_power_check()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for row in report["results"]:
        print(
            f'{row["code"]} H={row["h"]:3d} RSI<{row["rsi_threshold"]:2d} '
            f'n={row["n_events"]:2d} above={row["n_above"]:2d} below={row["n_below"]:2d} '
            f'MDE={row["mde"]:.3f}' if row["n_events"] > 1 else f'{row["code"]} H={row["h"]} RSI<{row["rsi_threshold"]} n={row["n_events"]}'
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
