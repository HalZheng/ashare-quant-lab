from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

DEFAULT_INDEX_CODES = [
    "000300",
    "H00300",
    "000905",
    "000852",
    "000922",
    "H30269",
    "000986",
    "000992",
    "932077",
    "931775",
]

DEFAULT_ETF_SYMBOLS = ["sh510300", "sh510500", "sh512100", "sh512890"]


def _coverage(df: pd.DataFrame, date_col: str, ohlc_cols: list[str]) -> dict:
    dates = pd.to_datetime(df[date_col])
    out = {
        "rows": int(len(df)),
        "start": str(dates.min().date()) if len(df) else None,
        "end": str(dates.max().date()) if len(df) else None,
        "columns": list(df.columns),
    }
    present = [c for c in ohlc_cols if c in df.columns]
    out["ohlc_nonnull"] = {c: int(df[c].notna().sum()) for c in present}
    if present:
        mask = df[present].notna().all(axis=1)
        sub = dates[mask]
        out["ohlc_start"] = str(sub.min().date()) if len(sub) else None
        out["ohlc_end"] = str(sub.max().date()) if len(sub) else None
    return out


def probe_index(code: str, start: str = "20100101", end: str = "20261225") -> dict:
    import akshare as ak  # lazy import

    try:
        df = ak.index_hist_csindex(symbol=code, start_date=start, end_date=end)
    except Exception as exc:  # pragma: no cover - network dependent
        return {"code": code, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    info = _coverage(df, "日期", ["开盘", "最高", "最低", "收盘"])
    info.update({"code": code, "ok": True, "source": "csindex"})
    if "样本数量" in df.columns and len(df):
        info["samples_last"] = int(df["样本数量"].iloc[-1])
    return info


def probe_etf(symbol: str) -> dict:
    import akshare as ak  # lazy import

    try:
        df = ak.fund_etf_hist_sina(symbol=symbol)
    except Exception as exc:  # pragma: no cover - network dependent
        return {"symbol": symbol, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    info = _coverage(df, "date", ["open", "high", "low", "close"])
    info.update({"symbol": symbol, "ok": True, "source": "sina"})
    return info


def probe_calendar() -> dict:
    import akshare as ak  # lazy import

    try:
        df = ak.calendar_trade_date_hist_sina()
    except Exception as exc:  # pragma: no cover - network dependent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    dates = pd.to_datetime(df["trade_date"])
    return {
        "ok": True,
        "rows": int(len(df)),
        "start": str(dates.min().date()),
        "end": str(dates.max().date()),
        "source": "sina",
    }


def probe_constituents(symbol: str = "000300") -> dict:
    import akshare as ak  # lazy import

    try:
        df = ak.index_stock_cons_csindex(symbol=symbol)
    except Exception as exc:  # pragma: no cover - network dependent
        return {"symbol": symbol, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    dates = sorted({str(x) for x in df["日期"].unique()}) if "日期" in df.columns else []
    return {
        "symbol": symbol,
        "ok": True,
        "rows": int(len(df)),
        "n_dates": len(dates),
        "dates": dates[:5],
        "note": "current snapshot only" if len(dates) <= 1 else "multiple dates",
    }


def probe_cash_rate() -> dict:
    import akshare as ak  # lazy import

    out: dict = {}
    try:
        df = ak.interest_rate_shibor_js()
        dates = pd.to_datetime(df["日期"])
        out["shibor_1w"] = {
            "ok": True,
            "rows": int(len(df)),
            "start": str(dates.min().date()),
            "end": str(dates.max().date()),
            "columns": list(df.columns)[:6],
        }
    except Exception as exc:  # pragma: no cover - network dependent
        out["shibor_1w"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


def run_default() -> dict:
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "spec": "SPEC-v1.4.md",
        "index": [probe_index(c) for c in DEFAULT_INDEX_CODES],
        "etf": [probe_etf(s) for s in DEFAULT_ETF_SYMBOLS],
        "calendar": probe_calendar(),
        "constituents": probe_constituents("000300"),
        "cash_rate": probe_cash_rate(),
    }
    ok_index = [x for x in report["index"] if x.get("ok")]
    ok_etf = [x for x in report["etf"] if x.get("ok")]
    report["summary"] = {
        "index_ok": len(ok_index),
        "index_total": len(report["index"]),
        "etf_ok": len(ok_etf),
        "etf_total": len(report["etf"]),
        "calendar_ok": bool(report["calendar"].get("ok")),
        "constituents_ok": bool(report["constituents"].get("ok")),
        "cash_rate_ok": bool(report["cash_rate"].get("shibor_1w", {}).get("ok")),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 data source probe")
    parser.add_argument("--out", default="reports/phase0_data_probe.json")
    args = parser.parse_args()
    report = run_default()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
