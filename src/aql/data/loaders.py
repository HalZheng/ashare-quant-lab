from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..calendar import TradingCalendar


def _retry(fn, *args, retries: int = 3, **kwargs):
    last: Exception | None = None
    for i in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # network / transient
            last = exc
            if i + 1 < retries:
                time.sleep(2.0 * (i + 1))
    assert last is not None
    raise last

INDEX_TOTAL_CODES: dict[str, str] = {
    "000300": "H00300",
    "000905": "H00905",
    "000852": "H00852",
    "000922": "H00922",
    "H30269": "H20269",
    **{f"00098{i}": f"H0098{i}" for i in range(6, 10)},
    "000990": "H00990",
    "000991": "H00991",
    "000992": "H00992",
    "000993": "H00993",
    "000994": "H00994",
    "000995": "H00995",
    **{f"9320{i}": f"9320{i}CNY01" for i in range(77, 87)},
    "931775": "931775CNY01",
}

_CANONICAL_INDEX_COLS = ["date", "open", "high", "low", "close", "volume", "amount", "code", "return_type"]


def _to_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.date


def load_index_daily(
    code: str,
    start: str = "20100101",
    end: str = "20261231",
    return_type: str = "price",
) -> pd.DataFrame:
    import akshare as ak  # lazy import

    df = _retry(ak.index_hist_csindex, symbol=code, start_date=start, end_date=end)
    df = df.rename(
        columns={
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
            "成交金额": "amount",
            "样本数量": "samples",
        }
    )
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = _to_date(df["date"])
    df["code"] = code
    df["return_type"] = return_type
    keep = [c for c in _CANONICAL_INDEX_COLS + ["samples"] if c in df.columns]
    return df[keep].sort_values("date").reset_index(drop=True)


def load_total_return_index(code: str, start: str = "20100101", end: str = "20261231") -> pd.DataFrame:
    total_code = INDEX_TOTAL_CODES.get(code)
    if total_code is None:
        raise KeyError(f"no total-return code mapped for {code}")
    return load_index_daily(total_code, start=start, end=end, return_type="total")


def load_etf_daily(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    import akshare as ak  # lazy import

    df = _retry(ak.fund_etf_hist_sina, symbol=symbol)
    df = df.rename(columns={"date": "date", "amount": "amount"})
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = _to_date(df["date"])
    df["code"] = symbol
    df["return_type"] = "price"
    if start:
        df = df[df["date"] >= date.fromisoformat(start)]
    if end:
        df = df[df["date"] <= date.fromisoformat(end)]
    return df[_CANONICAL_INDEX_COLS].sort_values("date").reset_index(drop=True)


def load_calendar() -> TradingCalendar:
    return TradingCalendar.from_akshare()


def load_cash_rate_shibor() -> pd.DataFrame:
    import akshare as ak  # lazy import

    df = _retry(ak.interest_rate_shibor_js)
    out = df[["日期", "1W-定价"]].rename(columns={"日期": "date", "1W-定价": "rate_1w"})
    out["date"] = _to_date(out["date"])
    out["rate_1w"] = pd.to_numeric(out["rate_1w"], errors="coerce") / 100.0
    return out.dropna().sort_values("date").reset_index(drop=True)


def load_cash_rate_shibor_1w(
    start: str = "20100101",
    end: str = "20261231",
    cache_path: str | Path = "data/cash_rate_shibor_1w.parquet",
) -> pd.DataFrame:
    """Full-history Shibor 1W (decimal, PIT). Proxy for 7-day money-market cash rate (O-9)."""
    path = Path(cache_path)
    if path.exists():
        out = pd.read_parquet(path)
        out["date"] = pd.to_datetime(out["date"]).dt.date
    else:
        import akshare as ak  # lazy import

        df = _retry(
            ak.interest_rate_interbank_em,
            market="上海银行同业拆借市场",
            symbol="Shibor人民币",
            indicator="1周",
        )
        out = df.rename(columns={"报告日": "date", "利率": "rate_1w"})[["date", "rate_1w"]].copy()
        out["date"] = pd.to_datetime(out["date"]).dt.date
        out["rate_1w"] = pd.to_numeric(out["rate_1w"], errors="coerce") / 100.0
        out = out.dropna().sort_values("date").reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
    lo = date.fromisoformat(f"{start[:4]}-{start[4:6]}-{start[6:]}")
    hi = date.fromisoformat(f"{end[:4]}-{end[4:6]}-{end[6:]}")
    out = out[(out["date"] >= lo) & (out["date"] <= hi)].reset_index(drop=True)
    return out


def load_total_return_index_cached(
    code: str,
    start: str = "20100101",
    end: str = "20261231",
    cache_dir: str | Path = "data/index",
) -> pd.DataFrame:
    total_code = INDEX_TOTAL_CODES.get(code)
    if total_code is None:
        raise KeyError(f"no total-return code mapped for {code}")
    path = Path(cache_dir) / f"{total_code}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        df = load_total_return_index(code, start=start, end=end)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    df["date"] = pd.to_datetime(df["date"])
    return df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].sort_values("date").reset_index(drop=True)


def load_stock_daily_baostock(
    code: str,
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    adjust: str = "raw",
) -> pd.DataFrame:
    """Load A-share daily bars from baostock.

    adjust: "raw" (不复权), "qfq" (前复权), "hfq" (后复权).
    """
    import baostock as bs  # lazy import

    flag = {"raw": "3", "qfq": "2", "hfq": "1"}[adjust]
    bs_code = ("sh." if code.startswith("6") else "sz.") + code
    fields = "date,open,high,low,close,volume,amount,turn,tradestatus,isST,pctChg"
    bs.login()
    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            fields,
            start_date=start,
            end_date=end,
            frequency="d",
            adjustflag=flag,
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()
    df = pd.DataFrame(rows, columns=fields.split(","))
    for col in ["open", "high", "low", "close", "volume", "amount", "turn", "pctChg"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = _to_date(df["date"])
    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(int)
    df["is_st"] = df["isST"].astype(str).eq("1")
    df["code"] = code
    df["adjust"] = adjust
    return df[
        ["date", "open", "high", "low", "close", "volume", "amount", "turn", "tradestatus", "is_st", "pctChg", "code", "adjust"]
    ].sort_values("date").reset_index(drop=True)


def write_manifest(path: str | Path, datasets: dict[str, pd.DataFrame]) -> dict:
    manifest: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"), "datasets": {}}
    for name, df in datasets.items():
        payload = df.to_csv(index=False).encode("utf-8")
        manifest["datasets"][name] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
