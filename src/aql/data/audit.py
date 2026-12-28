from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .loaders import INDEX_TOTAL_CODES, load_etf_daily, load_index_daily, load_total_return_index

AUDIT_CODES = ["000300", "000905", "000852", "000922", "H30269", "000986", "000992", "932077", "931775"]
AUDIT_ETFS = ["sh510300", "sh510500", "sh512100", "sh512890"]


def _ohlc_stats(df: pd.DataFrame) -> dict:
    cols = ["open", "high", "low", "close"]
    present = [c for c in cols if c in df.columns]
    nonnull = {c: int(df[c].notna().sum()) for c in present}
    mask = df[present].notna().all(axis=1) if present else pd.Series(False, index=df.index)
    sub = df.loc[mask, "date"]
    return {
        "rows": int(len(df)),
        "start": str(df["date"].min()) if len(df) else None,
        "end": str(df["date"].max()) if len(df) else None,
        "ohlc_nonnull": nonnull,
        "ohlc_start": str(sub.min()) if len(sub) else None,
        "ohlc_end": str(sub.max()) if len(sub) else None,
    }


def _metadata_map() -> dict:
    import akshare as ak

    allx = ak.index_all_csindex()
    out = {}
    for _, row in allx.iterrows():
        out[str(row["指数代码"])] = {
            "name": row.get("指数简称"),
            "full_name": row.get("指数全称"),
            "base_date": row.get("基日"),
            "launch_date": row.get("发布时间"),
            "samples": row.get("样本数量"),
            "category": row.get("指数类别"),
        }
    return out


def audit_index(code: str, meta: dict, start: str = "20100101", end: str = "20261231") -> dict:
    out: dict = {"code": code, "meta": meta.get(code, {})}
    try:
        price = load_index_daily(code, start=start, end=end, return_type="price")
        out["price"] = {"ok": True, **_ohlc_stats(price)}
    except Exception as exc:
        out["price"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    total_code = INDEX_TOTAL_CODES.get(code)
    out["total_code"] = total_code
    if total_code:
        try:
            total = load_total_return_index(code, start=start, end=end)
            out["total"] = {"ok": True, **_ohlc_stats(total)}
        except Exception as exc:
            out["total"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        out["total"] = {"ok": False, "error": "no total-return code mapped"}
    return out


def audit_etf(symbol: str) -> dict:
    try:
        df = load_etf_daily(symbol)
        return {"symbol": symbol, "ok": True, **_ohlc_stats(df)}
    except Exception as exc:
        return {"symbol": symbol, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_audit() -> dict:
    meta = _metadata_map()
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "spec": "SPEC-v1.4.md",
        "indices": [audit_index(c, meta) for c in AUDIT_CODES],
        "etfs": [audit_etf(s) for s in AUDIT_ETFS],
        "constituents_note": "index_stock_cons_csindex returns current snapshot only; historical PIT constituents unavailable via this endpoint",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0-B index audit")
    parser.add_argument("--out", default="reports/phase0_index_audit.json")
    args = parser.parse_args()
    report = run_audit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for row in report["indices"]:
        meta = row.get("meta", {})
        price = row.get("price", {})
        total = row.get("total", {})
        print(
            f'{row["code"]:7s} launch={meta.get("launch_date")} '
            f'price_rows={price.get("rows")} total={row.get("total_code")} '
            f'total_rows={total.get("rows")} total_ohlc={total.get("ohlc_nonnull")}'
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
