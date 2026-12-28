"""Corporate-action (cash dividend / bonus / transfer shares) data layer — CA v1.

Source: Sina "分红配股详情" (akshare ``stock_history_dividend_detail(symbol, indicator='分红')``)
per code, full history.  Columns in Sina table are per-10-share amounts; we keep
both raw and per-share fields.

Eligibility for entitlement in the NAV_account ledger (pre-registered here):
  a position is entitled to an action if record_date is a trading day (or any
  date) with entry_date <= record_date < exit_date (held at record-date close;
  the exit close is T+H, so a sale on record date is treated as NOT entitled).

Tax assumption (SPEC v1.4 §3.5; holding-period-based):
  * sale on/after 2015-09-08: holding <=30 calendar days 20%, 31-365 days 10%,
    >365 days 0%;
  * 2013-01-01..2015-09-07: <=30d 20%, 31-365d 10%, >365d 5%;
  * before 2013-01-01: flat 10%.
  With H=45/60 the holding is always >30 days, so the effective rate is 10%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CORP_ACTION_VERSION = "corporate_actions_v1"
RAW_COLS = ["公告日期", "送股", "转增", "派息", "进度", "除权除息日", "股权登记日", "红股上市日"]
ACTION_COLS = [
    "code",
    "ex_date",
    "record_date",
    "bonus_list_date",
    "announce_date",
    "bonus_per_10",
    "transfer_per_10",
    "cash_per_10",
    "cash_per_share",
    "bonus_shares_per_share",
    "share_factor",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dividend_history(
    codes: list[str],
    out_dir: str | Path = "data/stocks/corporate_actions",
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    out = Path(out_dir)
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    failed: list[str] = []
    fetched = 0
    for i, code in enumerate(codes):
        cache = raw_dir / f"{code}.parquet"
        if cache.exists() and not force:
            continue
        df = None
        for attempt in range(3):
            try:
                df = ak.stock_history_dividend_detail(symbol=code, indicator="分红")
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        if df is None:
            failed.append(code)
            continue
        df = df.copy()
        df["code"] = code
        df.to_parquet(cache, index=False)
        fetched += 1
        if verbose and (i + 1) % 25 == 0:
            print(f"  dividend history {i + 1}/{len(codes)} (fetched={fetched}, failed={len(failed)})", flush=True)
        time.sleep(0.05)
    # combine cached raw files
    frames = []
    for code in codes:
        cache = raw_dir / f"{code}.parquet"
        if cache.exists():
            d = pd.read_parquet(cache)
            d["code"] = code
            frames.append(d)
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RAW_COLS + ["code"])
    raw.to_parquet(out / "dividend_raw.parquet", index=False)
    actions = parse_actions(raw)
    actions.to_parquet(out / "corporate_actions.parquet", index=False)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "version": CORP_ACTION_VERSION,
        "source": "Sina 分红配股详情 (akshare stock_history_dividend_detail, indicator='分红')",
        "units": "Sina 送股/转增 (shares) and 派息 (CNY) are per 10 shares; parsed per-share fields = /10",
        "codes_requested": int(len(codes)),
        "codes_with_cache": int(len(frames)),
        "codes_cached": [c for c in codes if (raw_dir / f"{c}.parquet").exists()],
        "codes_failed": sorted(failed),
        "raw_rows": int(len(raw)),
        "action_rows": int(len(actions)),
        "actions_by_year": {str(k): int(v) for k, v in actions["ex_date"].dt.year.value_counts().sort_index().to_dict().items()} if len(actions) else {},
        "files": {
            "dividend_raw.parquet": {"rows": int(len(raw)), "sha256": _sha256_file(out / "dividend_raw.parquet")},
            "corporate_actions.parquet": {"rows": int(len(actions)), "sha256": _sha256_file(out / "corporate_actions.parquet")},
        },
    }
    (out / "corporate_actions_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_actions(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=ACTION_COLS)
    df = raw.copy()
    for c in RAW_COLS:
        if c not in df.columns:
            df[c] = np.nan
    for c in ("送股", "转增", "派息"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    for c in ("公告日期", "除权除息日", "股权登记日", "红股上市日"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["进度"] = df["进度"].astype(str)
    df = df[(df["进度"] == "实施") & df["除权除息日"].notna()].copy()
    if len(df) == 0:
        return pd.DataFrame(columns=ACTION_COLS)
    out = pd.DataFrame(
        {
            "code": df["code"].astype(str).str.zfill(6),
            "ex_date": df["除权除息日"].dt.normalize(),
            "record_date": df["股权登记日"].dt.normalize(),
            "bonus_list_date": df["红股上市日"].dt.normalize(),
            "announce_date": df["公告日期"].dt.normalize(),
            "bonus_per_10": df["送股"].astype(float),
            "transfer_per_10": df["转增"].astype(float),
            "cash_per_10": df["派息"].astype(float),
        }
    )
    out["cash_per_share"] = out["cash_per_10"] / 10.0
    out["bonus_shares_per_share"] = (out["bonus_per_10"] + out["transfer_per_10"]) / 10.0
    out["share_factor"] = 1.0 + out["bonus_shares_per_share"]
    out = out.sort_values(["code", "ex_date"]).drop_duplicates(subset=["code", "ex_date"], keep="last").reset_index(drop=True)
    return out[ACTION_COLS]


def load_actions(path: str | Path = "data/stocks/corporate_actions/corporate_actions.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    for c in ("ex_date", "record_date", "bonus_list_date", "announce_date"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def dividend_tax_rate(exit_date: Any, holding_days: int) -> float:
    """Holding-period dividend tax rate (SPEC v1.4 §3.5; see module docstring)."""
    d = pd.Timestamp(exit_date)
    if d >= pd.Timestamp("2015-09-08"):
        if holding_days <= 30:
            return 0.20
        if holding_days <= 365:
            return 0.10
        return 0.0
    if d >= pd.Timestamp("2013-01-01"):
        if holding_days <= 30:
            return 0.20
        if holding_days <= 365:
            return 0.10
        return 0.05
    return 0.10


def apply_corporate_actions_to_trade(
    actions: pd.DataFrame,
    entry_date: Any,
    exit_date: Any,
    shares: int,
) -> dict[str, Any]:
    """Apply actions with entry_date <= record_date < exit_date.

    Returns dict: shares_final (int), cash_dividends_gross, dividend_tax,
    cash_dividends_net, n_actions, split_events, dividend_events, actions_detail.
    Shares are adjusted at ex_date by floor(shares * share_factor) sequentially.
    Tax is computed at exit using the trade's holding calendar days (all gross
    dividends of the trade taxed at the same rate).
    """
    entry = pd.Timestamp(entry_date).normalize()
    exit_ = pd.Timestamp(exit_date).normalize()
    hold_days = int((exit_ - entry).days)
    if actions is None or len(actions) == 0:
        return {
            "shares_final": int(shares),
            "cash_dividends_gross": 0.0,
            "dividend_tax": 0.0,
            "cash_dividends_net": 0.0,
            "n_actions": 0,
            "split_events": 0,
            "dividend_events": 0,
            "actions_detail": [],
        }
    rec = actions[(actions["record_date"] >= entry) & (actions["record_date"] < exit_)].sort_values("ex_date")
    cur_shares = int(shares)
    gross_total = 0.0
    details = []
    for _, a in rec.iterrows():
        cash_ps = float(a["cash_per_share"])
        factor = float(a["share_factor"])
        gross = cur_shares * cash_ps
        gross_total += gross
        new_shares = int(np.floor(cur_shares * factor + 1e-9)) if factor != 1.0 else cur_shares
        details.append(
            {
                "ex_date": pd.Timestamp(a["ex_date"]).date().isoformat(),
                "record_date": pd.Timestamp(a["record_date"]).date().isoformat(),
                "cash_per_share": cash_ps,
                "share_factor": factor,
                "shares_before": cur_shares,
                "shares_after": new_shares,
                "gross_dividend": gross,
            }
        )
        cur_shares = new_shares
    rate = dividend_tax_rate(exit_, hold_days)
    tax = gross_total * rate
    return {
        "shares_final": cur_shares,
        "cash_dividends_gross": float(gross_total),
        "dividend_tax": float(tax),
        "cash_dividends_net": float(gross_total - tax),
        "n_actions": int(len(rec)),
        "split_events": int((rec["share_factor"] != 1.0).sum()) if len(rec) else 0,
        "dividend_events": int((rec["cash_per_share"] > 0).sum()) if len(rec) else 0,
        "actions_detail": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Corporate-action history fetch/parse (CA v1)")
    parser.add_argument("--events", default="reports/module_a_datacare_v1/module_a_events.parquet")
    parser.add_argument("--codes", default="", help="comma separated codes; default derived from events H3-A/H3-L")
    parser.add_argument("--out", default="data/stocks/corporate_actions")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.codes:
        codes = [c.strip().zfill(6) for c in args.codes.split(",") if c.strip()]
    else:
        ev = pd.read_parquet(args.events)
        if "h" not in ev.columns and "H" in ev.columns:
            ev = ev.rename(columns={"H": "h"})
        sub = ev[ev["variant"].isin(["H3-A", "H3-L"])]
        codes = sorted(sub["code"].astype(str).str.zfill(6).unique().tolist())
    if args.limit and args.limit < len(codes):
        codes = codes[: args.limit]
    print(f"dividend history: {len(codes)} codes -> {args.out}")
    manifest = fetch_dividend_history(codes, args.out, force=args.force)
    print(json.dumps({k: v for k, v in manifest.items() if k != "actions_by_year"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
