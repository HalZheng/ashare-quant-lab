"""Exploratory fetch of Eastmoney daily PE(TTM) via akshare.stock_value_em.

Scope & safety:
  * READ-ONLY w.r.t. frozen artifacts. Never touches data/stocks/panel.parquet or reports/.
  * Target universe: in-market (在市, stock_basic.out_date empty) main-board (60/00) codes
    present in the frozen panel `data/stocks/panel.parquet`.
  * Output ONLY to a fresh directory (default `data/pe_em/`):
      - stocks/<code>.parquet (per-code cache, enables resume)
      - pe_ttm.parquet        (combined daily cache, 2018-01-02 onward, date dtype ns)
      - manifest.json         (counts, failures, empties, timing, SHA-256, close cross-check)
  * `ak.stock_value_em` is pure HTTP JSON (requests-based, no py_mini_racer), so a modest
    ThreadPoolExecutor is safe; per-code exceptions are caught and recorded, never hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_VERSION = "aql.fetch_pe_em.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
PANEL_PATH = ROOT / "data" / "stocks" / "panel.parquet"
BASIC_PATH = ROOT / "data" / "stocks" / "stock_basic.csv"
EXPECTED_PANEL_SHA256 = "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db"
DATE_MIN = pd.Timestamp("2018-01-02")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_em(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["code", "date", "close_em", "pe_ttm", "total_mcap", "float_mcap_em"])
    out = pd.DataFrame(
        {
            "code": str(code),
            "date": pd.to_datetime(raw["数据日期"], errors="coerce").astype("datetime64[ns]"),
            "close_em": pd.to_numeric(raw["当日收盘价"], errors="coerce").astype("float64"),
            "pe_ttm": pd.to_numeric(raw["PE(TTM)"], errors="coerce").astype("float64"),
            "total_mcap": pd.to_numeric(raw["总市值"], errors="coerce").astype("float64"),
            "float_mcap_em": pd.to_numeric(raw["流通市值"], errors="coerce").astype("float64"),
        }
    )
    out = out.dropna(subset=["date"])
    out = out[out["date"] >= DATE_MIN]
    out = out.drop_duplicates(subset=["code", "date"], keep="last").sort_values("date", ignore_index=True)
    return out


def _fetch_one(code: str, cache_dir: Path, resume: bool, max_attempts: int = 3) -> dict[str, Any]:
    import akshare as ak

    fpath = cache_dir / f"{code}.parquet"
    if resume and fpath.exists():
        try:
            df = pd.read_parquet(fpath)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
            return {"code": code, "status": "cached", "rows": int(len(df)), "elapsed_s": 0.0}
        except Exception:
            pass  # fall through to refetch corrupt cache

    t0 = time.time()
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            raw = ak.stock_value_em(symbol=code)
            df = _normalize_em(raw, code)
            df.to_parquet(fpath, index=False)
            return {
                "code": code,
                "status": "ok" if len(df) > 0 else "empty",
                "rows": int(len(df)),
                "date_min": str(df["date"].min().date()) if len(df) else None,
                "date_max": str(df["date"].max().date()) if len(df) else None,
                "attempts": attempt,
                "elapsed_s": round(time.time() - t0, 3),
            }
        except Exception as exc:  # noqa: BLE001 - record every failure type explicitly
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                time.sleep(1.5 * (2 ** (attempt - 1)))
    return {
        "code": code,
        "status": "failed",
        "rows": 0,
        "attempts": max_attempts,
        "error": last_err,
        "elapsed_s": round(time.time() - t0, 3),
    }


def run_fetch(out_dir: Path, workers: int = 8, resume: bool = True, limit: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "stocks"
    cache_dir.mkdir(parents=True, exist_ok=True)

    panel_sha = sha256_file(PANEL_PATH)
    panel_codes = sorted(pd.read_parquet(PANEL_PATH, columns=["code"])["code"].astype(str).unique().tolist())
    basic = pd.read_csv(BASIC_PATH, dtype=str)
    basic["code"] = basic["code"].astype(str)
    basic["out_date_s"] = basic["out_date"].fillna("").astype(str).str.strip()
    out_map = basic.set_index("code")["out_date_s"].to_dict()
    delisted_in_panel = sorted([c for c in panel_codes if out_map.get(c, "")])
    target_codes = sorted(
        [
            c
            for c in panel_codes
            if c not in out_map or not out_map[c]
        ]
    )
    target_codes = [c for c in target_codes if c.startswith(("60", "00"))]
    non_delisted_other = [c for c in panel_codes if (not out_map.get(c, "")) and not c.startswith(("60", "00"))]
    if non_delisted_other:
        raise RuntimeError(f"unexpected non-60/00 listed codes in panel: {non_delisted_other[:10]}")

    fetch_list = target_codes[:limit] if limit is not None else target_codes
    statuses: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, c, cache_dir, resume): c for c in fetch_list}
        for fut in as_completed(futs):
            statuses.append(fut.result())
            done += 1
            if done % 200 == 0 or done == len(fetch_list):
                n_ok = sum(1 for s in statuses if s["status"] in ("ok", "cached"))
                n_fail = sum(1 for s in statuses if s["status"] == "failed")
                print(f"[pe_em] {done}/{len(fetch_list)} done, ok={n_ok}, failed={n_fail}, elapsed={time.time()-t0:.1f}s", flush=True)

    statuses.sort(key=lambda d: d["code"])
    frames = []
    for r in statuses:
        if r["status"] == "failed":
            continue
        fp = cache_dir / f"{r['code']}.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
            frames.append(df)
    combined = (
        pd.concat(frames, ignore_index=True).sort_values(["code", "date"], ignore_index=True)
        if frames
        else pd.DataFrame(columns=["code", "date", "close_em", "pe_ttm", "total_mcap", "float_mcap_em"])
    )
    combined_path = out_dir / "pe_ttm.parquet"
    combined.to_parquet(combined_path, index=False)

    # Close-price cross-check on exact (code, date) intersection with frozen panel (>=2018-01-02).
    close_check: dict[str, Any] = {}
    if len(combined):
        p_close = pd.read_parquet(PANEL_PATH, columns=["code", "date", "close"])
        p_close["code"] = p_close["code"].astype(str)
        p_close["date"] = pd.to_datetime(p_close["date"]).astype("datetime64[ns]")
        p_close = p_close[p_close["date"] >= DATE_MIN]
        m = p_close.merge(combined[["code", "date", "close_em", "pe_ttm"]], on=["code", "date"], how="inner")
        diff = (m["close"] - m["close_em"]).abs()
        left_unm = p_close.merge(combined[["code", "date"]], on=["code", "date"], how="left", indicator=True)
        left_unm = left_unm[left_unm["_merge"] == "left_only"]
        n_unm_in_market = int(left_unm["code"].isin(target_codes).sum())
        close_check = {
            "panel_rows_since_2018": int(len(p_close)),
            "matched_rows_inner_join": int(len(m)),
            "unmatched_panel_rows_since_2018": int(len(p_close) - len(m)),
            "unmatched_rows_belonging_to_delisted_panel_codes": int(len(left_unm) - n_unm_in_market),
            "unmatched_rows_for_in_market_target_codes": n_unm_in_market,
            "close_diff_gt_0.001_count": int((diff > 0.001).sum()),
            "close_diff_gt_0.01_count": int((diff > 0.01).sum()),
            "max_abs_close_diff": float(diff.max()) if len(diff) else None,
            "pe_ttm_nan_rows_in_em": int(combined["pe_ttm"].isna().sum()),
            "pe_ttm_negative_rows": int((combined["pe_ttm"] < 0).sum()),
            "pe_ttm_positive_rows": int((combined["pe_ttm"] > 0).sum()),
        }

    import akshare as ak

    manifest = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fetch_date": datetime.now().date().isoformat(),
        "source": "akshare.stock_value_em (Eastmoney RPT_VALUEANALYSIS_DET PE(TTM))",
        "akshare_version": getattr(ak, "__version__", "unknown"),
        "concurrency_workers": workers,
        "elapsed_seconds": round(time.time() - t0, 2),
        "date_requested_start": "2018-01-02",
        "date_min_actual": str(combined["date"].min().date()) if len(combined) else None,
        "date_max_actual": str(combined["date"].max().date()) if len(combined) else None,
        "panel_path": "data/stocks/panel.parquet",
        "panel_sha256": panel_sha,
        "panel_sha256_expected": EXPECTED_PANEL_SHA256,
        "panel_sha256_ok": panel_sha == EXPECTED_PANEL_SHA256,
        "universe_definition": "frozen panel codes with stock_basic.out_date empty (在市) and prefix 60/00",
        "n_panel_codes_total": len(panel_codes),
        "n_delisted_in_panel_excluded_from_fetch": len(delisted_in_panel),
        "n_stock_basic_total_rows": int(len(basic)),
        "n_stock_basic_delisted_total": int((basic["out_date_s"] != "").sum()),
        "n_target_in_market_codes": len(target_codes),
        "n_codes_attempted_this_run": len(fetch_list),
        "n_codes_nonempty_ok_or_cached": int(sum(1 for s in statuses if s["status"] in ("ok", "cached"))),
        "n_codes_returned_empty_no_exception": int(sum(1 for s in statuses if s["status"] == "empty")),
        "n_codes_failed_after_retries": int(sum(1 for s in statuses if s["status"] == "failed")),
        "total_rows_in_combined_parquet": int(len(combined)),
        "total_unique_codes_in_combined_parquet": int(combined["code"].nunique()) if len(combined) else 0,
        "duplicate_code_date_rows": int(combined.duplicated(subset=["code", "date"]).sum()) if len(combined) else 0,
        "failed_codes": [s for s in statuses if s["status"] == "failed"],
        "empty_codes": [s["code"] for s in statuses if s["status"] == "empty"],
        "per_code_status": statuses,
        "delisted_panel_codes_not_fetched": delisted_in_panel,
        "close_vs_panel_crosscheck": close_check,
        "combined_parquet": str(combined_path.relative_to(ROOT)).replace("\\", "/") if combined_path.is_relative_to(ROOT) else str(combined_path),
        "combined_parquet_sha256": sha256_file(combined_path),
        "known_limitations": [
            "起点 2018-01-02：覆盖不了 SPEC G3 要求的 2010–2020 检验段中的 2010–2017 部分。",
            f"面板内 {len(delisted_in_panel)} 只退市股未抓（东财接口对退市股返回空表）：存在幸存者偏差。stock_basic.csv 全表退市 297/3490 (8.51%)，面板内为 {len(delisted_in_panel)}/3423 ({len(delisted_in_panel)/3423:.2%})。",
            "亏损股 PE(TTM) 为负：不能按『PE 越小越便宜』直接混排，负 PE 单独剔除并记跳过原因，同时给影子对照统计。",
            f"冻结面板最后交易日为 2026-12-25，而东财数据已含 {datetime.now().date().isoformat()} 当日收盘；共同日期之外的行不参与面板对拍与信号合并。",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Eastmoney daily PE(TTM) for in-market main-board panel codes")
    ap.add_argument("--out-dir", default="data/pe_em")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    m = run_fetch(out_dir, workers=args.workers, resume=not args.no_resume, limit=args.limit)
    print(
        json.dumps(
            {k: m[k] for k in (
                "n_target_in_market_codes",
                "n_codes_nonempty_ok_or_cached",
                "n_codes_returned_empty_no_exception",
                "n_codes_failed_after_retries",
                "total_rows_in_combined_parquet",
                "elapsed_seconds",
                "close_vs_panel_crosscheck",
                "panel_sha256_ok",
            )},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
