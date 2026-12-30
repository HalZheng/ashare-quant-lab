"""Offline feature precomputation for em_oversold_dissect_v1 (local data only, no network).

Computes daily KDJ/MACD/MA10, weekly W-DYN/W-FRI KDJ features, volume MAs, all-market volume rank,
PIT total market cap (from share structure cache), and PIT debt ratio (from balance sheet cache) for
all mainboard (60/00) stocks on the frozen panel, writing to a NEW parquet under data/em_ref_v1/.

Reproduce: .venv/Scripts/python.exe -u -m aql.analysis.em_feature_build
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..data.em_ref_fetch import sha256_file
from ..data.special_treatment import apply_delist_overlay, load_intervals
from .em_indicators import align_debt_ratio_pit, align_share_capital, kdj_arrays, macd_arrays, weekly_feature_arrays_for_stock
from .module_a_eval import build_calendar, load_panel_compact

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "data" / "em_ref_v1"
PANEL_PATH = ROOT / "data" / "stocks" / "panel.parquet"
NONMAIN_PATH = ROOT / "data" / "stocks_nonmain" / "panel.parquet"
ST_PATH = ROOT / "data" / "stocks" / "special_treatment" / "special_treatment_intervals.parquet"
OUT_PARQUET = OUT_DIR / "features_main.parquet"
META_JSON = OUT_DIR / "features_main_manifest.json"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[feat] loading mainboard panel compact...", flush=True)
    panel = load_panel_compact(PANEL_PATH)
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    iv = load_intervals(ST_PATH)
    panel, ov_stats = apply_delist_overlay(panel, iv)
    del iv
    panel = panel.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    cal_dates, date_to_cal, week_last_dates, _ = build_calendar(panel["date"])
    n_cal = len(cal_dates)
    print(f"[feat] panel rows={len(panel):,}, cal days={n_cal}, elapsed={time.time() - t0:.1f}s", flush=True)

    print("[feat] computing whole-market vol_ma20 cross-sectional rank (main + nonmain)...", flush=True)
    nonmain = pd.read_parquet(NONMAIN_PATH, columns=["code", "date", "volume"])
    nonmain["code"] = nonmain["code"].astype(str).str.zfill(6)
    nonmain["date"] = pd.to_datetime(nonmain["date"]).astype("datetime64[ns]")

    mb_v = panel[["code", "date", "volume"]].copy()
    mb_v["volume"] = mb_v["volume"].astype(float)
    nm_v = nonmain.copy()
    nm_v["volume"] = nm_v["volume"].astype(float)
    del nonmain

    all_v = pd.concat([mb_v, nm_v], ignore_index=True)
    del mb_v, nm_v
    all_v = all_v.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    all_v["vol_ma20"] = all_v.groupby("code", sort=False)["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    all_v = all_v.dropna(subset=["vol_ma20"])
    all_v = all_v.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    all_v["vol_rank_pct"] = all_v.groupby("date", sort=False)["vol_ma20"].rank(pct=True, method="average")
    mb_codes_set = set(panel["code"].unique())
    vol_rank_mb = all_v[all_v["code"].isin(mb_codes_set)][["code", "date", "vol_rank_pct"]].copy()
    vol_rank_mb = vol_rank_mb.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    del all_v
    print(f"[feat] vol_rank_mb rows={len(vol_rank_mb):,}, elapsed={time.time() - t0:.1f}s", flush=True)

    # PIT alignment caches grouped by code
    sh = pd.read_parquet(OUT_DIR / "share_structure.parquet")
    sh["code"] = sh["code"].astype(str).str.zfill(6)
    sh_by = {c: (g["change_date"].to_numpy(), g["total_shares"].to_numpy(dtype=float)) for c, g in sh.groupby("code", sort=False)}
    del sh

    bs = pd.read_parquet(OUT_DIR / "balance_sheet.parquet")
    bs["code"] = bs["code"].astype(str).str.zfill(6)
    bs_by = {
        c: (g["report_period"].to_numpy(), g["pub_date"].to_numpy(), g["debt_ratio"].to_numpy(dtype=float))
        for c, g in bs.groupby("code", sort=False)
    }
    del bs

    # Precompute scalar/per-stock columns on panel
    panel["cal_idx"] = panel["date"].map(date_to_cal).astype("int32")
    panel["listed_days"] = (panel["date"] - pd.to_datetime(panel["ipo_date"], errors="coerce")).dt.days.astype("float32")
    panel["daily_count"] = panel.groupby("code", sort=False).cumcount().add(1).astype("int32")
    panel["vol_ma5"] = panel.groupby("code", sort=False)["volume"].transform(lambda s: s.rolling(5, min_periods=5).mean()).astype(float)
    panel["vol_ma20"] = panel.groupby("code", sort=False)["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean()).astype(float)
    iso = panel["date"].dt.isocalendar()
    panel["_wkey"] = (iso.year.to_numpy(dtype=np.int64) * 100 + iso.week.to_numpy(dtype=np.int64))

    # Merge vol_rank_pct onto panel
    panel = panel.merge(vol_rank_mb, on=["code", "date"], how="left", sort=False, validate="1:1")
    del vol_rank_mb
    panel = panel.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)

    keep_cols = [
        "code", "date", "cal_idx", "close", "adj_close", "volume", "vol_ma5", "vol_ma20", "vol_rank_pct",
        "float_shares", "float_mcap", "is_st", "delist_period", "flags_ok", "tradestatus", "listed_days", "daily_count",
        "total_shares", "total_mcap", "debt_ratio", "debt_report_period",
        "dK", "dJ", "dDIF", "dMACDbar", "ma10",
        "wK_dyn", "wJ_dyn", "wJup_dyn", "wBarup_dyn", "wK_fri", "wJ_fri", "wJup_fri", "wBarup_fri",
    ]
    schema = pa.Table.from_pandas(pd.DataFrame({c: pd.Series(dtype="float64") for c in keep_cols}), preserve_index=False).schema
    # Explicit exact types to avoid all-float dummy schema mismatch
    types: dict[str, Any] = {
        "code": pa.string(), "date": pa.timestamp("ns"), "cal_idx": pa.int32(),
        "volume": pa.float64(), "vol_ma5": pa.float64(), "vol_ma20": pa.float64(), "vol_rank_pct": pa.float64(),
        "float_shares": pa.float64(), "listed_days": pa.float32(), "daily_count": pa.int32(), "tradestatus": pa.int8(),
        "is_st": pa.bool_(), "delist_period": pa.bool_(), "flags_ok": pa.bool_(),
        "wJup_dyn": pa.bool_(), "wBarup_dyn": pa.bool_(), "wJup_fri": pa.bool_(), "wBarup_fri": pa.bool_(),
        "debt_report_period": pa.timestamp("ns"),
    }
    arrow_fields = [pa.field(c, types.get(c, pa.float64())) for c in keep_cols]
    arrow_schema = pa.schema(arrow_fields)

    groups = list(panel.groupby("code", sort=False).indices.items())
    writer: pq.ParquetWriter | None = None
    n_written = 0
    batch_size = 120
    batch_frames: list[pd.DataFrame] = []

    all_codes = [str(g[0]) for g in panel.groupby("code", sort=False).groups.items()]

    for bi, start in enumerate(range(0, len(groups), batch_size)):
        sub_groups = groups[start : start + batch_size]
        for code_val, idx in sub_groups:
            c = str(code_val)
            g = panel.iloc[idx]
            # panel already sorted by code,date -> idx is contiguous ascending positions
            dates_np = g["date"].to_numpy(dtype="datetime64[ns]")
            h = g["adj_high"].to_numpy(dtype=float)
            l = g["adj_low"].to_numpy(dtype=float)
            cl = g["adj_close"].to_numpy(dtype=float)
            wkey = g["_wkey"].to_numpy(dtype=np.int64)

            kd, _, jd, _ = kdj_arrays(h, l, cl)
            mm = macd_arrays(cl)
            ma10 = pd.Series(cl).rolling(10, min_periods=10).mean().to_numpy(dtype=float)
            wf = weekly_feature_arrays_for_stock(wkey, h, l, cl, min_prior_weeks=30)

            if c in sh_by:
                cd, ts = sh_by[c]
                tsh = align_share_capital(dates_np, cd, ts)
            else:
                tsh = np.full(len(g), np.nan)
            if c in bs_by:
                rp, pd_, dr = bs_by[c]
                dr_al, rp_al = align_debt_ratio_pit(dates_np, rp, pd_, dr)
            else:
                dr_al = np.full(len(g), np.nan)
                rp_al = np.full(len(g), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")

            out = pd.DataFrame(
                {
                    "code": c,
                    "date": dates_np,
                    "cal_idx": g["cal_idx"].to_numpy(dtype=np.int32),
                    "close": g["close"].to_numpy(dtype=float),
                    "adj_close": cl,
                    "volume": g["volume"].to_numpy(dtype=float),
                    "vol_ma5": g["vol_ma5"].to_numpy(dtype=float),
                    "vol_ma20": g["vol_ma20"].to_numpy(dtype=float),
                    "vol_rank_pct": g["vol_rank_pct"].to_numpy(dtype=float),
                    "float_shares": g["float_shares"].to_numpy(dtype=float),
                    "float_mcap": g["float_mcap"].to_numpy(dtype=float),
                    "is_st": g["is_st"].to_numpy(dtype=bool),
                    "delist_period": g["delist_period"].to_numpy(dtype=bool),
                    "flags_ok": g["flags_ok"].to_numpy(dtype=bool),
                    "tradestatus": g["tradestatus"].to_numpy(dtype=np.int8),
                    "listed_days": g["listed_days"].to_numpy(dtype=np.float32),
                    "daily_count": g["daily_count"].to_numpy(dtype=np.int32),
                    "total_shares": tsh,
                    "total_mcap": g["close"].to_numpy(dtype=float) * tsh,
                    "debt_ratio": dr_al,
                    "debt_report_period": rp_al.astype("datetime64[ns]"),
                    "dK": kd,
                    "dJ": jd,
                    "dDIF": mm["dif"],
                    "dMACDbar": mm["bar"],
                    "ma10": ma10,
                    "wK_dyn": wf["wK_dyn"],
                    "wJ_dyn": wf["wJ_dyn"],
                    "wJup_dyn": wf["wJup_dyn"],
                    "wBarup_dyn": wf["wBarup_dyn"],
                    "wK_fri": wf["wK_fri"],
                    "wJ_fri": wf["wJ_fri"],
                    "wJup_fri": wf["wJup_fri"],
                    "wBarup_fri": wf["wBarup_fri"],
                }
            )[keep_cols]
            batch_frames.append(out)

        big = pd.concat(batch_frames, ignore_index=True)
        batch_frames.clear()
        tbl = pa.Table.from_pandas(big, schema=arrow_schema, preserve_index=False)
        if writer is None:
            tmp_out = OUT_PARQUET.with_suffix(".tmp.parquet")
            writer = pq.ParquetWriter(tmp_out, arrow_schema, compression="snappy")
        writer.write_table(tbl)
        n_written += len(big)
        print(f"[feat] batch {bi + 1} written, rows total={n_written:,}, elapsed={time.time() - t0:.1f}s", flush=True)

    assert writer is not None
    writer.close()
    os_replace = Path(str(OUT_PARQUET).replace(".parquet", ".tmp.parquet"))
    os_replace.replace(OUT_PARQUET)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(n_written),
        "n_stocks": len(all_codes),
        "n_cal_dates": int(n_cal),
        "cal_start": str(pd.Timestamp(cal_dates[0]).date()),
        "cal_end": str(pd.Timestamp(cal_dates[-1]).date()),
        "delist_overlay_stats": ov_stats,
        "source_panel_sha256": sha256_file(PANEL_PATH),
        "columns": keep_cols,
        "file_sha256": sha256_file(OUT_PARQUET),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    META_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("columns", "delist_overlay_stats")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
