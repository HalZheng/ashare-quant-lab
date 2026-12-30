"""Detect seamless A-share ticker code renames from local frozen daily panels (offline, deterministic).

Definition of a seamless rename (old_code -> new_code on eff_tday):
- There is a date d_last such that old_code has its final bar on d_last and new_code also has a bar on d_last;
- On the last K=10 common trading dates up to d_last, BOTH open and close (raw, unadjusted) and volume match
  identically between old_code and new_code (proving they are the SAME security stream);
- new_code continues to have bars after d_last while old_code has no bars after d_last;
- first trading date after d_last in exchange calendar is eff_tday.

Reproduce: .venv/Scripts/python.exe -u -m aql.data.detect_code_renames
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON = ROOT / "data" / "em_ref_v1" / "code_renames.json"


def detect_code_renames() -> list[dict[str, Any]]:
    cols = ["code", "date", "open", "close", "volume"]
    mb = pd.read_parquet(ROOT / "data" / "stocks" / "panel.parquet", columns=cols)
    nm = pd.read_parquet(ROOT / "data" / "stocks_nonmain" / "panel.parquet", columns=cols)
    df = pd.concat([mb, nm], ignore_index=True)
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.drop_duplicates(subset=["code", "date"]).sort_values(["code", "date"]).reset_index(drop=True)

    cal = np.sort(df["date"].unique())
    cal_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal]
    cal_idx_of = {s: i for i, s in enumerate(cal_strs)}

    # Group per code -> dict date_str -> (open, close, volume)
    by_code: dict[str, dict[str, tuple[float, float, float]]] = {}
    last_date_of: dict[str, str] = {}
    for c, g in df.groupby("code", sort=False):
        ds = g["date"].dt.strftime("%Y-%m-%d").tolist()
        dmap: dict[str, tuple[float, float, float]] = {}
        for d_s, o, cl, v in zip(ds, g["open"].tolist(), g["close"].tolist(), g["volume"].tolist()):
            dmap[d_s] = (float(o) if pd.notna(o) else np.nan, float(cl) if pd.notna(cl) else np.nan, float(v) if pd.notna(v) else np.nan)
        by_code[c] = dmap
        last_date_of[c] = ds[-1]

    # Candidates for old_code: codes that stopped well before panel end (at least 5 trading days before last cal date)
    max_cal_s = cal_strs[-1]
    stopped_old = [c for c, ld in last_date_of.items() if cal_idx_of[ld] < len(cal_strs) - 6]
    # Candidates for new_code: codes that have bars after the old stop date
    renames: list[dict[str, Any]] = []

    # Index codes by their last date for quick lookup of codes active on given date
    for old in stopped_old:
        ld = last_date_of[old]
        ld_idx = cal_idx_of[ld]
        eff_s = cal_strs[ld_idx + 1]
        old_map = by_code[old]
        # Need old_code last bar on ld (has bar on ld)
        # Candidate new_code must have bar on ld AND eff_s
        cands = [
            nc for nc, mp in by_code.items()
            if nc != old and ld in mp and eff_s in mp and len(mp) > 30
        ]
        for new in cands:
            new_map = by_code[new]
            # Check last K common trading dates up to ld
            common = sorted(set(d for d in old_map.keys() if d <= ld and d in new_map.keys()))
            if len(common) < 10:
                continue
            tail = common[-10:]
            ok_all = True
            for d in tail:
                vo = old_map[d]
                vn = new_map[d]
                if not (np.isclose(vo[0], vn[0], atol=1e-6) and np.isclose(vo[1], vn[1], atol=1e-6) and abs(vo[2] - vn[2]) < 1.0):
                    ok_all = False
                    break
            if ok_all:
                renames.append({"old_code": old, "new_code": new, "last_common_date": ld, "eff_tday": eff_s, "verified_tail_days": 10})

    renames.sort(key=lambda r: r["eff_tday"])
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(renames, ensure_ascii=False, indent=2), encoding="utf-8")
    return renames


if __name__ == "__main__":
    rs = detect_code_renames()
    print(json.dumps(rs, ensure_ascii=False, indent=2), flush=True)
