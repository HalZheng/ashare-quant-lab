"""Special-treatment (ST/*ST/退市整理期) history overlay — data repair v1.

Why: baostock ``isST`` matches official Shenzhen name-change history for ST/*ST
exactly (checked row-by-row on 2020-2026, SZ: 0 mismatches on 5.2M rows), but it
does NOT flag delisting-period (退市整理期) stocks whose short name has changed
to "退市XX"/"XX退".  Those stocks therefore passed Module A eligibility and
produced a large share of the G7 tail-risk events.

This module builds a dated ``delist_period`` overlay from official sources:

  * SZ main board: Shenzhen Stock Exchange "简称变更" table
    (akshare ``stock_info_sz_change_name``): exact change date of "XX退".
  * SH main board: delisted stocks whose final name contains "退" are resolved
    from CNINFO "退市整理期" announcements (akshare
    ``stock_zh_a_disclosure_report_cninfo``).  The first risk-warning / first-day
    announcement date maps to the first trading day on/after that date; the
    interval end is the stock's last bar.  Every interval is validated to have
    exactly 15 (new rules) or 30 (old rules) trading days.

Outputs (in ``--out`` directory):
  - special_treatment_intervals.parquet
  - name_change_sz.parquet
  - announcements_sh_delist.parquet
  - special_treatment_manifest.json

The overlay is applied to the stock panel at evaluation time (no frozen
parameter or rule change): ``delist_period`` rows are excluded from eligibility
and rejected at entry, exactly like ST rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DELIST_DAYS_ALLOWED = (15, 30)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _st_from_name(name: Any) -> bool:
    if not isinstance(name, str):
        return False
    s = name.replace(" ", "").replace("　", "")
    s2 = re.sub(r"^(G|S)+", "", s)
    return bool(re.match(r"^(\*?ST|S\*?ST)", s2)) or ("ST" in s[:3])


def fetch_sz_change_name(cache_path: Path | None = None, force: bool = False) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not force:
        df = pd.read_parquet(cache_path)
    else:
        import akshare as ak

        df = ak.stock_info_sz_change_name(symbol="简称变更")
        df["变更日期"] = pd.to_datetime(df["变更日期"])
        df["证券代码"] = df["证券代码"].astype(str).str.zfill(6)
        df = df.sort_values(["证券代码", "变更日期"]).reset_index(drop=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
    df["变更日期"] = pd.to_datetime(df["变更日期"])
    df["证券代码"] = df["证券代码"].astype(str).str.zfill(6)
    return df


def fetch_sh_announcements(codes: list[str], cache_path: Path | None = None, force: bool = False) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not force:
        return pd.read_parquet(cache_path)
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    frames = []
    for c in codes:
        df = ak.stock_zh_a_disclosure_report_cninfo(
            symbol=c,
            market="沪深京",
            keyword="退市整理期",
            start_date="20100101",
            end_date=datetime.now().strftime("%Y%m%d"),
        )
        if df is None or len(df) == 0:
            continue
        df = df.copy()
        df["公告时间"] = pd.to_datetime(df["公告时间"])
        df["code"] = c
        frames.append(df[["code", "公告时间", "公告标题"]])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["code", "公告时间", "公告标题"])
    out = out.sort_values(["code", "公告时间"]).reset_index(drop=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out


def build_intervals(
    panel_path: str | Path = "data/stocks/panel.parquet",
    basic_path: str | Path = "data/stocks/stock_basic.csv",
    out_dir: str | Path = "data/stocks/special_treatment",
    force: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(panel_path, columns=["code", "date", "is_st"])
    panel["date"] = pd.to_datetime(panel["date"])
    basic = pd.read_csv(basic_path, dtype={"code": str})
    cal = pd.DatetimeIndex(sorted(panel["date"].unique()))
    lb = panel.groupby("code", observed=True)["date"].max().to_dict()
    panel_codes = set(lb.keys())

    # ---------------- SZ: exchange name-change table ----------------
    sz_change = fetch_sz_change_name(out / "name_change_sz.parquet", force=force)
    rows_sz: list[dict[str, Any]] = []
    sz_delist = sz_change[sz_change["变更后简称"].astype(str).str.contains("退")].copy()
    for code, g in sz_delist.groupby("证券代码", sort=True):
        if code not in panel_codes:
            continue
        g = g.sort_values("变更日期")
        rec = g.iloc[0]
        start = pd.Timestamp(rec["变更日期"]).normalize()
        end = pd.Timestamp(lb[code]).normalize()
        if start > end:
            continue
        n_days = int(((cal >= start) & (cal <= end)).sum())
        rows_sz.append(
            {
                "code": code,
                "exchange": "SZ",
                "name_at_delist": str(g["变更后简称"].iloc[-1]),
                "start_date": start.date().isoformat(),
                "end_date": end.date().isoformat(),
                "n_trading_days": n_days,
                "rule_days_valid": n_days in DELIST_DAYS_ALLOWED,
                "source": "szse_change_name",
                "evidence_date": start.date().isoformat(),
                "evidence_title": f"简称变更 {rec['变更前简称']} -> {rec['变更后简称']}",
            }
        )

    # ---------------- SH: CNINFO delisting-period announcements ----------------
    sh_candidates = basic[
        basic["out_date"].notna()
        & basic["code_name"].astype(str).str.contains("退")
        & basic["code"].str.startswith("60")
        & basic["code"].isin(panel_codes)
    ].copy()
    ann = fetch_sh_announcements(sh_candidates["code"].tolist(), out / "announcements_sh_delist.parquet", force=force)
    rows_sh: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for code in sh_candidates["code"]:
        sub = ann[ann["code"] == code].sort_values("公告时间")
        risk = sub[sub["公告标题"].astype(str).str.contains("风险提示|首日")]
        if len(risk) == 0:
            unresolved.append(code)
            continue
        ev = risk.iloc[0]
        ev_date = pd.Timestamp(ev["公告时间"]).normalize()
        j = int(cal.searchsorted(ev_date))
        if j >= len(cal):
            unresolved.append(code)
            continue
        start = pd.Timestamp(cal[j]).normalize()
        end = pd.Timestamp(lb[code]).normalize()
        if start > end:
            unresolved.append(code)
            continue
        n_days = int(((cal >= start) & (cal <= end)).sum())
        if n_days not in DELIST_DAYS_ALLOWED:
            unresolved.append(code)
            continue
        rows_sh.append(
            {
                "code": code,
                "exchange": "SH",
                "name_at_delist": str(sh_candidates.loc[sh_candidates["code"] == code, "code_name"].iloc[0]),
                "start_date": start.date().isoformat(),
                "end_date": end.date().isoformat(),
                "n_trading_days": n_days,
                "rule_days_valid": True,
                "source": "cninfo_sh_delist_announcement",
                "evidence_date": ev_date.date().isoformat(),
                "evidence_title": str(ev["公告标题"]).replace("<em>", "").replace("</em>", ""),
            }
        )
    if unresolved:
        raise RuntimeError(f"unresolved SH delist-period intervals (fail-closed): {unresolved}")
    intervals = pd.DataFrame(rows_sz + rows_sh).sort_values(["exchange", "code"]).reset_index(drop=True)
    intervals = intervals[
        [
            "code",
            "exchange",
            "name_at_delist",
            "start_date",
            "end_date",
            "n_trading_days",
            "rule_days_valid",
            "source",
            "evidence_date",
            "evidence_title",
        ]
    ]
    intervals.to_parquet(out / "special_treatment_intervals.parquet", index=False)

    # ---------------- cross-check SZ ST names vs baostock is_st ----------------
    # Build name intervals for all SZ codes that exist in the change table, compare daily flag.
    sz_panel = panel[panel["code"].str.startswith(("00", "30"))].copy()
    have = set(sz_change["证券代码"])
    matched = sz_panel[sz_panel["code"].isin(have)].sort_values(["code", "date"])
    intervals_name = []
    for code, g in sz_change.groupby("证券代码", sort=False):
        g = g.sort_values("变更日期")
        ds = g["变更日期"].tolist()
        nm = g["变更后简称"].tolist()
        even = g["变更前简称"].iloc[0]
        intervals_name.append((code, pd.Timestamp("1990-01-01"), ds[0], even))
        for i, d in enumerate(ds):
            nd = ds[i + 1] if i + 1 < len(ds) else pd.Timestamp("2030-01-01")
            intervals_name.append((code, d, nd, nm[i]))
    iv = pd.DataFrame(intervals_name, columns=["code", "start", "end", "name"])
    iv["st_name"] = iv["name"].map(_st_from_name)
    m = pd.merge_asof(
        matched.sort_values("date"),
        iv.rename(columns={"start": "date"}).sort_values("date"),
        on="date",
        by="code",
        direction="backward",
    )
    m["is_st"] = m["is_st"].astype(bool)
    st_mismatch = int((m["st_name"].astype(bool) != m["is_st"]).sum())
    st_checked_rows = int(len(m))
    st_missing_codes = sorted(set(sz_panel["code"].unique()) - have)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "version": "special_treatment_v1",
        "purpose": "dag: delist-period (退市整理期) exclusion overlay; ST/*ST cross-check",
        "methods": {
            "SZ": "Shenzhen Stock Exchange 简称变更 (akshare stock_info_sz_change_name); first date where 变更后简称 contains '退'; end=last panel bar",
            "SH": "CNINFO announcements keyword '退市整理期': earliest 风险提示/首日 announcement date -> first trading day on/after that date; end=last panel bar; require 15 or 30 trading days",
            "ST_crosscheck": "SZ name-derived ST flag vs baostock is_st, row-by-row on matched codes",
        },
        "counts": {
            "intervals_total": int(len(intervals)),
            "by_exchange": intervals["exchange"].value_counts().to_dict(),
            "by_n_trading_days": intervals["n_trading_days"].value_counts().to_dict(),
            "panel_codes_flagged": int(intervals["code"].nunique()),
            "sz_st_checked_rows": st_checked_rows,
            "sz_st_mismatch_rows": st_mismatch,
            "sz_codes_not_in_change_table": st_missing_codes,
        },
        "validations": {
            "all_rule_days_valid": bool(intervals["rule_days_valid"].all()),
            "sz_st_name_vs_baostock_mismatch": st_mismatch,
        },
        "files": {
            fname: {"rows": int(len(obj)), "sha256": _sha256_file(out / fname)}
            for fname, obj in [
                ("special_treatment_intervals.parquet", intervals),
                ("name_change_sz.parquet", sz_change),
                ("announcements_sh_delist.parquet", ann),
            ]
        },
        "seconds": round(time.time() - t0, 1),
    }
    (out / "special_treatment_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_intervals(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for c in ("start_date", "end_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def apply_delist_overlay(panel: pd.DataFrame, intervals: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add boolean ``delist_period`` column to panel rows inside each [start_date, end_date]."""
    if "delist_period" in panel.columns:
        panel = panel.drop(columns=["delist_period"])
    if not isinstance(panel.index, pd.RangeIndex) or panel.index.start != 0 or panel.index.step != 1:
        panel = panel.reset_index(drop=True)
    dates = panel["date"].to_numpy("datetime64[ns]")
    mask = np.zeros(len(panel), dtype=bool)
    groups = panel.groupby("code", observed=True, sort=False).indices
    group_map = {str(k): v for k, v in groups.items()}
    n_codes_hit = 0
    for _, row in intervals.iterrows():
        idx = group_map.get(str(row["code"]))
        if idx is None or len(idx) == 0:
            continue
        dts = dates[idx]
        # panel is expected sorted by code,date; verify and fall back to argsort if needed
        if len(dts) > 1 and np.any(dts[1:] < dts[:-1]):
            order = np.argsort(dts, kind="mergesort")
            idx = idx[order]
            dts = dts[order]
        lo = int(np.searchsorted(dts, np.datetime64(row["start_date"]), side="left"))
        hi = int(np.searchsorted(dts, np.datetime64(row["end_date"]), side="right"))
        if hi > lo:
            mask[idx[lo:hi]] = True
            n_codes_hit += 1
    panel["delist_period"] = mask
    stats = {
        "n_intervals": int(len(intervals)),
        "n_codes_in_intervals": int(intervals["code"].nunique()),
        "n_codes_hit": n_codes_hit,
        "rows_flagged": int(mask.sum()),
        "start_min": str(intervals["start_date"].min().date()) if len(intervals) else None,
        "start_max": str(intervals["start_date"].max().date()) if len(intervals) else None,
    }
    return panel, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build special-treatment / delisting-period overlay")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--basic", default="data/stocks/stock_basic.csv")
    parser.add_argument("--out", default="data/stocks/special_treatment")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.build:
        manifest = build_intervals(args.panel, args.basic, args.out, force=args.force)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
