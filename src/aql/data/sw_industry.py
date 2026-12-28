"""Shenwan (SW) industry data layer — PIT classification, L1 members, L1 index daily.

Built as the data foundation for a *new exploratory* Module C-SW study.  It does
NOT modify the frozen CSI Module C universe.  Free-source coverage (probed
2026-12-27):
  * stock_industry_clf_hist_sw : 12,950 rows / 5,951 symbols / 1990-2026
  * index_first_info_sw        : 31 SW L1 industries
  * index_component_sw         : current members per L1 (5,222 symbols)
  * index_hist_sw              : daily price index for 31 L1 (3 new industries
                                 start 2021-12-13; others 1999-12-30 or 2014-02-21)

Mapping classification codes -> L1 is clean only for the 2021 taxonomy
(start_date >= 2021-07-30); older codes are kept in raw classification but
flagged unmapped / ambiguous and must not be used for PIT breadth.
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

SW_DATA_VERSION = "sw_industry_v1"
CLEAN_TAXONOMY_START = "2021-07-30"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_code2l1(clf: pd.DataFrame, components: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
    """Map classification code -> L1 index code using current members' latest classification."""
    c = clf.copy()
    c["start_date"] = pd.to_datetime(c["start_date"])
    c["symbol"] = c["symbol"].astype(str).str.zfill(6)
    c["industry_code"] = c["industry_code"].astype(str)
    latest = c.sort_values("start_date").groupby("symbol").tail(1)[["symbol", "industry_code"]]
    cur = components[["symbol", "l1_code"]].drop_duplicates("symbol")
    m = latest.merge(cur, on="symbol", how="inner")
    grp = m.groupby("industry_code")["l1_code"]
    code2l1 = grp.agg(lambda s: s.value_counts().idxmax())
    n_amb = int((grp.nunique() > 1).sum())
    stats = {
        "latest_codes": int(latest["industry_code"].nunique()),
        "mapped_codes": int(len(code2l1)),
        "ambiguous_codes": n_amb,
        "covered_current_symbols": int(len(m)),
        "current_symbols_with_classification": int(len(latest)),
    }
    return code2l1, stats


def attach_l1(clf: pd.DataFrame, code2l1: pd.Series) -> pd.DataFrame:
    out = clf.copy()
    out["start_date"] = pd.to_datetime(out["start_date"])
    out["symbol"] = out["symbol"].astype(str).str.zfill(6)
    out["industry_code"] = out["industry_code"].astype(str)
    out["l1_code"] = out["industry_code"].map(code2l1)
    out["taxonomy_clean"] = out["start_date"] >= pd.Timestamp(CLEAN_TAXONOMY_START)
    return out


def build_sw_industry(out_dir: str | Path = "data/sw_industry", force: bool = False, verbose: bool = True) -> dict[str, Any]:
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p_clf = out / "classification.parquet"
    p_first = out / "l1_list.parquet"
    p_comp = out / "components.parquet"
    p_idx = out / "index_daily.parquet"

    if p_clf.exists() and not force:
        clf = pd.read_parquet(p_clf)
    else:
        clf = ak.stock_industry_clf_hist_sw()
        clf.to_parquet(p_clf, index=False)
    if p_first.exists() and not force:
        first = pd.read_parquet(p_first)
    else:
        first = ak.index_first_info_sw()
        first.to_parquet(p_first, index=False)
    first = first.copy()
    first["l1_code"] = first["行业代码"].astype(str).str.replace(".SI", "", regex=False)
    first = first.rename(columns={"行业名称": "l1_name"})
    first.to_parquet(p_first, index=False)
    codes = first["l1_code"].tolist()

    if p_comp.exists() and not force:
        comp = pd.read_parquet(p_comp)
    else:
        frames = []
        for c in codes:
            d = ak.index_component_sw(symbol=c)
            d = d.copy()
            d["l1_code"] = c
            d["l1_name"] = first.set_index("l1_code").loc[c, "l1_name"]
            d["symbol"] = d["证券代码"].astype(str).str.zfill(6)
            frames.append(d[["l1_code", "l1_name", "symbol", "证券名称", "最新权重", "计入日期"]])
            time.sleep(0.05)
        comp = pd.concat(frames, ignore_index=True)
        comp.to_parquet(p_comp, index=False)

    if p_idx.exists() and not force:
        idx = pd.read_parquet(p_idx)
    else:
        frames = []
        for c in codes:
            d = ak.index_hist_sw(symbol=c, period="day")
            d = d.copy()
            d["l1_code"] = c
            d["l1_name"] = first.set_index("l1_code").loc[c, "l1_name"]
            frames.append(d)
            time.sleep(0.05)
        idx = pd.concat(frames, ignore_index=True)
        idx["日期"] = pd.to_datetime(idx["日期"])
        idx.to_parquet(p_idx, index=False)

    code2l1, map_stats = derive_code2l1(clf, comp)
    membership = attach_l1(clf, code2l1)
    membership.to_parquet(out / "membership_mapped.parquet", index=False)
    clean = membership[(membership["taxonomy_clean"]) & membership["l1_code"].notna()]
    clean_stats = {
        "clean_rows_start_2021_07_30": int(len(clean)),
        "clean_symbols": int(clean["symbol"].nunique()),
        "clean_l1": int(clean["l1_code"].nunique()),
        "clean_unmapped_rows": int(((membership["taxonomy_clean"]) & membership["l1_code"].isna()).sum()),
        "clean_unmapped_codes": sorted(membership.loc[membership["taxonomy_clean"] & membership["l1_code"].isna(), "industry_code"].unique().tolist()),
        "old_rows": int((~membership["taxonomy_clean"]).sum()),
        "old_mapped_rows": int(((~membership["taxonomy_clean"]) & membership["l1_code"].notna()).sum()),
    }
    idx_summary = idx.groupby("l1_code")["日期"].agg(["min", "max", "count"]).reset_index()
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "version": SW_DATA_VERSION,
        "sources": {
            "classification": "ak.stock_industry_clf_hist_sw (申万宏源 行业分类变动历史)",
            "l1_list": "ak.index_first_info_sw (乐咕乐股 申万一级分类)",
            "components": "ak.index_component_sw (申万宏源 指数发布 成分股, current snapshot)",
            "index_daily": "ak.index_hist_sw period=day (申万宏源 指数历史数据, price index not total-return)",
        },
        "mapping_stats": map_stats,
        "clean_2021_taxonomy": clean_stats,
        "index_coverage": {
            "n_l1": int(len(codes)),
            "start_dates": idx_summary["min"].astype(str).str[:10].value_counts().to_dict(),
            "all_end_2026_12_25": bool((idx_summary["max"].astype(str).str[:10] == "2026-12-25").all()),
        },
        "caveats": [
            "Only taxonomy rows with start_date >= 2021-07-30 map cleanly to the 31 current SW L1; pre-2021 codes are ambiguous for 122/211 old codes and must not be used.",
            "SW L1 index daily series are price indices (no free total-return series); mark RETURN_TYPE_PROXY if used for returns.",
            "Components are a current snapshot (5,222 symbols); historical membership must be reconstructed from classification start_date rows, not from this snapshot.",
            "Index daily for 801960/801970/801980 starts 2021-12-13; clean all-31-industry window starts 2021-12-13.",
        ],
        "files": {
            fname: {"rows": int(len(obj)), "sha256": _sha256_file(out / fname)}
            for fname, obj in [
                ("classification.parquet", clf),
                ("l1_list.parquet", first),
                ("components.parquet", comp),
                ("index_daily.parquet", idx),
                ("membership_mapped.parquet", membership),
            ]
        },
        "seconds": round(time.time() - t0, 1),
    }
    (out / "sw_industry_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps({k: manifest[k] for k in ("mapping_stats", "clean_2021_taxonomy", "index_coverage", "seconds")}, ensure_ascii=False, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Shenwan industry data layer (SW v1)")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--out", default="data/sw_industry")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.build:
        build_sw_industry(args.out, force=args.force)


if __name__ == "__main__":
    main()
