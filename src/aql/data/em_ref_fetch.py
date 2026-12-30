"""Eastmoney-reference-formula dissection: PIT raw data fetchers (new cache dirs only).

All outputs go under data/em_ref_v1/. Never modifies frozen panels, seed CA dirs, or frozen reports.
- cons:  baostock historical CSI300 / CSI500 constituents (multi-process, each process own socket, sequential in process).
- debt:  Eastmoney quarterly balance sheets via ak.stock_zcfz_em (sequential, full market per report period).
- gbjg:  Eastmoney share structure via ak.stock_zh_a_gbjg_em (pure HTTP GET, thread-safe, threads with retries).
- ca:    Sina dividend detail via ak.stock_history_dividend_detail (pure HTTP, no JS/miniracer, threads),
         seeds copied read-only from existing CA raw caches, parsed with project parse_actions.

Reproduce from project root:
  .venv/Scripts/python.exe -m aql.data.em_ref_fetch cons --workers 4
  .venv/Scripts/python.exe -m aql.data.em_ref_fetch debt
  .venv/Scripts/python.exe -m aql.data.em_ref_fetch gbjg --workers 4
  .venv/Scripts/python.exe -m aql.data.em_ref_fetch ca --workers 4
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "data" / "em_ref_v1"
PANEL_PATH = ROOT / "data" / "stocks" / "panel.parquet"
STOCK_BASIC_PATH = ROOT / "data" / "stocks" / "stock_basic.csv"
SEED_CA_DIRS = [
    ROOT / "data" / "stocks" / "corporate_actions",
    ROOT / "data" / "stocks" / "corporate_actions_all",
    ROOT / "data" / "stocks" / "corporate_actions_g1_extra",
    ROOT / "data" / "stocks" / "corporate_actions_pead_extra",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def panel_calendar() -> np.ndarray:
    d = pd.read_parquet(PANEL_PATH, columns=["date"])["date"]
    return np.sort(pd.to_datetime(d).astype("datetime64[ns]").unique())


def mainboard_codes() -> list[str]:
    c = pd.read_parquet(PANEL_PATH, columns=["code", "is_main_board"])
    c["code"] = c["code"].astype(str).str.zfill(6)
    mb = c[c["is_main_board"].astype(bool)]["code"].unique()
    return sorted(x for x in mb if x.startswith(("60", "00")))


# ---------------------------------------------------------------------------
# 1. Baostock CSI300 / CSI500 historical constituents
# ---------------------------------------------------------------------------

_BS_KIND_FN = {"hs300": "query_hs300_stocks", "zz500": "query_zz500_stocks"}
_BS_EXPECT = {"hs300": (290, 310), "zz500": (490, 510)}


def _bs_worker_init() -> None:
    import warnings

    warnings.filterwarnings("ignore")
    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed in worker: {lg.error_code} {lg.error_msg}")

    def _bye() -> None:
        try:
            bs.logout()
        except Exception:
            pass

    atexit.register(_bye)


def _bs_query_one_date(kind: str, date_str: str) -> list[tuple[str, str, str, str]]:
    import baostock as bs

    fn = getattr(bs, _BS_KIND_FN[kind])
    min_n, max_n = _BS_EXPECT[kind]
    last_err = ""
    for att in range(5):
        try:
            rs = fn(date=date_str)
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0":
                last_err = f"error_code={rs.error_code} msg={rs.error_msg}"
            else:
                codes = []
                upd = ""
                for r in rows:
                    parts = str(r[1]).split(".")
                    c = parts[-1].zfill(6)
                    codes.append(c)
                    upd = str(r[0])
                uniq = sorted(set(codes))
                if len(codes) == len(uniq) and min_n <= len(uniq) <= max_n:
                    return [(kind, date_str, upd, c) for c in uniq]
                last_err = f"bad row count rows={len(codes)} uniq={len(uniq)}"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(0.8 * (att + 1))
    raise RuntimeError(f"baostock {kind} {date_str} failed after retries: {last_err}")


def _bs_chunk_task(payload: tuple[str, list[str]]) -> list[tuple[str, str, str, str]]:
    kind, dates = payload
    out: list[tuple[str, str, str, str]] = []
    for d in dates:
        out.extend(_bs_query_one_date(kind, d))
    return out


def run_bs_queries(tasks_dates: list[str], kinds: tuple[str, ...], chunk_size: int, workers: int, chunk_dir: Path) -> pd.DataFrame:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    payloads: list[tuple[str, list[str], Path]] = []
    for kind in kinds:
        for i in range(0, len(tasks_dates), chunk_size):
            sub = tasks_dates[i : i + chunk_size]
            cid = len(payloads)
            fp = chunk_dir / f"{kind}_chunk_{cid:05d}.parquet"
            payloads.append((kind, sub, fp))

    frames: list[pd.DataFrame] = []
    pending: list[tuple[str, list[str], Path]] = []
    for kind, sub, fp in payloads:
        if fp.exists():
            frames.append(pd.read_parquet(fp))
        else:
            pending.append((kind, sub, fp))

    if pending:
        t0 = time.time()
        done = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=_bs_worker_init) as ex:
            futs = {ex.submit(_bs_chunk_task, (k, s)): (k, s, fp) for k, s, fp in pending}
            for fut in as_completed(futs):
                k, s, fp = futs[fut]
                rows = fut.result()
                df = pd.DataFrame(rows, columns=["kind", "query_date", "update_date", "code"])
                _atomic_write_parquet(df, fp)
                frames.append(df)
                done += 1
                if done % 5 == 0 or done == len(pending):
                    print(
                        f"[cons] chunks {done}/{len(pending)} done, elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["kind", "query_date", "update_date", "code"])
    return all_df.drop_duplicates(subset=["kind", "query_date", "code"]).reset_index(drop=True)


def select_initial_sample_dates(cal: np.ndarray) -> list[str]:
    s = pd.Series(pd.to_datetime(cal))
    iso = s.dt.isocalendar()
    wk_key = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
    keep: set[int] = set()
    df_wk = pd.DataFrame({"i": np.arange(len(s)), "wk": wk_key})
    for _, g in df_wk.groupby("wk", sort=False):
        idxs = g["i"].tolist()
        keep.add(idxs[0])
        keep.add(idxs[-1])
    return sorted(pd.Timestamp(cal[i]).strftime("%Y-%m-%d") for i in keep)


def _sets_from_snap(df: pd.DataFrame, kind: str) -> dict[str, frozenset[str]]:
    sub = df[df["kind"] == kind]
    return {d: frozenset(g["code"].tolist()) for d, g in sub.groupby("query_date", sort=False)}


def run_cons(out_root: Path = DEFAULT_OUT, workers: int = 4) -> dict[str, Any]:
    t0 = time.time()
    cdir = out_root / "csi800_cons"
    cdir.mkdir(parents=True, exist_ok=True)
    cal = panel_calendar()
    cal_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal]
    cal_to_idx = {d: i for i, d in enumerate(cal_strs)}

    sample_dates = select_initial_sample_dates(cal)
    print(f"[cons] initial sample dates: {len(sample_dates)} (first & last trading day of every ISO week)", flush=True)
    all_rows = run_bs_queries(sample_dates, ("hs300", "zz500"), chunk_size=12, workers=workers, chunk_dir=cdir / "chunks_init")

    # Exact refinement: whenever consecutive known snapshots have unequal sets and interior trading days,
    # query ALL interior trading days so consecutive known dates with unequal sets become adjacent trading days.
    for it in range(5):
        df_known = all_rows.drop_duplicates(subset=["kind", "query_date", "code"]).reset_index(drop=True)
        need: set[str] = set()
        max_interior_seen = 0
        for kind in ("hs300", "zz500"):
            mp = _sets_from_snap(df_known, kind)
            kdates = sorted(mp.keys())
            for a, b in zip(kdates[:-1], kdates[1:]):
                ia, ib = cal_to_idx[a], cal_to_idx[b]
                mids = cal_strs[ia + 1 : ib]
                max_interior_seen = max(max_interior_seen, len(mids))
                if mids and mp[a] != mp[b]:
                    need.update(mids)
        print(f"[cons] refine iter {it}: interior days to query={len(need)}, max interior gap seen={max_interior_seen}", flush=True)
        if not need:
            break
        extra = run_bs_queries(sorted(need), ("hs300", "zz500"), chunk_size=8, workers=workers, chunk_dir=cdir / f"chunks_refine_{it}")
        all_rows = pd.concat([all_rows, extra], ignore_index=True).drop_duplicates(subset=["kind", "query_date", "code"]).reset_index(drop=True)
    else:
        raise RuntimeError("cons refinement did not converge in 5 iterations")

    # Build exact daily membership by carrying latest known snapshot forward.
    # After refinement, if two consecutive known dates have interior days, their sets are guaranteed identical.
    for kind in ("hs300", "zz500"):
        mp = _sets_from_snap(all_rows, kind)
        kdates = sorted(mp.keys())
        assert kdates[0] <= cal_strs[0], f"{kind} earliest snapshot {kdates[0]} after panel start {cal_strs[0]}"
        for a, b in zip(kdates[:-1], kdates[1:]):
            ia, ib = cal_to_idx[a], cal_to_idx[b]
            if ib - ia > 1 and mp[a] != mp[b]:
                raise AssertionError(f"{kind} unequal sets across untransited interior: {a} ({ia}) -> {b} ({ib})")

    mp_hs = _sets_from_snap(all_rows, "hs300")
    mp_zz = _sets_from_snap(all_rows, "zz500")
    dhs = sorted(mp_hs.keys())
    dzz = sorted(mp_zz.keys())
    ihs = izz = 0
    cur_hs: frozenset[str] = frozenset()
    cur_zz: frozenset[str] = frozenset()
    out_codes: list[str] = []
    out_dates: list[Any] = []
    out_hs: list[bool] = []
    out_zz: list[bool] = []
    daily_n_hs: list[int] = []
    daily_n_zz: list[int] = []
    for d, dt in zip(cal_strs, cal):
        while ihs < len(dhs) and dhs[ihs] <= d:
            cur_hs = mp_hs[dhs[ihs]]
            ihs += 1
        while izz < len(dzz) and dzz[izz] <= d:
            cur_zz = mp_zz[dzz[izz]]
            izz += 1
        assert len(cur_hs) >= 290 and len(cur_zz) >= 490
        daily_n_hs.append(len(cur_hs))
        daily_n_zz.append(len(cur_zz))
        both = sorted(set(cur_hs) | set(cur_zz))
        out_dates.extend([dt] * len(both))
        out_codes.extend(both)
        hs_set, zz_set = cur_hs, cur_zz
        out_hs.extend([c in hs_set for c in both])
        out_zz.extend([c in zz_set for c in both])

    daily_df = pd.DataFrame({"date": out_dates, "code": out_codes, "in_hs300": out_hs, "in_zz500": out_zz})
    daily_df["in_hs300"] = daily_df["in_hs300"].astype(bool)
    daily_df["in_zz500"] = daily_df["in_zz500"].astype(bool)
    daily_path = out_root / "csi800_cons_daily.parquet"
    _atomic_write_parquet(daily_df, daily_path)

    sb = pd.read_csv(STOCK_BASIC_PATH, dtype={"code": str})
    sb["code"] = sb["code"].str.zfill(6)
    dl = sb[sb["out_date"].notna() & (sb["out_date"] != "")]
    dl_set = set(dl["code"])
    mem_main_codes = sorted(c for c in daily_df["code"].unique() if c.startswith(("60", "00")))
    later_dl_in_2015 = 0
    sub_2015 = daily_df[daily_df["date"] == pd.Timestamp("2015-06-15")]["code"]
    later_dl_in_2015 = int(sub_2015.isin(dl_set).sum())

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "baostock query_hs300_stocks(date=...) / query_zz500_stocks(date=...) historical snapshots",
        "sampling_and_refinement": "First & last trading day of every ISO week; plus ALL interior trading days queried iteratively whenever consecutive known snapshots have unequal sets, until every unequal-set interval has zero unqueried interior trading days (exact daily effective dates; no unqueried trading day can be an effective change date inside an equal-set gap except hypothetical multiple offsetting intra-week changes which CSI index rules do not perform)",
        "n_panel_trading_days": int(len(cal_strs)),
        "n_snapshot_rows": int(len(all_rows)),
        "n_unique_snapshot_dates_hs300": len(dhs),
        "n_unique_snapshot_dates_zz500": len(dzz),
        "daily_hs300_count_min_max": [int(min(daily_n_hs)), int(max(daily_n_hs))],
        "daily_zz500_count_min_max": [int(min(daily_n_zz)), int(max(daily_n_zz))],
        "unique_total_members_all_boards": int(daily_df["code"].nunique()),
        "unique_mainboard_60_00_members": len(mem_main_codes),
        "survivorship_check_later_delisted_in_2015_06_15_members": later_dl_in_2015,
        "files": {"csi800_cons_daily.parquet": {"rows": int(len(daily_df)), "sha256": sha256_file(daily_path)}},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(manifest, cdir / "cons_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


# ---------------------------------------------------------------------------
# 2. Eastmoney balance sheet (debt ratio) by report period
# ---------------------------------------------------------------------------


def run_debt(out_root: Path = DEFAULT_OUT) -> dict[str, Any]:
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    t0 = time.time()
    qdir = out_root / "balance_sheet"
    qdir.mkdir(parents=True, exist_ok=True)
    periods = pd.date_range("2008-09-30", "2026-09-30", freq="QE-DEC")
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    for i, p in enumerate(periods):
        ymd = p.strftime("%Y%m%d")
        fp = qdir / f"q_{ymd}.parquet"
        if fp.exists():
            frames.append(pd.read_parquet(fp))
            continue
        df = None
        err = ""
        for att in range(4):
            try:
                raw = ak.stock_zcfz_em(date=ymd)
                if raw is None:
                    raise ValueError("None dataframe returned")
                sub = pd.DataFrame(
                    {
                        "code": raw["股票代码"].astype(str).str.zfill(6),
                        "report_period": p,
                        "pub_date": pd.to_datetime(raw["公告日期"], errors="coerce"),
                        "debt_ratio": pd.to_numeric(raw["资产负债率"], errors="coerce"),
                    }
                )
                df = sub
                break
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (att + 1))
        if df is None:
            failed.append(ymd)
            print(f"[debt] FAILED {ymd}: {err}", flush=True)
            continue
        _atomic_write_parquet(df, fp)
        frames.append(df)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[debt] {i + 1}/{len(periods)} periods ({ymd}, rows={len(df)}), elapsed={time.time() - t0:.1f}s", flush=True)
        time.sleep(0.2)

    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["code", "report_period", "pub_date", "debt_ratio"])
    # Keep earliest non-null pub_date per (code, report_period), drop NaT pub_date / NaN debt_ratio for analysis later too
    all_df = all_df.sort_values(["pub_date", "code"], na_position="last").drop_duplicates(subset=["code", "report_period"], keep="first").reset_index(drop=True)
    out_path = out_root / "balance_sheet.parquet"
    _atomic_write_parquet(all_df, out_path)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Eastmoney ak.stock_zcfz_em(date=quarter_end) via 资产负债表",
        "period_range": ["20080930", "20260930"],
        "n_periods_requested": int(len(periods)),
        "n_periods_failed": len(failed),
        "failed_periods": failed,
        "rows_dedup_by_code_period": int(len(all_df)),
        "pub_date_max": str(all_df["pub_date"].max()),
        "files": {"balance_sheet.parquet": {"rows": int(len(all_df)), "sha256": sha256_file(out_path)}},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(manifest, qdir / "balance_sheet_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if failed:
        raise RuntimeError(f"balance sheet failed periods: {failed}")
    return manifest


# ---------------------------------------------------------------------------
# 3. Eastmoney share structure (total shares) per stock
# ---------------------------------------------------------------------------


def _fetch_one_gbjg(code: str, raw_dir: Path) -> tuple[str, bool, int, str]:
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    cache = raw_dir / f"{code}.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
        return code, True, int(len(d)), ""
    err = ""
    for att in range(4):
        try:
            df = ak.stock_zh_a_gbjg_em(symbol=code)
            if df is None:
                raise ValueError("None returned")
            d = df.copy()
            d["code"] = code
            _atomic_write_parquet(d, cache)
            time.sleep(0.03)
            return code, True, int(len(d)), ""
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.2 * (att + 1))
    return code, False, 0, err


def run_gbjg(out_root: Path = DEFAULT_OUT, workers: int = 4, codes: list[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    if codes is None:
        codes = mainboard_codes()
    codes = sorted(set(codes))
    gdir = out_root / "share_structure"
    raw_dir = gdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ok_codes: list[str] = []
    fail: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_gbjg, c, raw_dir): c for c in codes}
        for i, fut in enumerate(as_completed(futs), start=1):
            c, ok, n, err = fut.result()
            if ok:
                ok_codes.append(c)
            else:
                fail[c] = err
            if i % 200 == 0 or i == len(codes):
                print(f"[gbjg] {i}/{len(codes)} done (ok={len(ok_codes)}, fail={len(fail)}), elapsed={time.time() - t0:.1f}s", flush=True)

    frames = []
    for c in ok_codes:
        d = pd.read_parquet(raw_dir / f"{c}.parquet")
        if "变更日期" not in d.columns or "总股本" not in d.columns:
            continue
        sub = pd.DataFrame(
            {
                "code": c,
                "change_date": pd.to_datetime(d["变更日期"], errors="coerce"),
                "total_shares": pd.to_numeric(d["总股本"], errors="coerce"),
            }
        )
        sub = sub.dropna(subset=["change_date", "total_shares"])
        sub = sub[sub["total_shares"] > 0]
        frames.append(sub)
    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["code", "change_date", "total_shares"])
    all_df = all_df.sort_values(["code", "change_date"], kind="mergesort").drop_duplicates(subset=["code", "change_date"], keep="last").reset_index(drop=True)
    out_path = out_root / "share_structure.parquet"
    _atomic_write_parquet(all_df, out_path)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Eastmoney ak.stock_zh_a_gbjg_em(symbol=code) 股本结构 (END_DATE->变更日期, TOTAL_SHARES->总股本)",
        "codes_requested": len(codes),
        "codes_ok": len(ok_codes),
        "codes_failed": sorted(fail.keys()),
        "fail_errors_sample": dict(list(sorted(fail.items()))[:10]),
        "rows_normalized": int(len(all_df)),
        "files": {"share_structure.parquet": {"rows": int(len(all_df)), "sha256": sha256_file(out_path)}},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(manifest, gdir / "gbjg_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


# ---------------------------------------------------------------------------
# 4. Corporate actions (Sina dividend detail), seed-copied, new directory
# ---------------------------------------------------------------------------


def _fetch_one_ca(code: str, raw_dir: Path) -> tuple[str, bool, int, str, str]:
    import warnings

    warnings.filterwarnings("ignore")
    import akshare as ak

    cache = raw_dir / f"{code}.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
        return code, True, int(len(d)), "cache", ""
    err = ""
    for att in range(4):
        try:
            df = ak.stock_history_dividend_detail(symbol=code, indicator="分红")
            if df is None:
                raise ValueError("None returned")
            d = df.copy()
            d["code"] = code
            _atomic_write_parquet(d, cache)
            time.sleep(0.05)
            return code, True, int(len(d)), "fetched", ""
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 * (att + 1))
    return code, False, 0, "failed", err


def run_ca(out_root: Path = DEFAULT_OUT, workers: int = 4, codes: list[str] | None = None) -> dict[str, Any]:
    from aql.data.corporate_actions import parse_actions

    t0 = time.time()
    if codes is None:
        codes = mainboard_codes()
    codes = sorted(set(codes))
    cadir = out_root / "corporate_actions"
    raw_dir = cadir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seed_copied = 0
    for sd in SEED_CA_DIRS:
        sraw = sd / "raw"
        if not sraw.exists():
            continue
        for p in sraw.glob("*.parquet"):
            c = p.stem
            if c not in set(codes):
                continue
            dst = raw_dir / f"{c}.parquet"
            if not dst.exists():
                shutil.copy2(p, dst)
                seed_copied += 1

    ok_codes: list[str] = []
    fail: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_ca, c, raw_dir): c for c in codes}
        for i, fut in enumerate(as_completed(futs), start=1):
            c, ok, n, src, err = fut.result()
            if ok:
                ok_codes.append(c)
            else:
                fail[c] = err
            if i % 200 == 0 or i == len(codes):
                print(f"[ca] {i}/{len(codes)} done (ok={len(ok_codes)}, fail={len(fail)}), elapsed={time.time() - t0:.1f}s", flush=True)

    frames = []
    raw_cols = ["公告日期", "送股", "转增", "派息", "进度", "除权除息日", "股权登记日", "红股上市日"]
    for c in ok_codes:
        d = pd.read_parquet(raw_dir / f"{c}.parquet")
        if len(d) == 0:
            d = pd.DataFrame(columns=raw_cols)
        d = d.copy()
        d["code"] = c
        frames.append(d)
    raw_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=raw_cols + ["code"])
    raw_path = cadir / "dividend_raw.parquet"
    _atomic_write_parquet(raw_all, raw_path)
    actions = parse_actions(raw_all)
    act_path = cadir / "corporate_actions.parquet"
    _atomic_write_parquet(actions, act_path)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "version": "corporate_actions_v1 (same parser as project corporate_actions.py)",
        "source": "Sina stock_history_dividend_detail(indicator='分红') + copied read-only seeds from project CA caches",
        "seed_copied_count": seed_copied,
        "codes_requested": len(codes),
        "codes_cached": sorted(ok_codes),
        "codes_failed": sorted(fail.keys()),
        "fail_errors_sample": dict(list(sorted(fail.items()))[:10]),
        "raw_rows": int(len(raw_all)),
        "action_rows": int(len(actions)),
        "files": {
            "dividend_raw.parquet": {"rows": int(len(raw_all)), "sha256": sha256_file(raw_path)},
            "corporate_actions.parquet": {"rows": int(len(actions)), "sha256": sha256_file(act_path)},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(manifest, cadir / "corporate_actions_manifest.json")
    summary_print = {k: v for k, v in manifest.items() if k != "codes_cached"}
    print(json.dumps(summary_print, ensure_ascii=False, indent=2), flush=True)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def benchmark_cons() -> None:
    cal = panel_calendar()
    sample = select_initial_sample_dates(cal)
    sample = sample[200:236]  # 36 non-trivial sample dates
    for w in (1, 4):
        cdir = DEFAULT_OUT / "bench_tmp" / f"w{w}_{time.time_ns()}"
        t0 = time.time()
        df = run_bs_queries(sample, ("hs300", "zz500"), chunk_size=6, workers=w, chunk_dir=cdir)
        print(f"[benchmark] workers={w}: dates={len(sample)}x2, rows={len(df)}, wall_sec={time.time() - t0:.2f}", flush=True)
        shutil.rmtree(cdir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cons", "debt", "gbjg", "ca", "benchmark"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "cons":
        run_cons(out_root, workers=args.workers)
    elif args.stage == "debt":
        run_debt(out_root)
    elif args.stage == "gbjg":
        run_gbjg(out_root, workers=args.workers)
    elif args.stage == "ca":
        run_ca(out_root, workers=args.workers)
    elif args.stage == "benchmark":
        benchmark_cons()


if __name__ == "__main__":
    main()
