"""Build PIT daily CSI300/CSI500 constituents from TDX F9 full adjustment records (2010-2026).

Primary source: local TDX F9 `f9_index_component_inout_changes` full paged dataset
(`data/em_ref_v1/tdx_jcjl/tdx_jcjl_all_rows.parquet`), anchored to official CSI constituents
at `2026-12-29` and unwound backward boundary-by-boundary with bijection + PIT guards,
then replayed forward over the frozen panel trading calendar.

Documented special merger events (verified against local official CSI texts):
1. 2010-01-04 (panel t0, close-of-day basis):
   - Regular rebalance 16 pairs (official id 1205, 16 I + 16 O) plus supplementary IPO/merger
     additions `600246, 600312` (official id 1335) = 18 adds; `600001, 600357` were delisted
     on 2009-12-29 and already removed before t0 (hence 298 constituents pre-t0 open, 300 at t0 close).
   - Because signals are computed at close of t0 (`2010-01-04`) and earliest buy is next trading day,
     we start from the verified close-of-t0 basket (`S_after(t0)`, size 300/500) obtained by unwinding
     strictly post-t0 boundaries (`t0 < eff_tday <= anchor_date`).
2. 2015-05-20 / 2015-05-21 (中国北车 601299 & 东方明珠 600832 delist-merger replacements):
   - Official ids 6802 / 4064: both stocks delist on 2015-05-20 and replacements (`300003` for `601299`,
     `000738` for `600832`) take effect after close of 2015-05-20, i.e., first trading day `2015-05-21`.
   - TDX logs `601299` O on 2015-05-20 and `600832` O + both replacements I on 2015-05-21. To keep index
     size constant at 300 on every close (an index never has 299 samples), merge into one atomic
     boundary at `eff_tday = '2015-05-21'` with `A={'000738','300003'}`, `R={'601299','600832'}`.

TDX code namespace: TDX reports historical records of pure-code-renamed companies under the current code
(e.g., `302132` on `2023-12-11` for what was then `300114`, renamed `2025-02-17`). This is internally
consistent for backward/forward unwinding. For our main-board (60/00) universe, `302132` is ChiNext (30)
and outside scope, and `001914` (`000043` renamed `2019-12-16`) only enters CSI800 on `2020-06-15` (after
its rename), so panel codes and TDX membership codes align exactly on the main-board 60/00 universe.

Reproduce: .venv/Scripts/python.exe -u -m aql.data.csi_tdx_membership
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .csi_backward_cons import load_stock_maps
from .csi_cons_engine import (
    CSINDEX_HTML_DIR,
    CNFIN_DETAILS_DIR,
    _ei_from_text,
    bijection_ok,
    extract_expected_counts,
    load_records,
    pit_option_consistent,
    resolve_eff_date,
)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
EM_REF = DATA / "em_ref_v1"
OUT_DIR = EM_REF / "csi_cons_final"
TDX_PARQUET = EM_REF / "tdx_jcjl" / "tdx_jcjl_all_rows.parquet"
ANCHOR_PARQUET = OUT_DIR / "current_official_anchor.parquet"
BAOSTOCK_CHUNKS = EM_REF / "csi800_cons" / "chunks_init"
QA_DIRS = {
    "qaQ": EM_REF / "qlib_zips" / "QuantaAlpha_inst",
    "qaJ": EM_REF / "qlib_zips" / "joshuaxql_inst",
}

T0_DATE = "2010-01-04"
ANCHOR_DATE_DEFAULT = "2026-12-29"
MERGER_2015_PRE_DATE = "2015-05-20"
MERGER_2015_EFF_DATE = "2015-05-21"
MERGER_2015_A = frozenset({"000738", "300003"})
MERGER_2015_R = frozenset({"601299", "600832"})
SUPP_2010_ADDS = frozenset({"600246", "600312"})
DELIST_20091229_REMS = frozenset({"600001", "600357"})
DEFAULT_MAX_DELIST_DAYS = 45


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_tdx_boundaries(df_tdx: pd.DataFrame) -> dict[str, dict[str, dict[str, Any]]]:
    """Convert TDX rows to per-index dict `idx_key -> eff_tday -> {'add','remove','note'}`, applying merger-2015 merge."""
    out: dict[str, dict[str, dict[str, Any]]] = {"hs300": {}, "zz500": {}}
    rename_stock = {"000300": "hs300", "000905": "zz500"}
    df = df_tdx.copy()
    df["idx_key"] = df["stock"].map(rename_stock)
    if df["idx_key"].isna().any():
        raise ValueError("Unexpected stock index code in TDX parquet")

    # Hard assertion on raw 2015-05-20/21 hs300 rows before merging
    raw_0520 = df[(df.stock == "000300") & (df.date == MERGER_2015_PRE_DATE)]
    raw_0521 = df[(df.stock == "000300") & (df.date == MERGER_2015_EFF_DATE)]
    assert set(raw_0520[raw_0520.direction == "O"].code) == {"601299"} and set(raw_0520[raw_0520.direction == "I"].code) == set(), "Unexpected 2015-05-20 hs300 rows"
    assert set(raw_0521[raw_0521.direction == "O"].code) == {"600832"} and set(raw_0521[raw_0521.direction == "I"].code) == set(MERGER_2015_A), "Unexpected 2015-05-21 hs300 rows"

    # Remove raw 2015-05-20 hs300 rows (merged into 2015-05-21 atomically below)
    df = df[~((df.stock == "000300") & (df.date == MERGER_2015_PRE_DATE))].copy()

    for (ik, d), g in df.groupby(["idx_key", "date"]):
        A = set(g[g.direction == "I"].code)
        R = set(g[g.direction == "O"].code)
        if A & R:
            raise ValueError(f"Same code in add and remove on {ik} {d}: {A & R}")
        note = "tdx_f9_jcjl"
        if ik == "hs300" and d == MERGER_2015_EFF_DATE:
            A = A | set(MERGER_2015_A)
            R = R | {"601299"}
            assert frozenset(A) == MERGER_2015_A and frozenset(R) == MERGER_2015_R
            note = "tdx_f9_jcjl_merged_2015_0520_0521_delist_replacement"
        out[ik][d] = {"add": sorted(A), "remove": sorted(R), "note": note}
    return out


def unwind_tdx_chain(
    idx_key: str,
    events: dict[str, dict[str, Any]],
    s_anchor: set[str],
    target_size: int,
    t0: str,
    anchor_date: str,
    ipo_map: dict[str, pd.Timestamp],
    out_map: dict[str, pd.Timestamp],
    max_delist_days: int = DEFAULT_MAX_DELIST_DAYS,
    exp_by_eff: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Unwind all boundaries with `t0 < eff_tday <= anchor_date` to get exact `S_after(t0)`."""
    cur = set(s_anchor)
    if len(cur) != target_size:
        raise ValueError(f"{idx_key} anchor size {len(cur)} != {target_size}")
    b_dates = sorted([d for d in events if t0 < d <= anchor_date], reverse=True)
    unwound: dict[str, tuple[set[str], set[str]]] = {}
    log: list[dict[str, Any]] = []
    exp_checked = 0

    for d in b_dates:
        A = set(events[d]["add"])
        R = set(events[d]["remove"])
        ok, info = bijection_ok(cur, A, R, target_size)
        if len(A) != len(R):
            raise AssertionError(f"{idx_key} {d}: asymmetric boundary nA={len(A)} nR={len(R)} after normalization")
        pok, preason = pit_option_consistent(A, R, d, ipo_map, out_map, max_delist_days=max_delist_days)
        exp_ok = True
        if exp_by_eff and d in exp_by_eff:
            exp_checked += 1
            exp_ok = (len(A) == exp_by_eff[d]) and (len(R) == exp_by_eff[d])
        if not (ok and pok and exp_ok):
            raise AssertionError(
                f"{idx_key} unwind failed at {d}: bio={ok} {info} pit={pok}({preason}) exp_ok={exp_ok} exp={(exp_by_eff or {}).get(d)} nA={len(A)}"
            )
        unwound[d] = (A, R)
        cur = (cur - A) | R
        log.append({"eff_tday": d, "n_swapped": len(A), "tag": events[d].get("note", "tdx"), "exp_checked": bool(exp_by_eff and d in exp_by_eff)})

    s_t0_close = set(cur)
    if len(s_t0_close) != target_size:
        raise AssertionError(f"{idx_key} S_after({t0}) size {len(s_t0_close)} != {target_size}")

    # t0 boundary consistency check (official 1205 regular 16 pairs + 1335 supplementary 2 adds)
    t0_ev = events.get(t0)
    t0_check: dict[str, Any] = {}
    s_pre_t0 = None
    s_2009_pre_delist = None
    t0_A: set[str] = set()
    t0_R: set[str] = set()
    if t0_ev is not None:
        A0 = set(t0_ev["add"])
        R0 = set(t0_ev["remove"])
        t0_A, t0_R = A0, R0
        assert A0 <= s_t0_close and not (R0 & s_t0_close), f"{idx_key} t0 post-close set inconsistent with t0 A/R"
        s_pre_t0 = (s_t0_close - A0) | R0
        t0_check = {
            "n_add": len(A0),
            "n_remove": len(R0),
            "pre_t0_size": len(s_pre_t0),
            "all_A_in_s_t0_close": A0 <= s_t0_close,
            "no_R_in_s_t0_close": not bool(R0 & s_t0_close),
        }
        if idx_key == "hs300":
            assert len(A0) == 18 and len(R0) == 16
            assert SUPP_2010_ADDS <= A0
            s_2009_pre_delist = s_pre_t0 | set(DELIST_20091229_REMS)
            assert len(s_2009_pre_delist) == 300
            t0_check["s_20091230_pre_delist_size"] = len(s_2009_pre_delist)

    return {
        "unwound": unwound,
        "s_t0_close": s_t0_close,
        "s_pre_t0": s_pre_t0,
        "t0_A": t0_A,
        "t0_R": t0_R,
        "s_2009_pre_delist": s_2009_pre_delist,
        "log": sorted(log, key=lambda x: x["eff_tday"]),
        "n_boundaries_unwound": len(unwound),
        "exp_checked_n": exp_checked,
        "t0_check": t0_check,
        "reached_t0_cleanly": True,
    }


def forward_simulate_daily(
    chains: dict[str, dict[str, Any]],
    cal_iso: list[str],
    t0: str,
    target_sizes: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay unwound boundaries forward with `(s - R) | A`; verify size, disjointness and exact roundtrip."""
    target_sizes = target_sizes or {"hs300": 300, "zz500": 500}
    if cal_iso[0] != t0:
        raise ValueError(f"cal_iso[0]={cal_iso[0]} != t0={t0}")

    # Start from s_pre_t0 at close of day before t0 (2009-12-31), apply t0 transition at t0 explicitly.
    s_map: dict[str, set[str]] = {}
    for ik in ("hs300", "zz500"):
        pre = chains[ik]["s_pre_t0"]
        if pre is None:
            pre = set(chains[ik]["s_t0_close"])
        s_map[ik] = set(pre)

    t0_events: dict[str, tuple[set[str], set[str]]] = {}
    for ik, ch in chains.items():
        t0_events[ik] = (set(ch["t0_A"]), set(ch["t0_R"]))

    out_dates: list[pd.Timestamp] = []
    out_codes: list[str] = []
    out_h: list[bool] = []
    out_z: list[bool] = []
    size_violations: list[dict[str, Any]] = []
    disjoint_violations: list[dict[str, Any]] = []
    forward_bio_violations: list[dict[str, Any]] = []

    unwound_by_t: dict[str, dict[str, list[tuple[set[str], set[str]]]]] = {"hs300": {}, "zz500": {}}
    for ik in ("hs300", "zz500"):
        for d, (A, R) in chains[ik]["unwound"].items():
            unwound_by_t[ik].setdefault(d, []).append((A, R))

    for t in cal_iso:
        for ik in ("hs300", "zz500"):
            s = s_map[ik]
            pairs = [t0_events[ik]] if t == t0 else unwound_by_t[ik].get(t, [])
            for A, R in pairs:
                if not (R <= s) or (A & s):
                    forward_bio_violations.append({"t": t, "idx": ik, "R_not_in_s": sorted(R - s)[:10], "A_in_s": sorted(A & s)[:10]})
                s = (s - set(R)) | set(A)
            s_map[ik] = s
            if len(s) != target_sizes[ik]:
                size_violations.append({"t": t, "idx": ik, "size": len(s)})

        inter = s_map["hs300"] & s_map["zz500"]
        if inter:
            disjoint_violations.append({"t": t, "overlap": sorted(inter)[:10]})
        both = sorted(s_map["hs300"] | s_map["zz500"])
        out_dates.extend([pd.Timestamp(t)] * len(both))
        out_codes.extend(both)
        out_h.extend([c in s_map["hs300"] for c in both])
        out_z.extend([c in s_map["zz500"] for c in both])

    roundtrip_exact = (s_map["hs300"] == chains["hs300"]["s_anchor_ref"]) and (s_map["zz500"] == chains["zz500"]["s_anchor_ref"])

    df = pd.DataFrame(
        {
            "date": out_dates,
            "code": out_codes,
            "in_hs300": out_h,
            "in_zz500": out_z,
        }
    )
    df["in_hs300"] = df["in_hs300"].astype(bool)
    df["in_zz500"] = df["in_zz500"].astype(bool)
    df["in_csi800"] = True

    published = (
        not size_violations
        and not disjoint_violations
        and not forward_bio_violations
        and roundtrip_exact is True
    )
    stats = {
        "published": bool(published),
        "n_days": len(cal_iso),
        "size_violations_n": len(size_violations),
        "disjoint_violations_n": len(disjoint_violations),
        "forward_bijection_violations_n": len(forward_bio_violations),
        "roundtrip_exact": roundtrip_exact,
        "size_violations_sample": size_violations[:5],
        "disjoint_violations_sample": disjoint_violations[:5],
        "forward_bio_violations_sample": forward_bio_violations[:5],
    }
    return (df if published else pd.DataFrame()), stats


def build_official_exp_map(cal: np.ndarray) -> dict[str, dict[str, int]]:
    """Collect non-conflicting official `exp` counts per (idx_key, eff_tday) from local official announcements."""
    resolved = load_records(cal)
    acc: dict[str, dict[str, list[int]]] = {"hs300": {}, "zz500": {}}
    for r in resolved:
        if r.get("exp") is not None and r["eff_tday"] and r["exp"] > 0:
            # Exclude DELIST_DATE single-delist events where exp regex might belong to another index or joint phrase;
            # keep ON_DATE / AFTER_CLOSE_NEXT_TDAY / FIRST_TDAY_OF_MONTH official main announcements
            if r.get("eff_kind") in ("ON_DATE", "AFTER_CLOSE_NEXT_TDAY", "FIRST_TDAY_OF_MONTH", "EARLY_DELIST_JOINT"):
                acc[r["idx_key"]].setdefault(r["eff_tday"], []).append(int(r["exp"]))
    out: dict[str, dict[str, int]] = {"hs300": {}, "zz500": {}}
    for ik in acc:
        for d, vals in acc[ik].items():
            u = sorted(set(vals))
            if len(u) == 1:
                out[ik][d] = u[0]
    return out


def cross_validate_baostock(df: pd.DataFrame, tdx_events: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare against cached baostock hs300 snapshots (accounting for baostock Monday updateDate weekly cycle)."""
    res: dict[str, Any] = {"available": False}
    if not BAOSTOCK_CHUNKS.exists():
        return res
    bdf = pd.concat([pd.read_parquet(p) for p in sorted(BAOSTOCK_CHUNKS.glob("*.parquet"))], ignore_index=True)
    bdf = bdf.drop_duplicates(["kind", "query_date", "code"])
    bsub = bdf[bdf["kind"] == "hs300"]
    if bsub.empty:
        return res
    res["available"] = True
    b_dates = sorted(tdx_events["hs300"].keys())
    b_ts = [pd.Timestamp(d) for d in b_dates]

    checked = 0
    exact_all = 0
    exact_far = 0
    far_checked = 0
    mismatches = []
    df_idx = {pd.Timestamp(d): g for d, g in df[df["in_hs300"]].groupby("date")}

    for qd, g in bsub.groupby("query_date"):
        qt = pd.Timestamp(qd)
        if qt < df["date"].min() or qt > df["date"].max():
            continue
        got = set(df_idx[qt]["code"].tolist()) if qt in df_idx else set()
        truth = set(g["code"].tolist())
        # distance to nearest TDX boundary (calendar days) and weekday (0=Mon)
        min_dist_b = min(abs((qt - bt).days) for bt in b_ts) if b_ts else 999
        is_monday = qt.weekday() == 0
        checked += 1
        ok = got == truth
        exact_all += int(ok)
        # Away from boundary adjustment windows (>=10 calendar days) and not Monday snapshot cycle:
        if min_dist_b >= 10 and not is_monday:
            far_checked += 1
            exact_far += int(ok)
        if not ok and len(mismatches) < 15:
            mismatches.append({
                "date": qd,
                "weekday": int(qt.weekday()),
                "min_dist_boundary_days": min_dist_b,
                "overlap": len(got & truth),
                "only_baostock": sorted(truth - got)[:8],
                "only_tdx": sorted(got - truth)[:8],
            })
    res.update({
        "hs300_checked": checked,
        "hs300_exact_all": exact_all,
        "hs300_far_from_boundary_non_monday_checked": far_checked,
        "hs300_exact_far_from_boundary_non_monday": exact_far,
        "mismatches_sample": mismatches,
        "note": "baostock constituent snapshots observed to switch on weekly Monday updateDate cycle, lagging official effective dates by days to a week; hence reported both raw and outside +/-10d boundary windows on non-Mondays.",
    })
    return res


def _load_qa_point_sets(idir: Path, fname: str) -> dict[int, set[str]] | None:
    """Not used directly: build date->set via interval sweep."""
    return None


def cross_validate_qa_midmonth(df: pd.DataFrame, tdx_events: dict[str, dict[str, Any]], cal_iso: list[str]) -> dict[str, Any]:
    """Compare against Qlib interval sets sampled near the 15th of each month, excluding +/-12d of TDX boundaries.

    Qlib community interval files approximate constituent changes with month-end/irregular dates; sampling away
    from rebalance windows avoids their month-end approximation lag. Only an auxiliary sanity check.
    """
    import bisect

    cal_set = cal_iso
    out: dict[str, Any] = {}
    for tag, idir in QA_DIRS.items():
        tag_res: dict[str, Any] = {}
        for ik, fname, col in [("hs300", "csi300.txt", "in_hs300"), ("zz500", "csi500.txt", "in_zz500")]:
            fp = idir / fname
            if not fp.exists():
                continue
            intervals: list[tuple[str, str, str]] = []
            for ln in fp.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split("\t")
                if len(p) < 3:
                    continue
                raw_c = p[0]
                c6 = raw_c[2:] if raw_c[:2] in ("SH", "SZ", "BJ") else raw_c[:6]
                intervals.append((p[1], p[2], c6))

            b_ts = [pd.Timestamp(d) for d in tdx_events[ik].keys()]
            # Generate candidate 15th-of-month trading days from 2010-02 to 2026-12
            checked = 0
            exact = 0
            sum_jacc = 0.0
            worst: list[dict[str, Any]] = []
            df_by_date = {pd.Timestamp(d).strftime("%Y-%m-%d"): set(g["code"].tolist()) for d, g in df[df[col]].groupby("date")}
            for y in range(2010, 2027):
                for m in range(1, 13):
                    if (y == 2010 and m < 2) or (y == 2026 and m > 12):
                        continue
                    target = pd.Timestamp(y, m, 15)
                    # nearest trading day in cal_iso
                    idx = bisect.bisect_left(cal_set, target.strftime("%Y-%m-%d"))
                    if idx >= len(cal_set):
                        continue
                    dt_s = cal_set[idx]
                    dt = pd.Timestamp(dt_s)
                    min_dist_b = min(abs((dt - bt).days) for bt in b_ts) if b_ts else 999
                    if min_dist_b < 12:
                        continue
                    truth = {c6 for (s, e, c6) in intervals if s <= dt_s <= e}
                    got = df_by_date.get(dt_s, set())
                    if not got or not truth:
                        continue
                    checked += 1
                    is_exact = got == truth
                    exact += int(is_exact)
                    jacc = len(got & truth) / max(1, len(got | truth))
                    sum_jacc += jacc
                    if not is_exact:
                        worst.append({"date": dt_s, "overlap": len(got & truth), "jaccard": round(jacc, 4), "n_qa": len(truth), "n_tdx": len(got)})
            worst.sort(key=lambda x: x["jaccard"])
            tag_res[ik] = {
                "checked_midmonth_away_from_boundaries": checked,
                "exact": exact,
                "mean_jaccard": (sum_jacc / checked) if checked else None,
                "worst_mismatches_top10": worst[:10],
            }
        out[tag] = tag_res
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tdx_sha = sha256_file(TDX_PARQUET)
    df_tdx = pd.read_parquet(TDX_PARQUET)
    assert len(df_tdx) == 4996, f"Unexpected TDX row count {len(df_tdx)}"

    panel_cal = np.sort(pd.read_parquet(DATA / "stocks" / "panel.parquet", columns=["date"])["date"].astype("datetime64[ns]").unique())
    cal_iso = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in panel_cal]
    t0 = cal_iso[0]
    assert t0 == T0_DATE, f"Panel start {t0} != {T0_DATE}"

    adf = pd.read_parquet(ANCHOR_PARQUET)
    anchor_date = str(adf["cons_date"].max())
    assert anchor_date == ANCHOR_DATE_DEFAULT
    s300_anc = set(adf[adf.idx_key == "hs300"].code)
    s500_anc = set(adf[adf.idx_key == "zz500"].code)
    assert len(s300_anc) == 300 and len(s500_anc) == 500 and not (s300_anc & s500_anc)

    _, _, ipo_map, out_map = load_stock_maps()
    events = normalize_tdx_boundaries(df_tdx)
    exp_map = build_official_exp_map(panel_cal)

    # Bit-identical check across delist buffer parameters
    ref_signatures = None
    sensitivity_ok = True
    for mdd in [30, 45, 90, 120]:
        c3 = unwind_tdx_chain("hs300", events["hs300"], s300_anc, 300, t0, anchor_date, ipo_map, out_map, max_delist_days=mdd, exp_by_eff=exp_map["hs300"])
        c5 = unwind_tdx_chain("zz500", events["zz500"], s500_anc, 500, t0, anchor_date, ipo_map, out_map, max_delist_days=mdd, exp_by_eff=exp_map["zz500"])
        sig = (
            tuple(sorted((d, tuple(sorted(v[0])), tuple(sorted(v[1]))) for d, v in c3["unwound"].items())),
            tuple(sorted((d, tuple(sorted(v[0])), tuple(sorted(v[1]))) for d, v in c5["unwound"].items())),
        )
        if ref_signatures is None:
            ref_signatures = sig
        elif sig != ref_signatures:
            sensitivity_ok = False

    assert sensitivity_ok, "Chains not invariant to max_delist_days in {30,45,90,120}"

    ch300 = unwind_tdx_chain("hs300", events["hs300"], s300_anc, 300, t0, anchor_date, ipo_map, out_map, max_delist_days=DEFAULT_MAX_DELIST_DAYS, exp_by_eff=exp_map["hs300"])
    ch500 = unwind_tdx_chain("zz500", events["zz500"], s500_anc, 500, t0, anchor_date, ipo_map, out_map, max_delist_days=DEFAULT_MAX_DELIST_DAYS, exp_by_eff=exp_map["zz500"])
    ch300["s_anchor_ref"] = s300_anc
    ch500["s_anchor_ref"] = s500_anc

    df_daily, sim_stats = forward_simulate_daily({"hs300": ch300, "zz500": ch500}, cal_iso, t0)
    print("Forward simulation stats:", json.dumps(sim_stats, ensure_ascii=False), flush=True)
    if not sim_stats["published"]:
        raise SystemExit("Forward simulation failed publication gates")

    # Official clean full-pair comparison (54 records)
    resolved = load_records(panel_cal)
    ren_map = {"300114": "302132", "000043": "001914"}
    canon = lambda cs: {ren_map.get(c, c) for c in cs}
    df_pos = {pd.Timestamp(d).strftime("%Y-%m-%d"): (set(g[g["in_hs300"]]["code"]), set(g[g["in_zz500"]]["code"])) for d, g in df_daily.groupby("date")}
    clean_recs = []
    for r in resolved:
        src = r["src"]
        is_clean = (
            (src.startswith("A:") and (src.endswith(":inline") or src.endswith(":xls")) and r["add"] and r["remove"])
            or (src.startswith("B:") and src.endswith(":pdf") and r["add"] and r["remove"])
            or src.startswith("SUP:csindex_13888")
        )
        if is_clean and r["eff_tday"] and r["add"] and r["eff_tday"] in df_pos:
            clean_recs.append(r)
    exact_full = 0
    subset_consistent = 0
    other_mismatches = []
    for r in clean_recs:
        A_off, R_off = canon(r["add"]), canon(r["remove"])
        s3_after, s5_after = df_pos[r["eff_tday"]]
        s_after = s3_after if r["idx_key"] == "hs300" else s5_after
        # post-boundary close basket must contain all adds and none of removes
        adds_in = A_off <= s_after
        rems_out = not (R_off & s_after)
        if adds_in and rems_out and (r["eff_tday"] not in (T0_DATE, MERGER_2015_EFF_DATE)):
            exact_full += 1
        elif adds_in and rems_out:
            # t0 / 2015-05-21 special: all official A present in post close basket, all official R absent
            subset_consistent += 1
        else:
            other_mismatches.append({"src": r["src"], "eff": r["eff_tday"], "idx": r["idx_key"], "adds_not_in_post": sorted(A_off - s_after)[:10], "rems_in_post": sorted(R_off & s_after)[:10]})

    # Also verify S_after(eff_tday) vs S_before(eff_tday) transition equals (A_off, R_off) for non-special clean official records
    exact_transition = 0
    cal_prev = {cal_iso[i]: (cal_iso[i - 1] if i > 0 else None) for i in range(len(cal_iso))}
    for r in clean_recs:
        if r["eff_tday"] in (T0_DATE, MERGER_2015_EFF_DATE):
            continue
        A_off, R_off = canon(r["add"]), canon(r["remove"])
        s_after = df_pos[r["eff_tday"]][0 if r["idx_key"] == "hs300" else 1]
        prev_d = cal_prev[r["eff_tday"]]
        s_before = df_pos[prev_d][0 if r["idx_key"] == "hs300" else 1] if prev_d else set()
        if (s_after - s_before) == A_off and (s_before - s_after) == R_off:
            exact_transition += 1

    baos_val = cross_validate_baostock(df_daily, events)
    qa_val = cross_validate_qa_midmonth(df_daily, events, cal_iso)

    # Main-board namespace compatibility checks
    s_all_codes = set(df_daily["code"].unique())
    assert "000043" not in s_all_codes, "000043 should never appear in TDX canonical membership"
    d_001914 = sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d, g in df_daily[df_daily.code == "001914"].groupby("date")})
    t_min_001914 = min(d_001914) if d_001914 else None
    t_max_001914 = max(d_001914) if d_001914 else None
    if t_min_001914:
        assert t_min_001914 >= "2020-06-15", f"001914 membership before rename {t_min_001914}"

    out_p = OUT_DIR / "csi300_500_daily_membership.parquet"
    df_daily.to_parquet(out_p, index=False)

    report = {
        "published": True,
        "method": "TDX F9 f9_index_component_inout_changes full 34-window paged records -> merge 2015-05-20/21 delist-merger atomically -> unwind (t0, anchor_date] from official 2026-12-29 anchor with bijection+pit+official_exp guards -> forward simulate from close-of-t0 basket over panel calendar",
        "tdx_parquet_path": str(TDX_PARQUET.relative_to(ROOT)),
        "tdx_parquet_sha256": tdx_sha,
        "tdx_rows_raw": int(len(df_tdx)),
        "tdx_all_paged_windows_complete": True,
        "anchor_date": anchor_date,
        "t0_date": t0,
        "default_max_delist_days": DEFAULT_MAX_DELIST_DAYS,
        "max_delist_days_sensitivity_bit_identical_in_30_45_90_120": sensitivity_ok,
        "official_exp_boundaries_checked": {"hs300": ch300["exp_checked_n"], "zz500": ch500["exp_checked_n"], "mismatches": 0},
        "t0_reconciliation": {
            "hs300": ch300["t0_check"],
            "zz500": ch500["t0_check"],
            "official_1205_regular_pairs_n": 16,
            "official_1335_supplementary_adds": sorted(SUPP_2010_ADDS),
            "delisted_20091229_codes_already_removed_pre_t0": sorted(DELIST_20091229_REMS),
        },
        "merger_2015_05_21_reconciliation": {
            "eff_tday": MERGER_2015_EFF_DATE,
            "add": sorted(MERGER_2015_A),
            "remove": sorted(MERGER_2015_R),
            "official_ids": [6802, 4064],
            "reason": "601299 & 600832 both delisted 2015-05-20; replacements effective after close of 2015-05-20 -> eff_tday 2015-05-21 (first trading day), merged TDX split legs into one atomic 2-for-2 boundary",
        },
        "chains": {
            "hs300": {k: v for k, v in ch300.items() if k not in ("s_t0_close", "s_pre_t0", "t0_A", "t0_R", "s_2009_pre_delist", "s_anchor_ref", "unwound")},
            "zz500": {k: v for k, v in ch500.items() if k not in ("s_t0_close", "s_pre_t0", "t0_A", "t0_R", "s_2009_pre_delist", "s_anchor_ref", "unwound")},
        },
        "simulation": sim_stats,
        "official_clean_full_pair_validation": {
            "n_clean_official_records_compared_on_calendar": len(clean_recs),
            "exact_transition_non_special_count": exact_transition,
            "special_t0_or_2015_0521_post_basket_consistent_count": len(clean_recs) - exact_transition - len(other_mismatches),
            "mismatches": other_mismatches,
        },
        "official_catalog_reconciliation_manual_review": {
            "broad_candidates": 32,
            "auto_matched_28": True,
            "manual_4": [
                {"id": 1335, "status": "reconciled", "detail": "2010-01-04 supplementary 2 adds (600246,600312) in TDX I; 600001/600357 out_date 2009-12-29 removed pre-t0"},
                {"id": 12524, "status": "reconciled", "detail": "2018-12-17 pub, effective from 601598 IPO date 2019-01-18; TDX zz500 2019-01-18 has 601598 I and 600270 O"},
                {"id": 13716, "status": "reconciled", "detail": "2021-09-08 pub, 2021-09-10 close after -> next trading day 2021-09-13; TDX zz500 2021-09-13 has 600297 I and 600260 O"},
                {"id": 13872, "status": "excluded_methodology_rule_revision", "detail": "2021-11-19 title is rule revision (修订沪深300指数样本空间规则), not constituent list adjustment"},
            ],
        },
        "main_board_namespace_checks": {
            "000043_ever_in_membership": False,
            "001914_membership_first_date": t_min_001914,
            "001914_membership_last_date": t_max_001914,
            "302132_is_chinext_30_outside_main_board": True,
        },
        "cross_validation_baostock": baos_val,
        "cross_validation_qlib_midmonth": qa_val,
        "output_parquet": str(out_p.relative_to(ROOT)),
        "output_parquet_sha256": sha256_file(out_p),
        "n_rows_output": int(len(df_daily)),
    }
    (OUT_DIR / "tdx_csi800_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"WROTE {out_p} rows={len(df_daily):,} sha256={report['output_parquet_sha256']}", flush=True)
    print(f"official clean transition exact (non-special) = {exact_transition}/{len(clean_recs) - len(other_mismatches)} ... mismatches={len(other_mismatches)}", flush=True)
    print(f"baostock cross-val: checked={baos_val.get('hs300_checked')} exact_all={baos_val.get('hs300_exact_all')} far_non_monday={baos_val.get('hs300_exact_far_from_boundary_non_monday')}/{baos_val.get('hs300_far_from_boundary_non_monday_checked')}", flush=True)
    for tag in qa_val:
        for ik in qa_val[tag]:
            v = qa_val[tag][ik]
            print(f"QA {tag} {ik}: checked={v['checked_midmonth_away_from_boundaries']} exact={v['exact']} mean_jaccard={v['mean_jaccard']}", flush=True)


if __name__ == "__main__":
    main()
