"""Pure signal rhythm, cooldown, and Family-B anchor/wait builders (no I/O)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

RHYTHMS = ("R-DAY", "R-FIRST", "R-WEEK")


def candidate_indices_for_rhythm(
    mask: np.ndarray,
    codes: np.ndarray,
    is_market_week_last: np.ndarray,
    rhythm: str,
) -> np.ndarray:
    """Return row positions passing mask & rhythm BEFORE cooldown.

    mask, codes, is_market_week_last must be aligned and sorted by (code, cal_idx).
    """
    m = np.asarray(mask, dtype=bool)
    if rhythm == "R-DAY":
        return np.flatnonzero(m)
    if rhythm == "R-WEEK":
        return np.flatnonzero(m & np.asarray(is_market_week_last, dtype=bool))
    if rhythm == "R-FIRST":
        c = np.asarray(codes)
        prev_same = np.zeros(len(m), dtype=bool)
        if len(m) > 1:
            prev_same[1:] = (c[1:] == c[:-1]) & m[:-1]
        return np.flatnonzero(m & ~prev_same)
    raise ValueError(f"unknown rhythm: {rhythm}")


def cooldown_keep_indices(
    codes_sorted: np.ndarray,
    cals_sorted: np.ndarray,
    h: int,
) -> tuple[np.ndarray, int]:
    """Frozen cooldown: skip if cal <= last_sig[code] + h (do not update last_sig on skip)."""
    n = len(codes_sorted)
    keep = np.zeros(n, dtype=bool)
    last_sig: dict[Any, int] = {}
    n_skip = 0
    for i in range(n):
        c = codes_sorted[i]
        cal = int(cals_sorted[i])
        prev = last_sig.get(c)
        if prev is not None and cal <= prev + h:
            n_skip += 1
            continue
        last_sig[c] = cal
        keep[i] = True
    return keep, n_skip


def select_signals_with_cooldown(
    feat: pd.DataFrame,
    mask: np.ndarray,
    rhythm: str,
    is_market_week_last: np.ndarray,
    cal_dates: np.ndarray,
    h: int,
    variant_tag: str,
) -> tuple[list[dict[str, Any]], Counter]:
    """Select candidate rows by rhythm, then apply frozen per-stock cooldown."""
    feat_sorted = feat  # contract: caller passes feat sorted by (code, cal_idx)
    row_idx = candidate_indices_for_rhythm(mask, feat_sorted["code"].to_numpy(), is_market_week_last, rhythm)
    sub = feat_sorted.iloc[row_idx]
    # already sorted by (code, cal_idx) since feat_sorted is sorted by (code, cal_idx)
    codes_arr = sub["code"].to_numpy()
    cals_arr = sub["cal_idx"].to_numpy(dtype=np.int64)
    keep, n_hold_skip = cooldown_keep_indices(codes_arr, cals_arr, h)
    kept_pos = np.flatnonzero(keep)
    sel = sub.iloc[kept_pos]

    iso = pd.DatetimeIndex(cal_dates).isocalendar()
    wk_strs = [f"{y}-W{w:02d}" for y, w in zip(iso.year, iso.week)]
    cal_dates_str = pd.to_datetime(pd.Series(cal_dates)).dt.strftime("%Y-%m-%d").tolist()

    sigs: list[dict[str, Any]] = []
    for r in sel.itertuples(index=False):
        cal = int(r.cal_idx)
        code = str(r.code)
        wk_id = wk_strs[cal]
        sigs.append(
            {
                "variant": variant_tag,
                "code": code,
                "signal_date": cal_dates_str[cal],
                "cal_idx": cal,
                "week_id": wk_id,
                "float_mcap": float(r.float_mcap),
                "signal_id": f"{variant_tag}|H{h}|{cal_dates_str[cal]}|{code}",
            }
        )
    skip = Counter({"HOLDING_WINDOW": int(n_hold_skip)})
    return sigs, skip


def build_family_b_anchors(
    feat: pd.DataFrame,
    pool_base: np.ndarray,
    wk_os: np.ndarray,
    h: int,
) -> pd.DataFrame:
    """Anchor events: POOL_BASE & wk_os rising edge (per-stock prev bar False -> True), then H-cooldown.

    feat sorted by (code, cal_idx). Returns DataFrame of kept anchor row positions with anchor metadata.
    """
    st = np.asarray(pool_base, dtype=bool) & np.asarray(wk_os, dtype=bool)
    codes = feat["code"].to_numpy()
    cals = feat["cal_idx"].to_numpy(dtype=np.int64)
    prev_st = np.zeros(len(st), dtype=bool)
    if len(st) > 1:
        prev_st[1:] = (codes[1:] == codes[:-1]) & st[:-1]
    edge_rows = np.flatnonzero(st & ~prev_st)
    sub = feat.iloc[edge_rows]
    keep, _ = cooldown_keep_indices(sub["code"].to_numpy(), sub["cal_idx"].to_numpy(dtype=np.int64), h)
    kept_anchor_rows = edge_rows[keep]
    out = feat.iloc[kept_anchor_rows][["code", "cal_idx", "float_mcap"]].copy()
    out["anchor_row_pos"] = kept_anchor_rows
    return out.reset_index(drop=True)


def first_trigger_rows_for_anchors(
    anchors: pd.DataFrame,
    trigger_rows_sorted_by_code_cal: np.ndarray,
    trigger_cals_sorted: np.ndarray,
    trigger_codes_sorted: np.ndarray,
    feat_cals: np.ndarray,
    wait_days: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """For each anchor (row order preserved), find first trigger row with cal in [sig_cal, sig_cal+wait_days].

    Returns (trigger_row_positions int64 array with -1 if none, delay_cal int array with -1 if none).
    """
    trig_cals_by_code: dict[Any, np.ndarray] = {}
    trig_rows_by_code: dict[Any, np.ndarray] = {}
    # trigger arrays are already sorted by (code, cal_idx)
    if len(trigger_codes_sorted):
        uniq_codes, start_idx = np.unique(trigger_codes_sorted, return_index=True)
        end_idx = np.append(start_idx[1:], len(trigger_codes_sorted))
        for c, s, e in zip(uniq_codes, start_idx, end_idx):
            trig_cals_by_code[c] = trigger_cals_sorted[s:e]
            trig_rows_by_code[c] = trigger_rows_sorted_by_code_cal[s:e]

    out_rows = np.full(len(anchors), -1, dtype=np.int64)
    out_delay = np.full(len(anchors), -1, dtype=np.int64)
    a_codes = anchors["code"].to_numpy()
    a_cals = anchors["cal_idx"].to_numpy(dtype=np.int64)
    for i in range(len(anchors)):
        arr = trig_cals_by_code.get(a_codes[i])
        if arr is None or len(arr) == 0:
            continue
        sig_cal = int(a_cals[i])
        pos = int(np.searchsorted(arr, sig_cal, side="left"))
        if pos < len(arr) and int(arr[pos]) <= sig_cal + int(wait_days):
            out_rows[i] = int(trig_rows_by_code[a_codes[i]][pos])
            out_delay[i] = int(arr[pos]) - sig_cal
    return out_rows, out_delay


def rows_to_signal_dicts(
    feat: pd.DataFrame,
    row_positions: np.ndarray,
    cal_dates: np.ndarray,
    h: int,
    variant_tag: str,
) -> list[dict[str, Any]]:
    sel = feat.iloc[row_positions]
    iso = pd.DatetimeIndex(cal_dates).isocalendar()
    wk_strs = [f"{y}-W{w:02d}" for y, w in zip(iso.year, iso.week)]
    cal_dates_str = pd.to_datetime(pd.Series(cal_dates)).dt.strftime("%Y-%m-%d").tolist()
    sigs: list[dict[str, Any]] = []
    for r in sel.itertuples(index=False):
        cal = int(r.cal_idx)
        code = str(r.code)
        dstr = cal_dates_str[cal]
        sigs.append(
            {
                "variant": variant_tag,
                "code": code,
                "signal_date": dstr,
                "cal_idx": cal,
                "week_id": wk_strs[cal],
                "float_mcap": float(r.float_mcap),
                "signal_id": f"{variant_tag}|H{h}|{dstr}|{code}|r{cal}",
            }
        )
    return sigs
