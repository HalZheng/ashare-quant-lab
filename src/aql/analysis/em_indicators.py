"""Pure indicator and PIT-alignment primitives for em_oversold_dissect_v1.

No I/O, no network, no global mutable state. All functions use only observations <= t for day t.
Protocols: reports/em_oversold_dissect_v1/protocol_spec.json (+ protocol_amendment_1.json).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def kdj_arrays(
    high: np.ndarray | pd.Series,
    low: np.ndarray | pd.Series,
    close: np.ndarray | pd.Series,
    n: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chinese SMA(X,3,1) KDJ seeded with K=D=50.

    rsv_ff forward-fills undefined RSV (warmup or HHV==LLV) from prior RSV (initial 50.0),
    then K=ewm(alpha=1/3, adjust=False)(rsv_ff), D=ewm(alpha=1/3, adjust=False)(K), J=3K-2D.
    Returns (K, D, J, rsv_ff).
    """
    h = pd.Series(np.asarray(high, dtype=float))
    l = pd.Series(np.asarray(low, dtype=float))
    c = pd.Series(np.asarray(close, dtype=float))
    hh = h.rolling(n, min_periods=n).max()
    ll = l.rolling(n, min_periods=n).min()
    denom = hh - ll
    rsv = np.where((denom > 0) & np.isfinite(denom), (c - ll) / denom.where(denom > 0, 1.0) * 100.0, np.nan)
    rsv_ff = pd.Series(rsv).ffill().fillna(50.0)
    k = rsv_ff.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    d = k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    j = 3.0 * k - 2.0 * d
    return k.to_numpy(dtype=float), d.to_numpy(dtype=float), j.to_numpy(dtype=float), rsv_ff.to_numpy(dtype=float)


def macd_arrays(close: np.ndarray | pd.Series) -> dict[str, np.ndarray]:
    c = pd.Series(np.asarray(close, dtype=float))
    e12 = c.ewm(span=12, adjust=False).mean().to_numpy(dtype=float)
    e26 = c.ewm(span=26, adjust=False).mean().to_numpy(dtype=float)
    dif = e12 - e26
    dea = pd.Series(dif).ewm(span=9, adjust=False).mean().to_numpy(dtype=float)
    bar = 2.0 * (dif - dea)
    return {"ema12": e12, "ema26": e26, "dif": dif, "dea": dea, "bar": bar}


def weekly_feature_arrays_for_stock(
    wkey: np.ndarray,
    adj_h: np.ndarray,
    adj_l: np.ndarray,
    adj_c: np.ndarray,
    min_prior_weeks: int = 30,
) -> dict[str, np.ndarray]:
    """Compute W-DYN (dynamic current ISO week) and W-FRI (last completed ISO week) weekly KDJ/MACD features.

    wkey: int64 array of ISO week key per daily bar, sorted by date ascending for one stock.
    Only bars of that stock are used; weeks with no stock bars do not create weekly bars (like charting software).
    """
    n = len(wkey)
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_f = np.zeros(0, dtype=float)
        return {
            "wK_dyn": empty_f, "wJ_dyn": empty_f, "wJup_dyn": empty_b, "wBarup_dyn": empty_b,
            "wK_fri": empty_f, "wJ_fri": empty_f, "wJup_fri": empty_b, "wBarup_fri": empty_b,
        }
    wkey = np.asarray(wkey, dtype=np.int64)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = wkey[1:] != wkey[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], n)
    n_w = len(starts)
    counts = ends - starts
    day_wi = np.repeat(np.arange(n_w, dtype=np.int64), counts)

    w_h = np.maximum.reduceat(np.asarray(adj_h, dtype=float), starts)
    w_l = np.minimum.reduceat(np.asarray(adj_l, dtype=float), starts)
    w_c = np.asarray(adj_c, dtype=float)[ends - 1]

    k_w, d_w, j_w, rsv_ff_w = kdj_arrays(w_h, w_l, w_c, n=9)
    m_w = macd_arrays(w_c)

    # W-DYN: one exact step from state at end of week (i-1)
    h_dyn = pd.Series(np.asarray(adj_h, dtype=float)).groupby(wkey, sort=False).cummax().to_numpy(dtype=float)
    l_dyn = pd.Series(np.asarray(adj_l, dtype=float)).groupby(wkey, sort=False).cummin().to_numpy(dtype=float)

    prev8_hmax = pd.Series(w_h).rolling(8, min_periods=8).max().shift(1).to_numpy(dtype=float)
    prev8_lmin = pd.Series(w_l).rolling(8, min_periods=8).min().shift(1).to_numpy(dtype=float)

    idx_prev = np.maximum(day_wi - 1, 0)
    valid_dyn = day_wi >= min_prior_weeks

    hhv9 = np.maximum(h_dyn, prev8_hmax[day_wi])
    llv9 = np.minimum(l_dyn, prev8_lmin[day_wi])
    denom = hhv9 - llv9
    rsv_fb = rsv_ff_w[idx_prev]
    safe_denom = np.where(denom > 0, denom, 1.0)
    rsv_dyn = np.where(np.isfinite(denom) & (denom > 0), (np.asarray(adj_c, dtype=float) - llv9) / safe_denom * 100.0, rsv_fb)

    k_dyn = (rsv_dyn + 2.0 * k_w[idx_prev]) / 3.0
    d_dyn = (k_dyn + 2.0 * d_w[idx_prev]) / 3.0
    j_dyn = 3.0 * k_dyn - 2.0 * d_dyn

    e12_dyn = (2.0 * np.asarray(adj_c, dtype=float) + 11.0 * m_w["ema12"][idx_prev]) / 13.0
    e26_dyn = (2.0 * np.asarray(adj_c, dtype=float) + 25.0 * m_w["ema26"][idx_prev]) / 27.0
    dif_dyn = e12_dyn - e26_dyn
    dea_dyn = (2.0 * dif_dyn + 8.0 * m_w["dea"][idx_prev]) / 10.0
    bar_dyn = 2.0 * (dif_dyn - dea_dyn)

    # W-FRI: strictly completed weeks prior to current ISO week (index i-1)
    idx_prev2 = np.maximum(day_wi - 2, 0)
    valid_fri = day_wi >= min_prior_weeks

    return {
        "wK_dyn": np.where(valid_dyn, k_dyn, np.nan),
        "wJ_dyn": np.where(valid_dyn, j_dyn, np.nan),
        "wJup_dyn": (valid_dyn & (j_dyn > j_w[idx_prev])).astype(bool),
        "wBarup_dyn": (valid_dyn & (bar_dyn > m_w["bar"][idx_prev])).astype(bool),
        "wK_fri": np.where(valid_fri, k_w[idx_prev], np.nan),
        "wJ_fri": np.where(valid_fri, j_w[idx_prev], np.nan),
        "wJup_fri": (valid_fri & (j_w[idx_prev] > j_w[idx_prev2])).astype(bool),
        "wBarup_fri": (valid_fri & (m_w["bar"][idx_prev] > m_w["bar"][idx_prev2])).astype(bool),
    }


def align_share_capital(dates: np.ndarray, change_dates: np.ndarray, total_shares: np.ndarray) -> np.ndarray:
    """Latest total_shares with change_date <= t for each date t (handles unsorted query dates)."""
    dates_arr = pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").to_numpy()
    cd = pd.to_datetime(pd.Series(change_dates)).astype("datetime64[ns]").to_numpy()
    ts = np.asarray(total_shares, dtype=float)
    ok = ~np.isnat(cd) & np.isfinite(ts) & (ts > 0)
    cd, ts = cd[ok], ts[ok]
    if len(cd) == 0:
        return np.full(len(dates_arr), np.nan, dtype=float)
    order = np.argsort(cd, kind="mergesort")
    cd_s = cd[order]
    ts_s = ts[order]
    # dedup same change_date keep last row in original order
    keep = np.ones(len(cd_s), dtype=bool)
    keep[:-1] = cd_s[:-1] != cd_s[1:]
    cd_u, ts_u = cd_s[keep], ts_s[keep]

    q_order = np.argsort(dates_arr, kind="mergesort")
    q_sorted = dates_arr[q_order]
    pos = np.searchsorted(cd_u, q_sorted, side="right") - 1
    out_sorted = np.where(pos >= 0, ts_u[np.maximum(pos, 0)], np.nan)
    out = np.empty(len(dates_arr), dtype=float)
    out[q_order] = out_sorted
    return out


def align_debt_ratio_pit(
    dates: np.ndarray,
    report_periods: np.ndarray | pd.Series,
    pub_dates: np.ndarray | pd.Series,
    debt_ratios: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """At day t: among rows with pub_date <= t, take row with max report_period.

    Streaming exact segments + searchsorted; handles unsorted query dates and interleaved publication order.
    Returns (debt_ratio_array [NaN if none], report_period_datetime64_array [NaT if none]).
    """
    dates_arr = pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").to_numpy()
    rp = pd.to_datetime(pd.Series(report_periods)).astype("datetime64[ns]").to_numpy()
    pd_ = pd.to_datetime(pd.Series(pub_dates)).astype("datetime64[ns]").to_numpy()
    dr = np.asarray(debt_ratios, dtype=float)
    ok = ~np.isnat(rp) & ~np.isnat(pd_) & np.isfinite(dr)
    rp, pd_, dr = rp[ok], pd_[ok], dr[ok]
    if len(rp) == 0:
        return np.full(len(dates_arr), np.nan, dtype=float), np.full(len(dates_arr), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")

    # For each report_period keep earliest non-null pub_date
    tmp = pd.DataFrame({"rp": rp, "pd": pd_, "dr": dr}).sort_values(["rp", "pd"], kind="mergesort")
    tmp = tmp.drop_duplicates(subset=["rp"], keep="first").sort_values(["pd", "rp"], kind="mergesort").reset_index(drop=True)

    seg_pd: list[Any] = []
    seg_dr: list[float] = []
    seg_rp: list[Any] = []
    best_rp: Any = None
    best_dr = np.nan
    pds = tmp["pd"].to_numpy()
    rps = tmp["rp"].to_numpy()
    drs = tmp["dr"].to_numpy(dtype=float)

    i, m = 0, len(pds)
    while i < m:
        cur_pd = pds[i]
        j = i
        while j < m and pds[j] == cur_pd:
            if best_rp is None or rps[j] > best_rp:
                best_rp = rps[j]
                best_dr = float(drs[j])
            j += 1
        seg_pd.append(cur_pd)
        seg_dr.append(best_dr)
        seg_rp.append(best_rp)
        i = j

    seg_pd_arr = np.array(seg_pd, dtype="datetime64[ns]")
    seg_dr_arr = np.asarray(seg_dr, dtype=float)
    seg_rp_arr = np.array(seg_rp, dtype="datetime64[ns]")

    q_order = np.argsort(dates_arr, kind="mergesort")
    q_sorted = dates_arr[q_order]
    pos = np.searchsorted(seg_pd_arr, q_sorted, side="right") - 1
    out_dr = np.full(len(dates_arr), np.nan, dtype=float)
    out_rp = np.full(len(dates_arr), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    out_dr[q_order] = np.where(pos >= 0, seg_dr_arr[np.maximum(pos, 0)], np.nan)
    out_rp[q_order] = np.where(pos >= 0, seg_rp_arr[np.maximum(pos, 0)], np.datetime64("NaT", "ns"))
    return out_dr, out_rp
