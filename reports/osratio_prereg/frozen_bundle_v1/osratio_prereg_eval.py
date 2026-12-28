"""Frozen pre-registered offline evaluation for `OSR-REL` (SPEC-prereg-osratio-rel-v1).

Execution discipline (enforced in code):
  * Normal mode REFUSES to run before `time_lock_datetime` (default 2030-04-01T00:00:00)
    or if benchmark data max date < `min_benchmark_date_required` (2030-03-25).
  * Normal mode verifies SHA-256 of this script and `panel_hac.py` against
    `frozen_manifest.json`, and verifies the frozen pre-2027 clean PIT snapshot hash.
  * `--selftest` mode is ONLY for pipeline verification with synthetic/offline test
    inputs BEFORE the lock date. It bypasses the time lock & code hash, and REFUSES
    to write into any output directory whose path does not contain `selftest`
    (case-insensitive), stamping every report with `SELFTEST_NOT_FOR_INFERENCE`.

This script NEVER fetches data online, NEVER schedules jobs, and NEVER writes outside
its given `--out-dir`. Reproduce/usage is documented in `SPEC-prereg-osratio-rel-v1.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aql.analysis.panel_hac import ols_overlap_hh

SCRIPT_VERSION = "aql.osratio_prereg_eval.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]


def _ns(values) -> pd.Series | pd.DatetimeIndex:
    """Normalize any datetime-like series/index to datetime64[ns] (pandas 3 defaults to 'us')."""
    if isinstance(values, pd.Series):
        return pd.to_datetime(values).astype("datetime64[ns]")
    return pd.DatetimeIndex(pd.to_datetime(values)).astype("datetime64[ns]")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_sf_two_sided(t: float) -> float:
    if not math.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def _bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    m = len(arr)
    order = np.argsort(arr)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, arr[idx] * m / rank)
        q[idx] = val
        prev = val
    return q.tolist()


# ---------------------------------------------------------------------------
# Locks & integrity guards
# ---------------------------------------------------------------------------


def check_time_lock(cfg: dict[str, Any], extended: bool = False, now: datetime | None = None, selftest: bool = False) -> None:
    if selftest:
        return
    lock_str = cfg["extension"]["extended_time_lock_datetime"] if extended else cfg["time_lock_datetime"]
    lock_dt = datetime.fromisoformat(lock_str)
    cur = now or datetime.now()
    if cur < lock_dt:
        raise RuntimeError(
            f"PRE-REGISTRATION TIME LOCK ACTIVE: current time {cur.isoformat(timespec='seconds')} < lock {lock_str}. "
            "Refusing to compute pre-registered forward statistics before window closure. "
            "Use --selftest only on synthetic data for pipeline verification."
        )


def verify_frozen_bundle(manifest_path: Path, selftest: bool = False) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if selftest:
        return manifest
    code_files = manifest.get("code_files_sha256", {})
    if not code_files:
        raise RuntimeError("frozen manifest missing code_files_sha256")
    for rel, expected in code_files.items():
        p = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists():
            raise RuntimeError(f"frozen code file missing: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"CODE TAMPER / MISMATCH for {rel}: expected {expected}, got {actual}. Refusing evaluation.")
    data_files = manifest.get("data_files_sha256", {})
    for rel, expected in data_files.items():
        p = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists() or sha256_file(p) != expected:
            raise RuntimeError(f"FROZEN DATA SNAPSHOT HASH MISMATCH: {rel}")
    return manifest


# ---------------------------------------------------------------------------
# PIT membership & weekly breadth
# ---------------------------------------------------------------------------


def is_valid_universe_code(code: str, cfg: dict[str, Any]) -> bool:
    c = str(code)
    eq = cfg["equity_universe"]
    for p in eq["exclude_prefixes"]:
        if c.startswith(p):
            return False
    return any(c.startswith(p) for p in eq["include_prefixes"])


def prepare_membership(
    frozen_clf: pd.DataFrame,
    frozen_code2l1: dict[str, str],
    updates_clf: pd.DataFrame | None,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    clean_start = pd.Timestamp(cfg["clean_taxonomy_start"])
    l1_set = set(cfg["industries_l1_31"])
    parts = [frozen_clf[["symbol", "start_date", "industry_code", "l1_code"]].copy()]
    stats = {"frozen_rows": int(len(frozen_clf)), "update_rows_raw": 0, "update_rows_used": 0, "update_rows_unmapped_code": 0, "update_rows_out_of_window_date": 0}
    if updates_clf is not None and len(updates_clf):
        u = updates_clf.copy()
        stats["update_rows_raw"] = int(len(u))
        u["symbol"] = u["symbol"].astype(str).str.zfill(6)
        u["start_date"] = pd.to_datetime(u["start_date"])
        u["industry_code"] = u["industry_code"].astype(str)
        # only classification changes taking effect on/after signal_start (2027-01-01) are taken from updates;
        # pre-2027 history is strictly locked to frozen snapshot
        u = u[u["start_date"] >= pd.Timestamp(cfg["signal_start"])].copy()
        u["l1_code"] = u["industry_code"].map(frozen_code2l1)
        unmapped = int(u["l1_code"].isna().sum())
        stats["update_rows_unmapped_code"] = unmapped
        u = u[u["l1_code"].notna() & u["l1_code"].isin(l1_set)][["symbol", "start_date", "industry_code", "l1_code"]]
        stats["update_rows_used"] = int(len(u))
        parts.append(u)
    m = pd.concat(parts, ignore_index=True)
    m["start_date"] = pd.to_datetime(m["start_date"]).astype("datetime64[ns]")
    m = m[m["start_date"] >= clean_start].drop_duplicates(["symbol", "start_date"], keep="last").sort_values(["start_date", "symbol"]).reset_index(drop=True)
    stats["combined_clean_rows"] = int(len(m))
    stats["combined_symbols"] = int(m["symbol"].nunique())
    return m[["symbol", "start_date", "l1_code"]], stats


def _rsi_wilder_series(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def compute_breadth_table(
    bars: pd.DataFrame,
    week_last_dates: np.ndarray,
    membership: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (industry-week breadth table, mapped weekly stock frame)."""
    p_rsi = int(cfg["rsi_w_period"])
    thr = float(cfg["rsi_w_threshold"])
    membership = membership.copy()
    membership["start_date"] = pd.to_datetime(membership["start_date"]).astype("datetime64[ns]")
    b = bars[["code", "date", "adj_close"]].copy()
    b["code"] = b["code"].astype(str).str.zfill(6)
    b["date"] = _ns(b["date"])
    b = b[b["adj_close"].notna() & (b["adj_close"] > 0)].sort_values(["code", "date"]).reset_index(drop=True)

    iso = b["date"].dt.isocalendar()
    b["_iy"] = iso.year.to_numpy()
    b["_iw"] = iso.week.to_numpy()
    is_last = (
        (b["code"].shift(-1) != b["code"])
        | (b["_iy"].shift(-1) != b["_iy"])
        | (b["_iw"].shift(-1) != b["_iw"])
    ).to_numpy()
    wp = b.loc[is_last, ["code", "date", "adj_close"]].copy()
    wp["weekly_rsi"] = wp.groupby("code", sort=False, observed=True)["adj_close"].transform(lambda s: _rsi_wilder_series(s, p_rsi))
    wl_set = set(pd.to_datetime(week_last_dates).astype("datetime64[ns]"))
    wp = wp[wp["date"].isin(wl_set) & wp["weekly_rsi"].notna()].copy()
    wp = wp.sort_values("date").reset_index(drop=True)
    iso_w = wp["date"].dt.isocalendar()
    wp["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(iso_w.year.to_numpy(), iso_w.week.to_numpy())]

    right = membership.rename(columns={"symbol": "code", "start_date": "date"}).sort_values("date")
    left = wp[["code", "date", "week_id", "weekly_rsi"]].sort_values("date")
    mapped = pd.merge_asof(left, right, on="date", by="code", direction="backward")
    mapped = mapped[mapped["l1_code"].notna()].copy()
    mapped["oversold"] = (mapped["weekly_rsi"] < thr).astype(int)

    g = mapped.groupby(["l1_code", "week_id"], as_index=False).agg(n_valid=("weekly_rsi", "count"), n_oversold=("oversold", "sum"))
    nmin = int(cfg["n_valid_min"])
    g["os_ratio"] = np.where(g["n_valid"] >= nmin, g["n_oversold"] / g["n_valid"].replace(0, np.nan), np.nan)
    min_ind = int(cfg["os_mkt_min_valid_industries"])
    wk_agg = g.dropna(subset=["os_ratio"]).groupby("week_id")["os_ratio"].agg(["mean", "count"])
    valid_mkt_weeks = set(wk_agg.index[wk_agg["count"] >= min_ind])
    os_mkt_map = wk_agg.loc[wk_agg["count"] >= min_ind, "mean"].to_dict()
    g["os_mkt"] = np.where(g["week_id"].isin(valid_mkt_weeks), g["week_id"].map(os_mkt_map), np.nan)
    g["os_rel"] = g["os_ratio"] - g["os_mkt"]
    return g, mapped


# ---------------------------------------------------------------------------
# Self-built PIT free-float market-cap weighted total-return-proxy index
# ---------------------------------------------------------------------------


def build_cap_weighted_indices(
    bars: pd.DataFrame,
    cal_dates: np.ndarray,
    membership: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build close_index and open_index (cap-weighted, T-1 weights, suspension r=0).

    `cal_dates` is the inner-join trading calendar of H00852 & H00300 used for indexing.
    """
    warm_start = pd.Timestamp(cfg["warm_start_ew_or_cap_index"])
    cal = _ns(cal_dates).sort_values().unique()
    cal = cal[cal >= warm_start]
    T_cal = len(cal)
    date_map = {d: i for i, d in enumerate(cal.values)}

    membership = membership.copy()
    membership["start_date"] = pd.to_datetime(membership["start_date"]).astype("datetime64[ns]")
    b = bars.copy()
    b["code"] = b["code"].astype(str).str.zfill(6)
    b["date"] = _ns(b["date"])
    b = b[[is_valid_universe_code(c, cfg) for c in b["code"]]].copy()
    b = b[b["date"].isin(set(cal.values))].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    # compute bar-to-bar adjusted returns BEFORE slicing to warm_start
    full = bars[["code", "date", "open", "close", "adj_open", "adj_close", "float_shares"]].copy()
    full["code"] = full["code"].astype(str).str.zfill(6)
    full["date"] = _ns(full["date"])
    full = full.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    prev_adj = full.groupby("code", sort=False)["adj_close"].shift(1)
    full["r_close_bar"] = np.where(prev_adj > 0, full["adj_close"] / prev_adj - 1.0, np.nan)
    full["r_open_bar"] = np.where(prev_adj > 0, full["adj_open"] / prev_adj - 1.0, np.nan)
    full["mcap"] = full["float_shares"] * full["close"]
    # attach PIT industry on bar date (exact merge_asof backward)
    full_s = full.sort_values("date")
    mem_s = membership.rename(columns={"symbol": "code", "start_date": "date"}).sort_values("date")
    m_ap = pd.merge_asof(full_s, mem_s, on="date", by="code", direction="backward").sort_values(["code", "date"]).reset_index(drop=True)

    sub = m_ap[m_ap["date"] >= warm_start].copy()
    l1_list = cfg["industries_l1_31"]
    l1_to_int = {c: i for i, c in enumerate(l1_list)}
    sub["l1_int"] = sub["l1_code"].map(l1_to_int).fillna(-1).astype(int)

    codes_all = sorted(sub["code"].unique())
    code_to_j = {c: j for j, c in enumerate(codes_all)}
    J = len(codes_all)
    # only industries with clean membership are needed for PIT membership; unmapped (-1) excluded from indices
    row_i = np.array([date_map[d] for d in sub["date"].values], dtype=int)
    col_j = sub["code"].map(code_to_j).to_numpy(dtype=int)

    M = np.full((T_cal, J), np.nan, dtype=float)
    RC = np.zeros((T_cal, J), dtype=float)
    RO = np.zeros((T_cal, J), dtype=float)
    L1 = np.full((T_cal, J), -1, dtype=np.int8)
    has_bar = np.zeros((T_cal, J), dtype=bool)

    M[row_i, col_j] = sub["mcap"].to_numpy(dtype=float)
    rc_v = sub["r_close_bar"].to_numpy(dtype=float)
    ro_v = sub["r_open_bar"].to_numpy(dtype=float)
    RC[row_i, col_j] = np.where(np.isfinite(rc_v), rc_v, 0.0)
    RO[row_i, col_j] = np.where(np.isfinite(ro_v), ro_v, 0.0)
    L1[row_i, col_j] = sub["l1_int"].to_numpy(dtype=np.int8)
    has_bar[row_i, col_j] = True

    # forward-fill market cap across suspension days (delisted stocks keep last mcap only until their membership or listing ends?
    # Delisted stocks with no more bars after delisting must NOT stay in portfolio forever with zero return:
    # treat a stock as active on day t only if it has listed by t AND has not gone stale for > 30 calendar days after its last bar.)
    # build last observed bar index per stock on each calendar day
    last_obs_idx = np.full((T_cal, J), -1, dtype=int)
    last_seen = np.full(J, -1, dtype=int)
    for t in range(T_cal):
        cols_today = np.flatnonzero(has_bar[t])
        last_seen[cols_today] = t
        last_obs_idx[t] = last_seen
    # active = last_seen >= 0 and (t - last_seen) <= 30 trading days (suspend beyond ~6 weeks excluded as non-tradable/delisted proxy)
    # better and strictly PIT: active if last_bar within <= 20 trading days OR bar today; delisted stocks stop appearing in industry index after delisting date.
    # For delisted stocks, out_date is unknown here; using staleness > 20 trading days is conservative & deterministic.
    active = (last_obs_idx >= 0) & ((np.arange(T_cal)[:, None] - last_obs_idx) <= 20)

    M_df = pd.DataFrame(M).ffill().to_numpy(dtype=float)
    M_prev = np.vstack([np.full((1, J), np.nan), M_df[:-1]])
    L1_prev = np.vstack([np.full((1, J), -1, dtype=np.int8), L1[:-1]])
    active_prev = np.vstack([np.zeros((1, J), dtype=bool), active[:-1]])
    # membership validity on d-1: must have L1_prev >= 0 AND active_prev (listed & not stale >20 trading days)
    mem_mask_prev = (L1_prev >= 0) & active_prev

    out: dict[str, pd.DataFrame] = {}
    cov_weeks_rows = []
    min_n = int(cfg["cap_index_min_constituents"])
    for l1_code in l1_list:
        lid = l1_to_int[l1_code]
        in_ind = mem_mask_prev & (L1_prev == lid)
        w_raw = np.where(in_ind & np.isfinite(M_prev) & (M_prev > 0), M_prev, 0.0)
        w_sum = w_raw.sum(axis=1)
        n_c = ((w_raw > 0)).sum(axis=1)
        n_tot_members = in_ind.sum(axis=1)
        w_norm = np.divide(w_raw, w_sum[:, None], out=np.zeros_like(w_raw), where=w_sum[:, None] > 0)
        r_c = (w_norm * RC).sum(axis=1)
        r_o = (w_norm * RO).sum(axis=1)
        ok = (n_c >= min_n) & (w_sum > 0)
        r_c_clean = np.where(ok, r_c, 0.0)
        r_o_clean = np.where(ok, r_o, 0.0)
        close_idx = np.cumprod(1.0 + r_c_clean)
        # open_index is overnight bridge close_{d-1} * (1 + r_open_gap_d); before first valid day close_idx=1.0
        open_idx = np.empty(T_cal, dtype=float)
        open_idx[0] = close_idx[0]  # warm-up boundary
        open_idx[1:] = close_idx[:-1] * (1.0 + r_o_clean[1:])
        out[l1_code] = pd.DataFrame(
            {
                "date": cal,
                "close_index": close_idx,
                "open_index": open_idx,
                "ret_close": r_c_clean,
                "n_c": n_c,
                "n_members": n_tot_members,
                "valid_mcap_count_ok": ok,
                "stock_coverage_ratio": np.divide(n_c, np.maximum(n_tot_members, 1), out=np.ones(T_cal), where=n_tot_members > 0),
            }
        )
    stats = {
        "T_calendar_days": int(T_cal),
        "stocks_in_matrix": int(J),
        "note": "T-1 market-cap weights, T-1 PIT industry, suspension r=0 with weight kept, stale >20 trading days treated inactive.",
    }
    return out, stats


# ---------------------------------------------------------------------------
# Industry-week regression panel & hypotheses
# ---------------------------------------------------------------------------


def _weekly_rsi_on_index(s_dates: pd.Series, s_close: pd.Series, period: int) -> pd.Series:
    df = pd.DataFrame({"date": _ns(pd.Series(s_dates)).to_numpy(), "close": np.asarray(s_close, dtype=float)})
    iso = df["date"].dt.isocalendar()
    df["iy"] = iso.year
    df["iw"] = iso.week
    wdf = df.groupby(["iy", "iw"], as_index=False).tail(1).sort_values("date").reset_index(drop=True)
    wdf["rsi"] = _rsi_wilder_series(wdf["close"], period)
    return pd.Series(wdf["rsi"].to_numpy(), index=wdf["date"].values)


def build_regression_panel(
    indices: dict[str, pd.DataFrame],
    breadth: pd.DataFrame,
    broad300: pd.DataFrame,
    broad852: pd.DataFrame,
    cfg: dict[str, Any],
    h: int,
    signal_start: str,
    signal_end: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    b3 = broad300.copy()
    b3["date"] = _ns(b3["date"])
    b3 = b3.sort_values("date").drop_duplicates("date").set_index("date")["close"]
    b8 = broad852.copy()
    b8["date"] = _ns(b8["date"])
    b8 = b8.sort_values("date").drop_duplicates("date").set_index("date")["close"]
    cal_common = b3.index.intersection(b8.index).sort_values()
    h3c = b3.reindex(cal_common).to_numpy(dtype=float)
    h8c = b8.reindex(cal_common).to_numpy(dtype=float)
    ma200 = pd.Series(h3c).rolling(200, min_periods=200).mean().to_numpy()
    regime_arr = np.where(np.isnan(ma200), np.nan, np.where(h3c > ma200, 1.0, 0.0))

    iso_cal = cal_common.isocalendar()
    wk_id_cal = [f"{y}-W{w:02d}" for y, w in zip(iso_cal.year.to_numpy(), iso_cal.week.to_numpy())]
    # ISO week last trading day on cal_common
    tmp_cal = pd.DataFrame({"date": cal_common, "week_id": wk_id_cal})
    week_last_map = tmp_cal.groupby("week_id")["date"].max().to_dict()

    b852_s = pd.Series(h8c, index=cal_common)
    b300_s = pd.Series(h3c, index=cal_common)
    date_to_pos = {d: i for i, d in enumerate(cal_common)}

    all_weeks_sorted = sorted(set(wk_id_cal))
    wk_seq_map = {w: i for i, w in enumerate(all_weeks_sorted)}
    br_map = {(str(r["l1_code"]), str(r["week_id"])): r for _, r in breadth.iterrows()}
    rows = []
    skips = {"open_position_skips": 0, "rsi_unready_skips": 0}
    t_start, t_end = pd.Timestamp(signal_start), pd.Timestamp(signal_end)
    for l1, idf in indices.items():
        s = idf.set_index("date").reindex(cal_common)
        close_idx = s["close_index"].ffill().to_numpy(dtype=float)
        ret_daily = pd.Series(s["ret_close"].fillna(0.0).to_numpy(dtype=float), index=cal_common)
        vol120 = (ret_daily.rolling(120).std() * math.sqrt(float(cfg["ann_trading_days"]))).to_numpy()
        wrsi_s = _weekly_rsi_on_index(cal_common.to_series(), s["close_index"].ffill(), int(cfg["rsi_w_period"]))
        for d in cal_common:
            if d < t_start or d > t_end:
                continue
            pos = date_to_pos[d]
            # d must be the last trading day of its ISO week in cal_common
            wk_id = wk_id_cal[pos]
            if week_last_map.get(wk_id) != d:
                continue
            exit_pos = pos + 1 + h
            if exit_pos >= len(cal_common):
                skips["open_position_skips"] += 1
                continue
            rsi_v = wrsi_s.get(d, np.nan)
            if not np.isfinite(rsi_v) or pos < 60 or not np.isfinite(vol120[pos]):
                skips["rsi_unready_skips"] += 1
                continue
            br = br_map.get((l1, wk_id))
            os_ratio = float(br["os_ratio"]) if br is not None and pd.notna(br["os_ratio"]) else np.nan
            os_mkt = float(br["os_mkt"]) if br is not None and pd.notna(br["os_mkt"]) else np.nan
            os_rel = float(br["os_rel"]) if br is not None and pd.notna(br["os_rel"]) else np.nan
            ret_ind = float(close_idx[exit_pos] / close_idx[pos + 1] - 1.0)
            ret_8 = float(h8c[exit_pos] / h8c[pos + 1] - 1.0)
            ret_3 = float(h3c[exit_pos] / h3c[pos + 1] - 1.0)
            lag20_ind = float(close_idx[pos] / close_idx[pos - 20] - 1.0)
            lag20_b8 = float(h8c[pos] / h8c[pos - 20] - 1.0)
            lag60_ind = float(close_idx[pos] / close_idx[pos - 60] - 1.0)
            lag60_b8 = float(h8c[pos] / h8c[pos - 60] - 1.0)
            rows.append(
                {
                    "industry": l1,
                    "week_id": wk_id,
                    "week_idx": wk_seq_map[wk_id],
                    "date": d,
                    "year": int(d.year),
                    "h": h,
                    "Y_852": ret_ind - ret_8,
                    "Y_300": ret_ind - ret_3,
                    "ret_ind": ret_ind,
                    "D": 1.0 if rsi_v < 30.0 else 0.0,
                    "os_ratio": os_ratio,
                    "os_mkt": os_mkt,
                    "os_rel": os_rel,
                    "vol120": float(vol120[pos]),
                    "regime_bin": float(regime_arr[pos]),
                    "rel_lag20": lag20_ind - lag20_b8,
                    "rel_lag60": lag60_ind - lag60_b8,
                    "pos": pos,
                    "entry_pos": pos + 1,
                    "exit_pos_h_rule": pos + h,  # SPEC §5.2 G10 exit T+H close
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["week_idx", "industry"]).reset_index(drop=True)
    return df, skips


def _fit_and_summary(df: pd.DataFrame, x_cols: list[str], y_col: str, h: int, W: int) -> dict[str, Any]:
    if df is None or len(df) == 0 or y_col not in df.columns or "os_rel" not in df.columns:
        return {"n_obs": 0, "n_clusters_unique_weeks": 0, "r2": float("nan"), "coef": float("nan"), "se_hh": float("nan"), "p_hh": 1.0, "ci_hh": [float("nan"), float("nan")], "os_rel_sd": float("nan"), "coef_per_1sd": float("nan"), "se_hh_per_1sd": float("nan"), "ci_hh_per_1sd": [float("nan"), float("nan")], "mde80_per_1sd": float("nan"), "_sub": pd.DataFrame(columns=["week_id", "industry", "pos", "os_rel"])}
    sub = df.dropna(subset=[y_col] + x_cols).copy()
    if len(sub) < 20:
        return {"n_obs": int(len(sub)), "n_clusters_unique_weeks": int(sub["week_id"].nunique()), "r2": float("nan"), "coef": float("nan"), "se_hh": float("nan"), "p_hh": 1.0, "ci_hh": [float("nan"), float("nan")], "os_rel_sd": float("nan"), "coef_per_1sd": float("nan"), "se_hh_per_1sd": float("nan"), "ci_hh_per_1sd": [float("nan"), float("nan")], "mde80_per_1sd": float("nan"), "_sub": sub}
    # ensure industry and year dummies present even if subset
    fit = ols_overlap_hh(sub, x_cols, y_col, h_days=h, W=W)
    names = fit["names"]
    i = names.index("os_rel")
    b = float(fit["beta"][i])
    se = float(fit["se_hh"][i])
    p = _norm_sf_two_sided(b / se) if se > 0 else float("nan")
    sd_rel = float(sub["os_rel"].std()) if len(sub) else float("nan")
    return {
        "n_obs": int(len(sub)),
        "n_clusters_unique_weeks": int(sub["week_id"].nunique()),
        "r2": float(fit["r2"]),
        "coef": b,
        "se_hh": se,
        "p_hh": p,
        "ci_hh": [b - 1.96 * se, b + 1.96 * se],
        "os_rel_sd": sd_rel,
        "coef_per_1sd": b * sd_rel if np.isfinite(sd_rel) else float("nan"),
        "se_hh_per_1sd": se * sd_rel if np.isfinite(sd_rel) else float("nan"),
        "ci_hh_per_1sd": [(b - 1.96 * se) * sd_rel, (b + 1.96 * se) * sd_rel] if np.isfinite(sd_rel) else None,
        "mde80_per_1sd": 2.80 * se * sd_rel if np.isfinite(sd_rel) else float("nan"),
        "_sub": sub,
    }


def run_four_tests(panel45: pd.DataFrame, panel60: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    x_main = cfg["model_main_cols"]
    x_nomom = cfg["model_no_mom_cols"]
    r1 = _fit_and_summary(panel60, x_main, "Y_852", 60, int(math.ceil(60 / 5)))
    r2 = _fit_and_summary(panel45, x_main, "Y_852", 45, int(math.ceil(45 / 5)))
    r3 = _fit_and_summary(panel60, x_main, "Y_300", 60, int(math.ceil(60 / 5)))
    r4 = _fit_and_summary(panel60, x_nomom, "Y_852", 60, int(math.ceil(60 / 5)))
    items = [("T1_main_H60", r1), ("T2_confirm_H45", r2), ("T3_broad_H00300", r3), ("T4_no_mom", r4)]
    qs = _bh_fdr([x[1]["p_hh"] for x in items])
    out = {}
    for (name, r), q in zip(items, qs):
        r_out = {k: v for k, v in r.items() if k != "_sub"}
        r_out["bh_q"] = float(q)
        out[name] = r_out
    # public_model_sub is kept separately via function for G10 (complete-case of T1)
    t1_sub = r1["_sub"].copy()
    return {"tests": out, "t1_complete_panel": t1_sub}


# ---------------------------------------------------------------------------
# Decision tree (SPEC-prereg-osratio-rel-v1 §5 / §6)
# ---------------------------------------------------------------------------


def decide_statistical_verdict(
    tests: dict[str, Any],
    panel45: pd.DataFrame,
    indices: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    # G0 guards
    t1_n_obs = tests["T1_main_H60"]["n_obs"]
    if t1_n_obs == 0:
        return "Untestable (Data)", ["T1 complete observations = 0"]
    sub_n_ind = panel45.groupby("week_id")["industry"].nunique().median() if len(panel45) else 0
    if sub_n_ind < cfg["g0_guards"]["min_median_industries_in_panel"]:
        return "Untestable (Data)", [f"G0 failed: median industries in panel {sub_n_ind} < {cfg['g0_guards']['min_median_industries_in_panel']}"]
    # mcap coverage ratio weekly <0.60 share across industries (averaged across industries per week)
    cov_rows = []
    cal = indices[cfg["industries_l1_31"][0]]["date"]
    for l1, df in indices.items():
        s = df.set_index("date")["stock_coverage_ratio"]
        cov_rows.append(s.reindex(cal).to_numpy(dtype=float))
    cov_mat = np.array(cov_rows)  # (31, T_cal)
    mean_cov_per_day = np.nanmean(cov_mat, axis=0)
    # weekly mean coverage
    tmp = pd.DataFrame({"date": cal, "cov": mean_cov_per_day}).dropna()
    iso = tmp["date"].dt.isocalendar()
    tmp["wk"] = [f"{y}-W{w:02d}" for y, w in zip(iso.year, iso.week)]
    wk_cov = tmp.groupby("wk")["cov"].mean()
    wk_cov_eval = wk_cov.loc[[k for k in wk_cov.index if cfg["signal_start"][:4] <= k[:4] <= cfg["signal_end"][:4]]]
    low_cov_share = float((wk_cov_eval < cfg["g0_guards"]["min_mcap_weight_coverage_ratio"]).mean()) if len(wk_cov_eval) else 1.0
    if low_cov_share > cfg["g0_guards"]["max_week_share_below_coverage"]:
        return "Untestable (Data)", [f"G0 failed: week share with stock coverage < {cfg['g0_guards']['min_mcap_weight_coverage_ratio']} is {low_cov_share:.2%} > {cfg['g0_guards']['max_week_share_below_coverage']:.2%}"]

    # G-P guard
    n_cl = tests["T1_main_H60"]["n_clusters_unique_weeks"]
    if n_cl < cfg["power_guard"]["g_min_clusters_main_for_confirm"]:
        reasons.append(f"G-P failed: T1 weekly clusters {n_cl} < {cfg['power_guard']['g_min_clusters_main_for_confirm']}")
        return "Underpowered (Descriptive Only)", reasons

    t1, t2, t3, t4 = tests["T1_main_H60"], tests["T2_confirm_H45"], tests["T3_broad_H00300"], tests["T4_no_mom"]
    mse = float(cfg["mse_per_1sd_decimal_h60"])
    # 1. Refuted
    if t1["coef"] <= 0 and t2["coef"] <= 0:
        reasons.append("T1 and T2 point estimates both <= 0")
        return "Refuted / Not Supported", reasons
    if (t1["ci_hh_per_1sd"] and t1["ci_hh_per_1sd"][1] < mse) and (t2["ci_hh_per_1sd"] and t2["ci_hh_per_1sd"][1] < mse):
        reasons.append(f"Both T1 ({t1['ci_hh_per_1sd'][1]:.4%}) and T2 ({t2['ci_hh_per_1sd'][1]:.4%}) per-1SD CI upper < MSE ({mse:.2%})")
        return "Refuted / Not Supported", reasons
    if t1["coef"] > 0:
        atten = (t1["coef"] - t4["coef"]) / t1["coef"]
        if atten >= cfg["attribution_thresholds"]["mom_attenuation_refute_threshold"] and t1["bh_q"] >= cfg["inference"]["family_q_threshold"]:
            reasons.append(f"Momentum control attenuation {atten:.1%} >= 60% and T1 q >= 0.10 (supports OSR-H2b momentum proxy)")
            return "Refuted / Not Supported", reasons

    # Style-sensitive check
    if t3["coef"] < 0 and abs(t3["coef"]) > 0.5 * abs(t1["coef"]):
        reasons.append(f"T3 (H00300 benchmark) coef {t3['coef']:.4%} negative with |T3| > 0.5|T1|")
        return "Inconclusive - Style Sensitive", reasons

    # 2. Statistical Support
    cond_sup = [
        t1["bh_q"] < cfg["inference"]["family_q_threshold"] and t1["p_hh"] < cfg["inference"]["t1_raw_p_threshold"],
        t1["coef"] > 0 and t2["coef"] > 0,
        t1["coef_per_1sd"] >= mse,
        t4["coef"] > 0,
        t3["coef"] > 0,
    ]
    if all(cond_sup):
        return "Statistical Support", ["All T1/T2/T3/T4 sign and T1 multiplicity/effect thresholds passed"]
    if not cond_sup[0]:
        reasons.append(f"T1 significance gate failed: p={t1['p_hh']:.4f}, q={t1['bh_q']:.4f}")
    if not (t1["coef"] > 0 and t2["coef"] > 0):
        reasons.append("T1/T2 not both positive")

    # 3. Directionally Consistent
    if t1["coef"] > 0 and t2["coef"] > 0:
        reasons.append("T1 and T2 point estimates both positive but statistical gate not fully passed")
        return "Directionally Consistent", reasons

    return "Inconclusive", reasons


# ---------------------------------------------------------------------------
# G10 theoretical portfolio (SPEC §5.2 T+1 open -> T+H close; C=200k, P=10k, max 3 pos)
# ---------------------------------------------------------------------------


def simulate_g10_portfolio(
    t1_complete_panel: pd.DataFrame,
    indices: dict[str, pd.DataFrame],
    broad852: pd.DataFrame,
    cash_rate_daily: pd.Series,
    cfg: dict[str, Any],
    h: int,
    signal_end: str,
) -> dict[str, Any]:
    pc = cfg["portfolio_g10"]
    C = float(pc["initial_cash_C"])
    P = float(pc["per_position_P"])
    max_pos = int(pc["max_concurrent_positions"])
    top_k = int(pc["top_k_industries_per_week"])
    comm_rate = float(pc["fee_rate_commission"])
    min_comm = float(pc["min_commission"])
    slip = float(pc["slippage_per_side"])
    ann = float(cfg["ann_trading_days"])

    # common daily calendar from industry 0 index
    cal = indices[cfg["industries_l1_31"][0]]["date"].tolist()
    cal = pd.DatetimeIndex(cal)
    open_mat = {l1: indices[l1].set_index("date")["open_index"].reindex(cal).ffill().to_numpy(dtype=float) for l1 in cfg["industries_l1_31"]}
    close_mat = {l1: indices[l1].set_index("date")["close_index"].reindex(cal).ffill().to_numpy(dtype=float) for l1 in cfg["industries_l1_31"]}
    rate_daily = cash_rate_daily.reindex(cal).ffill().fillna(0.0).to_numpy(dtype=float)

    b8 = broad852.copy()
    b8["date"] = _ns(b8["date"])
    b8 = b8.sort_values("date").set_index("date")["close"].reindex(cal).ffill()

    # signals by entry position (T+1 open -> entry_idx = pos+1, exit_idx = pos + h per SPEC §5.2)
    t_end = pd.Timestamp(signal_end)
    df = t1_complete_panel.copy()
    df = df[df["date"] <= t_end]
    by_week = {wk: g.sort_values(["os_rel", "industry"], ascending=[False, True]).head(top_k) for wk, g in df.groupby("week_id")}
    signals = []
    for wk, g in by_week.items():
        for _, r in g.iterrows():
            pos = int(r["pos"])
            ei, xi = pos + 1, pos + h
            if xi >= len(cal):
                continue  # counted below via open position skip
            signals.append({"industry": r["industry"], "pos": pos, "week_id": wk, "entry_pos": ei, "exit_pos": xi, "os_rel": float(r["os_rel"])})
    # count tail signals from top-k candidates whose exit is beyond available calendar
    cand_rows_pos = []
    for wk, g in by_week.items():
        for _, r in g.iterrows():
            cand_rows_pos.append(int(r["pos"]))
    n_unclosable = int(sum(1 for p0 in cand_rows_pos if p0 + h >= len(cal)))

    by_entry: dict[int, list[dict]] = {}
    for s in signals:
        by_entry.setdefault(s["entry_pos"], []).append(s)
    for k in by_entry:
        by_entry[k].sort(key=lambda x: (-x["os_rel"], x["industry"]))

    cash = C
    positions: dict[str, dict[str, Any]] = {}
    last_sig_pos: dict[str, int] = {}
    trades = []
    navs, invs = [], []
    skip = {"MAX_POSITIONS": 0, "CASH_INSUFFICIENT": 0, "SUPPRESSED_IN_POSITION": 0, "HOLDING_WINDOW": 0, "LOT_TOO_EXPENSIVE": 0, "UNCLOSABLE_TAIL_DROPPED": n_unclosable}

    date_list = list(cal)
    for d in range(len(cal)):
        # entries at open
        for s in by_entry.get(d, []):
            ind = s["industry"]
            if ind in positions:
                skip["SUPPRESSED_IN_POSITION"] += 1
                continue
            if ind in last_sig_pos and s["pos"] - last_sig_pos[ind] < h + 1:
                skip["HOLDING_WINDOW"] += 1
                continue
            if len(positions) >= max_pos:
                skip["MAX_POSITIONS"] += 1
                continue
            buy_px = open_mat[ind][d] * (1.0 + slip)
            shares = int(math.floor(P / buy_px))
            if shares <= 0:
                skip["LOT_TOO_EXPENSIVE"] += 1
                continue
            amount = shares * buy_px
            fee = max(min_comm, comm_rate * amount)
            need = amount + fee
            if cash + 1e-9 < need:
                skip["CASH_INSUFFICIENT"] += 1
                continue
            cash -= need
            last_sig_pos[ind] = s["pos"]
            positions[ind] = {
                "shares": shares,
                "entry_amount": amount,
                "buy_fee": fee,
                "exit_pos": s["exit_pos"],
                "signal_date": str(date_list[s["pos"]].date()),
                "entry_date": str(date_list[d].date()),
                "entry_price": float(buy_px),
            }
        # exits at close
        for ind in list(positions.keys()):
            p = positions[ind]
            if d == p["exit_pos"]:
                sell_px = close_mat[ind][d] * (1.0 - slip)
                proceeds = p["shares"] * sell_px
                s_fee = max(min_comm, comm_rate * proceeds)
                cash += proceeds - s_fee
                pnl = proceeds - s_fee - p["entry_amount"] - p["buy_fee"]
                trades.append(
                    {
                        "industry": ind,
                        "signal_date": p["signal_date"],
                        "entry_date": p["entry_date"],
                        "exit_date": str(date_list[d].date()),
                        "shares": p["shares"],
                        "entry_price": p["entry_price"],
                        "exit_price": float(sell_px),
                        "buy_fee": p["buy_fee"],
                        "sell_fee": float(s_fee),
                        "pnl": float(pnl),
                    }
                )
                del positions[ind]
        # mark and interest
        invested = sum(p["shares"] * close_mat[ind][d] for ind, p in positions.items())
        interest = cash * float(rate_daily[d])
        cash += interest
        navs.append(cash + invested)
        invs.append(invested)

    navs_arr = np.asarray(navs, dtype=float)
    n_days = len(navs_arr) - 1
    daily_ret = np.diff(navs_arr) / navs_arr[:-1] if n_days > 0 else np.array([])
    cagr_nav = float((navs_arr[-1] / navs_arr[0]) ** (ann / max(n_days, 1)) - 1.0)
    r_d = rate_daily[1:] if len(rate_daily) > 1 else np.array([0.0])
    cagr_cash = float(np.prod(1.0 + r_d) ** (ann / len(r_d)) - 1.0)
    peak = np.maximum.accumulate(navs_arr)
    mdd = float((navs_arr / peak - 1.0).min())
    calmar = float(cagr_nav / abs(mdd)) if mdd < 0 else float("inf")
    u = float(np.mean(np.asarray(invs) / C))
    b852_arr = b8.to_numpy(dtype=float)
    b852_cagr = float((b852_arr[-1] / b852_arr[0]) ** (ann / max(n_days, 1)) - 1.0)
    bcm = float(u * b852_cagr + (1.0 - u) * cagr_cash)
    excess = cagr_nav - cagr_cash
    conds = {
        "cagr_nav>=5%": bool(cagr_nav >= 0.05),
        "cagr_excess>=3.5%": bool(excess >= 0.035),
        "calmar>=0.5": bool(calmar >= 0.5),
        "mdd_nav<=20%": bool(mdd >= -0.20),
        "cagr_excess_bcm>0": bool((cagr_nav - bcm) > 0),
        "beat_H00852_cagr": bool(cagr_nav > b852_cagr),
    }
    return {
        "h": h,
        "n_trades": len(trades),
        "skip_reasons": {k: int(v) for k, v in skip.items() if v},
        "final_nav": float(navs_arr[-1]),
        "cagr_nav": cagr_nav,
        "cagr_cash": cagr_cash,
        "cagr_excess": excess,
        "calmar": calmar,
        "mdd_nav": mdd,
        "u": u,
        "b_cash_matched_cagr": bcm,
        "cagr_excess_bcm": cagr_nav - bcm,
        "h00852_cagr": b852_cagr,
        "g10_conds": conds,
        "g10_pass": bool(all(conds.values())),
        "trades": trades,
    }


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------


def run_evaluation(
    cfg_path: str | Path,
    frozen_manifest_path: str | Path,
    bars_files: list[str | Path],
    benchmark_852_path: str | Path,
    benchmark_300_path: str | Path,
    cash_rate_path: str | Path,
    out_dir: str | Path,
    updates_clf_path: str | Path | None = None,
    extended: bool = False,
    selftest: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    if selftest and "selftest" not in out.name.lower():
        raise ValueError("selftest output directory (final folder name) must contain 'selftest' to prevent overwriting formal reports")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    check_time_lock(cfg, extended=extended, now=now, selftest=selftest)
    manifest = verify_frozen_bundle(Path(frozen_manifest_path), selftest=selftest)
    out.mkdir(parents=True, exist_ok=True)

    # Benchmark date coverage check (not bypassed in selftest on real data — selftest uses synthetic benchmark)
    b852 = pd.read_parquet(benchmark_852_path)
    b300 = pd.read_parquet(benchmark_300_path)
    for df in (b852, b300):
        df["date"] = _ns(df["date"])
    sig_start = cfg["signal_start"]
    sig_end = cfg["extension"]["extended_signal_end"] if extended else cfg["signal_end"]
    min_req_date = pd.Timestamp("2032-03-25" if extended else cfg["min_benchmark_date_required"])
    if not selftest and max(b852["date"].max(), b300["date"].max()) < min_req_date:
        raise RuntimeError(f"Benchmark data max date {max(b852['date'].max(), b300['date'].max()).date()} < required {min_req_date.date()}")

    # Load bars and deduplicate with overlap audit
    frames = []
    for f in bars_files:
        d = pd.read_parquet(f)
        frames.append(d)
    raw_all = pd.concat(frames, ignore_index=True)
    raw_all["code"] = raw_all["code"].astype(str).str.zfill(6)
    raw_all["date"] = _ns(raw_all["date"])
    # overlap price audit before dedup
    dup_mask = raw_all.duplicated(subset=["code", "date"], keep=False)
    overlap_diff_rate = 0.0
    if dup_mask.any() and "close" in raw_all.columns:
        dsub = raw_all[dup_mask]
        diffs = dsub.groupby(["code", "date"])["close"].nunique()
        overlap_diff_rate = float((diffs > 1).mean())
    bars = raw_all.drop_duplicates(subset=["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)

    # frozen membership & hash verify
    bundle_dir = Path(frozen_manifest_path).parent / "frozen_bundle_v1"
    if not (bundle_dir / "clean_pit_membership_pre2027.parquet").exists():
        bundle_dir = ROOT / manifest.get("bundle_dir", "reports/osratio_prereg/frozen_bundle_v1")
    frozen_clf = pd.read_parquet(bundle_dir / "clean_pit_membership_pre2027.parquet")
    frozen_code2l1 = json.loads((bundle_dir / "code2l1_frozen.json").read_text(encoding="utf-8"))
    updates_clf = pd.read_parquet(updates_clf_path) if updates_clf_path else None
    membership, mem_stats = prepare_membership(frozen_clf, frozen_code2l1, updates_clf, cfg)

    # trading calendar: common dates of benchmarks within data span; week_last from benchmark calendar
    cal_common_all = _ns(b852.set_index("date").index.intersection(b300.set_index("date").index).sort_values())
    cal_np = cal_common_all.to_numpy(dtype="datetime64[ns]")
    iso_c = pd.DatetimeIndex(cal_np).isocalendar()
    cal_tmp = pd.DataFrame({"date": cal_np, "wk": [f"{y}-W{w:02d}" for y, w in zip(iso_c.year, iso_c.week)]})
    week_last_dates = cal_tmp.groupby("wk")["date"].max().sort_values().to_numpy(dtype="datetime64[ns]")

    breadth, _ = compute_breadth_table(bars, week_last_dates, membership, cfg)
    # filter bars used for indices up to latest benchmark date (inclusive)
    max_bdate = min(b852["date"].max(), b300["date"].max())
    cal_for_idx = cal_common_all[cal_common_all <= max_bdate].to_numpy(dtype="datetime64[ns]")
    indices, idx_stats = build_cap_weighted_indices(bars, cal_for_idx, membership, cfg)

    panel60, sk60 = build_regression_panel(indices, breadth, b300, b852, cfg, 60, sig_start, sig_end)
    panel45, sk45 = build_regression_panel(indices, breadth, b300, b852, cfg, 45, sig_start, sig_end)
    t_res = run_four_tests(panel45, panel60, cfg)
    tests = t_res["tests"]
    stat_verdict, reasons = decide_statistical_verdict(tests, t_res["t1_complete_panel"], indices, cfg)
    eligible_extension = (stat_verdict == "Directionally Consistent") and (not extended)

    # Cash rate PIT daily series
    cr = pd.read_parquet(cash_rate_path)
    cr["date"] = _ns(cr["date"])
    cr = cr.sort_values("date").set_index("date")
    rate_col = "rate_1w" if "rate_1w" in cr.columns else cr.columns[0]
    cash_daily = cr[rate_col].astype(float) / 242.0

    g10_main = simulate_g10_portfolio(t_res["t1_complete_panel"], indices, b852, cash_daily, cfg, 60, sig_end)
    g10_conf = simulate_g10_portfolio(t_res["t1_complete_panel"], indices, b852, cash_daily, cfg, 45, sig_end)

    if stat_verdict == "Statistical Support":
        final_verdict = "Supported (Historical OOS 2027–2029 only)" if g10_main["g10_pass"] else "Not Worth Executing"
        if extended and g10_main["g10_pass"]:
            final_verdict = "Supported (Historical OOS extended window only)"
    else:
        final_verdict = stat_verdict

    pd.concat([panel45.assign(h_role="confirm_H45"), panel60.assign(h_role="main_H60")], ignore_index=True).to_csv(out / "prereg_panel.csv", index=False)
    trades_all = pd.DataFrame(g10_main["trades"] + g10_conf["trades"])
    trades_all.to_csv(out / "prereg_g10_trades.csv", index=False)

    report = {
        "watermark": "SELFTEST_NOT_FOR_INFERENCE" if selftest else "FORMAL_PREREGISTRATION_EVALUATION",
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "script_version": SCRIPT_VERSION,
            "prereg_version": cfg["prereg_version"],
            "extended": extended,
            "signal_start": sig_start,
            "signal_end": sig_end,
            "bars_files": [str(p) for p in bars_files],
            "overlap_price_mismatch_cell_ratio_before_dedup": overlap_diff_rate,
            "membership_stats": mem_stats,
            "index_stats": idx_stats,
            "panel_skips": {"H60": sk60, "H45": sk45},
            "frozen_manifest_sha256": sha256_file(frozen_manifest_path),
            "selftest": selftest,
        },
        "hypothesis_tests": tests,
        "statistical_verdict": stat_verdict,
        "statistical_reasons": reasons,
        "eligible_for_one_time_extension": eligible_extension,
        "g10_portfolio": {"H60_primary": g10_main, "H45_report_only": g10_conf},
        "final_verdict": final_verdict,
    }
    if not selftest:
        # strip non-serializable structures (tests are all floats/lists already)
        pass
    (out / "osratio_prereg_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# OSR-REL 预注册一次性离线评估报告（{report['watermark']}）",
        "",
        f"- 预注册编号：`{cfg['prereg_version']}`；脚本版本：`{SCRIPT_VERSION}`；信号窗口：`{sig_start}` ~ `{sig_end}`；延期复评：{extended}",
        f"- **最终裁决：`{final_verdict}`**（统计层裁决：`{stat_verdict}`）",
        f"- 是否允许一次性延期复评（仅限主窗口非延期评估）：`{eligible_extension}`",
        f"- 统计理由：{'；'.join(reasons) if reasons else '无（通过）'}",
        "",
        "## 1. 四个预注册检验（HH 重叠自相关推断，BH-FDR m=4）",
        "",
        "| 检验 | H | 每+1SD 效应 | 每+1SD HH SE | HH p | BH q | 95% HH CI（每 SD） | MDE80/SD | n_obs | 周簇数 |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for k in ("T1_main_H60", "T2_confirm_H45", "T3_broad_H00300", "T4_no_mom"):
        t = tests[k]
        ci = t["ci_hh_per_1sd"]
        lines.append(
            f"| {k} | {'60' if 'H60' in k else '45'} | {t['coef_per_1sd']*100:+.2f}% | {t['se_hh_per_1sd']*100:.2f}% | "
            f"{t['p_hh']:.4f} | {t['bh_q']:.3f} | [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%] | {t['mde80_per_1sd']*100:.2f}% | {t['n_obs']} | {t['n_clusters_unique_weeks']} |"
        )
    lines += ["", "## 2. G10 组合层（理论组合，C=20万、P=1万、最多3仓，T+1 open → T+H close）", ""]
    for lbl, g in (("H60 主口径", g10_main), ("H45 并列报告", g10_conf)):
        lines.append(
            f"- **{lbl}**：成交 {g['n_trades']} 笔，CAGR_NAV={g['cagr_nav']*100:.2f}%，CAGR_excess={g['cagr_excess']*100:.2f}%，"
            f"Calmar={g['calmar']:.2f}，MDD={g['mdd_nav']*100:.1f}%，u={g['u']*100:.1f}%，B_cash_matched={g['b_cash_matched_cagr']*100:.2f}%，"
            f"H00852 持有 CAGR={g['h00852_cagr']*100:.2f}%；G10={'PASS' if g['g10_pass'] else 'FAIL'}；跳过={g['skip_reasons']}；G10 各项={g['g10_conds']}。"
        )
    lines += [
        "",
        "## 3. 数据与样本完整性记录",
        "",
        f"- 重叠价格审计（合并去重前同 `(code,date)` 收盘价不一致比例）：{overlap_diff_rate:.4%}（`keep='last'` 以到期输入文件顺序后者为准）。",
        f"- 分类归属统计：`{mem_stats}`。",
        f"- 面板尾部未闭合跳过：`{report['meta']['panel_skips']}`。",
        "",
    ]
    if selftest:
        lines.append("> **注意**：本报告由 `--selftest` 生成，水印为 `SELFTEST_NOT_FOR_INFERENCE`，仅验证脚本流程，不构成预注册检验结论。")
    (out / "osratio_prereg_eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Offline one-shot evaluation for SPEC-prereg-osratio-rel-v1")
    p.add_argument("--config", default="reports/osratio_prereg/prereg_config_v1.json")
    p.add_argument("--frozen-manifest", default="reports/osratio_prereg/frozen_manifest.json")
    p.add_argument("--bars", required=True, help="Comma-separated bar parquet files (history + forward/updated)")
    p.add_argument("--benchmark-852", default="data/index/H00852.parquet")
    p.add_argument("--benchmark-300", default="data/index/H00300.parquet")
    p.add_argument("--cash-rate", default="data/cash_rate_shibor_1w.parquet")
    p.add_argument("--updates-clf", default=None, help="Optional parquet from stock_industry_clf_hist_sw for post-2027 updates")
    p.add_argument("--out-dir", default="reports/osratio_prereg_eval_v1")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--selftest", action="store_true", help="Pipeline self-test mode (requires 'selftest' in out-dir path)")
    args = p.parse_args()
    bars_files = [x.strip() for x in args.bars.split(",") if x.strip()]
    run_evaluation(
        cfg_path=args.config,
        frozen_manifest_path=args.frozen_manifest,
        bars_files=bars_files,
        benchmark_852_path=args.benchmark_852,
        benchmark_300_path=args.benchmark_300,
        cash_rate_path=args.cash_rate,
        out_dir=args.out_dir,
        updates_clf_path=args.updates_clf,
        extended=args.extended,
        selftest=args.selftest,
    )


if __name__ == "__main__":
    main()
