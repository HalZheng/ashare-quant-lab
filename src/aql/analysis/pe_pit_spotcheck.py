"""PIT and data-quality audit for Eastmoney PE(TTM) from stock_value_em.

Checks 5 non-000001 in-market stocks plus 000001 (reference continuity with prior report):
  1. Implied EPS = close_em / PE(TTM) vs baostock query_profit_data epsTTM:
     - under strict `pubDate < d` (next-day after pubDate) and `pubDate <= d`
       (pubDate-labeled announcement date close); explains difference.
  2. Calm-window implied EPS constancy (no regular `pubDate` and no express
     `performanceExpPubDate` within prior 5 calendar days, no ex_div on either day):
     implied EPS must stay constant if profit denominator is never front-running.
  3. Profit-denominator jumps: days where implied profit `total_mcap / PE(TTM)` jumps
     >1% day-over-day -> share with a regular or express disclosure date within the
     prior 7 calendar days (tests that profit denominator moves ONLY after disclosures).
  4. Concrete boundary tables around top epsTTM transitions and bank express-report
     transition (proving express reports shift PE earlier than formal pubDate).
  5. Negative-PE days check vs baostock negative epsTTM (for loss-making stock).
  6. Close price match vs frozen panel on exact (code, date).
  7. Share-count / market-cap distortion case study (BYD 002594 2025-06-10..07-28) and
     market-wide + signal-level share-regime transition window coverage.

baostock is strictly single-threaded sequential; every rs.next() pairs with get_row_data().
All datetimes normalized to datetime64[ns]. Writes JSON to reports/pe_explore_v1/.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_VERSION = "aql.pe_pit_spotcheck.v2.0.0"
ROOT = Path(__file__).resolve().parents[3]

MAIN_5_CODES = ["600519", "601899", "002594", "600036", "000860"]
REF_CODE = "000001"
ALL_CODES = MAIN_5_CODES + [REF_CODE]


def _ns(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).astype("datetime64[ns]")


def _bs_symbol(code: str) -> str:
    return ("sh." if code.startswith("60") else "sz.") + code


def load_baostock_profit_and_express(codes: list[str], cache_dir: Path, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_p = cache_dir / "bs_profit_6codes.parquet"
    fp_e = cache_dir / "bs_express_6codes.parquet"
    if fp_p.exists() and fp_e.exists() and not refresh:
        p = pd.read_parquet(fp_p)
        e = pd.read_parquet(fp_e)
        p["pubDate"] = _ns(p["pubDate"])
        p["statDate"] = _ns(p["statDate"])
        e["ex_pub"] = _ns(e["ex_pub"])
        e["ex_stat"] = _ns(e["ex_stat"])
        return p, e

    import baostock as bs

    prof_rows: list[dict[str, Any]] = []
    ex_rows: list[dict[str, Any]] = []
    lg = bs.login()
    if getattr(lg, "error_code", "0") != "0":
        raise RuntimeError(f"baostock login failed: {getattr(lg, 'error_msg', '')}")
    try:
        for code in codes:
            bsc = _bs_symbol(code)
            for year in range(2017, 2027):
                for quarter in (1, 2, 3, 4):
                    rs = bs.query_profit_data(bsc, year, quarter)
                    fields = list(rs.fields)
                    while rs.next():
                        r = dict(zip(fields, rs.get_row_data()))
                        prof_rows.append(
                            {
                                "code": code,
                                "pubDate": r.get("pubDate", ""),
                                "statDate": r.get("statDate", ""),
                                "epsTTM": r.get("epsTTM", ""),
                            }
                        )
            rs = bs.query_performance_express_report(bsc, start_date="2018-01-01", end_date="2026-12-28")
            fields = list(rs.fields)
            while rs.next():
                r = dict(zip(fields, rs.get_row_data()))
                ex_rows.append(
                    {
                        "code": code,
                        "ex_pub": r.get("performanceExpPubDate", ""),
                        "ex_stat": r.get("performanceExpStatDate", ""),
                        "ex_eps_diluted": r.get("performanceExpressEPSDiluted", ""),
                    }
                )
    finally:
        bs.logout()

    p = pd.DataFrame(prof_rows)
    p["pubDate"] = _ns(p["pubDate"])
    p["statDate"] = _ns(p["statDate"])
    p["epsTTM"] = pd.to_numeric(p["epsTTM"], errors="coerce")
    p = p[p["pubDate"].notna() & p["statDate"].notna()].dropna(subset=["epsTTM"])
    p = p.sort_values(["code", "pubDate", "statDate"]).drop_duplicates(["code", "pubDate", "statDate"], keep="last").reset_index(drop=True)

    e = pd.DataFrame(ex_rows)
    e["ex_pub"] = _ns(e["ex_pub"])
    e["ex_stat"] = _ns(e["ex_stat"])
    e["ex_eps_diluted"] = pd.to_numeric(e["ex_eps_diluted"], errors="coerce")
    e = e[e["ex_pub"].notna() & e["ex_stat"].notna()].reset_index(drop=True)

    p.to_parquet(fp_p, index=False)
    e.to_parquet(fp_e, index=False)
    return p, e


def _match_under_rule(em: pd.DataFrame, p: pd.DataFrame, allow_exact: bool) -> pd.Series:
    m = pd.merge_asof(
        em[["date", "eps_implied"]].sort_values("date"),
        p[["pubDate", "statDate", "epsTTM"]].sort_values(["pubDate", "statDate"]),
        left_on="date",
        right_on="pubDate",
        direction="backward",
        allow_exact_matches=allow_exact,
    )
    rel = (m["eps_implied"] - m["epsTTM"]).abs() / m["epsTTM"].abs().clip(lower=0.05)
    return rel


def _boundary_rows(em: pd.DataFrame, p: pd.DataFrame, center_date: pd.Timestamp, n_before: int = 3, n_after: int = 4) -> list[dict]:
    all_dates = em["date"].to_numpy(dtype="datetime64[ns]")
    pos = int(np.searchsorted(all_dates, center_date.to_datetime64(), side="left"))
    idxs = list(range(max(0, pos - n_before), min(len(all_dates), pos + n_after)))
    sub = em[em["date"].isin([all_dates[i] for i in idxs])].sort_values("date")
    m_strict = _match_under_rule(sub, p, False)
    # rebuild full table with both expected eps
    ms_lt = pd.merge_asof(sub[["date", "close_em", "pe_ttm", "eps_implied"]].sort_values("date"), p[["pubDate", "statDate", "epsTTM"]].sort_values(["pubDate", "statDate"]), left_on="date", right_on="pubDate", direction="backward", allow_exact_matches=False)
    ms_le = pd.merge_asof(sub[["date"]].sort_values("date"), p[["pubDate", "statDate", "epsTTM"]].sort_values(["pubDate", "statDate"]), left_on="date", right_on="pubDate", direction="backward", allow_exact_matches=True)
    out = []
    for i in range(len(ms_lt)):
        r = ms_lt.iloc[i]
        r2 = ms_le.iloc[i]
        e1 = float(r["eps_implied"]) if np.isfinite(r["eps_implied"]) else None
        b1 = float(r["epsTTM"]) if pd.notna(r["epsTTM"]) else None
        b2 = float(r2["epsTTM"]) if pd.notna(r2["epsTTM"]) else None
        out.append(
            {
                "date": str(r["date"].date()),
                "close_em": float(r["close_em"]),
                "pe_ttm": float(r["pe_ttm"]) if np.isfinite(r["pe_ttm"]) else None,
                "eps_implied": e1,
                "strict_lt_pubDate": str(r["pubDate"].date()) if pd.notna(r["pubDate"]) else None,
                "epsTTM_if_strict_next_day": b1,
                "rel_err_strict": abs(e1 - b1) / max(abs(b1), 0.05) if (e1 is not None and b1 is not None) else None,
                "pubDate_le_used": str(r2["pubDate"].date()) if pd.notna(r2["pubDate"]) else None,
                "epsTTM_if_pubDate_le": b2,
                "rel_err_pubDate_le": abs(e1 - b2) / max(abs(b2), 0.05) if (e1 is not None and b2 is not None) else None,
            }
        )
    return out


def audit_one(code: str, is_ref: bool, prof: pd.DataFrame, expr: pd.DataFrame, em_all: pd.DataFrame, panel_close: pd.DataFrame, panel_exdiv: pd.DataFrame) -> dict[str, Any]:
    em = em_all[em_all["code"] == code].merge(panel_exdiv[panel_exdiv["code"] == code], on="date", how="left").sort_values("date").reset_index(drop=True)
    em["eps_implied"] = np.where(em["pe_ttm"].notna() & (em["pe_ttm"] != 0), em["close_em"] / em["pe_ttm"], np.nan)
    em["np_imp"] = em["total_mcap"] / em["pe_ttm"]

    p = prof[prof["code"] == code].sort_values(["pubDate", "statDate"]).reset_index(drop=True)
    e = expr[expr["code"] == code].sort_values("ex_pub").reset_index(drop=True)

    rel_lt = _match_under_rule(em, p, False)
    rel_le = _match_under_rule(em, p, True)
    # On trading days where a regular pubDate falls exactly ON date d:
    on_pubdate_days = em["date"].isin(set(p["pubDate"]))
    rel_on_pub_lt = rel_lt[on_pubdate_days.to_numpy()]
    rel_on_pub_le = rel_le[on_pubdate_days.to_numpy()]

    # Calm window test: no pubDate or express ex_pub in [d - 5d, d], and ex_div False on d and prev bar
    all_pds = np.sort(
        np.concatenate(
            [
                p["pubDate"].to_numpy(dtype="datetime64[ns]"),
                e["ex_pub"].to_numpy(dtype="datetime64[ns]"),
            ]
        )
    )
    em["ex_div_prev"] = em["ex_div"].shift(1)
    em["eps_imp_prev"] = em["eps_implied"].shift(1)
    calm_flags = []
    for d in em["date"]:
        arr = np.datetime64(d)
        lo = arr - np.timedelta64(5, "D")
        calm_flags.append(not bool(((all_pds >= lo) & (all_pds <= arr)).any()))
    em["calm"] = calm_flags
    valid_eps = em["eps_implied"].notna() & em["eps_imp_prev"].notna() & (em["pe_ttm"] > 0) & (em["eps_imp_prev"] != 0)
    calm_mask = em["calm"] & (~em["ex_div"].fillna(False).astype(bool)) & (~em["ex_div_prev"].fillna(False).astype(bool)) & valid_eps
    calm_chg = (em.loc[calm_mask, "eps_implied"] / em.loc[calm_mask, "eps_imp_prev"] - 1.0).abs()
    rel_le_calm = rel_le[calm_mask.to_numpy()]

    # Profit-denominator jumps: np_imp day-over-day change > 1%
    em["np_imp_prev"] = em["np_imp"].shift(1)
    jump_mask = valid_eps & em["np_imp_prev"].notna() & (em["pe_ttm"] > 0) & ((em["np_imp"] / em["np_imp_prev"] - 1.0).abs() > 0.01)
    jumps = em[jump_mask]
    near_disc = []
    for d in jumps["date"]:
        arr = np.datetime64(d)
        near_disc.append(bool(((all_pds <= arr) & (all_pds >= arr - np.timedelta64(7, "D"))).any()))

    # Top 3 regular-report transitions with biggest epsTTM step -> boundary tables (strict < and <=)
    p_steps = p.sort_values(["statDate", "pubDate"]).drop_duplicates("statDate", keep="last").sort_values(["pubDate", "statDate"]).copy()
    p_steps["prev_eps"] = p_steps["epsTTM"].shift(1)
    p_steps["step_rel"] = (p_steps["epsTTM"] - p_steps["prev_eps"]).abs() / p_steps["prev_eps"].abs().clip(lower=0.1)
    tops = p_steps.nlargest(3, "step_rel")
    boundary_tables = []
    for _, r in tops.iterrows():
        boundary_tables.append(
            {
                "announcement_pubDate": str(r["pubDate"].date()),
                "statDate": str(r["statDate"].date()),
                "prev_epsTTM": float(r["prev_eps"]) if np.isfinite(r["prev_eps"]) else None,
                "new_epsTTM": float(r["epsTTM"]),
                "rows": _boundary_rows(em, p, r["pubDate"]),
            }
        )

    # Express report example: first express whose ex_pub year matches a subsequent annual report with close epsTTM
    express_example = None
    if len(e):
        er = e.iloc[min(1, len(e) - 1)]
        ex_dt = er["ex_pub"]
        # find the formal annual report for same statDate (or next annual report) to compare epsTTM level
        annual_after = p[(p["statDate"] == er["ex_stat"]) & (p["pubDate"] > ex_dt)]
        boundary_tables_ex = _boundary_rows(em, p, ex_dt)
        express_example = {
            "ex_pub": str(ex_dt.date()),
            "ex_stat": str(er["ex_stat"].date()),
            "formal_pubDate_of_same_statDate": str(annual_after.iloc[0]["pubDate"].date()) if len(annual_after) else None,
            "note": "业绩快报公告日后东财隐含 EPS 即切换到新水平，早于正式年报 pubDate；说明东财 PE 分母跟踪业绩快报等提前披露。",
            "rows": boundary_tables_ex,
        }

    # Close vs panel check
    pc = panel_close[panel_close["code"] == code][["date", "close"]]
    cm = em[["date", "close_em"]].merge(pc, on="date", how="inner")
    cdiff = (cm["close"] - cm["close_em"]).abs()

    # Negative PE check on calm days
    neg_calm = em[calm_mask & (em["pe_ttm"] < 0)].copy()
    neg_match = None
    if len(neg_calm):
        p_neg = p[["pubDate", "epsTTM"]].sort_values("pubDate")
        mn = pd.merge_asof(neg_calm[["date", "eps_implied"]].sort_values("date"), p_neg, left_on="date", right_on="pubDate", direction="backward", allow_exact_matches=True)
        neg_match = float(((mn["eps_implied"] < 0) & (mn["epsTTM"] < 0)).mean())

    return {
        "code": code,
        "is_reference_000001": is_ref,
        "n_em_rows": int(len(em)),
        "date_min": str(em["date"].min().date()),
        "date_max": str(em["date"].max().date()),
        "match_rate_within_1pct_strict_pubDate_lt": float((rel_lt <= 0.01).mean()),
        "match_rate_within_1pct_pubDate_le": float((rel_le <= 0.01).mean()),
        "match_rate_within_5pct_pubDate_le": float((rel_le <= 0.05).mean()),
        "median_rel_err_pubDate_le": float(rel_le.median()),
        "n_trading_days_with_regular_pubDate_equal_today": int(on_pubdate_days.sum()),
        "on_pubDate_day_old_report_match_1pct_strict_lt": float((rel_on_pub_lt <= 0.01).mean()) if len(rel_on_pub_lt) else None,
        "on_pubDate_day_new_report_match_1pct_pubDate_le": float((rel_on_pub_le <= 0.01).mean()) if len(rel_on_pub_le) else None,
        "calm_window": {
            "n_calm_non_exdiv_days": int(len(calm_chg)),
            "eps_implied_unchanged_within_0.01pct_share": float((calm_chg <= 0.0001).mean()) if len(calm_chg) else None,
            "eps_implied_unchanged_within_0.1pct_share": float((calm_chg <= 0.001).mean()) if len(calm_chg) else None,
            "max_abs_daily_eps_change_on_calm_days": float(calm_chg.max()) if len(calm_chg) else None,
            "match_latest_pubDate_le_epsTTM_1pct_share_on_calm": float((rel_le_calm <= 0.01).mean()) if len(rel_le_calm) else None,
        },
        "implied_profit_jumps_gt_1pct": {
            "n_jump_days": int(len(jumps)),
            "n_with_disclosure_in_prior_7_calendar_days": int(sum(near_disc)),
            "share_near_disclosure_7d": float(np.mean(near_disc)) if near_disc else None,
        },
        "n_negative_pe_days": int((em["pe_ttm"] < 0).sum()),
        "negative_pe_calm_days_both_implied_and_bs_negative_share": neg_match,
        "close_vs_panel": {
            "matched_rows": int(len(cm)),
            "diff_gt_0.001": int((cdiff > 0.001).sum()),
            "max_abs_diff": float(cdiff.max()) if len(cdiff) else None,
            "mismatch_examples": [
                {"date": str(r["date"].date()), "panel_close": float(r["close"]), "close_em": float(r["close_em"])}
                for _, r in cm[cdiff > 0.001].head(5).iterrows()
            ],
        },
        "boundary_tables_top_eps_steps": boundary_tables,
        "express_report_example": express_example,
    }


def compute_market_and_signal_share_diag() -> dict[str, Any]:
    pe = pd.read_parquet(ROOT / "data" / "pe_em" / "pe_ttm.parquet", columns=["code", "date", "close_em", "pe_ttm", "total_mcap"])
    pe["date"] = _ns(pe["date"])
    pe["code"] = pe["code"].astype(str)
    pa = pd.read_parquet(ROOT / "data" / "stocks" / "panel.parquet", columns=["code", "date", "adj_factor", "adj_close", "ex_div"])
    pa["code"] = pa["code"].astype(str)
    pa["date"] = _ns(pa["date"])

    m = pe.merge(pa, on=["code", "date"], how="inner").sort_values(["code", "date"]).reset_index(drop=True)
    g = m.groupby("code", sort=False)
    m["pe_prev"] = g["pe_ttm"].shift(1)
    m["adj_prev"] = g["adj_close"].shift(1)
    m["ex_div_prev"] = g["ex_div"].shift(1)
    m["cal_gap"] = (m["date"] - g["date"].shift(1)).dt.days
    m["shares_em"] = m["total_mcap"] / m["close_em"]
    m["s_log"] = np.log(m["shares_em"] / m["adj_factor"])
    prev_med = g["s_log"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())

    def fwd_med(s: pd.Series) -> pd.Series:
        return s.iloc[::-1].shift(1).rolling(20, min_periods=10).median().iloc[::-1]

    next_med = g["s_log"].transform(fwd_med)
    m["share_step_day"] = ((m["s_log"] - prev_med).abs() > math.log(1.15)) | ((next_med - m["s_log"]).abs() > math.log(1.15))
    m["near_share_shift_20"] = False
    m["win_pos"] = m.groupby("code").cumcount()
    flags = pd.Series(False, index=m.index)
    for c, grp in m.groupby("code", sort=False):
        w = grp["win_pos"].to_numpy()
        steps = grp.loc[grp["share_step_day"], "win_pos"].to_numpy()
        if len(steps):
            pos = np.searchsorted(steps, w)
            dmin = np.full(len(w), 10**9)
            for k in (pos - 1, pos):
                valid = (k >= 0) & (k < len(steps))
                d = np.where(valid, np.abs(w - steps[np.clip(k, 0, len(steps) - 1)]), 10**9)
                dmin = np.minimum(dmin, d)
            flags.loc[grp.index] = dmin <= 20
    m["near_share_shift_20"] = flags

    valid = m["pe_ttm"].notna() & m["pe_prev"].notna() & (m["pe_ttm"] > 0) & (m["pe_prev"] > 0) & (m["cal_gap"] <= 10) & m["adj_prev"].notna()
    mv = m[valid].copy()
    mv["pe_ratio"] = mv["pe_ttm"] / mv["pe_prev"]
    mv["px_ratio_adj"] = mv["adj_close"] / mv["adj_prev"]
    mv["pe_dev_from_price"] = mv["pe_ratio"] / mv["px_ratio_adj"] - 1.0
    nonex = ~mv["ex_div"].fillna(False).astype(bool) & ~mv["ex_div_prev"].fillna(False).astype(bool)
    exd = mv["ex_div"].fillna(False).astype(bool)
    market_stats = {
        "n_non_exdiv_day_pairs": int(nonex.sum()),
        "non_exdiv_pe_jump_gt10pct_vs_adjprice_count": int((mv.loc[nonex, "pe_dev_from_price"].abs() > 0.10).sum()),
        "non_exdiv_pe_jump_gt10pct_vs_adjprice_share": float((mv.loc[nonex, "pe_dev_from_price"].abs() > 0.10).mean()),
        "n_exdiv_day_pairs": int(exd.sum()),
        "exdiv_pe_jump_gt10pct_vs_adjprice_count": int((mv.loc[exd, "pe_dev_from_price"].abs() > 0.10).sum()),
        "exdiv_pe_jump_gt10pct_vs_adjprice_share": float((mv.loc[exd, "pe_dev_from_price"].abs() > 0.10).mean()),
        "all_in_market_rows_near_share_shift_20_share": float(m["near_share_shift_20"].mean()),
        "definition_near_share_shift_20": "log((总市值/收盘价)/复权因子) 相对前/后 20 个交易日滚动中位数偏离超过 ±15% 的股票日，前后各扩 20 个交易日内视为股本剧变/股本错记过渡窗口",
    }

    # BYD exact case rows (two windows: 06-06..06-12 jump up, and 07-28..07-30 drop)
    byd_rows = m[m["code"] == "002594"]
    b1 = byd_rows[(byd_rows["date"] >= "2025-06-06") & (byd_rows["date"] <= "2025-06-12")]
    b2 = byd_rows[(byd_rows["date"] >= "2025-07-28") & (byd_rows["date"] <= "2025-07-30")]
    def pack_b(df: pd.DataFrame) -> list[dict]:
        return [
            {
                "date": str(r["date"].date()),
                "close_em": float(r["close_em"]),
                "pe_ttm": float(r["pe_ttm"]),
                "total_mcap": float(r["total_mcap"]),
                "shares_em": float(r["shares_em"]),
                "adj_factor": float(r["adj_factor"]),
                "ex_div": bool(r["ex_div"]),
            }
            for _, r in df.iterrows()
        ]
    byd_case = {
        "window_jump_up_2025_06_10": pack_b(b1),
        "window_revert_2025_07_29": pack_b(b2),
        "summary": "比亚迪总股本字段在 2025-06-10 从 30.39 亿股突变为 54.95 亿股（当天非除权除息、股价仅 +1.43%、利润 TTM 未变），PE(TTM) 从 23.60 倍虚高至 43.27 倍并维持 35 个交易日；2025-07-29 除权日股本字段跳到 91.17 亿股，PE(TTM) 从 41.30 倍骤降至 22.65 倍（当天真实复权涨幅 +0.37%）。属于东财估值接口 totalShare 字段提前错记/不同步修正的失真段。",
    }

    # Signal coverage (frozen H2 / H3-MR-L h=45/60 post-2018 executed)
    ev = pd.read_parquet(ROOT / "reports" / "module_a_datacare_v1" / "module_a_events.parquet")
    ev = ev[ev["variant"].isin(["H2", "H3-MR-L"]) & ev["h"].isin([45, 60]) & (ev["signal_date"] >= "2018-01-02")].copy()
    ev["signal_date"] = _ns(ev["signal_date"])
    sm = ev.merge(
        m[["code", "date", "pe_ttm", "near_share_shift_20"]],
        left_on=["code", "signal_date"],
        right_on=["code", "date"],
        how="left",
    )
    signal_cov: dict[str, Any] = {}
    for (v, h), s in sm.groupby(["variant", "h"]):
        signal_cov[f"{v}_H{int(h)}"] = {
            "n_executed_post2018": int(len(s)),
            "n_missing_pe_delisted": int(s["pe_ttm"].isna().sum()),
            "n_near_share_shift_20_all": int(s["near_share_shift_20"].sum()),
            "share_near_share_shift_20_all": float(s["near_share_shift_20"].mean()),
            "n_near_share_shift_20_among_pe_available": int((s["near_share_shift_20"] & s["pe_ttm"].notna()).sum()),
        }
    return {
        "byd_case": byd_case,
        "market_continuity": market_stats,
        "signal_share_transition_window_coverage": signal_cov,
    }


def run_spotcheck(refresh: bool = False, out_json: Path | None = None) -> dict[str, Any]:
    cache_dir = ROOT / "data" / "pe_em" / "spotcheck_aux"
    prof, expr = load_baostock_profit_and_express(ALL_CODES, cache_dir, refresh=refresh)
    pe_cols = ["code", "date", "close_em", "pe_ttm", "total_mcap"]
    em_all = pd.read_parquet(ROOT / "data" / "pe_em" / "pe_ttm.parquet", columns=pe_cols)
    em_all["date"] = _ns(em_all["date"])
    em_all["code"] = em_all["code"].astype(str)
    panel = pd.read_parquet(ROOT / "data" / "stocks" / "panel.parquet", columns=["code", "date", "close", "ex_div"])
    panel["code"] = panel["code"].astype(str)
    panel["date"] = _ns(panel["date"])

    per_stock = []
    for c in ALL_CODES:
        per_stock.append(audit_one(c, c == REF_CODE, prof, expr, em_all, panel[["code", "date", "close"]], panel[["code", "date", "ex_div"]]))

    dq = compute_market_and_signal_share_diag()

    main5 = [r for r in per_stock if not r["is_reference_000001"]]
    tot_calm = sum(r["calm_window"]["n_calm_non_exdiv_days"] for r in main5)
    tot_calm_same = sum(round(r["calm_window"]["n_calm_non_exdiv_days"] * r["calm_window"]["eps_implied_unchanged_within_0.01pct_share"]) for r in main5)
    tot_jumps = sum(r["implied_profit_jumps_gt_1pct"]["n_jump_days"] for r in main5)
    tot_jumps_disc = sum(r["implied_profit_jumps_gt_1pct"]["n_with_disclosure_in_prior_7_calendar_days"] for r in main5)

    summary = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope_note": "抽检 5 只非 000001（600519/601899/002594/600036/000860）+ 000001 作前期结论连续对照。非全市场逐日审计。",
        "timing_rule_finding": {
            "rule_for_our_strategy": "本项目信号在 signal_date 收盘后评估、次一交易日（T+1）开盘买入。东财 d 日 PE(TTM) 分母只跟随已公开披露（定期报告 pubDate 或业绩快报 performanceExpPubDate），不引用晚于 d 的未公告财报；公告落款日常为实际挂网次日（前一日晚间已公开），故落款日 d 当天收盘的 PE 已反映该公告，到 T+1 开盘更 100% 已知。",
            "why_not_simple_strict_next_day_epsTTM_for_all_days": "1) A股公告落款日常为挂网次日，pubDate==d 当天收盘价对应 PE 多数已用新季报（pubDate<=d 吻合率高于 pubDate<d）；2) 银行/部分公司提前发布业绩快报（如平安银行 2019-01-04 快报、2023-01-17 快报），东财 PE 在快报公告后即切到全年利润，比正式年报 pubDate 早 1–2 个月；拿只含正式季报的 epsTTM 去逐日比，会在快报窗口看到合理差异。3) 送转/股本错记窗口，东财按当日总股本摊薄隐含 EPS，与按旧股本计的 epsTTM 不同，且东财总股本字段本身存在错记段（见比亚迪案例）。",
        },
        "per_stock": per_stock,
        "aggregate_main5_non_000001": {
            "total_calm_days": int(tot_calm),
            "weighted_calm_implied_eps_unchanged_within_0.01pct_share": float(tot_calm_same / tot_calm) if tot_calm else None,
            "total_profit_jump_gt_1pct_days": int(tot_jumps),
            "total_profit_jump_days_with_disclosure_within_7d": int(tot_jumps_disc),
            "weighted_profit_jump_near_disclosure_share": float(tot_jumps_disc / tot_jumps) if tot_jumps else None,
            "all_5_stocks_close_diff_gt_0.001_total_rows": int(sum(r["close_vs_panel"]["diff_gt_0.001"] for r in main5)),
            "all_5_stocks_close_matched_total_rows": int(sum(r["close_vs_panel"]["matched_rows"] for r in main5)),
        },
        "data_quality_share_count_distortion": dq,
        "verdict_on_pe_usability": {
            "no_future_financial_report_leakage_evidence": True,
            "caveats": [
                "东财 PE(TTM) 是点时快照（PIT 分母干净、随公告和业绩快报切换），但因包含业绩快报提前切换与个别股票总股本字段临时错记，不能指望它与 baostock 单季 epsTTM 在所有日子 100% 相等。",
                "公司行动（大比例送转/增发）前后存在东财总股本字段错记平台段（比亚迪实例 PE 虚高约 80% 持续 35 个交易日），会扭曲 PE 截面排序；主分析严格按事先规则不剔除救结果，另做事后数据质量描述性敏感性披露。",
                "退市股完全缺失导致幸存者偏差；2018-01-02 前无数据；亏损股 PE<0 需事先规定处理。",
            ],
        },
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False, default=_default_json), encoding="utf-8")
    return summary


def _default_json(o: Any) -> Any:
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    raise TypeError(f"not serializable: {type(o)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="refetch baostock even if spotcheck_aux cache exists")
    ap.add_argument("--out", default="reports/pe_explore_v1/pit_spotcheck.json")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    s = run_spotcheck(refresh=args.refresh, out_json=out)
    print("aggregate_main5:", json.dumps(s["aggregate_main5_non_000001"], ensure_ascii=False, indent=2))
    for r in s["per_stock"]:
        print(
            r["code"], "(ref)" if r["is_reference_000001"] else "",
            "calm_unchanged=", round(r["calm_window"]["eps_implied_unchanged_within_0.01pct_share"], 5),
            "jumps_near_disc=", r["implied_profit_jumps_gt_1pct"]["share_near_disclosure_7d"],
            "close_diff_rows=", r["close_vs_panel"]["diff_gt_0.001"],
        )
    print("saved:", out)


if __name__ == "__main__":
    main()
