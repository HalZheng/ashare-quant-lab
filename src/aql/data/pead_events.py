"""Build PIT-consistent PEAD candidate event table from fetched Eastmoney tables.

Reads:
  * data/pead/yjyg_em.parquet (业绩预告, 归母净利润口径)
  * data/pead/yjbb_em.parquet (业绩报表, 累计归母净利润)
  * data/stocks/panel.parquet (行情/ST/涨跌停/交易日历)

Writes ONLY to data/pead/:
  * pead_events.parquet
  * pead_events_manifest.json

No backtest is performed here; forward returns are intentionally NOT computed so a
pre-registration can be written without peeking at outcomes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CODE_VERSION = "aql.pead_events.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
PEAD_DIR = ROOT / "data" / "pead"
PANEL_PATH = ROOT / "data" / "stocks" / "panel.parquet"
PANEL_SHA = "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db"
POS_TYPES = ("预增", "略增", "扭亏", "续盈")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    panel_sha = sha256_file(PANEL_PATH)
    if panel_sha != PANEL_SHA:
        raise RuntimeError("panel.parquet SHA mismatch; frozen panel must not change")

    yjyg = pd.read_parquet(PEAD_DIR / "yjyg_em.parquet")
    yjbb = pd.read_parquet(PEAD_DIR / "yjbb_em.parquet")
    panel = pd.read_parquet(
        PANEL_PATH,
        columns=[
            "date", "code", "is_main_board", "is_st", "tradestatus",
            "one_word_board", "limit_up_open", "float_mcap", "close",
        ],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    cal = pd.DatetimeIndex(sorted(panel_dates(PANEL_PATH)))
    cal_pos = {d: i for i, d in enumerate(cal)}

    # 1. Single-quarter net profit from cumulative yjbb (same code, consecutive quarters)
    q = yjbb[["code", "report_period", "net_profit"]].sort_values(["code", "report_period"]).copy()
    q["q_num"] = q["report_period"].dt.month.map({3: 1, 6: 2, 9: 3, 12: 4})
    q["yr"] = q["report_period"].dt.year
    q["cum"] = q["net_profit"]
    grp = q.groupby(["code", "yr"], sort=False)
    q["q_net_profit"] = q["cum"]
    q.loc[q["q_num"] > 1, "q_net_profit"] = (
        q["cum"] - grp["cum"].shift(1).where(q["q_num"] > 1)
    )
    # only keep rows where previous quarter exists in the same year
    q.loc[(q["q_num"] > 1) & grp["cum"].shift(1).isna(), "q_net_profit"] = np.nan
    q_single = q[["code", "report_period", "q_net_profit"]].rename(
        columns={"report_period": "signal_period"}
    )

    # 2. Event base: positive forecast types, conservative next-trading-day entry
    ev = yjyg[yjyg["forecast_type"].isin(POS_TYPES)].copy()
    ev["ann_i"] = ev["announce_date"].map(cal_pos)
    ev["buy_i"] = ev["ann_i"] + 1  # strictly after announcement date (PIT-safe)
    ev = ev[ev["ann_i"].notna() & (ev["buy_i"] < len(cal))].copy()
    ev["ann_i"] = ev["ann_i"].astype(int)
    ev["buy_i"] = ev["buy_i"].astype(int)
    ev["buy_date"] = cal[ev["buy_i"]]
    ev["sell40_date"] = [cal[i + 40] if i + 40 < len(cal) else pd.NaT for i in ev["buy_i"]]
    ev["sell60_date"] = [cal[i + 60] if i + 60 < len(cal) else pd.NaT for i in ev["buy_i"]]
    ev["window_ok_60"] = ev["sell60_date"].notna()

    # 3. Join execution-day filters from frozen panel
    buy = panel.loc[
        panel["date"].isin(ev["buy_date"].unique()),
        ["date", "code", "is_main_board", "is_st", "tradestatus", "one_word_board", "limit_up_open", "float_mcap", "close"],
    ].copy()
    buy["date"] = pd.to_datetime(buy["date"])
    ev = ev.merge(
        buy,
        left_on=["buy_date", "code"],
        right_on=["date", "code"],
        how="left",
        validate="many_to_one",
    )
    ev["has_bar"] = ev["is_main_board"].notna()
    ev["tradable"] = (
        ev["has_bar"]
        & (ev["is_main_board"] == True)
        & (ev["is_st"] == False)
        & (ev["tradestatus"] == 1)
        & (ev["one_word_board"] == False)
        & (ev["limit_up_open"] == False)
        & ev["window_ok_60"]
    )
    ev["reason"] = np.select(
        [
            ~ev["has_bar"],
            ev["has_bar"] & (ev["is_main_board"] != True),
            ev["has_bar"] & (ev["is_st"] == True),
            ev["has_bar"] & (ev["tradestatus"] != 1),
            ev["has_bar"] & (ev["one_word_board"] == True),
            ev["has_bar"] & (ev["limit_up_open"] == True),
            ~ev["window_ok_60"],
        ],
        ["NO_BAR", "NON_MAIN", "IS_ST", "SUSPENDED", "ONE_WORD", "LIMIT_UP_OPEN", "SHORT_WINDOW"],
        default="OK",
    )

    # 4. Attach previous-year single-quarter net profit for SUE-like ranking
    ev["signal_period"] = (
        ev["report_period"] - pd.DateOffset(years=1)
    )
    ev = ev.merge(q_single, on=["code", "signal_period"], how="left")

    keep = [
        "code", "report_period", "announce_date", "buy_date", "sell40_date", "sell60_date",
        "forecast_type", "change_pct", "forecast_value", "prior_year_value", "q_net_profit",
        "float_mcap", "tradable", "reason",
    ]
    ev = ev[keep].sort_values(["announce_date", "change_pct", "code"], ascending=[True, False, True]).reset_index(drop=True)

    out = PEAD_DIR / "pead_events.parquet"
    ev.to_parquet(out, index=False)

    t = ev[ev["tradable"]].copy()
    t["yr"] = t["buy_date"].dt.year
    summary = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "panel_sha256": panel_sha,
        "yjyg_sha256": sha256_file(PEAD_DIR / "yjyg_em.parquet"),
        "yjbb_sha256": sha256_file(PEAD_DIR / "yjbb_em.parquet"),
        "out_sha256": sha256_file(out),
        "positive_type_rows": int(len(ev)),
        "tradable_rows": int(len(t)),
        "skip_reasons": ev["reason"].value_counts().to_dict(),
        "thresholds": {
            f"change_pct>={thr}": {
                "rows": int((t["change_pct"] >= thr).sum()),
                "years": int(t.loc[t["change_pct"] >= thr, "yr"].nunique()),
                "by_year": t.loc[t["change_pct"] >= thr].groupby("yr").size().astype(int).to_dict(),
            }
            for thr in (50, 100, 200, 300)
        },
        "top_k_per_quarter": {
            f"top{k}": {
                "signals_per_year": k * 4,
                "total": int(sum(min(k, len(g)) for _, g in t.groupby(["yr", t["buy_date"].dt.quarter]))),
            }
            for k in (1, 2, 3)
        },
        "pit_note": "东财业绩预告公告日期抽检 21/34 与公告大全业绩预告标题同日；13 条未匹配多为定期报告日。买入统一取公告日后第一个交易日，杜绝偷看未来；正式预注册前需补充逐条公告原文核验。",
    }
    (PEAD_DIR / "pead_events_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("positive_type_rows", "tradable_rows", "skip_reasons")}, ensure_ascii=False))
    for k, v in summary["thresholds"].items():
        print(k, v["rows"], "rows", v["years"], "years", "per-year", sorted(v["by_year"].items()))
    print("top_k_per_quarter", summary["top_k_per_quarter"])


def panel_dates(path: Path) -> np.ndarray:
    return pd.read_parquet(path, columns=["date"])["date"].unique()


if __name__ == "__main__":
    main()
