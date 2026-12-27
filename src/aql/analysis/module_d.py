from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.loaders import load_cash_rate_shibor_1w, load_total_return_index_cached
from ..metrics import TRADING_DAYS, cagr, cagr_cash, cvar
from .module_a_eval import _fmt, _jsonable, tier_for
from .module_b import _cash_daily, _regime_series, _weekly_bars
from .power import rsi_wilder

CODE_VERSION = "aql.module_d.v1.4.0"
DIVIDEND_INDICES = {
    "000922": {"name": "中证红利", "start": "2010-01-01", "launch": "2008-05-26"},
    "H30269": {"name": "中证红利低波", "start": "2013-12-19", "launch": "2013-12-19"},
}


def _events_for_index(
    code: str,
    start: str,
    h: int,
    total: pd.DataFrame,
    regime_daily: pd.DataFrame,
    rsi_thr: float = 30.0,
) -> dict[str, Any]:
    daily = total[["date", "close"]].copy().sort_values("date").reset_index(drop=True)
    daily = daily[daily["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if len(daily) <= h + 2:
        return {"index_code": code, "h": h, "n_events": 0, "error": "insufficient data"}
    weekly = _weekly_bars(daily)
    weekly["signal"] = weekly["weekly_rsi"] < rsi_thr
    dates = daily["date"].to_numpy()
    close = daily["close"].to_numpy(dtype=float)
    reg = regime_daily.set_index("date")
    events = []
    last_idx = -10**9
    n_raw = int(weekly["signal"].sum())
    for _, row in weekly[weekly["signal"]].iterrows():
        sig_date = row["date"]
        idx = int(np.searchsorted(dates, np.datetime64(sig_date)))
        if idx >= len(dates) or dates[idx] != np.datetime64(sig_date):
            continue
        if idx - last_idx < h:
            continue
        entry_idx = idx + 1
        exit_idx = idx + 1 + h
        if exit_idx >= len(dates):
            continue
        regime = "NA"
        if sig_date in reg.index:
            rv = reg.at[sig_date, "regime"]
            if isinstance(rv, str):
                regime = rv
        events.append(
            {
                "index_code": code,
                "h": h,
                "signal_date": sig_date.strftime("%Y-%m-%d"),
                "entry_date": pd.Timestamp(dates[entry_idx]).strftime("%Y-%m-%d"),
                "exit_date": pd.Timestamp(dates[exit_idx]).strftime("%Y-%m-%d"),
                "weekly_rsi": float(row["weekly_rsi"]),
                "ret_phase0": float(close[exit_idx] / close[entry_idx] - 1.0),
                "regime": regime,
                "year": int(sig_date.year),
                "cluster_week": str(row["week_id"]),
            }
        )
        last_idx = idx
    if not events:
        return {"index_code": code, "h": h, "n_events": 0, "n_raw_signals": n_raw, "events": []}
    edf = pd.DataFrame(events)
    rets = edf["ret_phase0"].to_numpy(dtype=float)
    n = len(edf)
    n_clusters = int(edf["cluster_week"].nunique())
    sigma = float(np.std(rets, ddof=1)) if n > 1 else float("nan")
    mde_v = float(2.8016 * sigma / math.sqrt(n_clusters)) if n_clusters > 1 else float("nan")
    by_year = []
    for yr, g in edf.groupby("year"):
        by_year.append({"year": int(yr), "n_events": int(len(g)), "mean_ret": float(g["ret_phase0"].mean()), "win_rate": float((g["ret_phase0"] > 0).mean()), "events": g["signal_date"].tolist()})
    return {
        "index_code": code,
        "h": h,
        "start": start,
        "n_raw_signals": n_raw,
        "n_events": n,
        "n_clusters": n_clusters,
        "n_above": int((edf["regime"] == "ABOVE").sum()),
        "n_below": int((edf["regime"] == "BELOW").sum()),
        "mean_ret": float(rets.mean()),
        "median_ret": float(np.median(rets)),
        "sigma_ret": sigma,
        "mde": mde_v,
        "tier": tier_for(n_clusters, mde_v),
        "win_rate": float((rets > 0).mean()),
        "cvar5": float(cvar(rets, 0.05)),
        "max_loss": float(rets.min()),
        "by_year": by_year,
        "events": events,
    }


def run_module_d(
    out_json: str = "reports/module_d_dividend.json",
    out_dir: str = "reports",
    verbose: bool = True,
) -> dict[str, Any]:
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    tr300 = load_total_return_index_cached("000300", start="20100101", end="20261231")
    tr300["date"] = pd.to_datetime(tr300["date"]).astype("datetime64[ns]")
    regime_daily = _regime_series(tr300)
    regime_daily["date"] = pd.to_datetime(regime_daily["date"]).astype("datetime64[ns]")
    results: dict[str, Any] = {}
    all_events = []
    for code, meta in DIVIDEND_INDICES.items():
        total = load_total_return_index_cached(code, start="20100101", end="20261231")
        total["date"] = pd.to_datetime(total["date"]).astype("datetime64[ns]")
        daily = total[["date", "close"]].sort_values("date").reset_index(drop=True)
        daily = daily[daily["date"] >= pd.Timestamp(meta["start"])].reset_index(drop=True)
        dates = daily["date"]
        n_days = len(daily) - 1
        cash_daily = _cash_daily(dates)
        cash_cagr = float(cagr_cash(cash_daily[1:], TRADING_DAYS))
        hold_total = float(daily["close"].iloc[-1] / daily["close"].iloc[0] - 1.0)
        hold_cagr = float(cagr(daily["close"].iloc[0], daily["close"].iloc[-1], n_days, TRADING_DAYS))
        close = daily["close"].to_numpy(dtype=float)
        weekly = _weekly_bars(daily)
        b_main = {}
        for h in (20, 45, 60, 90, 120):
            vals = []
            for sig_date in weekly["date"]:
                idx = int(np.searchsorted(dates.to_numpy(), np.datetime64(sig_date)))
                if idx >= len(dates) or dates.to_numpy()[idx] != np.datetime64(sig_date):
                    continue
                if idx + 1 + h >= len(dates):
                    continue
                vals.append(float(close[idx + 1 + h] / close[idx + 1] - 1.0))
            arr = np.asarray(vals, dtype=float)
            b_main[h] = {"n_weeks": int(len(arr)), "mean": float(arr.mean()) if len(arr) else None, "median": float(np.median(arr)) if len(arr) else None}
        results[code] = {
            "meta": {**meta, "code": code},
            "start": str(daily["date"].iloc[0].date()),
            "end": str(daily["date"].iloc[-1].date()),
            "n_days": int(n_days),
            "b_hold": {"total_return": hold_total, "cagr": hold_cagr},
            "cagr_cash": cash_cagr,
            "b_main_unconditional": b_main,
            "by_h": {},
            "benchmarks": {},
        }
        for h in (20, 45, 60, 90, 120):
            res = _events_for_index(code, meta["start"], h, total, regime_daily, rsi_thr=30.0)
            results[code]["by_h"][str(h)] = {k: v for k, v in res.items() if k != "events"}
            for ev in res.get("events", []):
                all_events.append(ev)
            n_ev = res.get("n_events", 0)
            u = n_ev * h / n_days if n_days > 0 else 0.0
            bm = b_main[h]["mean"]
            results[code]["benchmarks"][str(h)] = {
                "u": u,
                "B_main_mean": bm,
                "B_hold_cagr": hold_cagr,
                "cash_cagr": cash_cagr,
                "B_cash_matched": (u * bm + (1 - u) * cash_cagr) if bm is not None else None,
            }
            if verbose:
                print(
                    f"  {code} H={h}: n={n_ev} clusters={res.get('n_clusters')} above={res.get('n_above')} "
                    f"mean={_fmt(res.get('mean_ret'))} mde={_fmt(res.get('mde'))} tier={res.get('tier')}",
                    flush=True,
                )
    if all_events:
        pd.DataFrame(all_events).to_csv(out_dir_p / "module_d_events.csv", index=False)
    # ETF metadata note
    etf_note = {}
    try:
        from ..data.loaders import load_etf_daily

        etf = load_etf_daily("sh512890")
        etf_note = {
            "etf_code": "512890",
            "name": "华泰柏瑞中证红利低波ETF",
            "listing_date_spec": "2019-01-18",
            "sina_rows": int(len(etf)),
            "sina_start": str(pd.to_datetime(etf["date"]).min().date()) if len(etf) else None,
            "sina_end": str(pd.to_datetime(etf["date"]).max().date()) if len(etf) else None,
            "note": "ETF execution layer deferred to Phase 4; listing date 2019-01-18 per SPEC",
        }
    except Exception as exc:
        etf_note = {"etf_code": "512890", "error": f"{type(exc).__name__}: {exc}"}
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.module_d",
            "role": "P3 Module D: independent dividend style control; descriptive only",
            "data_sources": "csindex total-return indices H00922 (000922), H20269 (H30269); 000300 regime; Shibor 1W cash proxy",
            "limitations": [
                "000922 launch 2008-05-26; our total-return data starts 2010-01-01 (no backfill before 2010 in this fetch window).",
                "H30269 launch 2013-12-19; data starts 2013-12-19.",
                "Total-return index close only; returns are close-to-close H-day proxies (T+1 close to T+1+H close).",
                "Module D is independent descriptive style control; n_clusters < 10 likely -> Tier C; no timing claim.",
                "512890 ETF listed 2019-01-18; ETF execution fidelity deferred to Phase 4.",
            ],
        },
        "indices": results,
        "etf_512890": etf_note,
        "conclusions": {
            code: {h: ("Underpowered (Descriptive Only)" if results[code]["by_h"].get(str(h), {}).get("tier") == "Tier C" else results[code]["by_h"].get(str(h), {}).get("tier")) for h in (45, 60)}
            for code in DIVIDEND_INDICES
        },
    }
    report_j = _jsonable(report)
    Path(out_json).write_text(json.dumps(report_j, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_md(out_dir_p / "module_d_dividend.md", report_j)
    if verbose:
        print(f"wrote {out_json} and {out_dir_p / 'module_d_dividend.md'}", flush=True)
    return report


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# Module D 红利独立对照报告（P3，SPEC-v1.4）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}；代码版本：`{report['meta']['code_version']}`")
    lines.append(f"- 复现：`{report['meta']['reproduce']}`")
    lines.append("- 定位：红利风格独立对照，描述性统计，不混入行业面板。")
    lines.append("")
    lines.append("| 指数 | H | 事件 | 簇 | ABOVE | BELOW | 平均收益 | 中位 | 胜率 | CVaR5 | MDE | Tier |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for code in report["indices"]:
        for h in (20, 45, 60, 90, 120):
            s = report["indices"][code]["by_h"].get(str(h), {})
            lines.append(
                f"| {code} | {h} | {s.get('n_events')} | {s.get('n_clusters')} | {s.get('n_above')} | {s.get('n_below')} | "
                f"{_fmt(s.get('mean_ret'))} | {_fmt(s.get('median_ret'))} | {_fmt(s.get('win_rate'))} | {_fmt(s.get('cvar5'))} | "
                f"{_fmt(s.get('mde'))} | {s.get('tier')} |"
            )
    lines.append("")
    lines.append("## 基准")
    lines.append("")
    lines.append("| 指数 | H | u | B_main | B_hold CAGR | 现金 CAGR | B_cash_matched |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for code in report["indices"]:
        for h in (20, 45, 60, 90, 120):
            b = report["indices"][code]["benchmarks"].get(str(h), {})
            lines.append(
                f"| {code} | {h} | {_fmt(b.get('u'))} | {_fmt(b.get('B_main_mean'))} | {_fmt(b.get('B_hold_cagr'))} | "
                f"{_fmt(b.get('cash_cagr'))} | {_fmt(b.get('B_cash_matched'))} |"
            )
    lines.append("")
    lines.append("## 结论与限制")
    lines.append("")
    lines.append(f"- 结论：{json.dumps(report['conclusions'], ensure_ascii=False)}")
    lines.append(f"- 512890 ETF：{json.dumps(report.get('etf_512890', {}), ensure_ascii=False)}")
    for lim in report["meta"]["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module D dividend descriptive report (SPEC-v1.4 P3)")
    parser.add_argument("--out", default="reports/module_d_dividend.json")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()
    run_module_d(out_json=args.out, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
