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
from ..metrics import TRADING_DAYS, cagr, cagr_cash, cvar, mde
from .module_a_eval import _fmt, _jsonable, tier_for
from .power import rsi_wilder

BROAD_INDICES = {
    "000300": {"start": "2010-01-01", "launch": "2005-04-08"},
    "000905": {"start": "2010-01-01", "launch": "2007-01-15"},
    "000852": {"start": "2014-10-17", "launch": "2014-10-17"},
}
CODE_VERSION = "aql.module_b.v1.4.0"


def _weekly_bars(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.sort_values("date").copy()
    iso = d["date"].dt.isocalendar()
    d["iy"] = iso.year.to_numpy()
    d["iw"] = iso.week.to_numpy()
    w = d.groupby(["iy", "iw"], as_index=False).tail(1).sort_values("date").reset_index(drop=True)
    w["weekly_rsi"] = rsi_wilder(w["close"], 14)
    w["week_id"] = [f"{int(y)}-W{int(ww):02d}" for y, ww in zip(w["iy"], w["iw"])]
    return w


def _regime_series(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily[["date", "close"]].copy()
    for ma in (120, 200, 250):
        out[f"ma{ma}"] = out["close"].rolling(ma, min_periods=ma).mean()
    out["regime"] = np.where(out["ma200"].isna(), "NA", np.where(out["close"] > out["ma200"], "ABOVE", "BELOW"))
    return out


def _cash_daily(dates: pd.DatetimeIndex) -> np.ndarray:
    cr = load_cash_rate_shibor_1w(
        start=dates.min().strftime("%Y%m%d"),
        end=dates.max().strftime("%Y%m%d"),
    )
    cr["date"] = pd.to_datetime(cr["date"]).astype("datetime64[ns]")
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    m = pd.merge_asof(left, cr.sort_values("date"), on="date", direction="backward")
    return m["rate_1w"].ffill().fillna(0.0).to_numpy(dtype=float) / TRADING_DAYS


def build_index_events(
    code: str,
    start: str,
    h: int,
    total: pd.DataFrame,
    price: pd.DataFrame,
    regime_daily: pd.DataFrame,
    rsi_thr: float = 30.0,
) -> dict[str, Any]:
    daily = total[["date", "close"]].copy().sort_values("date").reset_index(drop=True)
    daily = daily[daily["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if len(daily) <= h + 2:
        return {"code": code, "h": h, "n_events": 0, "error": "insufficient data"}
    weekly = _weekly_bars(daily)
    weekly["signal"] = weekly["weekly_rsi"] < rsi_thr
    dates = daily["date"].to_numpy()
    close = daily["close"].to_numpy(dtype=float)
    reg = regime_daily.set_index("date")
    # price index aligned by date
    p = price[["date", "open", "close"]].copy().sort_values("date")
    p = p.rename(columns={"open": "p_open", "close": "p_close"})
    pidx = p.set_index("date")

    events: list[dict] = []
    last_idx = -10**9
    n_raw = int(weekly["signal"].sum())
    for _, row in weekly[weekly["signal"]].iterrows():
        sig_date = row["date"]
        idx = int(np.searchsorted(dates, np.datetime64(sig_date)))
        if idx >= len(dates) or dates[idx] != np.datetime64(sig_date):
            continue
        if idx - last_idx < h:  # cooling = H trading days (SPEC v1.4 §4.5)
            continue
        entry_idx = idx + 1
        exit_main = idx + 1 + h
        exit_spec = idx + h
        if exit_main >= len(dates):
            continue
        entry_date = pd.Timestamp(dates[entry_idx])
        exit_date_main = pd.Timestamp(dates[exit_main])
        exit_date_spec = pd.Timestamp(dates[exit_spec])
        ret_phase0 = float(close[exit_main] / close[entry_idx] - 1.0)
        ret_spec = float(close[exit_spec] / close[entry_idx] - 1.0)
        ret_price_oc = None
        if entry_date in pidx.index and exit_date_spec in pidx.index:
            po = float(pidx.at[entry_date, "p_open"])
            pc = float(pidx.at[exit_date_spec, "p_close"])
            if np.isfinite(po) and po > 0 and np.isfinite(pc):
                ret_price_oc = float(pc / po - 1.0)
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
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date_phase0": exit_date_main.strftime("%Y-%m-%d"),
                "exit_date_spec": exit_date_spec.strftime("%Y-%m-%d"),
                "weekly_rsi": float(row["weekly_rsi"]),
                "ret_phase0": ret_phase0,
                "ret_spec": ret_spec,
                "ret_price_oc": ret_price_oc,
                "regime": regime,
                "year": int(sig_date.year),
                "cluster_week": str(row["week_id"]),
            }
        )
        last_idx = idx
    if not events:
        return {"code": code, "h": h, "n_events": 0, "n_raw_signals": n_raw, "events": []}
    edf = pd.DataFrame(events)
    rets = edf["ret_phase0"].to_numpy(dtype=float)
    n = len(edf)
    n_clusters = int(edf["cluster_week"].nunique())
    sigma = float(np.std(rets, ddof=1)) if n > 1 else float("nan")
    mde_v = float(2.8016 * sigma / math.sqrt(n_clusters)) if n_clusters > 1 else float("nan")
    tier = tier_for(n_clusters, mde_v)
    by_year = []
    for yr, g in edf.groupby("year"):
        by_year.append(
            {
                "year": int(yr),
                "n_events": int(len(g)),
                "mean_ret": float(g["ret_phase0"].mean()),
                "win_rate": float((g["ret_phase0"] > 0).mean()),
                "events": g["signal_date"].tolist(),
            }
        )
    hist = edf[edf["year"] <= 2020]
    dev = edf[edf["year"] >= 2021]
    ex24 = edf[edf["year"] != 2024]
    summary = {
        "index_code": code,
        "h": h,
        "start": start,
        "n_raw_signals": n_raw,
        "n_events": n,
        "n_clusters": n_clusters,
        "n_above": int((edf["regime"] == "ABOVE").sum()),
        "n_below": int((edf["regime"] == "BELOW").sum()),
        "n_regime_na": int((edf["regime"] == "NA").sum()),
        "mean_ret_phase0": float(rets.mean()),
        "median_ret_phase0": float(np.median(rets)),
        "sigma_ret": sigma,
        "mde": mde_v,
        "tier": tier,
        "mean_ret_spec": float(edf["ret_spec"].mean()),
        "mean_ret_price_oc": float(edf["ret_price_oc"].dropna().mean()) if edf["ret_price_oc"].notna().any() else None,
        "win_rate": float((rets > 0).mean()),
        "cvar5": float(cvar(rets, 0.05)),
        "max_loss": float(rets.min()),
        "ex_2024_mean_ret": float(ex24["ret_phase0"].mean()) if len(ex24) else None,
        "hist_2010_2020_mean_ret": float(hist["ret_phase0"].mean()) if len(hist) else None,
        "dev_2021_2026_mean_ret": float(dev["ret_phase0"].mean()) if len(dev) else None,
        "by_year": by_year,
        "events": events,
    }
    return summary


def run_module_b(
    out_json: str = "reports/module_b_descriptive.json",
    out_dir: str = "reports",
    verbose: bool = True,
) -> dict[str, Any]:
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    # 000300 total return drives regime
    tr300 = load_total_return_index_cached("000300", start="20100101", end="20261231")
    tr300["date"] = pd.to_datetime(tr300["date"]).astype("datetime64[ns]")
    regime_daily = _regime_series(tr300)
    regime_daily["date"] = pd.to_datetime(regime_daily["date"]).astype("datetime64[ns]")
    regime_out = regime_daily.copy()
    regime_out["date"] = regime_out["date"].dt.strftime("%Y-%m-%d")
    regime_out.to_csv(out_dir_p / "module_b_regime.csv", index=False)
    regime_stats = {
        "index": "000300",
        "rule": "total-return close > MA200 (daily, PIT)",
        "start": str(regime_daily["date"].min().date()),
        "end": str(regime_daily["date"].max().date()),
        "n_days": int(len(regime_daily)),
        "n_above": int((regime_daily["regime"] == "ABOVE").sum()),
        "n_below": int((regime_daily["regime"] == "BELOW").sum()),
        "n_na": int((regime_daily["regime"] == "NA").sum()),
        "above_ratio": float((regime_daily["regime"] == "ABOVE").mean()),
        "ma_grid": {
            f"ma{ma}": {
                "above_days": int((regime_daily["close"] > regime_daily[f"ma{ma}"]).sum()),
                "valid_days": int(regime_daily[f"ma{ma}"].notna().sum()),
                "above_ratio_valid": float(
                    (regime_daily["close"] > regime_daily[f"ma{ma}"]).sum() / regime_daily[f"ma{ma}"].notna().sum()
                )
                if regime_daily[f"ma{ma}"].notna().any()
                else None,
            }
            for ma in (120, 200, 250)
        },
    }

    index_results: dict[str, dict[str, Any]] = {}
    all_events: list[dict] = []
    benchmark_rows: list[dict] = []
    for code, meta in BROAD_INDICES.items():
        start = meta["start"]
        total = load_total_return_index_cached(code, start="20100101", end="20261231")
        total["date"] = pd.to_datetime(total["date"]).astype("datetime64[ns]")
        total = total[total["date"] >= pd.Timestamp(start)].reset_index(drop=True)
        price_path = Path("data/index") / f"price_{code}.parquet"
        if price_path.exists():
            price = pd.read_parquet(price_path)
            price["date"] = pd.to_datetime(price["date"]).astype("datetime64[ns]")
        else:
            from ..data.loaders import load_index_daily

            price = load_index_daily(code, start="20100101", end="20261231", return_type="price")
            price["date"] = pd.to_datetime(price["date"]).astype("datetime64[ns]")
        daily = total[["date", "close"]].sort_values("date").reset_index(drop=True)
        dates = daily["date"]
        n_days = len(daily) - 1
        cash_daily = _cash_daily(dates)
        cash_cagr = float(cagr_cash(cash_daily[1:], TRADING_DAYS))
        hold_total = float(daily["close"].iloc[-1] / daily["close"].iloc[0] - 1.0)
        hold_cagr = float(cagr(daily["close"].iloc[0], daily["close"].iloc[-1], n_days, TRADING_DAYS))
        close = daily["close"].to_numpy(dtype=float)
        # unconditional H-day forward mean on all weekly dates (descriptive)
        weekly = _weekly_bars(daily)
        b_main_by_h = {}
        for h in (20, 45, 60, 90, 120):
            vals = []
            for sig_date in weekly["date"]:
                idx = int(np.searchsorted(dates.to_numpy(), np.datetime64(sig_date)))
                if idx >= len(dates) or dates.to_numpy()[idx] != np.datetime64(sig_date):
                    continue
                entry_idx = idx + 1
                exit_idx = idx + 1 + h
                if exit_idx >= len(dates):
                    continue
                vals.append(float(close[exit_idx] / close[entry_idx] - 1.0))
            arr = np.asarray(vals, dtype=float)
            b_main_by_h[h] = {
                "n_weeks": int(len(arr)),
                "mean": float(arr.mean()) if len(arr) else None,
                "median": float(np.median(arr)) if len(arr) else None,
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            }
        index_results[code] = {
            "meta": {**meta, "code": code},
            "start": str(daily["date"].iloc[0].date()),
            "end": str(daily["date"].iloc[-1].date()),
            "n_days": int(n_days),
            "b_hold": {"total_return": hold_total, "cagr": hold_cagr},
            "cagr_cash": cash_cagr,
            "b_main_unconditional": b_main_by_h,
            "by_h": {},
        }
        for h in (20, 45, 60, 90, 120):
            res = build_index_events(code, start, h, total, price, regime_daily, rsi_thr=30.0)
            index_results[code]["by_h"][str(h)] = {k: v for k, v in res.items() if k != "events"}
            for ev in res.get("events", []):
                all_events.append(ev)
            # B_cash_matched scalar: u = n_events * H / N_days (cooling=H non-overlapping)
            n_ev = res.get("n_events", 0)
            u = (n_ev * h / n_days) if n_days > 0 else 0.0
            bm = b_main_by_h[h]["mean"]
            bcm = (u * bm + (1 - u) * cash_cagr) if bm is not None else None
            benchmark_rows.append(
                {
                    "index_code": code,
                    "h": h,
                    "n_events": n_ev,
                    "u": u,
                    "B_main_mean": bm,
                    "B_hold_cagr": hold_cagr,
                    "cash_cagr": cash_cagr,
                    "B_cash_matched": bcm,
                }
            )
            if verbose:
                print(
                    f"  {code} H={h}: n={n_ev} clusters={res.get('n_clusters')} above={res.get('n_above')} "
                    f"mean={_fmt(res.get('mean_ret_phase0'))} mde={_fmt(res.get('mde'))} tier={res.get('tier')}",
                    flush=True,
                )
    events_df = pd.DataFrame(all_events)
    if len(events_df):
        events_df.to_csv(out_dir_p / "module_b_events.csv", index=False)

    # Phase 0 consistency check
    phase0_consistency = {}
    p0_path = out_dir_p / "phase0_power_check.json"
    if p0_path.exists():
        try:
            p0 = json.loads(p0_path.read_text(encoding="utf-8"))
            p0_map = {(r["code"], r["h"], r["rsi_threshold"]): r for r in p0.get("results", []) if "n_events" in r}
            for code in BROAD_INDICES:
                for h in (20, 45, 60):
                    ours = index_results[code]["by_h"].get(str(h), {})
                    ref = p0_map.get((code, h, 30.0), {})
                    phase0_consistency[f"{code}_H{h}"] = {
                        "ours_n_events": ours.get("n_events"),
                        "phase0_n_events": ref.get("n_events"),
                        "ours_n_clusters": ours.get("n_clusters"),
                        "phase0_n_clusters": ref.get("n_clusters"),
                        "ours_above": ours.get("n_above"),
                        "phase0_above": ref.get("n_above"),
                    }
        except Exception:
            phase0_consistency = {"error": "failed to parse phase0_power_check.json"}

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": CODE_VERSION,
            "role": "P1-S Module B: regime and benchmark service; descriptive only, not a confirmation of index timing",
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.module_b",
            "data_sources": "csindex total-return indices (H00300/H00905/H00852) + price indices OHLC + Shibor 1W cash proxy",
            "limitations": [
                "Historical PIT index constituents unavailable (index_stock_cons_csindex returns current snapshot only) -> IDX-2R is Untestable.",
                "Total-return index has close only; entry/exit returns use close-to-close proxies (phase0: T+1 close to T+1+H close; spec proxy: T+1 close to T+H close); price-index open-to-close reported separately.",
                "Module B is descriptive only; n_clusters < 10 for broad indices at H=45/60 -> Tier C, do not claim timing is effective or ineffective.",
                "000852 starts 2014-10-17 (launch date), no backfill before launch.",
                "Regime overlap: ABOVE intersection with RSI14W<30 is very small; regime is a stratification variable, not a filter.",
            ],
        },
        "regime": regime_stats,
        "indices": index_results,
        "benchmarks": benchmark_rows,
        "phase0_consistency": phase0_consistency,
        "idx_2r": {
            "status": "Untestable",
            "reason": "historical PIT constituents unavailable; index_stock_cons_csindex returns current snapshot only",
        },
        "conclusions": {
            code: {
                h: ("Underpowered (Descriptive Only)" if index_results[code]["by_h"].get(str(h), {}).get("tier") == "Tier C" else index_results[code]["by_h"].get(str(h), {}).get("tier"))
                for h in (45, 60)
            }
            for code in BROAD_INDICES
        },
    }
    report_j = _jsonable(report)
    Path(out_json).write_text(json.dumps(report_j, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_module_b_md(out_dir_p / "module_b_descriptive.md", report_j)
    if verbose:
        print(f"wrote {out_json} and {out_dir_p / 'module_b_descriptive.md'}", flush=True)
    return report


def _write_module_b_md(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# Module B 宽基描述性报告（P1-S，SPEC-v1.4）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}；代码版本：`{report['meta']['code_version']}`")
    lines.append(f"- 复现：`{report['meta']['reproduce']}`")
    lines.append("- 定位：regime / 基准服务，**描述性报告，不宣称指数择时有效或无效**。")
    lines.append("")
    reg = report["regime"]
    lines.append("## 1. Regime 序列（000300 全收益 close > MA200）")
    lines.append("")
    lines.append(f"- 区间 {reg['start']} ~ {reg['end']}，{reg['n_days']} 日；ABOVE {reg['n_above']} 日（{_fmt(reg['above_ratio'])}），BELOW {reg['n_below']} 日，NA {reg['n_na']} 日")
    lines.append(f"- MA 网格：{json.dumps(reg['ma_grid'], ensure_ascii=False)}")
    lines.append("- 序列落盘：`reports/module_b_regime.csv`")
    lines.append("")
    lines.append("## 2. 描述性事件表（周线 RSI14 < 30，cooling=H）")
    lines.append("")
    lines.append("| 指数 | H | 事件 | 簇 | ABOVE | BELOW | 平均收益(phase0) | 中位 | 胜率 | CVaR5 | MDE | Tier |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for code in report["indices"]:
        for h in (20, 45, 60, 90, 120):
            s = report["indices"][code]["by_h"].get(str(h), {})
            lines.append(
                f"| {code} | {h} | {s.get('n_events')} | {s.get('n_clusters')} | {s.get('n_above')} | {s.get('n_below')} | "
                f"{_fmt(s.get('mean_ret_phase0'))} | {_fmt(s.get('median_ret_phase0'))} | {_fmt(s.get('win_rate'))} | "
                f"{_fmt(s.get('cvar5'))} | {_fmt(s.get('mde'))} | {s.get('tier')} |"
            )
    lines.append("")
    lines.append("## 3. 基准（B_hold / B_main / B_cash_matched）")
    lines.append("")
    lines.append("| 指数 | H | 事件 | u | B_main 无条件均值 | B_hold CAGR | 现金 CAGR | B_cash_matched |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in report["benchmarks"]:
        lines.append(
            f"| {r['index_code']} | {r['h']} | {r['n_events']} | {_fmt(r['u'])} | {_fmt(r['B_main_mean'])} | "
            f"{_fmt(r['B_hold_cagr'])} | {_fmt(r['cash_cagr'])} | {_fmt(r['B_cash_matched'])} |"
        )
    lines.append("")
    lines.append("## 4. 与 Phase 0-C 对账")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report.get("phase0_consistency", {}), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## 5. 结论与限制")
    lines.append("")
    lines.append(f"- 结论：{json.dumps(report['conclusions'], ensure_ascii=False)}；宽基 H=45/60 均属 Tier C，仅作描述性统计。")
    lines.append(f"- IDX-2R：{report['idx_2r']['status']} — {report['idx_2r']['reason']}")
    for lim in report["meta"]["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module B descriptive report (SPEC-v1.4 P1-S)")
    parser.add_argument("--out", default="reports/module_b_descriptive.json")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()
    run_module_b(out_json=args.out, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
