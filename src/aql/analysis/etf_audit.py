from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.loaders import load_etf_daily, load_total_return_index_cached
from ..metrics import TRADING_DAYS, max_drawdown
from .module_a_eval import _fmt, _jsonable

CODE_VERSION = "aql.etf_audit.v1.4.0"
ETFS = {
    "510300": {"name": "华泰柏瑞沪深300ETF", "tracked": "000300", "listing": "2012-05-28"},
    "510500": {"name": "南方中证500ETF", "tracked": "000905", "listing": "2013-02-06"},
    "512100": {"name": "南方中证1000ETF", "tracked": "000852", "listing": "2016-09-29"},
    "512890": {"name": "华泰柏瑞中证红利低波ETF", "tracked": "H30269", "listing": "2019-01-18"},
}


def _etf_stats(df: pd.DataFrame) -> dict[str, Any]:
    d = df.sort_values("date").reset_index(drop=True)
    ret = d["close"].pct_change()
    adv20 = d["amount"].rolling(20, min_periods=15).mean()
    return {
        "rows": int(len(d)),
        "start": str(pd.to_datetime(d["date"]).min().date()) if len(d) else None,
        "end": str(pd.to_datetime(d["date"]).max().date()) if len(d) else None,
        "missing_ohlc": int(d[["open", "high", "low", "close"]].isna().any(axis=1).sum()) if len(d) else 0,
        "zero_volume_days": int((d["volume"] <= 0).sum()) if len(d) else 0,
        "adv20_median_cny": float(adv20.median()) if adv20.notna().any() else None,
        "adv20_last_cny": float(adv20.iloc[-1]) if len(adv20) and pd.notna(adv20.iloc[-1]) else None,
        "annualized_vol": float(ret.std(ddof=1) * math.sqrt(TRADING_DAYS)) if ret.notna().sum() > 2 else None,
        "max_drawdown_price": float(max_drawdown(d["close"].to_numpy(dtype=float))) if len(d) else None,
        "total_return_price": float(d["close"].iloc[-1] / d["close"].iloc[0] - 1.0) if len(d) else None,
        "note": "Sina ETF daily is raw price (no dividend adjustment, no NAV/premium); amount unit from Sina as-is",
    }


def run_etf_audit(out_json: str = "reports/etf_execution_audit.json", out_dir: str = "reports") -> dict[str, Any]:
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    etf_dir = Path("data/etf")
    etf_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for code, meta in ETFS.items():
        cache = etf_dir / f"{code}.parquet"
        try:
            if cache.exists():
                df = pd.read_parquet(cache)
            else:
                df = load_etf_daily("sh" + code)
                df.to_parquet(cache, index=False)
            df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
            stats = _etf_stats(df)
            # tracking vs tracked index total return (price-return comparison for ETF, dividends excluded)
            te = None
            try:
                idx = load_total_return_index_cached(meta["tracked"], start="20100101", end="20261231")
                idx["date"] = pd.to_datetime(idx["date"]).astype("datetime64[ns]")
                m = df[["date", "close"]].merge(idx[["date", "close"]], on="date", how="inner", suffixes=("_etf", "_idx")).sort_values("date")
                if len(m) > 60:
                    re = m["close_etf"].pct_change()
                    ri = m["close_idx"].pct_change()
                    diff = (re - ri).dropna()
                    outlier = diff.abs() > 0.15
                    diff_trim = diff[~outlier]
                    outlier_rows = m.loc[diff.index[outlier], ["date", "close_etf", "close_idx"]].copy()
                    outlier_rows["date"] = pd.to_datetime(outlier_rows["date"]).dt.strftime("%Y-%m-%d")
                    te = {
                        "n_overlap_days": int(len(diff)),
                        "ann_tracking_error": float(diff.std(ddof=1) * math.sqrt(TRADING_DAYS)),
                        "ann_tracking_error_trimmed": float(diff_trim.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(diff_trim) > 30 else None,
                        "n_price_discontinuity_days_gt15pct": int(outlier.sum()),
                        "price_discontinuity_days": outlier_rows.to_dict("records"),
                        "mean_daily_diff": float(diff.mean()),
                        "corr": float(re.corr(ri)),
                        "cum_etf_price_return": float(m["close_etf"].iloc[-1] / m["close_etf"].iloc[0] - 1.0),
                        "cum_index_total_return": float(m["close_idx"].iloc[-1] / m["close_idx"].iloc[0] - 1.0),
                        "note": "ETF raw price return (no dividend/split adjustment) vs index total return; TE includes dividend gap and share-split/premium episodes; trimmed TE excludes |diff|>15% days",
                    }
            except Exception as exc:
                te = {"error": f"{type(exc).__name__}: {exc}"}
            results[code] = {"meta": meta, "stats": stats, "tracking": te}
            print(f"  ETF {code}: rows={stats['rows']} start={stats['start']} end={stats['end']} TE={_fmt((te or {}).get('ann_tracking_error'))}", flush=True)
        except Exception as exc:
            results[code] = {"meta": meta, "error": f"{type(exc).__name__}: {exc}"}
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.etf_audit",
            "role": "P4 ETF execution fidelity readiness audit",
            "status": "P4 not triggered: Module B/D are Tier C descriptive and Module C is exploratory; no index-level signal passes G-P. Audit prepared for future implementation validation.",
            "limitations": [
                "Free Sina ETF daily has raw price OHLCV only; NAV, premium/discount, fund dividends, fee schedules and AUM are not available -> premium/discount and true account NAV not computed.",
                "Tracking error compares ETF price return to index total return, so dividend gap is included; use as a conservative upper bound.",
                "ETF execution layer (T+1 open, premium skip, lot size, fees, dividend tax) is deferred until an index-level signal passes G-P.",
            ],
        },
        "etfs": results,
    }
    report_j = _jsonable(report)
    Path(out_json).write_text(json.dumps(report_j, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_md(out_dir_p / "etf_execution_audit.md", report_j)
    print(f"wrote {out_json}", flush=True)
    return report


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# ETF 执行保真审计（P4，SPEC-v1.4）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}；状态：{report['meta']['status']}")
    lines.append(f"- 复现：`{report['meta']['reproduce']}`")
    lines.append("")
    lines.append("| ETF | 名称 | 跟踪指数 | 上市日 | 行数 | 起始 | 结束 | 零成交日 | ADV20 中位 | 年化波动 | 最大回撤 | 年化跟踪误差 | 剔除>15%跳变后 TE | 跳变日数 |")
    lines.append("|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for code, r in report["etfs"].items():
        if "error" in r:
            lines.append(f"| {code} | {r['meta']['name']} | {r['meta']['tracked']} | {r['meta']['listing']} | error: {r['error']} | | | | | | | | | |")
            continue
        s = r["stats"]
        te = r.get("tracking") or {}
        lines.append(
            f"| {code} | {r['meta']['name']} | {r['meta']['tracked']} | {r['meta']['listing']} | {s['rows']} | {s['start']} | {s['end']} | {s['zero_volume_days']} | "
            f"{_fmt(s['adv20_median_cny'], False, 0)} | {_fmt(s['annualized_vol'])} | {_fmt(s['max_drawdown_price'])} | {_fmt(te.get('ann_tracking_error'))} | "
            f"{_fmt(te.get('ann_tracking_error_trimmed'))} | {te.get('n_price_discontinuity_days_gt15pct')} |"
        )
    lines.append("")
    lines.append("## 限制")
    lines.append("")
    for lim in report["meta"]["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ETF execution fidelity audit (P4 readiness)")
    parser.add_argument("--out", default="reports/etf_execution_audit.json")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()
    run_etf_audit(out_json=args.out, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
