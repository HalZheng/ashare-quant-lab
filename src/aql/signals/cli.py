from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.stock import load_panel
from .module_a import ModuleAParams, run


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, date):
        return obj.isoformat()
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module A signal engine")
    parser.add_argument("--panel", default="data/stocks/panel.parquet")
    parser.add_argument("--out", default="reports/module_a_sample.json")
    parser.add_argument("--h", type=int, default=60)
    parser.add_argument("--rsi-threshold", type=float, default=30.0)
    parser.add_argument("--cap-threshold", type=float, default=3e9)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    panel = load_panel(args.panel)
    params = ModuleAParams(h=args.h, rsi_w_threshold=args.rsi_threshold, cap_threshold=args.cap_threshold)
    res = run(panel, params, start=args.start, end=args.end)

    events = res["events"]
    nets = np.asarray([e["net"] for e in events if "net" in e], dtype=float)
    controls = {}
    for key, rows in res["controls"].items():
        p95 = np.asarray([r["p95"] for r in rows if r.get("p95") is not None], dtype=float)
        p50 = np.asarray([r["p50"] for r in rows if r.get("p50") is not None], dtype=float)
        controls[key] = {
            "n_trigger_weeks": len(rows),
            "mean_p50": float(p50.mean()) if len(p50) else None,
            "mean_p95": float(p95.mean()) if len(p95) else None,
        }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_stocks": int(panel["code"].nunique()),
        "n_rows": int(len(panel)),
        "n_weekly_dates": res["n_weekly_dates"],
        "n_signals": len(res["signals"]),
        "n_events": len(events),
        "mean_net": float(nets.mean()) if len(nets) else None,
        "win_net": float((nets > 0).mean()) if len(nets) else None,
        "controls": controls,
        "params": params.__dict__,
        "universe_complete": False,
    }
    breadth = res["breadth"].reset_index()
    breadth["date"] = breadth["date"].dt.strftime("%Y-%m-%d")
    report = {
        "summary": summary,
        "breadth_tail": _jsonable(breadth.tail(30).to_dict("records")),
        "events": _jsonable(events),
        "controls_by_week": _jsonable(res["controls"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
