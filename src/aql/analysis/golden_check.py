"""黄金样本对拍（SPEC-v1.5 §7.1 R0-2）.

Two layers, both read-only w.r.t. frozen artifacts:

  1. Hash layer (fast, always runs)
     * key data / sealed-prereg SHA-256 anchors;
     * every file hash recorded inside frozen manifests (osratio prereg,
       econ pgrid, CA NAV account).

  2. Rerun layer (default; ~1 minute, offline, no network)
     * re-runs the frozen Module A baseline (`module_a_eval.run_all`) with the
       frozen EvalParams + special_treatment_v1 overlay into a TEMP directory;
     * compares the regenerated report JSON section by section against
       `reports/module_a_full_datacare_v1.json` (timestamps/paths excluded);
     * compares regenerated `module_a_events.parquet`,
       `module_a_portfolio_trades.parquet` and `module_a_breadth.csv`
       row-by-row against the frozen files.
     * 0 mismatches required (tolerance 1e-9 for floats).

Never writes into data/ or into frozen report directories. Outputs only to
`reports/golden_check_v1/` (golden_check.json + golden_check.md).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.health_check import DATA_SHA256 as EXPECTED_SHA256, check_manifest_entries, sha256_file
from . import module_a_eval as M

CODE_VERSION = "aql.golden_check.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "reports" / "golden_check_v1"
FLOAT_TOL = 1e-9

FROZEN_REPORT = ROOT / "reports" / "module_a_full_datacare_v1.json"
FROZEN_DIR = ROOT / "reports" / "module_a_datacare_v1"
PANEL = ROOT / "data" / "stocks" / "panel.parquet"
DELIST = ROOT / "data" / "stocks" / "special_treatment" / "special_treatment_intervals.parquet"

REPORT_SECTIONS = [
    "data_quality",
    "breadth_summary",
    "variants",
    "portfolios",
    "controls",
    "controls_comparison",
    "grid",
    "sensitivity",
    "fee_sensitivity",
    "style_control_dividend_lowvol",
    "risk_special_review",
    "frozen_config",
    "gates",
    "conclusions",
    "variant_order",
    "limitations",
]
# Non-deterministic / path-dependent fields inside compared sections.
IGNORED_PATHS = {
    "forward_2027_plan/frozen_module_a_config",
    "forward_2027_plan/generated_at",
}


def check_hashes(root: Path = ROOT) -> list[dict[str, Any]]:
    rows = []
    for rel, expected in EXPECTED_SHA256.items():
        p = root / rel
        actual = sha256_file(p) if p.exists() else None
        rows.append({"path": rel, "expected": expected, "actual": actual, "ok": actual == expected})
    return rows


def compare_json(a: Any, b: Any, path: str = "", out: dict[str, Any] | None = None, tol: float = FLOAT_TOL) -> dict[str, Any]:
    """Recursive JSON comparison. Returns counts, max abs float diff and capped mismatch list."""
    if out is None:
        out = {"n_compared": 0, "n_mismatch": 0, "max_abs_diff": 0.0, "mismatches": []}

    def _mismatch(msg: str) -> None:
        out["n_mismatch"] += 1
        if len(out["mismatches"]) < 50:
            out["mismatches"].append(msg)

    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}/{k}" if path else str(k)
            if p in IGNORED_PATHS:
                continue
            if k not in a:
                _mismatch(f"{p}: missing in frozen")
                continue
            if k not in b:
                _mismatch(f"{p}: missing in rerun")
                continue
            compare_json(a[k], b[k], p, out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["n_compared"] += 1
            _mismatch(f"{path}: list length {len(a)} vs {len(b)}")
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, bool) or isinstance(b, bool):
        out["n_compared"] += 1
        if a is not b and a != b:
            _mismatch(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        out["n_compared"] += 1
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return out
        if not (math.isfinite(fa) and math.isfinite(fb)):
            if fa != fb:
                _mismatch(f"{path}: {a} vs {b}")
            return out
        d = abs(fa - fb)
        out["max_abs_diff"] = max(out["max_abs_diff"], d)
        if d > tol:
            _mismatch(f"{path}: {a} vs {b} (|d|={d:.3g})")
    else:
        out["n_compared"] += 1
        if a != b:
            _mismatch(f"{path}: {a!r} vs {b!r}")
    return out


def compare_frames(frozen: pd.DataFrame, rerun: pd.DataFrame, key_cols: list[str], tol: float = FLOAT_TOL) -> dict[str, Any]:
    """Row-by-row comparison of two DataFrames after sorting on key_cols."""
    out: dict[str, Any] = {"n_compared": 0, "n_mismatch": 0, "max_abs_diff": 0.0, "mismatches": [], "rows": int(len(frozen))}
    if list(frozen.columns) != list(rerun.columns):
        out["n_mismatch"] += 1
        out["mismatches"].append(f"columns differ: {list(frozen.columns)} vs {list(rerun.columns)}")
        return out
    if len(frozen) != len(rerun):
        out["n_mismatch"] += 1
        out["mismatches"].append(f"rows differ: {len(frozen)} vs {len(rerun)}")
        return out
    a = frozen.sort_values(key_cols).reset_index(drop=True)
    b = rerun.sort_values(key_cols).reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            va = a[col].to_numpy(dtype=float)
            vb = b[col].to_numpy(dtype=float)
            out["n_compared"] += int(len(va))
            nan_a, nan_b = np.isnan(va), np.isnan(vb)
            if not np.array_equal(nan_a, nan_b):
                out["n_mismatch"] += int((nan_a != nan_b).sum())
                out["mismatches"].append(f"{col}: NaN pattern differs")
            ok = np.isfinite(va) & np.isfinite(vb)
            if ok.any():
                d = np.abs(va[ok] - vb[ok])
                out["max_abs_diff"] = max(out["max_abs_diff"], float(d.max()))
                n_bad = int((d > tol).sum())
                if n_bad:
                    out["n_mismatch"] += n_bad
                    if len(out["mismatches"]) < 50:
                        out["mismatches"].append(f"{col}: {n_bad} numeric mismatches (max |d|={d.max():.3g})")
        else:
            na = a[col].isna().to_numpy()
            nb = b[col].isna().to_numpy()
            out["n_compared"] += int(len(na))
            if not np.array_equal(na, nb):
                n_pat = int((na != nb).sum())
                out["n_mismatch"] += n_pat
                if len(out["mismatches"]) < 50:
                    out["mismatches"].append(f"{col}: {n_pat} null-pattern mismatches")
            both = ~(na | nb)
            sa = a[col].astype(str).to_numpy()
            sb = b[col].astype(str).to_numpy()
            n_bad = int(((sa != sb) & both).sum())
            if n_bad:
                out["n_mismatch"] += n_bad
                if len(out["mismatches"]) < 50:
                    out["mismatches"].append(f"{col}: {n_bad} string mismatches")
    return out


def run_rerun_check(root: Path = ROOT, verbose: bool = False) -> dict[str, Any]:
    """Re-run frozen Module A baseline into a temp dir and diff against frozen artifacts."""
    t0 = time.time()
    frozen = json.loads(FROZEN_REPORT.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="aql_golden_"))
    try:
        out_json = tmp / "module_a_full_datacare_v1.json"
        out_dir = tmp / "datacare"
        # Relative input paths (cwd = project root) are required: frozen_config hashes
        # the literal panel_path / data_fix.path strings, so absolute paths would
        # change params_hash without any real data change.
        with contextlib.chdir(root):
            M.run_all(
                panel_path="data/stocks/panel.parquet",
                out_json=str(out_json),
                out_dir=str(out_dir),
                p=M.EvalParams(),
                do_grid=True,
                verbose=verbose,
                delist_period_path="data/stocks/special_treatment/special_treatment_intervals.parquet",
            )
        rerun = json.loads(out_json.read_text(encoding="utf-8"))

        sections: dict[str, Any] = {}
        for sec in REPORT_SECTIONS:
            sections[sec] = compare_json(frozen.get(sec), rerun.get(sec), sec)
        fwd = compare_json(frozen.get("forward_2027_plan"), rerun.get("forward_2027_plan"), "forward_2027_plan")
        sections["forward_2027_plan"] = fwd
        meta_checks = {}
        for k in ("params_hash", "panel_sha256", "code_version"):
            meta_checks[k] = {"frozen": frozen["meta"].get(k), "rerun": rerun["meta"].get(k), "ok": frozen["meta"].get(k) == rerun["meta"].get(k)}

        events_cmp = compare_frames(
            pd.read_parquet(FROZEN_DIR / "module_a_events.parquet"),
            pd.read_parquet(out_dir / "module_a_events.parquet"),
            ["variant", "h", "signal_date", "code"],
        )
        pf_cmp = compare_frames(
            pd.read_parquet(FROZEN_DIR / "module_a_portfolio_trades.parquet"),
            pd.read_parquet(out_dir / "module_a_portfolio_trades.parquet"),
            ["variant", "h", "signal_date", "code"],
        )
        breadth_cmp = compare_frames(
            pd.read_csv(FROZEN_DIR / "module_a_breadth.csv"),
            pd.read_csv(out_dir / "module_a_breadth.csv"),
            ["week_idx"] if "week_idx" in pd.read_csv(FROZEN_DIR / "module_a_breadth.csv").columns else ["date"],
        )
        return {
            "performed": True,
            "runtime_seconds": round(time.time() - t0, 1),
            "sections": sections,
            "meta_checks": meta_checks,
            "events": events_cmp,
            "portfolio_trades": pf_cmp,
            "breadth": breadth_cmp,
            "n_mismatch": int(
                sum(s["n_mismatch"] for s in sections.values())
                + events_cmp["n_mismatch"]
                + pf_cmp["n_mismatch"]
                + breadth_cmp["n_mismatch"]
                + sum(0 if v["ok"] else 1 for v in meta_checks.values())
            ),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_report(root: Path = ROOT, out_dir: Path = DEFAULT_OUT_DIR, skip_rerun: bool = False, verbose: bool = False) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    sha_rows = check_hashes(root)
    manifest_rows = check_manifest_entries(root)
    rerun = None if skip_rerun else run_rerun_check(root, verbose=verbose)

    n_failed = sum(1 for r in sha_rows if not r["ok"]) + sum(1 for r in manifest_rows if not r["ok"])
    if rerun is not None:
        n_failed += rerun["n_mismatch"]

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §7.1 R0-2",
            "code_version": CODE_VERSION,
            "root": str(root),
            "skip_rerun": bool(skip_rerun),
            "float_tol": FLOAT_TOL,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.golden_check",
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "sha_checks": sha_rows,
        "manifest_checks": manifest_rows,
        "rerun": rerun,
        "summary": {
            "n_sha_checks": len(sha_rows),
            "n_sha_failed": sum(1 for r in sha_rows if not r["ok"]),
            "n_manifest_checks": len(manifest_rows),
            "n_manifest_failed": sum(1 for r in manifest_rows if not r["ok"]),
            "rerun_performed": rerun is not None,
            "rerun_mismatches": rerun["n_mismatch"] if rerun else None,
            "all_pass": n_failed == 0,
            "n_failed": n_failed,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "golden_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "golden_check.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    lines: list[str] = []
    add = lines.append
    add("# 黄金样本对拍 v1（SPEC-v1.5 §7.1 R0-2）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`")
    add(f"- 复现命令：`{meta['reproduce']}`" + ("（本次 --skip-rerun，仅哈希层）" if meta["skip_rerun"] else "（默认重跑冻结基线，约 1 分钟）"))
    add(f"- 结论：**{'全部通过（0 差异）' if s['all_pass'] else '存在失败项，见下'}**；耗时 {meta['runtime_seconds']}s")
    add("")
    add("## 1. 关键 SHA-256 锚点")
    add("")
    add("| 文件 | 期望 | 实际 | 结果 |")
    add("|---|---|---|---|")
    for r in report["sha_checks"]:
        add(f"| `{r['path']}` | `{r['expected'][:16]}…` | `{(r['actual'] or '缺失')[:16]}…` | {'PASS' if r['ok'] else '**FAIL**'} |")
    add("")
    add("## 2. 冻结清单内的文件哈希")
    add("")
    n_ok = sum(1 for r in report["manifest_checks"] if r["ok"])
    add(f"- 共 {len(report['manifest_checks'])} 项，PASS {n_ok}，FAIL {len(report['manifest_checks']) - n_ok}。")
    bad = [r for r in report["manifest_checks"] if not r["ok"]]
    if bad:
        add("")
        add("| 清单 | 条目 | 结果 |")
        add("|---|---|---|")
        for r in bad:
            add(f"| `{r['manifest']}` | `{r['entry']}` | **FAIL** |")
    add("")
    add("## 3. 冻结基线重跑对拍（Module A datacare）")
    add("")
    if report["rerun"] is None:
        add("- 本次跳过了重跑层（`--skip-rerun`）。")
    else:
        rr = report["rerun"]
        add(f"- 重跑耗时：{rr['runtime_seconds']}s；对拍差异总数：**{rr['n_mismatch']}**（浮点容差 {meta['float_tol']:g}）。")
        add("")
        add("| 区块 | 比较项 | 差异 | 最大浮点差 |")
        add("|---|---:|---:|---:|")
        for name, c in rr["sections"].items():
            add(f"| {name} | {c['n_compared']} | {c['n_mismatch']} | {c['max_abs_diff']:.3g} |")
        add("")
        add("| 明细文件 | 行数 | 比较项 | 差异 | 最大浮点差 |")
        add("|---|---:|---:|---:|---:|")
        for name in ("events", "portfolio_trades", "breadth"):
            c = rr[name]
            add(f"| {name} | {c.get('rows', '—')} | {c['n_compared']} | {c['n_mismatch']} | {c['max_abs_diff']:.3g} |")
        add("")
        add("- meta 关键字段：" + "；".join(f"{k}={'PASS' if v['ok'] else 'FAIL'}" for k, v in rr["meta_checks"].items()))
        mism = []
        for name, c in rr["sections"].items():
            if c["n_mismatch"]:
                mism += [f"{name}: {m}" for m in c["mismatches"][:5]]
        for name in ("events", "portfolio_trades", "breadth"):
            c = rr[name]
            if c["n_mismatch"]:
                mism += [f"{name}: {m}" for m in c["mismatches"][:5]]
        if mism:
            add("")
            add("### 差异明细（最多列 10 条）")
            add("")
            for m in mism[:10]:
                add(f"- {m}")
    add("")
    add("## 4. 说明")
    add("")
    add("- 对拍只写到系统临时目录，结束后删除；**未改动**任何冻结报告、数据面板或封存清单。")
    add("- 被排除的非确定性字段：`meta.generated_at` / `meta.runtime_seconds` / `meta.reproduce` / `meta.frozen_config_path`、`forward_2027_plan.generated_at` / `forward_2027_plan.frozen_module_a_config`（临时路径）。")
    add("- 浮点比较容差 1e-9；字符串/布尔/整数要求完全一致。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="黄金样本对拍（SPEC-v1.5 §7.1 R0-2）")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--skip-rerun", action="store_true", help="只做哈希层校验，不重跑冻结基线")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rep = build_report(out_dir=Path(args.out_dir), skip_rerun=args.skip_rerun, verbose=args.verbose)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'golden_check.json'} and golden_check.md")
    if not rep["summary"]["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
