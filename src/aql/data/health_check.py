"""数据一键体检（SPEC-v1.5 §3.2 / §7.1 R0-3）.

Read-only health check of the data & frozen artifacts. Never writes into
data/ or frozen report directories, never fetches network. Outputs only to
`reports/data_health_v1/` (health_report.json + health_report.md).

Groups:
  1. 主板面板 panel.parquet       SHA / rows / codes / columns / date dtype / flags / manifest
  2. 非主板面板 panel.parquet     SHA / rows / codes / date range / manifest
  3. 退市整理期 overlay           SHA / rows / manifest file hashes
  4. 公司行动缓存                 coverage (254/254) / raw files / parquet rows / file hashes
  5. 精确成交额缓存               fetch 250/250 / raw files / exact amount SHA / fidelity flags
  6. 冻结清单与封存件             osratio / econ pgrid / CA / ST / amount manifests + frozen reports
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

CODE_VERSION = "aql.data.health_check.v1.0.0"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "reports" / "data_health_v1"

# Primary SHA-256 anchors (also used by aql.analysis.golden_check).
DATA_SHA256 = {
    "data/stocks/panel.parquet": "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db",
    "data/stocks_nonmain/panel.parquet": "9474246d3cac39cce874b2cb5549d0902600e2ad0664c2349fff31e5bb74c0ef",
    "data/stocks/special_treatment/special_treatment_intervals.parquet": "edcaae2f59c0b48e2eb210b638d7eb9ea796ec2bdd0e9c791f9bb689b63ce1a7",
    "reports/osratio_prereg/frozen_manifest.json": "1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112",
}

# Additional frozen-artifact anchors (health check only).
EXTRA_SHA256 = {
    "reports/module_a_full_datacare_v1.json": "53e09984b13622ceca777407aafa7b9b71ec25b171c2c2ad7c1d0ebff37c360d",
    "SPEC-prereg-osratio-rel-v1.md": "1b08d5f45e82065a29a9d8a7592b837f16ea1c8013941e9dd793df6bdf44ed78",
}

PANEL_REQUIRED_COLS = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "float_shares",
    "float_mcap",
    "ipo_date",
    "is_st",
    "flags_ok",
    "tradestatus",
    "is_main_board",
]

PANEL_ROWS = 10_556_018
PANEL_CODES = 3_423
NONMAIN_ROWS = 3_825_939
NONMAIN_CODES = 2_079
ST_ROWS = 114
CA_CODES = 254
AMOUNT_CODES = 250
AMOUNT_EXACT_ROWS = 870_095
AMOUNT_EXACT_SHA = "439d05db2a22c47f946b9ef66767dfd50457d861d47e04f28a82ae47eb34abb1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha_anchors(root: Path = ROOT, include_extra: bool = True) -> list[dict[str, Any]]:
    anchors = dict(DATA_SHA256)
    if include_extra:
        anchors.update(EXTRA_SHA256)
    rows = []
    for rel, expected in anchors.items():
        p = root / rel
        actual = sha256_file(p) if p.exists() else None
        rows.append({"path": rel, "expected": expected, "actual": actual, "ok": actual == expected})
    return rows


def check_manifest_entries(root: Path = ROOT) -> list[dict[str, Any]]:
    """Verify every file hash recorded inside frozen manifests (read-only)."""
    rows: list[dict[str, Any]] = []

    def _check(manifest_rel: str, entry: str, file_path: Path, expected: str | None) -> None:
        actual = sha256_file(file_path) if file_path.exists() else None
        rows.append(
            {
                "manifest": manifest_rel,
                "entry": entry,
                "expected": expected,
                "actual": actual,
                "ok": expected is not None and actual == expected,
            }
        )

    # osratio sealed prereg: code / data / frozen bundle
    osr = root / "reports" / "osratio_prereg" / "frozen_manifest.json"
    if osr.exists():
        m = json.loads(osr.read_text(encoding="utf-8"))
        for section in ("code_files_sha256", "data_files_sha256"):
            for rel, exp in m.get(section, {}).items():
                _check("reports/osratio_prereg/frozen_manifest.json", rel, root / rel, exp)
        for rel, exp in m.get("bundle_files_sha256", {}).items():
            norm = rel.replace("\\", "/")
            _check("reports/osratio_prereg/frozen_manifest.json", norm, root / norm, exp)

    # econ pgrid manifest
    econ = root / "reports" / "module_a_econ_pgrid_v1" / "module_a_econ_pgrid_manifest.json"
    if econ.exists():
        m = json.loads(econ.read_text(encoding="utf-8"))
        for name, exp in m.get("files", {}).items():
            _check("reports/module_a_econ_pgrid_v1/module_a_econ_pgrid_manifest.json", name, econ.parent / name, exp)

    # CA NAV account manifest
    ca = root / "reports" / "module_a_ca_v1" / "ca_manifest.json"
    if ca.exists():
        m = json.loads(ca.read_text(encoding="utf-8"))
        for name, info in m.get("files", {}).items():
            exp = info.get("sha256") if isinstance(info, dict) else info
            _check("reports/module_a_ca_v1/ca_manifest.json", name, ca.parent / name, exp)

    # special treatment manifest (data/stocks/special_treatment/)
    st_dir = root / "data" / "stocks" / "special_treatment"
    st_manifest = st_dir / "special_treatment_manifest.json"
    if st_manifest.exists():
        m = json.loads(st_manifest.read_text(encoding="utf-8"))
        for name, info in m.get("files", {}).items():
            exp = info.get("sha256") if isinstance(info, dict) else info
            _check("data/stocks/special_treatment/special_treatment_manifest.json", name, st_dir / name, exp)

    # exact amount manifest
    amt_dir = root / "data" / "stocks_baostock_amount"
    amt_manifest = amt_dir / "amount_exact_manifest.json"
    if amt_manifest.exists():
        m = json.loads(amt_manifest.read_text(encoding="utf-8"))
        _check("data/stocks_baostock_amount/amount_exact_manifest.json", "amount_exact.parquet", amt_dir / "amount_exact.parquet", m.get("sha256"))

    return rows


class _Collector:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, group: str, cid: str, label: str, ok: bool, expected: Any = None, actual: Any = None, detail: str = "") -> None:
        self.checks.append(
            {
                "group": group,
                "id": cid,
                "label": label,
                "ok": bool(ok),
                "expected": expected,
                "actual": actual,
                "detail": detail,
            }
        )


def _check_panel(root: Path, c: _Collector, group: str, rel: str, expected_sha: str, expected_rows: int, expected_codes: int, manifest_rel: str, is_main: bool) -> None:
    p = root / rel
    c.add(group, "exists", "文件存在", p.exists(), True, p.exists(), str(rel))
    if not p.exists():
        return
    actual_sha = sha256_file(p)
    c.add(group, "sha256", "SHA-256 锚点", actual_sha == expected_sha, expected_sha[:16] + "…", actual_sha[:16] + "…")
    pf = pq.ParquetFile(p)
    c.add(group, "rows", "行数", pf.metadata.num_rows == expected_rows, expected_rows, pf.metadata.num_rows)
    cols = pf.schema_arrow.names
    missing = [x for x in PANEL_REQUIRED_COLS if x not in cols]
    c.add(group, "columns", "必需列齐全", not missing, "all required", f"missing={missing}" if missing else f"{len(cols)} cols")
    sub = pd.read_parquet(p, columns=["date", "code", "flags_ok", "is_main_board"])
    n_codes = int(sub["code"].nunique())
    c.add(group, "codes", "股票只数", n_codes == expected_codes, expected_codes, n_codes)
    dmin, dmax = sub["date"].min(), sub["date"].max()
    date_ok = str(dmin)[:10] == "2010-01-04" and str(dmax)[:10] == "2026-12-25"
    c.add(group, "date_range", "日期范围 2010-01-04–2026-12-25", date_ok, "2010-01-04..2026-12-25", f"{str(dmin)[:10]}..{str(dmax)[:10]}")
    dtype_ok = str(sub["date"].dtype).startswith("datetime64")
    c.add(group, "date_dtype", "date 为 datetime 类型（分析代码须转 datetime64[ns]）", dtype_ok, "datetime64", str(sub["date"].dtype))
    flags_ratio = float(sub["flags_ok"].mean())
    if is_main:
        c.add(group, "flags_ok", "flags_ok 比例 ≥ 0.999", flags_ratio >= 0.999, ">=0.999", round(flags_ratio, 6))
    else:
        c.add(group, "flags_ok", "非主板未启用 flags 标记（预期，仅参考）", True, "informational", round(flags_ratio, 6))
    board_ok = bool(sub["is_main_board"].all()) if is_main else bool((~sub["is_main_board"]).all())
    c.add(group, "board_flag", "板块标记一致", board_ok, "all main" if is_main else "all non-main", f"main={int(sub['is_main_board'].sum())}/{len(sub)}")
    mpath = root / manifest_rel
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        c.add(group, "manifest_sha", "manifest.panel_sha256 一致", m.get("panel_sha256") == expected_sha, expected_sha[:16] + "…", str(m.get("panel_sha256", ""))[:16] + "…")
        c.add(group, "manifest_rows", "manifest 行数/只数一致", m.get("rows") == expected_rows and m.get("codes_with_data") == expected_codes, f"{expected_rows}/{expected_codes}", f"{m.get('rows')}/{m.get('codes_with_data')}")
        with_flags_ok = (m.get("with_flags") is True) if is_main else (m.get("with_flags") is False)
        c.add(group, "manifest_with_flags", "manifest.with_flags 与板块一致", with_flags_ok, "true" if is_main else "false", str(m.get("with_flags")))
    else:
        c.add(group, "manifest_exists", "manifest 存在", False, True, False, manifest_rel)


def _check_special_treatment(root: Path, c: _Collector) -> None:
    group = "退市整理期 overlay"
    p = root / "data/stocks/special_treatment/special_treatment_intervals.parquet"
    c.add(group, "exists", "文件存在", p.exists(), True, p.exists())
    if p.exists():
        df = pd.read_parquet(p)
        c.add(group, "rows", "区间数 = 114", len(df) == ST_ROWS, ST_ROWS, len(df))
        need = {"code", "start_date", "end_date"}
        c.add(group, "columns", "必需列齐全", need.issubset(df.columns), sorted(need), sorted(df.columns))
    mp = root / "data/stocks/special_treatment/special_treatment_manifest.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        counts = m.get("counts", {})
        c.add(group, "manifest_counts", "manifest 区间数/校验通过", counts.get("intervals_total") == ST_ROWS and bool(m.get("validations", {}).get("all_rule_days_valid")), f"intervals={ST_ROWS}, valid=True", f"intervals={counts.get('intervals_total')}, valid={m.get('validations', {}).get('all_rule_days_valid')}")
    else:
        c.add(group, "manifest_exists", "manifest 存在", False, True, False)


def _check_corporate_actions(root: Path, c: _Collector) -> None:
    group = "公司行动缓存"
    d = root / "data/stocks/corporate_actions_all"
    mp = d / "corporate_actions_manifest.json"
    c.add(group, "manifest_exists", "manifest 存在", mp.exists(), True, mp.exists())
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        c.add(group, "coverage", "覆盖 254/254、失败 0", m.get("codes_requested") == CA_CODES and m.get("codes_with_cache") == CA_CODES and len(m.get("codes_failed", [])) == 0, "254/254, failed=0", f"{m.get('codes_with_cache')}/{m.get('codes_requested')}, failed={len(m.get('codes_failed', []))}")
    raw_dir = d / "raw"
    n_raw = len(list(raw_dir.glob("*.parquet"))) if raw_dir.is_dir() else 0
    c.add(group, "raw_files", "raw 缓存文件 = 254", n_raw == CA_CODES, CA_CODES, n_raw)
    ap = d / "corporate_actions.parquet"
    c.add(group, "actions_exists", "corporate_actions.parquet 存在", ap.exists(), True, ap.exists())
    if ap.exists() and mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        n_rows = pq.ParquetFile(ap).metadata.num_rows
        c.add(group, "actions_rows", "action 行数与 manifest 一致", n_rows == m.get("action_rows"), m.get("action_rows"), n_rows)


def _check_amount_cache(root: Path, c: _Collector) -> None:
    group = "精确成交额缓存"
    d = root / "data/stocks_baostock_amount"
    fm = d / "fetch_manifest.json"
    c.add(group, "fetch_manifest_exists", "fetch_manifest 存在", fm.exists(), True, fm.exists())
    if fm.exists():
        m = json.loads(fm.read_text(encoding="utf-8"))
        codes = m.get("codes", {})
        n_ok = sum(1 for v in codes.values() if isinstance(v, dict) and v.get("status") == "ok")
        c.add(group, "fetch_codes", "抓取完成 250/250", m.get("codes_total") == AMOUNT_CODES and m.get("codes_done") == AMOUNT_CODES and n_ok == AMOUNT_CODES, "250/250 ok", f"{m.get('codes_done')}/{m.get('codes_total')}, ok={n_ok}")
    raw_dir = d / "raw"
    n_raw = len(list(raw_dir.glob("*.csv"))) if raw_dir.is_dir() else 0
    c.add(group, "raw_files", "raw 缓存文件（csv）= 250", n_raw == AMOUNT_CODES, AMOUNT_CODES, n_raw)
    ep = d / "amount_exact.parquet"
    c.add(group, "exact_exists", "amount_exact.parquet 存在", ep.exists(), True, ep.exists())
    if ep.exists():
        sha = sha256_file(ep)
        c.add(group, "exact_sha", "精确成交额 SHA 锚点", sha == AMOUNT_EXACT_SHA, AMOUNT_EXACT_SHA[:16] + "…", sha[:16] + "…")
        n_rows = pq.ParquetFile(ep).metadata.num_rows
        c.add(group, "exact_rows", "精确成交额行数", n_rows == AMOUNT_EXACT_ROWS, AMOUNT_EXACT_ROWS, n_rows)
    fr = root / "reports" / "module_a_amount_fidelity_v1" / "amount_fidelity_report.json"
    c.add(group, "fidelity_report_exists", "成交额保真报告存在", fr.exists(), True, fr.exists())
    if fr.exists():
        r = json.loads(fr.read_text(encoding="utf-8"))
        diff = r.get("candidate_level_diff", {})
        meta = r.get("meta", {})
        c.add(group, "fidelity_flags", "保真结论：topN 100% 一致、剔除名单一致率 ≥ 99.9%", diff.get("topN_agreement") == 1.0 and float(diff.get("dropped_set_agreement", 0.0)) >= 0.999, "topN=1.0, dropped>=0.999", f"topN={diff.get('topN_agreement')}, dropped={diff.get('dropped_set_agreement')}")
        c.add(group, "fidelity_panel_sha", "保真报告引用的面板 SHA 一致", meta.get("panel_sha256") == DATA_SHA256["data/stocks/panel.parquet"], DATA_SHA256["data/stocks/panel.parquet"][:16] + "…", str(meta.get("panel_sha256", ""))[:16] + "…")


def run_health_check(root: Path = ROOT, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    t0 = time.time()
    root = Path(root)
    out_dir = Path(out_dir)
    c = _Collector()

    _check_panel(root, c, "主板面板", "data/stocks/panel.parquet", DATA_SHA256["data/stocks/panel.parquet"], PANEL_ROWS, PANEL_CODES, "data/stocks/manifest.json", is_main=True)
    _check_panel(root, c, "非主板面板", "data/stocks_nonmain/panel.parquet", DATA_SHA256["data/stocks_nonmain/panel.parquet"], NONMAIN_ROWS, NONMAIN_CODES, "data/stocks_nonmain/manifest.json", is_main=False)
    _check_special_treatment(root, c)
    _check_corporate_actions(root, c)
    _check_amount_cache(root, c)

    # frozen anchors & manifests
    sha_rows = check_sha_anchors(root)
    for r in sha_rows:
        c.add("冻结锚点", "sha:" + r["path"], f"SHA-256 {r['path']}", r["ok"], r["expected"][:16] + "…", (r["actual"] or "缺失")[:16] + "…")
    man_rows = check_manifest_entries(root)
    n_bad = sum(1 for r in man_rows if not r["ok"])
    c.add("冻结清单", "manifest_all", f"清单内文件哈希 {len(man_rows)} 项全部一致", n_bad == 0, f"{len(man_rows)}/{len(man_rows)}", f"{len(man_rows) - n_bad}/{len(man_rows)}")
    seal = root / "reports" / "osratio_prereg" / "SEAL_README.md"
    c.add("冻结清单", "seal_readme", "SEAL_README.md 存在", seal.exists(), True, seal.exists())

    checks = c.checks
    groups: dict[str, dict[str, Any]] = {}
    for ch in checks:
        g = groups.setdefault(ch["group"], {"group": ch["group"], "n_checks": 0, "n_failed": 0})
        g["n_checks"] += 1
        if not ch["ok"]:
            g["n_failed"] += 1
    failed = [ch for ch in checks if not ch["ok"]]
    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.5.md §3.2 / §7.1 R0-3",
            "code_version": CODE_VERSION,
            "root": str(root),
            "reproduce": ".venv/Scripts/python.exe -m aql.data.health_check",
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "checks": checks,
        "groups": list(groups.values()),
        "manifest_checks": man_rows,
        "sha_anchors": sha_rows,
        "summary": {
            "n_checks": len(checks),
            "n_failed": len(failed),
            "all_pass": len(failed) == 0,
            "failed_ids": [ch["id"] for ch in failed],
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "health_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "health_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    lines: list[str] = []
    add = lines.append
    add("# 数据一键体检 v1（SPEC-v1.5 §3.2 / §7.1 R0-3）")
    add("")
    add(f"- 生成时间：{meta['generated_at']}；代码版本：`{meta['code_version']}`")
    add(f"- 复现命令：`{meta['reproduce']}`（只读，不联网，不改任何数据/冻结文件）")
    add(f"- 结论：**{'全部通过' if s['all_pass'] else '存在失败项'}**（{s['n_checks']} 项检查，失败 {s['n_failed']} 项）；耗时 {meta['runtime_seconds']}s")
    add("")
    add("## 1. 分组总览")
    add("")
    add("| 分组 | 检查项 | 失败 | 结果 |")
    add("|---|---:|---:|---|")
    for g in report["groups"]:
        add(f"| {g['group']} | {g['n_checks']} | {g['n_failed']} | {'PASS' if g['n_failed'] == 0 else '**FAIL**'} |")
    add("")
    add("## 2. 逐项结果")
    add("")
    add("| 分组 | 检查 | 期望 | 实际 | 结果 |")
    add("|---|---|---|---|---|")
    for ch in report["checks"]:
        exp = str(ch["expected"])
        act = str(ch["actual"])
        if len(exp) > 46:
            exp = exp[:43] + "…"
        if len(act) > 46:
            act = act[:43] + "…"
        add(f"| {ch['group']} | {ch['label']} | `{exp}` | `{act}` | {'PASS' if ch['ok'] else '**FAIL**'} |")
    add("")
    if not s["all_pass"]:
        add("## 3. 失败项")
        add("")
        for ch in report["checks"]:
            if not ch["ok"]:
                add(f"- **{ch['group']} / {ch['label']}**（id=`{ch['id']}`）：期望 `{ch['expected']}`，实际 `{ch['actual']}`。{ch.get('detail', '')}")
        add("")
        add("## 4. 说明")
    else:
        add("## 3. 说明")
    add("")
    add("- 主板面板 `date` 列在 parquet 中为 `datetime64[us]`（pandas 3 默认微秒）；分析代码使用前必须统一转 `datetime64[ns]`，否则 reindex 会静默全 NaN（SPEC-v1.5 §1.3）。")
    add("- 本脚本只做读取与哈希校验，不写入 `data/`、不改任何冻结报告；产物只落在 `reports/data_health_v1/`。")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="数据一键体检（SPEC-v1.5 §3.2）")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()
    rep = run_health_check(out_dir=Path(args.out_dir))
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'health_report.json'} and health_report.md")
    if not rep["summary"]["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
