from __future__ import annotations

import json

from aql.data import health_check as H


def test_sha_anchors_all_pass():
    rows = H.check_sha_anchors()
    assert len(rows) == 6
    bad = [r for r in rows if not r["ok"]]
    assert bad == []


def test_manifest_entries_all_pass():
    rows = H.check_manifest_entries()
    assert len(rows) >= 20
    bad = [r for r in rows if not r["ok"]]
    assert bad == []


def test_run_health_check_on_repo(tmp_path):
    rep = H.run_health_check(out_dir=tmp_path)
    assert rep["summary"]["all_pass"] is True
    assert rep["summary"]["n_failed"] == 0
    assert rep["summary"]["n_checks"] >= 40
    groups = {g["group"] for g in rep["groups"]}
    assert {"主板面板", "非主板面板", "退市整理期 overlay", "公司行动缓存", "精确成交额缓存", "冻结锚点", "冻结清单"} <= groups
    assert (tmp_path / "health_report.json").exists()
    assert (tmp_path / "health_report.md").exists()
    js = json.loads((tmp_path / "health_report.json").read_text(encoding="utf-8"))
    assert js["meta"]["spec"].startswith("SPEC-v1.5")
    md = (tmp_path / "health_report.md").read_text(encoding="utf-8")
    assert "数据一键体检" in md and "全部通过" in md
    # panel date dtype is reported (pandas 3 stores us; analysis must cast to ns)
    dtype_check = next(c for c in rep["checks"] if c["id"] == "date_dtype")
    assert dtype_check["ok"] is True
    assert "datetime64" in str(dtype_check["actual"])


def test_render_markdown_with_failure():
    c = H._Collector()
    c.add("测试组", "x", "示例检查", False, 1, 2, "detail")
    report = {
        "meta": {"generated_at": "t", "code_version": "v", "reproduce": "cmd", "runtime_seconds": 0.1},
        "checks": c.checks,
        "groups": [{"group": "测试组", "n_checks": 1, "n_failed": 1}],
        "summary": {"n_checks": 1, "n_failed": 1, "all_pass": False, "failed_ids": ["x"]},
    }
    md = H._render_markdown(report)
    assert "存在失败项" in md
    assert "**FAIL**" in md
    assert "失败项" in md
