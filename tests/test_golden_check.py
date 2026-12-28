from __future__ import annotations

import json

import pandas as pd
import pytest

from aql.analysis import golden_check as G


def test_compare_json_tolerance_and_ignored_paths():
    a = {"x": 1.0, "nested": {"v": [1.0, 2.0], "s": "ok"}, "flag": True, "forward_2027_plan": {"generated_at": "old", "frozen_module_a_config": "a"}}
    b = {"x": 1.0 + 1e-12, "nested": {"v": [1.0, 2.0 + 1e-12], "s": "ok"}, "flag": True, "forward_2027_plan": {"generated_at": "new", "frozen_module_a_config": "b"}}
    res = G.compare_json(a, b)
    assert res["n_mismatch"] == 0
    assert res["max_abs_diff"] < 1e-9

    b2 = {"x": 1.0 + 1e-3, "nested": {"v": [1.0, 2.0], "s": "different"}, "flag": False, "forward_2027_plan": {"generated_at": "new", "frozen_module_a_config": "b"}}
    res2 = G.compare_json(a, b2)
    assert res2["n_mismatch"] == 3
    assert any("x:" in m for m in res2["mismatches"])
    assert any("s:" in m for m in res2["mismatches"])


def test_compare_frames_detects_diffs():
    a = pd.DataFrame({"variant": ["H3-A", "H3-A"], "code": ["000001", "000002"], "net": [0.1, -0.05], "date": ["2020-01-02", "2020-01-03"]})
    b = a.copy()
    res = G.compare_frames(a, b, ["variant", "code"])
    assert res["n_mismatch"] == 0
    assert res["rows"] == 2

    c = a.copy()
    c.loc[1, "net"] = -0.06
    res2 = G.compare_frames(a, c, ["variant", "code"])
    assert res2["n_mismatch"] == 1
    assert res2["max_abs_diff"] == pytest.approx(0.01)


def test_hash_and_manifest_checks_on_repo():
    sha_rows = G.check_hashes()
    assert len(sha_rows) == 4
    assert all(r["ok"] for r in sha_rows), [r for r in sha_rows if not r["ok"]]

    manifest_rows = G.check_manifest_entries()
    assert len(manifest_rows) >= 8
    bad = [r for r in manifest_rows if not r["ok"]]
    assert bad == []


def test_build_report_skip_rerun(tmp_path):
    rep = G.build_report(out_dir=tmp_path, skip_rerun=True)
    assert rep["summary"]["all_pass"] is True
    assert rep["summary"]["rerun_performed"] is False
    assert rep["rerun"] is None
    assert (tmp_path / "golden_check.json").exists()
    assert (tmp_path / "golden_check.md").exists()
    js = json.loads((tmp_path / "golden_check.json").read_text(encoding="utf-8"))
    assert js["meta"]["skip_rerun"] is True
    assert js["summary"]["n_sha_failed"] == 0
