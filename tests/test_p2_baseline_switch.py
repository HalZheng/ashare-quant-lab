from __future__ import annotations

from aql.analysis import p2_baseline_switch as S


def test_build_p2_report(tmp_path):
    rep = S.build(out_dir=tmp_path / "p2", draft_path=tmp_path / "draft.md")
    s = rep["summary"]
    # P=2 万 与 P=1 万的差异符合 v1.6 重算表
    assert s["p2"]["max_positions"] == 10
    assert s["p1"]["max_positions"] == 20
    assert s["p2"]["n_trades"] == 77
    assert s["p1"]["n_trades"] == 85
    assert s["p2"]["n_pass"] == 8
    assert abs(s["delta"]["cagr_pp"] - 1.15) < 0.05
    assert len(s["skipped_at_p2"]) == 8
    assert (tmp_path / "p2" / "p2_switch_report.md").exists()
    assert (tmp_path / "p2" / "p2_switch_report.json").exists()
    assert (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("# 基线变更说明")
