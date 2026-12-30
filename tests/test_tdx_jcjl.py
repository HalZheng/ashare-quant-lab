"""Unit tests for TDX jcjl page completeness, dual-channel JSON extraction and cache guards."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "data" / "em_ref_v1" / "tdx_jcjl" / "extract_and_plan.py"


@pytest.fixture()
def mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("tdx_extract_plan", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "CACHE_DIR", tmp_path)
    return m


def _mk_obj(stock="000905", start="20130101", end="20131231", page="1", total=150, n_rows=None, bad_date=False, bad_dir=False):
    if n_rows is None:
        n_rows = min(100, max(0, total - (int(page) - 1) * 100))
    start_iso = f"{start[:4]}-{start[4:6]}-{start[6:8]}" if "-" not in start else start
    end_iso = f"{end[:4]}-{end[4:6]}-{end[6:8]}" if "-" not in end else end
    mid_iso = "2013-07-01" if start_iso <= "2013-07-01" <= end_iso else start_iso
    rows = []
    for i in range(n_rows):
        code = f"{i % 900 + 1:06d}"
        rows.append({"调整日期": "2099-01-05" if bad_date else mid_iso, "证券代码": code, "调整方向代码": "X" if bad_dir else "I"})
    return {
        "status": "executed",
        "selected_tool": "f9_index_component_inout_changes",
        "parameters": {"stock": stock, "start_date": start, "end_date": end, "page": str(page), "page_size": "100"},
        "data": {"result_sets": [{"rows": rows}, {"rows": [{"总条数": total}]}]},
    }


def test_expected_page_count(mod) -> None:
    assert mod.expected_page_count(1) == 1
    assert mod.expected_page_count(100) == 1
    assert mod.expected_page_count(101) == 2
    assert mod.expected_page_count(200) == 2
    assert mod.expected_page_count(201) == 3


def test_page_completeness_and_rejections(mod) -> None:
    pc: dict = {}
    # total=100 page 1 complete
    mod.ingest_found_objects([_mk_obj(total=100, page="1")], pc)
    assert pc["000905|2013-01-01|2013-12-31|1"]["complete"] is True
    # total=200 page 2 with only 99 rows -> incomplete
    pc2: dict = {}
    mod.ingest_found_objects([_mk_obj(total=200, page="2", n_rows=99)], pc2)
    assert pc2["000905|2013-01-01|2013-12-31|2"]["complete"] is False
    # bad date rejected -> incomplete
    pc3: dict = {}
    mod.ingest_found_objects([_mk_obj(total=100, bad_date=True)], pc3)
    assert pc3["000905|2013-01-01|2013-12-31|1"]["complete"] is False
    # bad direction rejected -> incomplete
    pc4: dict = {}
    mod.ingest_found_objects([_mk_obj(total=100, bad_dir=True)], pc4)
    assert pc4["000905|2013-01-01|2013-12-31|1"]["complete"] is False
    # test window not in initial 34 yearly windows ignored
    pc5: dict = {}
    mod.ingest_found_objects([_mk_obj(start="20130501", end="20130715", total=2, n_rows=2)], pc5)
    assert pc5 == {}


def test_conflicting_complete_pages_raise_value_error(mod) -> None:
    pc: dict = {}
    mod.ingest_found_objects([_mk_obj(total=100, page="1")], pc)
    bad = _mk_obj(total=100, page="1")
    bad["data"]["result_sets"][0]["rows"][0]["证券代码"] = "999999"
    with pytest.raises(ValueError, match="Conflicting complete page cache"):
        mod.ingest_found_objects([bad], pc)


def test_dual_channel_extraction_persisted_render_and_inline(mod, tmp_path, monkeypatch) -> None:
    # 1) Persisted pretty multi-line JSON file with Chinese summary header
    obj1 = _mk_obj(stock="000300", start="20120101", end="20121231", page="1", total=84, n_rows=84)
    pretty = json.dumps(obj1, ensure_ascii=False, indent=2)
    f1 = tmp_path / "DeferExecuteTool_1.txt"
    f1.write_text(f"查询: ...\n命中工具: f9_index_component_inout_changes\n详细结果:\n{pretty}\n\n" + json.dumps({"presentationContextId": "pcid_fake"}), encoding="utf-8")

    # 2) render file wrapping content in {"content": "..."}
    obj2 = _mk_obj(stock="000905", start="20130101", end="20131231", page="3", total=302, n_rows=102)
    # note n_rows=102 > expected 102? total=302 page 3 expected=100! so n_rows must be 100 for complete -> use total=302 page 4 (expected 2)
    obj2 = _mk_obj(stock="000905", start="20130101", end="20131231", page="4", total=302, n_rows=2)
    txt2 = "查询: ...\n详细结果:\n" + json.dumps(obj2, ensure_ascii=False, indent=2) + "\n"
    f2 = tmp_path / "DeferExecuteTool_2-render-abc.txt"
    f2.write_text(json.dumps({"content": txt2}, ensure_ascii=False), encoding="utf-8")

    # 3) inline JSONL with Chinese prefix in output.text
    obj3 = _mk_obj(stock="000905", start="20120101", end="20121231", page="1", total=100, n_rows=100)
    rec = {"type": "function_call_result", "output": {"text": "查询: 中证500\n状态: executed\n详细结果:\n" + json.dumps(obj3, ensure_ascii=False)}}
    jsonl = tmp_path / "session.jsonl"
    jsonl.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    monkeypatch.setattr(mod, "TOOL_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(mod, "SESSION_JSONL", jsonl)
    # prevent jsonl file from being picked up as a .txt file in tmp_path glob (suffix .jsonl so fine)

    pc: dict = {}
    mod.extract_from_jsonl(pc, 0)
    assert pc["000300|2012-01-01|2012-12-31|1"]["complete"] is True
    assert len(pc["000300|2012-01-01|2012-12-31|1"]["rows"]) == 84
    assert pc["000905|2013-01-01|2013-12-31|4"]["complete"] is True
    assert len(pc["000905|2013-01-01|2013-12-31|4"]["rows"]) == 2
    assert pc["000905|2012-01-01|2012-12-31|1"]["complete"] is True


def test_plan_missing_and_direction_conflicts(mod, monkeypatch) -> None:
    pc: dict = {}
    # Missing page 2 of total=200 window -> appears in missing
    mod.ingest_found_objects([_mk_obj(stock="000300", start="20110101", end="20111231", page="1", total=200, n_rows=100)], pc)
    missing, planned = mod.plan_missing(pc)
    assert {"stock": "000300", "start_date": "2011-01-01", "end_date": "2011-12-31", "page": 2} in missing

    # Populate all 34 windows with collision-free codes, then inject a cross-page I/O conflict in 000905 2010
    pc_conf: dict = {}
    for widx, (s, st, en) in enumerate(mod.initial_windows()):
        if (s, st, en) == ("000905", "2010-01-01", "2010-12-31"):
            continue
        o = _mk_obj(stock=s, start=st.replace("-", ""), end=en.replace("-", ""), page="1", total=1, n_rows=1)
        o["data"]["result_sets"][0]["rows"][0]["调整日期"] = st[:4] + "-06-01"
        o["data"]["result_sets"][0]["rows"][0]["证券代码"] = f"{700000 + widx:06d}"
        mod.ingest_found_objects([o], pc_conf)

    o1 = _mk_obj(stock="000905", start="20100101", end="20101231", page="1", total=200, n_rows=100)
    o2 = _mk_obj(stock="000905", start="20100101", end="20101231", page="2", total=200, n_rows=100)
    for i, r in enumerate(o1["data"]["result_sets"][0]["rows"]):
        r["证券代码"] = f"{100000 + i:06d}"
        r["调整日期"] = "2010-06-01"
        r["调整方向代码"] = "I"
    for i, r in enumerate(o2["data"]["result_sets"][0]["rows"]):
        r["证券代码"] = f"{200000 + i:06d}"
        r["调整日期"] = "2010-06-01"
        r["调整方向代码"] = "I"
    o2["data"]["result_sets"][0]["rows"][0]["证券代码"] = "100000"
    o2["data"]["result_sets"][0]["rows"][0]["调整方向代码"] = "O"
    mod.ingest_found_objects([o1, o2], pc_conf)
    ok, summary = mod.build_final_dataset(pc_conf)
    assert ok is False
    assert len(summary["direction_conflicts"]) >= 1
