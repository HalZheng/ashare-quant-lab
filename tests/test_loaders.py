import json

import pandas as pd

from aql.data.loaders import INDEX_TOTAL_CODES, write_manifest


def test_total_return_code_mapping():
    assert INDEX_TOTAL_CODES["000300"] == "H00300"
    assert INDEX_TOTAL_CODES["000905"] == "H00905"
    assert INDEX_TOTAL_CODES["000852"] == "H00852"
    assert INDEX_TOTAL_CODES["000922"] == "H00922"
    assert INDEX_TOTAL_CODES["H30269"] == "H20269"
    assert INDEX_TOTAL_CODES["000986"] == "H00986"
    assert INDEX_TOTAL_CODES["932077"] == "932077CNY01"
    assert INDEX_TOTAL_CODES["931775"] == "931775CNY01"


def test_write_manifest(tmp_path):
    df = pd.DataFrame({"date": ["2026-01-01"], "close": [100.0]})
    out = tmp_path / "manifest.json"
    manifest = write_manifest(out, {"demo": df})
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["datasets"]["demo"]["rows"] == 1
    assert len(loaded["datasets"]["demo"]["sha256"]) == 64
    assert manifest["datasets"]["demo"]["columns"] == ["date", "close"]
