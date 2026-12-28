from __future__ import annotations

from aql.analysis import r2_multi_signal_combo as C


def test_merge_signals_dedupes_by_code_and_date():
    sig = {
        "H3-MR-L": [
            {"signal_id": "H3-MR-L|H60|2020-01-03|000001", "code": "000001", "signal_date": "2020-01-03", "week_id": "2020-W01"},
            {"signal_id": "H3-MR-L|H60|2020-01-03|000002", "code": "000002", "signal_date": "2020-01-03", "week_id": "2020-W01"},
        ],
        "H3-A": [
            {"signal_id": "H3-A|H60|2020-01-03|000001", "code": "000001", "signal_date": "2020-01-03", "week_id": "2020-W01"},
            {"signal_id": "H3-A|H60|2020-02-07|000003", "code": "000003", "signal_date": "2020-02-07", "week_id": "2020-W06"},
        ],
    }
    out_h = {(v, 60): v2 for v, v2 in sig.items()}
    merged = C._merge_signals(out_h, ["H3-MR-L", "H3-A"])
    keys = [(s["code"], s["signal_date"]) for s in merged]
    assert len(merged) == 3
    assert len(set(keys)) == 3
    # 先出现的变体优先：000001 保留 H3-MR-L 的 signal_id
    first = [s for s in merged if s["code"] == "000001"][0]
    assert first["signal_id"].startswith("H3-MR-L|")


def test_combos_declared_and_cover_variants():
    keys = [c["key"] for c in C.COMBOS]
    assert keys[0] == "BASE_H3MR_L"
    assert "C1_MRL_A" in keys
    all_members = set()
    for c in C.COMBOS:
        all_members.update(c["members"])
    # 预先声明的组合只用冻结 H3 变体
    assert all_members <= set(C.SINGLE_VARIANTS)


def test_clean_handles_nan():
    import numpy as np

    out = C._clean({"a": float("nan"), "b": np.float64(1.5), "c": [np.int64(2)]})
    assert out["a"] is None
    assert out["b"] == 1.5
    assert out["c"] == [2]
