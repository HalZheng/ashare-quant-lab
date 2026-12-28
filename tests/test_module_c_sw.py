from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from aql.analysis.module_c_sw import build_membership_table, run_sw_hypotheses


def _write_sw_dir(tmp_path: Path) -> Path:
    sw = tmp_path / "sw"
    sw.mkdir()
    mem = pd.DataFrame(
        {
            "symbol": ["000001", "000002", "600001"],
            "start_date": ["2021-07-30", "2014-02-21", "2021-07-30"],
            "industry_code": ["430101", "410101", "430101"],
            "l1_code": ["801780", None, "801010"],
            "taxonomy_clean": [True, False, True],
        }
    )
    comp = pd.DataFrame({"symbol": ["000001", "000002", "600001", "600002"], "l1_code": ["801780", "801010", "801010", "801120"]})
    mem.to_parquet(sw / "membership_mapped.parquet", index=False)
    comp.to_parquet(sw / "components.parquet", index=False)
    return sw


def test_build_membership_clean_and_fallback(tmp_path):
    sw = _write_sw_dir(tmp_path)
    panel_codes = {"000001", "000002", "600001", "600002", "600003"}
    table, stats = build_membership_table(sw, panel_codes)
    assert stats["clean_symbols"] == 2  # 000001, 600001
    assert stats["fallback_current_component_symbols"] == 2  # 000002, 600002 (no clean row)
    assert stats["unmapped_panel_symbols"] == 1  # 600003
    assert set(table["symbol"]) == {"000001", "000002", "600001", "600002"}
    fb = table[table["symbol"] == "000002"].iloc[0]
    assert fb["l1_code"] == "801010" and fb["start_date"] == pd.Timestamp("2021-12-13")


def _synthetic_panel(seed=0, n_weeks=30, n_ind=8, breadth=True):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_weeks):
        for j in range(n_ind):
            d = float(rng.integers(0, 2))
            vol120 = float(rng.uniform(0.1, 0.5))
            vol_high = 1.0 if vol120 > 0.35 else 0.0
            vol_low = 1.0 if vol120 < 0.2 else 0.0
            osr = float(rng.uniform(0.0, 0.4)) if breadth else np.nan
            rev = float(rng.uniform(0.2, 0.9)) if breadth else np.nan
            ret = 0.001 * d + 0.01 * rng.normal()
            rows.append(
                {
                    "industry": f"8010{j:02d}",
                    "week_id": f"2022-W{w:02d}",
                    "week_idx": w,
                    "year": 2022,
                    "ret_rel": ret,
                    "rsi14": 25.0 if d else 50.0,
                    "rsi14_resid": 25.0 if d else 50.0,
                    "vol120": vol120,
                    "regime_bin": 1.0,
                    "vol_high": vol_high,
                    "vol_low": vol_low,
                    "D": d,
                    "D_resid": d,
                    "D_high": d * vol_high,
                    "D_low": d * vol_low,
                    "os_ratio": osr,
                    "rev_ratio": rev,
                    "D_x_OS": d * osr,
                    "D_x_Rev": d * rev,
                }
            )
    return pd.DataFrame(rows)


def test_run_sw_hypotheses_testable_with_breadth():
    panel = _synthetic_panel(breadth=True)
    res = run_sw_hypotheses(panel, h=5, n_boot=20, seed=1)
    assert res["n_obs_complete"] == len(panel)
    assert res["n_weeks"] == 30
    for k in ("IDX-0", "IDX-V", "IDX-3", "IDX-1", "IDX-2", "IDX-2R"):
        assert k in res
    assert res["IDX-1"]["status"] == "tested"
    assert res["IDX-2"]["status"] == "tested"
    assert res["IDX-2R"]["status"] == "tested"
    assert "bh_q" in res["IDX-0"]
    assert res["IDX-2R"]["p_joint"] is not None and 0.0 <= res["IDX-2R"]["p_joint"] <= 1.0
    assert res["IDX-1"]["n_obs"] == len(panel)


def test_run_sw_hypotheses_breadth_unstable_marks_untestable():
    panel = _synthetic_panel(breadth=False)
    res = run_sw_hypotheses(panel, h=5, n_boot=20, seed=2)
    for k in ("IDX-1", "IDX-2", "IDX-2R"):
        assert res[k]["status"] == "Untestable"
    assert res["IDX-0"]["n_obs"] == len(panel)
