from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aql.analysis.module_c_csi_hh_review import classify_segment_h, hh_for_csi_panel


def _synth_panel(n_w=80, n_ind=8, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_w):
        for j in range(n_ind):
            d = 1.0 if (w % 25 < 3 and j < 4) else 0.0
            dr = 1.0 if (w % 25 < 4 and j >= 2 and j < 6) else 0.0
            dt = pd.Timestamp("2020-01-03") + pd.Timedelta(days=7 * w)
            rows.append(
                {
                    "industry": f"{986 + j:06d}",
                    "week_id": dt.strftime("%G-W%V"),
                    "week_idx": w,
                    "date": dt,
                    "year": dt.year,
                    "ret_rel": 0.03 * dr + float(rng.normal(0, 0.03)),
                    "rsi14": 25.0 if d else 50.0,
                    "rsi14_resid": 25.0 if dr else 50.0,
                    "vol120": 0.25,
                    "regime_bin": 1.0,
                    "D": d,
                    "D_resid": dr,
                    "vol_high": 1.0 if j >= 5 else 0.0,
                    "vol_low": 1.0 if j < 3 else 0.0,
                    "D_high": d * (1.0 if j >= 5 else 0.0),
                    "D_low": d * (1.0 if j < 3 else 0.0),
                }
            )
    return pd.DataFrame(rows)


def test_hh_for_csi_panel_and_labels():
    panel = _synth_panel()
    hh = hh_for_csi_panel(panel, h=60)
    assert hh["n_obs_complete"] == len(panel)
    assert hh["actual_signal_date_min"] == "2020-01-03"
    for hyp in ("IDX-0", "IDX-3", "IDX-V"):
        assert "bh_q_hh" in hh[hyp]
        q = hh[hyp]["bh_q_hh"]
        assert q is None or (0.0 <= q <= 1.0)
    # D_resid has true +3% signal -> HH coef should be positive
    assert hh["IDX-3"]["hh"]["coef"] > 0

    naive_fake = {
        "IDX-0": {"bh_q": 0.5},
        "IDX-3": {"bh_q": 0.01},
        "IDX-V": {"bh_q": 0.5},
    }
    labels = classify_segment_h(hh, naive_fake)
    assert set(labels.keys()) == {"IDX-0", "IDX-3", "IDX-V"}
    assert "IDX-3" in labels and isinstance(labels["IDX-3"], str)


@pytest.mark.skipif(
    not Path("reports/module_c_csi_hh_review_v1/module_c_csi_hh_review.json").exists(),
    reason="generated review report not present",
)
def test_generated_review_report_has_zero_parity_drift():
    r = json.loads(Path("reports/module_c_csi_hh_review_v1/module_c_csi_hh_review.json").read_text(encoding="utf-8"))
    assert r["parity_check"]["passed"] is True
    assert r["parity_check"]["max_abs_coef_diff_all"] == 0.0
    # Original frozen S2 H60 window is short (24 clusters) and only covers 2022 H2 after warm-up
    assert r["segments"]["S2"]["hh_by_h"]["60"]["n_weeks"] == 24
    assert r["segments"]["S2"]["hh_by_h"]["60"]["actual_signal_date_min"] >= "2022-06-01"
