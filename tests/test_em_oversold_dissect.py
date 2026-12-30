"""Unit tests for pure statistical/inference helpers of em_oversold_dissect."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aql.analysis.em_oversold_dissect import (
    _week_mean_stats,
    bootstrap_diff,
    holm_adjust,
    nonoverlap_batch_stats,
    paired_cluster_boot_mean,
    trade_e_from_parts,
)


def test_trade_e_from_parts_hurdle_360_formula() -> None:
    nr, e_h = trade_e_from_parts(1000.0, 19000.0, 1000.0, 60)
    assert abs(nr - 0.05) < 1e-12
    assert abs(e_h - (0.05 - 0.10 * 60 / 360.0)) < 1e-12


def test_holm_step_down_monotonic_and_capped() -> None:
    p = [0.01, 0.04, 0.03, 0.8]
    adj = holm_adjust(p)
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> cummax 0.09, 0.8*1=0.8
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.8])
    adj2 = holm_adjust([0.9, 0.95])
    assert np.allclose(adj2, [1.0, 1.0])


def test_bootstrap_diff_seed_reproducible_and_paired() -> None:
    weeks = [f"2020-W{w:02d}" for w in range(1, 51)]
    rows_a, rows_b = [], []
    for i, w in enumerate(weeks):
        # A positive ~0.06, B slightly negative ~-0.01, 2 trades per week each
        for k in range(2):
            rows_a.append({"week_id": w, "E_hurdle": 0.06 + 0.001 * ((i + k) % 3), "cal_idx": i * 5 + k})
            rows_b.append({"week_id": w, "E_hurdle": -0.01 + 0.001 * ((i + k) % 3), "cal_idx": i * 5 + k})
    df_a, df_b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    r1 = bootstrap_diff(df_a, df_b, np.random.default_rng(42), n_boot=1000)
    r2 = bootstrap_diff(df_a, df_b, np.random.default_rng(42), n_boot=1000)
    assert r1 == r2, "bootstrap with same seed must be bit-identical"
    assert r1["diff_week_mean"] > 0.06
    assert r1["p_two_sided_week_mean"] < 0.01

    # Identical inputs -> diff == 0, non-significant
    r_same = bootstrap_diff(df_a, df_a.copy(), np.random.default_rng(42), n_boot=1000)
    assert abs(r_same["diff_week_mean"]) < 1e-15
    assert r_same["p_two_sided_week_mean"] > 0.5


def test_paired_cluster_boot_mean_positive_shift() -> None:
    d = np.full(80, 0.02) + np.linspace(-0.005, 0.005, 80)
    clusters = np.repeat([f"2021-W{w:02d}" for w in range(1, 41)], 2)
    res = paired_cluster_boot_mean(d, clusters, np.random.default_rng(42), n_boot=2000)
    assert abs(res["mean"] - float(d.mean())) < 1e-12
    assert res["n_clusters"] == 40 and res["n_paired"] == 80
    assert res["p_two_sided"] < 0.01


def test_nonoverlap_batch_grouping_and_week_mean_stats() -> None:
    # cal_idx 0..19 with h=10 -> batch 0 (0..9) and batch 1 (10..19)
    df_a = pd.DataFrame({
        "week_id": ["2020-W01"] * 5 + ["2020-W02"] * 5 + ["2020-W03"] * 5 + ["2020-W04"] * 5,
        "E_hurdle": [0.02] * 10 + [0.04] * 10,
        "cal_idx": np.arange(20),
    })
    nonov = nonoverlap_batch_stats(df_a, df_a.copy(), 10, np.random.default_rng(1), n_boot=500)
    assert nonov["A"]["n_nonempty_batches"] == 2
    assert abs(nonov["A"]["mean_batch_E"] - 0.03) < 1e-12
    wm, nwk = _week_mean_stats(df_a)
    # week means: W01=0.02, W02=0.02, W03=0.04, W04=0.04 -> mean = 0.03
    assert abs(wm - 0.03) < 1e-12 and nwk == 4
