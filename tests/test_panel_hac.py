from __future__ import annotations

import math

import numpy as np
import pandas as pd

from aql.analysis.module_c import _design, _norm_p, _ols_cluster
from aql.analysis.panel_hac import hh_bh_fdr_for_panel, hh_coef_summary, ols_overlap_hh


def test_ols_overlap_hh_iid_close_to_ols_se():
    rng = np.random.default_rng(11)
    rows = []
    for t in range(120):
        for j in range(10):
            x1 = float(rng.normal())
            y = 0.02 + 0.01 * x1 + float(rng.normal(0, 0.02))
            rows.append({"industry": f"801{j:03d}", "week_idx": t, "year": 2022 + t // 52, "x1": x1, "y": y})
    df = pd.DataFrame(rows)
    fit_hh = ols_overlap_hh(df, ["x1"], "y", h_days=60)
    s = hh_coef_summary(fit_hh, "x1")
    # Under i.i.d. errors, overlap-kernel SE with W=12 sums correlated weights of near-zero autocovariances;
    # it should remain on the same order of magnitude as plain OLS SE (within factor ~2.5) and not absurdly small.
    X, _ = _design(df, ["x1"])
    ols_se = math.sqrt(float(np.linalg.pinv(X.T @ X)[1, 1]) * np.var(df["y"] - X @ np.linalg.pinv(X.T @ X) @ (X.T @ df["y"].to_numpy())))
    assert 0.4 * ols_se < s["se_hh"] < 2.5 * ols_se
    assert 0 < s["p_hh"] <= 1.0


def test_hh_size_calibration_under_overlapping_errors():
    # Simulate a persistent regressor x_t and MA(W) overlapping errors with zero true beta.
    # HH overlap SE should have much lower false positive rate than naive week clustering.
    rng = np.random.default_rng(2026)
    W = 12
    G = 242
    K = 20
    rej_hh, rej_cl = 0, 0
    n_sim = 80
    for s in range(n_sim):
        # persistent AR(1) regressor per industry-week
        x = np.zeros((G, K))
        for t in range(G):
            shock = rng.normal(size=K) * 0.3
            x[t] = (0.85 * x[t - 1] + shock) if t > 0 else shock
        # MA(W) overlapping shocks
        u = rng.normal(size=(G + W, K)) @ np.linalg.cholesky(np.eye(K) * 0.0004 + np.ones((K, K)) * 0.0002)
        cs = np.cumsum(np.vstack([np.zeros((1, K)), u]), axis=0)
        e = (cs[W : W + G] - cs[0:G]) / math.sqrt(W)
        rows = []
        for t in range(G):
            for j in range(K):
                rows.append(
                    {
                        "industry": f"801{j:03d}",
                        "week_idx": t,
                        "year": 2022 + t // 52,
                        "x1": float(x[t, j]),
                        "y": float(e[t, j]),
                    }
                )
        df = pd.DataFrame(rows)
        fit_hh = ols_overlap_hh(df, ["x1"], "y", h_days=60)
        if abs(fit_hh["beta"][1] / fit_hh["se_hh"][1]) > 1.96:
            rej_hh += 1
        X, _ = _design(df, ["x1"])
        fit_cl = _ols_cluster(X, df["y"].to_numpy(), df["week_idx"].to_numpy())
        t_cl = fit_cl["beta"][1] / fit_cl["se"][1]
        if abs(t_cl) > 1.96:
            rej_cl += 1
    rate_hh = rej_hh / n_sim
    rate_cl = rej_cl / n_sim
    assert rate_hh < 0.12, f"HH size too high: {rate_hh}"
    assert rate_hh < rate_cl * 0.45, f"expected naive cluster to over-reject strongly: hh={rate_hh}, cl={rate_cl}"


def test_hh_bh_fdr_for_panel_outputs_q_values():
    rng = np.random.default_rng(5)
    rows = []
    for w in range(60):
        for j in range(8):
            d = 1.0 if (w % 15 < 2) else 0.0
            osr = float(rng.uniform(0, 0.4))
            rev = float(rng.uniform(0.2, 0.8))
            rows.append(
                {
                    "industry": f"8010{j:02d}",
                    "week_id": f"{2022 + w // 52}-W{(w % 52) + 1:02d}",
                    "week_idx": w,
                    "year": 2022 + w // 52,
                    "h": 60,
                    "ret_rel": 0.02 * d + float(rng.normal(0, 0.03)),
                    "rsi14": 25.0 if d else 50.0,
                    "rsi14_resid": 25.0 if d else 50.0,
                    "vol120": 0.25,
                    "regime_bin": 1.0,
                    "D": d,
                    "D_resid": d,
                    "vol_high": 0.0,
                    "vol_low": 1.0,
                    "D_high": 0.0,
                    "D_low": d,
                    "os_ratio": osr,
                    "rev_ratio": rev,
                    "D_x_OS": d * osr,
                    "D_x_Rev": d * rev,
                }
            )
    panel = pd.DataFrame(rows)
    out = hh_bh_fdr_for_panel(panel)
    for hyp in ("IDX-0", "IDX-V", "IDX-3", "IDX-1", "IDX-2", "IDX-2R"):
        assert hyp in out
        assert "bh_q_hh" in out[hyp]
        q = out[hyp]["bh_q_hh"]
        assert q is None or (0.0 <= q <= 1.0)
