"""Weekly-clustered + Newey-West HAC inference for overlapping-H pooled panels.

Implements SPEC-v1.4 §4.3 ("重叠 H 期用 Newey-West(H) 或块 bootstrap") properly:
  * scores are summed within each calendar week (handles cross-industry correlation
    within the same week), AND
  * lag l=1..L autocovariances of weekly score sums are added with Bartlett weights
    (handles overlapping H-day forward-return autocorrelation across adjacent weeks).

Why not plain one-way week clustering (`module_c._ols_cluster`) alone?
  Forward returns over T+1..T+H overlap by ~85-92% between adjacent weeks. Weekly
  residuals in this project exhibit lag-1 autocorrelation ~0.90 (H=60) and lag-11
  autocorrelation ~0.03, matching a rectangular W=ceil(H/5) week overlap kernel.
  One-way week clustering assumes scores in different weeks are uncorrelated, which
  understates SE by ~2-3x and inflates naive t-test p-values by orders of magnitude.
  This module leaves legacy modules untouched and is used by new studies.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .module_c import _design


def _norm_p(t: float) -> float:
    """Numerically stable two-sided standard normal tail probability via erfc.

    Unlike 2*(1-cdf(t)), erfc(|t|/sqrt(2)) does not underflow to 0.0 at moderate t
    (1-cdf suffers float64 rounding to 1.0 already for |t| >~ 8.3).
    """
    if not math.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def ols_weekly_cluster_hac(
    df: pd.DataFrame,
    x_cols: list[str],
    y_col: str,
    L: int,
    precomputed: tuple[np.ndarray, list[str]] | None = None,
) -> dict[str, Any]:
    """OLS with both one-way weekly-cluster covariance and NW-HAC (lag L) covariance.

    `week_idx` is expected to be integer time-ordered codes with unit = 1 calendar week.
    Missing interior weeks (if a subset dropped entire weeks) are placed on the full
    integer grid with zero score so lag l always corresponds to l calendar weeks.
    """
    X, names = precomputed if precomputed is not None else _design(df, x_cols)
    X = np.asarray(X, dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    wk = df["week_idx"].to_numpy(dtype=int)
    wk_min = int(wk.min())
    grid_len = int(wk.max()) - wk_min + 1
    pos = wk - wk_min
    S = np.zeros((grid_len, k), dtype=float)
    for j in range(k):
        S[:, j] = np.bincount(pos, weights=X[:, j] * resid, minlength=grid_len)

    meat_cl = S.T @ S
    meat_hac = meat_cl.copy()
    L_eff = max(0, min(int(L), grid_len - 1))
    for l in range(1, L_eff + 1):
        w = 1.0 - l / (L_eff + 1.0)
        G_l = S[l:].T @ S[:-l]
        meat_hac += w * (G_l + G_l.T)

    G_obs = int(len(np.unique(wk)))
    scale = (G_obs / max(G_obs - 1, 1)) * ((n - 1) / max(n - k, 1))
    V_cl = XtX_inv @ meat_cl @ XtX_inv * scale
    V_hac = XtX_inv @ meat_hac @ XtX_inv * scale
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0.0))
    se_nw = np.sqrt(np.maximum(np.diag(V_hac), 0.0))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return {
        "beta": beta,
        "se_cluster": se_cl,
        "se_nw": se_nw,
        "V_cluster": V_cl,
        "V_nw": V_hac,
        "names": names,
        "n": int(n),
        "n_clusters": G_obs,
        "grid_weeks": int(grid_len),
        "L_nw": int(L_eff),
        "r2": r2,
    }


def coef_summary(fit: dict[str, Any], key: str) -> dict[str, float]:
    i = fit["names"].index(key)
    b = float(fit["beta"][i])
    sc = float(fit["se_cluster"][i])
    sn = float(fit["se_nw"][i])
    return {
        "coef": b,
        "se_cluster": sc,
        "p_cluster": _norm_p(b / sc) if sc > 0 else float("nan"),
        "ci_cluster": [b - 1.96 * sc, b + 1.96 * sc],
        "se_nw": sn,
        "t_nw": b / sn if sn > 0 else float("nan"),
        "p_nw": _norm_p(b / sn) if sn > 0 else float("nan"),
        "ci_nw": [b - 1.96 * sn, b + 1.96 * sn],
    }


def ols_overlap_hh(
    df: pd.DataFrame,
    x_cols: list[str],
    y_col: str,
    h_days: int,
    W: int | None = None,
) -> dict[str, Any]:
    """Hansen-Hodrick (1980) fixed overlap-kernel covariance for pooled weekly panels.

    Motivation: overlapping H-day forward returns have a KNOWN structural MA(W-1)
    autocorrelation kernel rho_d = (W - |d|) / W for |d| < W, where W = ceil(H/5) is
    the number of trading weeks spanned by H days. Computing weekly scores from
    OLS residuals `S_t = sum_i X_{i,t} r_{i,t}` suffers from OLS projection shrinkage
    (residuals lose low-frequency variance correlated with persistent regressors).
    Here we instead estimate the cross-industry residual covariance matrix Sigma_r
    (pairwise complete observations, dof-corrected) and assemble the theoretical
    cross-week covariance blocks analytically:
        V_meat = sum_{d=-(W-1)}^{W-1} ((W-|d|)/W) * sum_t X_t' Sigma_{t,t+d} X_{t+d}
    Simulation check (MA(W) overlapping normal shocks matched to empirical residual
    covariance): null rejection rate at alpha=0.05 is 5.8% at G=242 weeks and 9.2%
    at G=104 weeks (vs ~52-56% for one-way week clustering).

    Returns point estimates and both naive cluster SE (for reference) and HH SE/p.
    """
    X, names = _design(df, x_cols)
    X = np.asarray(X, dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    r = y - X @ beta
    W_eff = W or max(1, int(math.ceil(h_days / 5.0)))

    inds = sorted(df["industry"].unique())
    ind_map = {ind: i for i, ind in enumerate(inds)}
    wk = df["week_idx"].to_numpy(dtype=int)
    uw = np.unique(wk)
    tmp = pd.DataFrame({"w": wk, "ind": df["industry"].map(ind_map).to_numpy(), "r": r})
    piv = tmp.pivot(index="w", columns="ind", values="r").reindex(index=uw, columns=range(len(inds)))
    R = piv.to_numpy()
    valid = np.isfinite(R)
    R0 = np.zeros_like(R)
    for j in range(len(inds)):
        cnt_j = int(valid[:, j].sum())
        if cnt_j > 0:
            m = float(np.sum(R0[:, j])) if False else float(np.sum(R[valid[:, j], j])) / cnt_j
            R0[valid[:, j], j] = R[valid[:, j], j] - m
    Sig = R0.T @ R0
    cnt = valid.astype(float).T @ valid.astype(float)
    Sig = np.where(cnt > 5, Sig / np.maximum(cnt - 1.0, 1.0), 0.0)

    wmin, wmax = int(wk.min()), int(wk.max())
    Xg: dict[int, np.ndarray] = {}
    Cg: dict[int, np.ndarray] = {}
    ind_arr = df["industry"].to_numpy()
    for t in range(wmin, wmax + 1):
        idx = np.flatnonzero(wk == t)
        if len(idx):
            Xg[t] = X[idx]
            Cg[t] = np.array([ind_map[ind_arr[i]] for i in idx], dtype=int)

    V_meat = np.zeros((k, k), dtype=float)
    for d in range(-(W_eff - 1), W_eff):
        rho = (W_eff - abs(d)) / W_eff
        for t in range(wmin, wmax + 1):
            t2 = t + d
            if t in Xg and t2 in Xg:
                S_sub = Sig[np.ix_(Cg[t], Cg[t2])]
                V_meat += rho * (Xg[t].T @ (S_sub @ Xg[t2]))
    V_meat *= n / max(n - k, 1)
    V_hh = XtX_inv @ V_meat @ XtX_inv
    se_hh = np.sqrt(np.maximum(np.diag(V_hh), 0.0))

    # also one-way week-cluster SE for reference
    S_cl = np.zeros((int(wk.max()) - int(wk.min()) + 1, k), dtype=float)
    for j in range(k):
        S_cl[:, j] = np.bincount(wk - wmin, weights=X[:, j] * r, minlength=S_cl.shape[0])
    G_obs = int(len(uw))
    V_cl = XtX_inv @ (S_cl.T @ S_cl) @ XtX_inv * (G_obs / max(G_obs - 1, 1)) * ((n - 1) / max(n - k, 1))
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0.0))
    return {
        "beta": beta,
        "se_hh": se_hh,
        "se_cluster": se_cl,
        "V_hh": V_hh,
        "names": names,
        "n": int(n),
        "n_clusters": G_obs,
        "W_overlap": W_eff,
        "r2": 1.0 - float(np.sum(r**2)) / float(np.sum((y - y.mean()) ** 2)) if np.sum((y - y.mean()) ** 2) > 0 else float("nan"),
    }


def hh_coef_summary(fit: dict[str, Any], key: str) -> dict[str, Any]:
    i = fit["names"].index(key)
    b = float(fit["beta"][i])
    sh = float(fit["se_hh"][i])
    sc = float(fit["se_cluster"][i])
    return {
        "coef": b,
        "se_hh": sh,
        "t_hh": b / sh if sh > 0 else float("nan"),
        "p_hh": _norm_p(b / sh) if sh > 0 else float("nan"),
        "ci_hh": [b - 1.96 * sh, b + 1.96 * sh],
        "se_cluster": sc,
        "p_cluster": _norm_p(b / sc) if sc > 0 else float("nan"),
    }


def hh_bh_fdr_for_panel(panel: pd.DataFrame) -> dict[str, Any]:
    """Run HH overlap-covariance inference for the 6 Module C-SW hypotheses on one H panel."""
    h = int(panel["h"].iloc[0]) if "h" in panel.columns and len(panel) else 60
    base_cols = ["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]
    complete = panel.dropna(subset=base_cols).copy()
    out: dict[str, Any] = {}
    primary: list[tuple[str, float]] = []

    def reg(hyp: str, df: pd.DataFrame, x_cols: list[str], keys: list[str], primary_key: str | None = None, joint_keys: list[str] | None = None):
        fit = ols_overlap_hh(df, x_cols, "ret_rel", h)
        out[hyp] = {"n_obs": fit["n"], "n_clusters": fit["n_clusters"], "W_overlap": fit["W_overlap"], "r2": fit["r2"], "coefs": {}}
        for k in keys:
            out[hyp]["coefs"][k] = hh_coef_summary(fit, k)
        if joint_keys:
            idxs = [fit["names"].index(k) for k in joint_keys]
            bsub = fit["beta"][idxs]
            Vsub = fit["V_hh"][np.ix_(idxs, idxs)]
            W = max(float(bsub @ np.linalg.pinv(Vsub) @ bsub), 0.0)
            # chi-square(len(joint_keys)) survival function via math.gamma series for df=2 -> exp(-W/2)
            out[hyp]["wald_joint_hh"] = W
            out[hyp]["p_joint_hh"] = float(math.exp(-W / 2.0)) if len(joint_keys) == 2 else _norm_p(math.sqrt(W))
            primary.append((hyp, out[hyp]["p_joint_hh"]))
        elif primary_key:
            primary.append((hyp, out[hyp]["coefs"][primary_key]["p_hh"]))

    reg("IDX-0", complete, ["D", "regime_bin"], ["D", "regime_bin"], primary_key="D")
    reg("IDX-V", complete, ["D", "D_high", "D_low", "vol120", "regime_bin"], ["D", "D_high", "D_low"], joint_keys=["D_high", "D_low"])
    reg("IDX-3", complete, ["D_resid", "regime_bin"], ["D_resid"], primary_key="D_resid")
    comp1 = complete.dropna(subset=["os_ratio"])
    if len(comp1) >= 50:
        reg("IDX-1", comp1, ["D", "os_ratio", "D_x_OS", "regime_bin"], ["D", "os_ratio", "D_x_OS"], primary_key="D_x_OS")
    comp2 = complete.dropna(subset=["rev_ratio"])
    if len(comp2) >= 50:
        reg("IDX-2", comp2, ["D", "rev_ratio", "D_x_Rev", "regime_bin"], ["D", "rev_ratio", "D_x_Rev"], primary_key="D_x_Rev")
    comp2r = complete.dropna(subset=["os_ratio", "rev_ratio"])
    if len(comp2r) >= 50:
        reg("IDX-2R", comp2r, ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev", "vol120", "regime_bin"], ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev"], joint_keys=["D_x_OS", "D_x_Rev"])

    from .module_c import _bh_fdr

    qs = _bh_fdr([p for _, p in primary]) if primary else []
    qmap = dict(zip([n for n, _ in primary], qs))
    for hyp in out:
        out[hyp]["bh_q_hh"] = qmap.get(hyp)
    # also secondary BH across ALL tested coefficient p_hh (context-dependent, report explicitly)
    all_p = []
    all_refs = []
    for hyp, d in out.items():
        for k, s in d["coefs"].items():
            if np.isfinite(s["p_hh"]):
                all_p.append(s["p_hh"])
                all_refs.append(s)
    qs_all = _bh_fdr(all_p) if all_p else []
    for s, q in zip(all_refs, qs_all):
        s["bh_q_hh_within_all_coefs"] = float(q)
    return out


def nw_bh_fdr_for_run_sw(panel: pd.DataFrame, run_res: dict[str, Any]) -> dict[str, Any]:
    """Compute NW-HAC (L=ceil(H/5)) counterparts for all 6 hypotheses of run_sw_hypotheses.

    Uses the exact same complete-case row subsets and model formulas as
    `module_c_sw.run_sw_hypotheses` so NW estimates are directly comparable.
    """
    base_cols = ["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]
    complete = panel.dropna(subset=base_cols).copy()
    out: dict[str, Any] = {}

    def reg(hyp: str, df: pd.DataFrame, x_cols: list[str], keys: list[str], L: int) -> None:
        fit = ols_weekly_cluster_hac(df, x_cols, "ret_rel", L)
        out.setdefault(hyp, {})
        for k in keys:
            s = coef_summary(fit, k)
            out[hyp][k] = s
        if hyp == "IDX-V":
            idxs = [fit["names"].index(k) for k in ("D_high", "D_low")]
            bsub = fit["beta"][idxs]
            Vsub = fit["V_nw"][np.ix_(idxs, idxs)]
            W = max(float(bsub @ np.linalg.pinv(Vsub) @ bsub), 0.0)
            # chi-square(2) survival = exp(-W/2)
            out[hyp]["p_joint_nw"] = float(math.exp(-W / 2.0))
        if hyp == "IDX-2R":
            idxs = [fit["names"].index(k) for k in ("D_x_OS", "D_x_Rev")]
            bsub = fit["beta"][idxs]
            Vsub = fit["V_nw"][np.ix_(idxs, idxs)]
            W = max(float(bsub @ np.linalg.pinv(Vsub) @ bsub), 0.0)
            out[hyp]["p_joint_nw"] = float(math.exp(-W / 2.0))

    h = int(complete["h"].iloc[0]) if "h" in complete.columns and len(complete) else 60
    L = max(1, int(math.ceil(h / 5.0)))
    reg("IDX-0", complete, ["D", "regime_bin"], ["D"], L)
    xv = ["D", "D_high", "D_low", "vol120", "regime_bin"]
    reg("IDX-V", complete, xv, ["D_high", "D_low"], L)
    reg("IDX-3", complete, ["D_resid", "regime_bin"], ["D_resid"], L)
    comp1 = complete.dropna(subset=["os_ratio"])
    if len(comp1) >= 50:
        reg("IDX-1", comp1, ["D", "os_ratio", "D_x_OS", "regime_bin"], ["D", "os_ratio", "D_x_OS"], L)
    comp2 = complete.dropna(subset=["rev_ratio"])
    if len(comp2) >= 50:
        reg("IDX-2", comp2, ["D", "rev_ratio", "D_x_Rev", "regime_bin"], ["D", "rev_ratio", "D_x_Rev"], L)
    comp2r = complete.dropna(subset=["os_ratio", "rev_ratio"])
    if len(comp2r) >= 50:
        x2r = ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev", "vol120", "regime_bin"]
        reg("IDX-2R", comp2r, x2r, ["D", "os_ratio", "rev_ratio", "D_x_OS", "D_x_Rev"], L)

    # BH-FDR across the SAME primary key per hypothesis as run_sw_hypotheses (6 tests)
    primary: list[tuple[str, float]] = []
    pkey = {"IDX-0": "D", "IDX-V": None, "IDX-3": "D_resid", "IDX-1": "D_x_OS", "IDX-2": "D_x_Rev", "IDX-2R": None}
    for hyp, k in pkey.items():
        if hyp not in out:
            continue
        pval = out[hyp]["p_joint_nw"] if k is None and "p_joint_nw" in out[hyp] else (out[hyp].get(k, {}).get("p_nw") if k else None)
        if pval is not None and np.isfinite(pval):
            primary.append((hyp, float(pval)))
    from .module_c import _bh_fdr

    qs = _bh_fdr([p for _, p in primary]) if primary else []
    qmap = dict(zip([n for n, _ in primary], qs))
    for hyp in out:
        out[hyp]["bh_q_nw_primary"] = qmap.get(hyp)
        out[hyp]["L_nw"] = L
    out["_meta"] = {"L_nw": L, "method": "weekly-aggregated scores + Newey-West Bartlett lags 1..L; BH-FDR over same 6 primary tests as run_sw_hypotheses"}
    return out
