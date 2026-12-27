from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ..data.loaders import load_total_return_index_cached
from .module_a_eval import _fmt, _jsonable
from .power import rsi_wilder

CODE_VERSION = "aql.module_c.v1.4.0"
OLD_CODES = ["000986", "000987", "000988", "000989", "000990", "000991", "000992", "000993", "000994", "000995"]
NEW_CODES = [f"9320{i}" for i in range(77, 87)] + ["931775"]
SEGMENTS = {
    "S1": {"start": "2011-08-02", "end": "2021-12-10", "codes": OLD_CODES, "role": "main"},
    "S2": {"start": "2021-12-13", "end": "2023-03-10", "codes": OLD_CODES + ["931775"], "role": "main"},
    "S3": {"start": "2023-03-13", "end": "2026-12-25", "codes": NEW_CODES, "role": "exploratory"},
}


def _norm_p(t: float) -> float:
    if not np.isfinite(t):
        return float("nan")
    return float(2.0 * (1.0 - NormalDist().cdf(abs(t))))


def _ols_cluster(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """OLS with one-way cluster-robust covariance (CR1 small-sample correction)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    scores = np.zeros((G, k), dtype=float)
    for j in range(k):
        scores[:, j] = np.bincount(inv, weights=X[:, j] * resid, minlength=G)
    meat = scores.T @ scores
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = XtX_inv @ meat @ XtX_inv * scale
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta, "se": se, "V": V, "r2": r2, "n": n, "n_clusters": G, "XtX_inv": XtX_inv}


def _design(df: pd.DataFrame, x_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    ind = pd.get_dummies(df["industry"], prefix="ind", drop_first=True, dtype=float)
    yr = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    parts = [np.ones((len(df), 1)), df[x_cols].to_numpy(dtype=float), ind.to_numpy(dtype=float), yr.to_numpy(dtype=float)]
    names = ["const"] + x_cols + list(ind.columns) + list(yr.columns)
    return np.column_stack(parts), names


def _block_bootstrap(
    df: pd.DataFrame,
    x_cols: list[str],
    y_col: str,
    key_cols: list[str],
    h: int,
    n_boot: int,
    seed: int,
) -> dict[str, list[float]]:
    weeks = np.sort(df["week_idx"].unique())
    block_len = max(1, int(math.ceil(h / 5.0)))
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {c: [] for c in key_cols}
    week_to_rows = {w: df.index[df["week_idx"] == w].to_numpy() for w in weeks}
    n_weeks = len(weeks)
    for _ in range(n_boot):
        picked: list[int] = []
        while len(picked) < n_weeks:
            start = int(rng.integers(0, n_weeks))
            picked.extend(weeks[(start + np.arange(block_len)) % n_weeks].tolist())
        picked = picked[:n_weeks]
        idx = np.concatenate([week_to_rows[w] for w in picked if w in week_to_rows])
        sub = df.loc[idx]
        if len(sub) < 50:
            continue
        X, names = _design(sub, x_cols)
        y = sub[y_col].to_numpy(dtype=float)
        beta = np.linalg.pinv(X.T @ X) @ (X.T @ y)
        for c in key_cols:
            out[c].append(float(beta[names.index(c)]))
    return out


def _bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    m = len(arr)
    order = np.argsort(arr)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, arr[idx] * m / rank)
        q[idx] = val
        prev = val
    return q.tolist()


def _effective_tests(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    sub = df[cols].dropna()
    if len(sub) < 10:
        return {"n": int(len(sub)), "eigenvalues": [], "n_effective": 0}
    sub = sub.loc[:, sub.std(ddof=0) > 0]
    if sub.shape[1] < 2:
        return {"n": int(len(sub)), "eigenvalues": [1.0] if sub.shape[1] else [], "n_effective": int(sub.shape[1])}
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(sub.to_numpy(dtype=float), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eig = np.linalg.eigvalsh(corr)[::-1]
    return {"n": int(len(sub)), "eigenvalues": [float(x) for x in eig], "n_effective": int((eig > 1.0).sum())}


def build_weekly_base(segment: str, start: str, end: str, codes: list[str], broad: pd.DataFrame, regime: pd.DataFrame, hs: list[int]) -> tuple[dict[int, pd.DataFrame], list[dict]]:
    """Build industry-week base panel and per-H panels with forward returns."""
    base_rows = []
    industry_daily: dict[str, pd.DataFrame] = {}
    coverage = []
    for code in codes:
        try:
            ind = load_total_return_index_cached(code, start="20110802", end="20261231")
        except Exception as exc:
            coverage.append({"code": code, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        ind["date"] = pd.to_datetime(ind["date"]).astype("datetime64[ns]")
        ind = ind[(ind["date"] >= pd.Timestamp(start)) & (ind["date"] <= pd.Timestamp(end))].sort_values("date").reset_index(drop=True)
        if len(ind) < 150:
            coverage.append({"code": code, "ok": False, "error": f"insufficient rows {len(ind)}"})
            continue
        df = ind[["date", "close"]].merge(broad[["date", "close"]], on="date", how="inner", suffixes=("_ind", "_broad")).sort_values("date").reset_index(drop=True)
        df["r_ind"] = df["close_ind"].pct_change()
        df["r_broad"] = df["close_broad"].pct_change()
        w = 120
        cov = df["r_ind"].rolling(w).cov(df["r_broad"]).shift(1)
        var = df["r_broad"].rolling(w).var().shift(1)
        beta = cov / var
        alpha = df["r_ind"].rolling(w).mean().shift(1) - beta * df["r_broad"].rolling(w).mean().shift(1)
        resid = df["r_ind"] - alpha - beta * df["r_broad"]
        df["resid_index"] = (1.0 + resid.fillna(0.0)).cumprod()
        df["vol120"] = df["r_ind"].rolling(120).std() * math.sqrt(242)
        iso = df["date"].dt.isocalendar()
        df["iy"] = iso.year.to_numpy()
        df["iw"] = iso.week.to_numpy()
        wdf = df.groupby(["iy", "iw"], as_index=False).tail(1).sort_values("date").reset_index(drop=True)
        wdf["week_id"] = [f"{int(y)}-W{int(ww):02d}" for y, ww in zip(wdf["iy"], wdf["iw"])]
        wdf["rsi14"] = rsi_wilder(wdf["close_ind"], 14)
        wdf["rsi14_resid"] = rsi_wilder(wdf["resid_index"], 14)
        wdf["daily_pos"] = wdf.index  # wdf is tail rows in same order as df? compute via searchsorted
        wdf["daily_pos"] = np.searchsorted(df["date"].to_numpy(), wdf["date"].to_numpy())
        wdf["industry"] = code
        industry_daily[code] = df
        base_rows.append(wdf[["industry", "week_id", "date", "daily_pos", "rsi14", "rsi14_resid", "vol120"]])
        coverage.append({"code": code, "ok": True, "rows": int(len(df)), "weeks": int(len(wdf)), "start": str(df["date"].iloc[0].date()), "end": str(df["date"].iloc[-1].date())})
    if not base_rows:
        return {h: pd.DataFrame() for h in hs}, coverage
    base = pd.concat(base_rows, ignore_index=True)
    base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
    # regime at week date (asof)
    reg = regime[["date", "regime"]].copy()
    reg["date"] = pd.to_datetime(reg["date"]).astype("datetime64[ns]")
    base = pd.merge_asof(base.sort_values("date"), reg.sort_values("date"), on="date", direction="backward")
    base["regime_bin"] = np.where(base["regime"] == "ABOVE", 1.0, np.where(base["regime"] == "BELOW", 0.0, np.nan))
    base["year"] = base["date"].dt.year
    # vol terciles per week (cross-sectional rank among industries)
    base["vol_tercile"] = base.groupby("week_id")["vol120"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.notna().sum() >= 3 else pd.Series(1, index=s.index)
    )
    base["vol_high"] = (base["vol_tercile"] == 2).astype(float)
    base["vol_low"] = (base["vol_tercile"] == 0).astype(float)
    panels: dict[int, pd.DataFrame] = {}
    for h in hs:
        rows = []
        for code, g in base.groupby("industry", sort=False):
            df = industry_daily[code]
            closes = df["close_ind"].to_numpy(dtype=float)
            bcloses = df["close_broad"].to_numpy(dtype=float)
            for _, r in g.iterrows():
                idx = int(r["daily_pos"])
                entry_idx = idx + 1
                exit_idx = idx + 1 + h
                if exit_idx >= len(closes):
                    continue
                ret_abs = float(closes[exit_idx] / closes[entry_idx] - 1.0)
                ret_broad = float(bcloses[exit_idx] / bcloses[entry_idx] - 1.0)
                rows.append(
                    {
                        "segment": segment,
                        "industry": code,
                        "week_id": r["week_id"],
                        "date": r["date"],
                        "year": int(r["year"]),
                        "h": h,
                        "ret_abs": ret_abs,
                        "ret_broad": ret_broad,
                        "ret_rel": ret_abs - ret_broad,
                        "rsi14": float(r["rsi14"]) if pd.notna(r["rsi14"]) else np.nan,
                        "rsi14_resid": float(r["rsi14_resid"]) if pd.notna(r["rsi14_resid"]) else np.nan,
                        "vol120": float(r["vol120"]) if pd.notna(r["vol120"]) else np.nan,
                        "regime": r["regime"],
                        "regime_bin": r["regime_bin"],
                        "vol_tercile": r["vol_tercile"],
                        "vol_high": r["vol_high"],
                        "vol_low": r["vol_low"],
                    }
                )
        pdf = pd.DataFrame(rows)
        if len(pdf):
            pdf["D"] = (pdf["rsi14"] < 30.0).astype(float)
            pdf["D_resid"] = (pdf["rsi14_resid"] < 30.0).astype(float)
            pdf["D_high"] = pdf["D"] * pdf["vol_high"]
            pdf["D_low"] = pdf["D"] * pdf["vol_low"]
            pdf["week_idx"] = pdf["week_id"].astype("category").cat.codes
            pdf = pdf.sort_values(["week_idx", "industry"]).reset_index(drop=True)
        panels[h] = pdf
    return panels, coverage


def run_regression_hypotheses(
    panel: pd.DataFrame,
    h: int,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    if len(panel) < 50:
        return {"n_obs": int(len(panel)), "error": "insufficient observations"}
    base_cols = ["D", "regime_bin", "vol120"]
    complete = panel.dropna(subset=["ret_rel", "rsi14", "vol120", "regime_bin", "rsi14_resid"]).copy()
    if len(complete) < 50:
        return {"n_obs": int(len(complete)), "error": "insufficient complete observations"}
    results: dict[str, Any] = {}
    pvals: list[tuple[str, float]] = []
    # IDX-0
    x0 = ["D", "regime_bin"]
    X, names = _design(complete, x0)
    y = complete["ret_rel"].to_numpy(dtype=float)
    fit = _ols_cluster(X, y, complete["week_idx"].to_numpy())
    idx = names.index("D")
    t = float(fit["beta"][idx] / fit["se"][idx]) if fit["se"][idx] > 0 else float("nan")
    p = _norm_p(t)
    boot = _block_bootstrap(complete, x0, "ret_rel", ["D"], h, n_boot, seed)
    bvals = np.asarray(boot["D"], dtype=float)
    results["IDX-0"] = {
        "formula": "ret_rel ~ D(RSI14W<30) + regime + industry FE + year FE",
        "coef_D": float(fit["beta"][idx]),
        "se_cluster": float(fit["se"][idx]),
        "t": t,
        "p": p,
        "ci_cluster": [float(fit["beta"][idx] - 1.96 * fit["se"][idx]), float(fit["beta"][idx] + 1.96 * fit["se"][idx])],
        "ci_block_boot": [float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))] if len(bvals) > 10 else None,
        "n_boot": int(len(bvals)),
        "r2": fit["r2"],
        "n_obs": fit["n"],
        "n_clusters": fit["n_clusters"],
    }
    pvals.append(("IDX-0", p))
    # IDX-V: D interacted with vol tercile (high/low vs mid), plus vol120 continuous
    xv = ["D", "D_high", "D_low", "vol120", "regime_bin"]
    Xv, names_v = _design(complete, xv)
    fitv = _ols_cluster(Xv, y, complete["week_idx"].to_numpy())
    idx_high = names_v.index("D_high")
    idx_low = names_v.index("D_low")
    # joint Wald for high & low interactions
    b_sub = np.array([fitv["beta"][idx_high], fitv["beta"][idx_low]])
    V_sub = fitv["V"][np.ix_([idx_high, idx_low], [idx_high, idx_low])]
    W = float(b_sub @ np.linalg.pinv(V_sub) @ b_sub)
    p_joint = float(math.exp(-W / 2.0))  # chi2 df=2 survival
    bootv = _block_bootstrap(complete, xv, "ret_rel", ["D_high", "D_low"], h, n_boot, seed + 1)
    results["IDX-V"] = {
        "formula": "ret_rel ~ D + D*vol_high + D*vol_low + vol120 + regime + FE",
        "coef_D_high": float(fitv["beta"][idx_high]),
        "se_D_high": float(fitv["se"][idx_high]),
        "t_D_high": float(fitv["beta"][idx_high] / fitv["se"][idx_high]) if fitv["se"][idx_high] > 0 else float("nan"),
        "p_D_high": _norm_p(float(fitv["beta"][idx_high] / fitv["se"][idx_high])) if fitv["se"][idx_high] > 0 else float("nan"),
        "coef_D_low": float(fitv["beta"][idx_low]),
        "se_D_low": float(fitv["se"][idx_low]),
        "t_D_low": float(fitv["beta"][idx_low] / fitv["se"][idx_low]) if fitv["se"][idx_low] > 0 else float("nan"),
        "p_D_low": _norm_p(float(fitv["beta"][idx_low] / fitv["se"][idx_low])) if fitv["se"][idx_low] > 0 else float("nan"),
        "wald_joint": W,
        "p_joint": p_joint,
        "ci_block_boot_D_high": [float(np.percentile(bootv["D_high"], 2.5)), float(np.percentile(bootv["D_high"], 97.5))] if len(bootv["D_high"]) > 10 else None,
        "ci_block_boot_D_low": [float(np.percentile(bootv["D_low"], 2.5)), float(np.percentile(bootv["D_low"], 97.5))] if len(bootv["D_low"]) > 10 else None,
        "n_boot": int(len(bootv["D_high"])),
        "r2": fitv["r2"],
        "n_obs": fitv["n"],
        "n_clusters": fitv["n_clusters"],
    }
    pvals.append(("IDX-V", p_joint))
    # IDX-3 residual reversal
    x3 = ["D_resid", "regime_bin"]
    X3, names3 = _design(complete, x3)
    fit3 = _ols_cluster(X3, y, complete["week_idx"].to_numpy())
    idx3 = names3.index("D_resid")
    t3 = float(fit3["beta"][idx3] / fit3["se"][idx3]) if fit3["se"][idx3] > 0 else float("nan")
    p3 = _norm_p(t3)
    boot3 = _block_bootstrap(complete, x3, "ret_rel", ["D_resid"], h, n_boot, seed + 2)
    b3 = np.asarray(boot3["D_resid"], dtype=float)
    results["IDX-3"] = {
        "formula": "ret_rel ~ D_resid(RSI14W_resid<30) + regime + industry FE + year FE",
        "prior": "residual momentum positive -> residual reversal negative (two-sided test)",
        "coef_D_resid": float(fit3["beta"][idx3]),
        "se_cluster": float(fit3["se"][idx3]),
        "t": t3,
        "p": p3,
        "ci_cluster": [float(fit3["beta"][idx3] - 1.96 * fit3["se"][idx3]), float(fit3["beta"][idx3] + 1.96 * fit3["se"][idx3])],
        "ci_block_boot": [float(np.percentile(b3, 2.5)), float(np.percentile(b3, 97.5))] if len(b3) > 10 else None,
        "n_boot": int(len(b3)),
        "r2": fit3["r2"],
        "n_obs": fit3["n"],
        "n_clusters": fit3["n_clusters"],
    }
    pvals.append(("IDX-3", p3))
    # BH-FDR across testable hypotheses
    qs = _bh_fdr([p for _, p in pvals])
    for (name, _), q in zip(pvals, qs):
        results[name]["bh_q"] = float(q)
    # IDX-1 / IDX-2 / IDX-2R untestable (PIT constituents unavailable)
    for name in ("IDX-1", "IDX-2", "IDX-2R"):
        results[name] = {
            "status": "Untestable",
            "reason": "OSRatio/RevRatio require PIT index constituents; historical PIT constituents unavailable (index_stock_cons_csindex returns current snapshot only)",
        }
    results["effective_independent_tests"] = _effective_tests(complete, ["D", "D_resid", "vol120", "regime_bin"])
    results["n_obs_complete"] = int(len(complete))
    results["n_weeks"] = int(complete["week_id"].nunique())
    results["n_industries"] = int(complete["industry"].nunique())
    return results


def run_module_c(
    out_json: str = "reports/module_c_pooled_panel.json",
    out_dir: str = "reports",
    n_boot: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    broad = load_total_return_index_cached("000300", start="20110802", end="20261231")
    broad["date"] = pd.to_datetime(broad["date"]).astype("datetime64[ns]")
    regime = broad[["date", "close"]].copy()
    regime["ma200"] = regime["close"].rolling(200, min_periods=200).mean()
    regime["regime"] = np.where(regime["ma200"].isna(), "NA", np.where(regime["close"] > regime["ma200"], "ABOVE", "BELOW"))
    hs = [45, 60]
    report_segments: dict[str, Any] = {}
    all_panels = []
    for seg, meta in SEGMENTS.items():
        if verbose:
            print(f"  Module C segment {seg} ({meta['start']} ~ {meta['end']}, {len(meta['codes'])} industries) ...", flush=True)
        panels, coverage = build_weekly_base(seg, meta["start"], meta["end"], meta["codes"], broad, regime, hs)
        seg_out = {
            "role": meta["role"],
            "start": meta["start"],
            "end": meta["end"],
            "codes": meta["codes"],
            "coverage": coverage,
            "by_h": {},
        }
        for h in hs:
            pdf = panels.get(h, pd.DataFrame())
            if len(pdf):
                all_panels.append(pdf)
            res = run_regression_hypotheses(pdf, h, n_boot=n_boot, seed=42 + h)
            seg_out["by_h"][str(h)] = res
            if verbose:
                r0 = res.get("IDX-0", {})
                print(
                    f"    {seg} H={h}: n={res.get('n_obs_complete')} weeks={res.get('n_weeks')} "
                    f"IDX-0 coef={_fmt(r0.get('coef_D'))} p={_fmt(r0.get('p'), False, 3)} bh_q={_fmt(r0.get('bh_q'), False, 3)}",
                    flush=True,
                )
        report_segments[seg] = seg_out
    if all_panels:
        pd.concat(all_panels, ignore_index=True).to_csv(out_dir_p / "module_c_panel.csv", index=False)

    report = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.module_c",
            "method": "pooled panel: industry-week, two-way FE (industry + year), cluster-robust SE by week, block bootstrap (block=ceil(H/5) weeks); BH-FDR across testable hypotheses",
            "data_sources": "csindex industry total-return indices (old 000986-000995; new 932077-932086 + 931775) + 000300 total return broad benchmark",
            "limitations": [
                "IDX-1/IDX-2/IDX-2R (OSRatio/RevRatio) are Untestable: historical PIT index constituents unavailable.",
                "S1/S2/S3 are reported separately; no cross-segment stitching. S3 is exploratory (~3.8 years).",
                "S2 mapping uses old codes 000986-000995 plus 931775 (real estate) as the 11th industry; metadata ambiguity noted.",
                "Weekly RSI14 computed within each segment; forward returns are H-day close-to-close proxies (T+1 close to T+1+H close).",
                "Vol120 terciles are cross-sectional per week (PIT); residual index uses rolling 120-day beta/alpha (shifted 1 day).",
            ],
        },
        "segments": report_segments,
        "conclusions": {
            "IDX-0": "See per-segment/H coefficients; no claim across segments.",
            "IDX-1/IDX-2/IDX-2R": "Untestable (PIT constituents unavailable)",
            "IDX-3": "Bidirectional residual reversal test; see per-segment/H coefficients.",
            "IDX-V": "Vol120 tercile interaction; see per-segment/H coefficients.",
        },
    }
    report_j = _jsonable(report)
    Path(out_json).write_text(json.dumps(report_j, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_md(out_dir_p / "module_c_pooled_panel.md", report_j)
    if verbose:
        print(f"wrote {out_json} and {out_dir_p / 'module_c_pooled_panel.md'}", flush=True)
    return report


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# Module C 行业 pooled panel 报告（P2，SPEC-v1.4）")
    lines.append("")
    lines.append(f"- 生成时间：{report['meta']['generated_at']}；代码版本：`{report['meta']['code_version']}`")
    lines.append(f"- 复现：`{report['meta']['reproduce']}`")
    lines.append(f"- 方法：{report['meta']['method']}")
    lines.append("")
    for seg, s in report["segments"].items():
        lines.append(f"## {seg}（{s['start']} ~ {s['end']}，{s['role']}）")
        lines.append("")
        lines.append("| H | 假设 | 系数 | 聚类 SE | t | p | BH q | 块 bootstrap 95% CI | n_obs | 周数 |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for h in ("45", "60"):
            r = s["by_h"].get(h, {})
            r0 = r.get("IDX-0", {})
            if r0:
                lines.append(f"| {h} | IDX-0 (D) | {_fmt(r0.get('coef_D'))} | {_fmt(r0.get('se_cluster'))} | {_fmt(r0.get('t'), False)} | {_fmt(r0.get('p'), False, 3)} | {_fmt(r0.get('bh_q'), False, 3)} | {r0.get('ci_block_boot')} | {r0.get('n_obs')} | {r0.get('n_clusters')} |")
            rv = r.get("IDX-V", {})
            if rv:
                lines.append(f"| {h} | IDX-V (D×high) | {_fmt(rv.get('coef_D_high'))} | {_fmt(rv.get('se_D_high'))} | {_fmt(rv.get('t_D_high'), False)} | {_fmt(rv.get('p_joint'), False, 3)} | {_fmt(rv.get('bh_q'), False, 3)} | {rv.get('ci_block_boot_D_high')} | {rv.get('n_obs')} | {rv.get('n_clusters')} |")
            r3 = r.get("IDX-3", {})
            if r3 and "coef_D_resid" in r3:
                lines.append(f"| {h} | IDX-3 (D_resid) | {_fmt(r3.get('coef_D_resid'))} | {_fmt(r3.get('se_cluster'))} | {_fmt(r3.get('t'), False)} | {_fmt(r3.get('p'), False, 3)} | {_fmt(r3.get('bh_q'), False, 3)} | {r3.get('ci_block_boot')} | {r3.get('n_obs')} | {r3.get('n_clusters')} |")
            if r.get("error"):
                lines.append(f"| {h} | error | {r['error']} | | | | | | {r.get('n_obs')} | |")
        lines.append("")
        lines.append("- IDX-1 / IDX-2 / IDX-2R：Untestable（历史 PIT 成分股不可得）。")
        lines.append("")
    lines.append("## 限制")
    lines.append("")
    for lim in report["meta"]["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module C pooled panel (SPEC-v1.4 P2)")
    parser.add_argument("--out", default="reports/module_c_pooled_panel.json")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args()
    run_module_c(out_json=args.out, out_dir=args.out_dir, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
