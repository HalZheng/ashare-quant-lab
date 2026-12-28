"""R3 小切口机制研究：统计工具与分级判据（纯函数、无 IO、可单测）。

约定（全篇统一，写进 protocol_snapshot.json）：
  * 聚类自助法：按信号周 week_id 整周重采样，n_boot=10,000，固定种子 42；
  * 双侧自助 p = min(1, 2 × (min(P(Δ>0), P(Δ<0)) + 1/n_boot))（加一次伪计数避免 p=0）；
  * 多重检验：Holm（族内 FWER）与 BH-FDR（族内 FDR），另给全 25 检验合并 Holm 敏感性列；
  * 分级判据全部写成本文件的纯函数，跑完机械套用。
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

N_BOOT = 10_000
SEED = 42


# ---------------------------------------------------------------------------
# 多重检验校正
# ---------------------------------------------------------------------------


def holm_adjust(pvals: Iterable[float]) -> np.ndarray:
    """Holm 逐步下降校正（FWER）。输入原始 p 值，返回同顺序校正 p 值。"""
    p = np.asarray(list(pvals), dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def bh_adjust(pvals: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正（q 值）。输入原始 p 值，返回同顺序 q 值。"""
    p = np.asarray(list(pvals), dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = p[idx] * m / (rank + 1)
        running = min(running, val)
        adj[idx] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# 聚类自助法
# ---------------------------------------------------------------------------


def _boot_cluster_means(sums: np.ndarray, cnts: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """对簇级和/计数重采样 n_boot 次，返回每次抽样的加权均值。"""
    k = len(sums)
    out = np.empty(n_boot, dtype=float)
    chunk = 2000
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        draw = rng.integers(0, k, size=(m, k))
        out[s : s + m] = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)
    return out


def _two_sided_p(p_gt0: float, p_lt0: float, n_boot: int) -> float:
    if p_gt0 + p_lt0 <= 0.0:
        return 1.0  # 自助分布全部恰为 0（如全零差值）：不显著
    return float(min(1.0, 2.0 * (min(p_gt0, p_lt0) + 1.0 / n_boot)))


def boot_mean(values: Iterable[float], clusters: Iterable[Any], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """单样本均值（配对差）按簇聚类自助法：95%CI、P(>0)、P(<0)、双侧 p。"""
    v = np.asarray(list(values), dtype=float)
    c = np.asarray(list(clusters))
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return {"mean": None, "ci95": [None, None], "p_gt0": None, "p_lt0": None, "p_two": None, "n": 0, "n_clusters": 0}
    uniq, inv = np.unique(c, return_inverse=True)
    k = len(uniq)
    sums = np.bincount(inv, weights=v, minlength=k)
    cnts = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    means = _boot_cluster_means(sums, cnts, rng, n_boot)
    lo95, hi95 = np.percentile(means, [2.5, 97.5])
    p_gt0 = float((means > 0).mean())
    p_lt0 = float((means < 0).mean())
    return {
        "mean": float(v.mean()),
        "ci95": [float(lo95), float(hi95)],
        "p_gt0": p_gt0,
        "p_lt0": p_lt0,
        "p_two": _two_sided_p(p_gt0, p_lt0, n_boot),
        "n": int(len(v)),
        "n_clusters": int(k),
    }


def boot_diff_groups(
    values: Iterable[float],
    groups: Iterable[str],
    clusters: Iterable[Any],
    group_a: str,
    group_b: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """两组均值差（A − B）按簇聚类自助法：组内整簇重采样，95%CI、双侧 p。

    组 A/B 的簇互不重叠（周级分层变量天然如此）；两组各自独立重采样后相减。
    """
    v = np.asarray(list(values), dtype=float)
    g = np.asarray(list(groups))
    c = np.asarray(list(clusters))
    ok = np.isfinite(v) & np.isin(g, [group_a, group_b])
    v, g, c = v[ok], g[ok], c[ok]
    ma, mb = g == group_a, g == group_b
    if not ma.any() or not mb.any():
        return {
            "mean_a": None, "mean_b": None, "diff": None, "ci95": [None, None],
            "p_gt0": None, "p_lt0": None, "p_two": None,
            "n_a": int(ma.sum()), "n_b": int(mb.sum()),
            "n_clusters_a": 0, "n_clusters_b": 0,
        }

    def _prep(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        uniq, inv = np.unique(c[mask], return_inverse=True)
        k = len(uniq)
        sums = np.bincount(inv, weights=v[mask], minlength=k)
        cnts = np.bincount(inv, minlength=k).astype(float)
        return sums, cnts, k

    sums_a, cnts_a, ka = _prep(ma)
    sums_b, cnts_b, kb = _prep(mb)
    rng = np.random.default_rng(seed)
    means_a = _boot_cluster_means(sums_a, cnts_a, rng, n_boot)
    means_b = _boot_cluster_means(sums_b, cnts_b, rng, n_boot)
    diff_draws = means_a - means_b
    lo95, hi95 = np.percentile(diff_draws, [2.5, 97.5])
    p_gt0 = float((diff_draws > 0).mean())
    p_lt0 = float((diff_draws < 0).mean())
    return {
        "mean_a": float(v[ma].mean()),
        "mean_b": float(v[mb].mean()),
        "diff": float(v[ma].mean() - v[mb].mean()),
        "ci95": [float(lo95), float(hi95)],
        "p_gt0": p_gt0,
        "p_lt0": p_lt0,
        "p_two": _two_sided_p(p_gt0, p_lt0, n_boot),
        "n_a": int(ma.sum()),
        "n_b": int(mb.sum()),
        "n_clusters_a": int(ka),
        "n_clusters_b": int(kb),
    }


def nonoverlap_week_selection(week_idx: Iterable[int], step_weeks: int = 12) -> np.ndarray:
    """按时间顺序贪心抽取互不重叠的信号周（相邻选中周间隔 ≥ step_weeks 周）。

    返回与输入等长的 bool 掩码（事件所属周被选中为 True）。
    """
    w = np.asarray(list(week_idx), dtype=int)
    uniq = np.sort(np.unique(w))
    selected: list[int] = []
    last = -10**9
    for x in uniq:
        if int(x) >= last + step_weeks:
            selected.append(int(x))
            last = int(x)
    return np.isin(w, selected)


# ---------------------------------------------------------------------------
# R3-A 分级判据（事先写死）
# ---------------------------------------------------------------------------

R3A_CAGR_TOL = 0.002          # 相对 B-Hold75 年化降幅 ≤0.2pp 视为打平
R3A_MDD_BUFFER_PP = 0.02      # 相对 B-Hold60 回撤最多深 2pp
R3A_RISK_MDD_IMPROVE = 0.02   # 回撤缓冲线索：相对 B-Hold60 回撤改善 ≥2pp
R3A_RISK_CAGR_DROP = 0.005    # 回撤缓冲线索：年化下降 ≤0.5pp
FRAC_KEYS = ("F050", "F033", "F025")


def classify_r3a(
    main_tests: dict[str, dict[str, Any]],
    h2_estimate: float | None,
    nonoverlap_estimate: float | None,
    acct_p2: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """R3-A 机械套用分级判据。

    main_tests: {frac_key: {"estimate", "p_holm_main", "p_holm_all9"}}（主族 k=0.99, P=2万）
    h2_estimate: H2 宽池同规则 ΔE 点估计（方向一致 >0）
    nonoverlap_estimate: 非重叠批次 ΔE 均值
    acct_p2: P=2万账户指标 {"B60"/"B75"/"F050"/"F033"/"F025": {"cagr_nav","mdd_nav","n_pass","n_items"}}
    """
    f50 = main_tests.get("F050", {})
    c1_stat = (
        f50.get("estimate") is not None
        and f50.get("estimate") > 0
        and f50.get("p_holm_main") is not None
        and f50["p_holm_main"] < 0.05
        and f50.get("p_holm_all9") is not None
        and f50["p_holm_all9"] < 0.10
    )
    c2_platform = all(
        main_tests.get(k, {}).get("estimate") is not None and main_tests[k]["estimate"] > 0 for k in FRAC_KEYS
    )
    c3_h2 = h2_estimate is not None and h2_estimate > 0
    c4_nonoverlap = nonoverlap_estimate is not None and nonoverlap_estimate > 0

    b60, b75 = acct_p2.get("B60"), acct_p2.get("B75")
    f50_acct = acct_p2.get("F050")
    c5_account = False
    c5_detail: dict[str, Any] = {}
    if b60 and b75 and f50_acct:
        cagr_ok = f50_acct["cagr_nav"] >= b75["cagr_nav"] - R3A_CAGR_TOL
        mdd_ok = f50_acct["mdd_nav"] >= b60["mdd_nav"] - R3A_MDD_BUFFER_PP
        lines_ok = f50_acct["n_pass"] == f50_acct["n_items"]
        c5_account = bool(cagr_ok and mdd_ok and lines_ok)
        c5_detail = {
            "cagr_vs_B75_ok": bool(cagr_ok),
            "cagr_diff_pp": float((f50_acct["cagr_nav"] - b75["cagr_nav"]) * 100.0),
            "mdd_vs_B60_ok": bool(mdd_ok),
            "mdd_diff_pp": float((f50_acct["mdd_nav"] - b60["mdd_nav"]) * 100.0),
            "eight_lines_ok": bool(lines_ok),
        }

    criteria = {
        "C1_main_frac50_stat": bool(c1_stat),
        "C2_platform_all_three_positive": bool(c2_platform),
        "C3_h2_wide_pool_positive": bool(c3_h2),
        "C4_nonoverlap_positive": bool(c4_nonoverlap),
        "C5_account_floor_and_drawdown": bool(c5_account),
    }
    strong = all(criteria.values())

    risk_buffer_fracs: list[str] = []
    if b60:
        for k in FRAC_KEYS:
            a = acct_p2.get(k)
            if not a:
                continue
            mdd_improve = a["mdd_nav"] - b60["mdd_nav"] >= R3A_RISK_MDD_IMPROVE
            cagr_drop_ok = b60["cagr_nav"] - a["cagr_nav"] <= R3A_RISK_CAGR_DROP
            lines_ok = a["n_pass"] == a["n_items"]
            if mdd_improve and cagr_drop_ok and lines_ok:
                risk_buffer_fracs.append(k)

    if strong:
        label = "Clue-Strong"
    elif risk_buffer_fracs:
        label = "Risk-Buffer Clue"
    elif f50.get("estimate") is not None and f50["estimate"] > 0:
        label = "Clue-Weak"
    else:
        label = "Not Supported"

    reasons: list[str] = []
    for name, ok in criteria.items():
        reasons.append(f"{name}={'PASS' if ok else 'FAIL'}")
    if risk_buffer_fracs:
        reasons.append("risk_buffer_fracs=" + ",".join(risk_buffer_fracs))
    return {
        "label": label,
        "criteria": criteria,
        "c5_detail": c5_detail,
        "risk_buffer_fracs": risk_buffer_fracs,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# R3-B 分级判据（事先写死）
# ---------------------------------------------------------------------------

R3B_MIN_WEEKS = 10


def classify_r3b(tests: dict[str, dict[str, dict[str, Any]]], ex2024_sign_ok: dict[str, bool]) -> dict[str, Any]:
    """R3-B 单个状态变量的分级判据。

    tests: {"H3": {"H60": {...}, "H45": {...}}, "H2": {...}}
           每个测试含 diff / weeks_a / weeks_b / p_holm
    ex2024_sign_ok: {"H3": bool}（H3 H60 剔除 2024 后方向不反转）
    """
    h3_60, h2_60 = tests["H3"]["H60"], tests["H2"]["H60"]
    h3_45, h2_45 = tests["H3"]["H45"], tests["H2"]["H45"]

    underpowered_tests = []
    for pool in ("H3", "H2"):
        for hk in ("H60", "H45"):
            t = tests[pool][hk]
            if t["weeks_a"] < R3B_MIN_WEEKS or t["weeks_b"] < R3B_MIN_WEEKS:
                underpowered_tests.append(f"{pool}_{hk}")

    d60_h3, d60_h2 = h3_60["diff"], h2_60["diff"]
    d45_h3, d45_h2 = h3_45["diff"], h2_45["diff"]

    c_dir60 = (d60_h3 > 0 and d60_h2 > 0) or (d60_h3 < 0 and d60_h2 < 0)
    c_weeks60 = all(
        t["weeks_a"] >= R3B_MIN_WEEKS and t["weeks_b"] >= R3B_MIN_WEEKS for t in (h3_60, h2_60)
    )
    c_holm = (h3_60["p_holm"] is not None and h3_60["p_holm"] < 0.05) and (
        h2_60["p_holm"] is not None and h2_60["p_holm"] < 0.05
    )
    c_dir45 = (d45_h3 > 0 and d45_h2 > 0) or (d45_h3 < 0 and d45_h2 < 0)
    c_ex2024 = bool(ex2024_sign_ok.get("H3", False))

    criteria = {
        "dir_H60_same_sign_two_pools": bool(c_dir60),
        "weeks_H60_both_groups_ge10": bool(c_weeks60),
        "holm12_both_H60_lt005": bool(c_holm),
        "dir_H45_same_sign_two_pools": bool(c_dir45),
        "H3_ex2024_not_reversed": bool(c_ex2024),
    }
    if all(criteria.values()):
        label = "Regime-Clue"
    elif (h3_60["weeks_a"] < R3B_MIN_WEEKS or h3_60["weeks_b"] < R3B_MIN_WEEKS or
          h2_60["weeks_a"] < R3B_MIN_WEEKS or h2_60["weeks_b"] < R3B_MIN_WEEKS):
        label = "Underpowered"
    else:
        label = "Regime-Not Supported"
    return {
        "label": label,
        "criteria": criteria,
        "underpowered_tests": underpowered_tests,
        "reasons": [f"{k}={'PASS' if v else 'FAIL'}" for k, v in criteria.items()],
    }


# ---------------------------------------------------------------------------
# R3-C 分级判据（事先写死）
# ---------------------------------------------------------------------------


def classify_r3c(tests: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """R3-C 机制判据：Monotonic-Support / Not Confirmed。

    tests: {"H3": {"H60": {"diff","p_holm"}, "H45": {...}}, "H2": {...}}
    """
    h3_60, h2_60 = tests["H3"]["H60"], tests["H2"]["H60"]
    h3_45, h2_45 = tests["H3"]["H45"], tests["H2"]["H45"]
    criteria = {
        "H3_H60_deep_minus_shallow_gt0": bool(h3_60["diff"] is not None and h3_60["diff"] > 0),
        "H2_H60_deep_minus_shallow_gt0": bool(h2_60["diff"] is not None and h2_60["diff"] > 0),
        "H3_H60_holm_lt005": bool(h3_60.get("p_holm") is not None and h3_60["p_holm"] < 0.05),
        "H2_H60_holm_lt005": bool(h2_60.get("p_holm") is not None and h2_60["p_holm"] < 0.05),
        "H3_H45_same_sign_gt0": bool(h3_45["diff"] is not None and h3_45["diff"] > 0),
        "H2_H45_same_sign_gt0": bool(h2_45["diff"] is not None and h2_45["diff"] > 0),
    }
    label = "Monotonic-Support" if all(criteria.values()) else "Not Confirmed"
    return {
        "label": label,
        "criteria": criteria,
        "reasons": [f"{k}={'PASS' if v else 'FAIL'}" for k, v in criteria.items()],
    }
