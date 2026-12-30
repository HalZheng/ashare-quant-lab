"""Unit tests for em_indicators.py and em_signals.py (pure math, no network, no frozen files)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aql.analysis.em_indicators import (
    align_debt_ratio_pit,
    align_share_capital,
    kdj_arrays,
    macd_arrays,
    weekly_feature_arrays_for_stock,
)
from aql.analysis.em_signals import (
    build_family_b_anchors,
    candidate_indices_for_rhythm,
    cooldown_keep_indices,
    first_trigger_rows_for_anchors,
    select_signals_with_cooldown,
)


def _explicit_kdj(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 9):
    K = np.empty(len(c))
    D = np.empty(len(c))
    J = np.empty(len(c))
    k_prev, d_prev, rsv_prev = 50.0, 50.0, 50.0
    for t in range(len(c)):
        if t >= n - 1:
            hh, ll = np.max(h[t - n + 1 : t + 1]), np.min(l[t - n + 1 : t + 1])
            rsv = (c[t] - ll) / (hh - ll) * 100.0 if hh > ll else rsv_prev
        else:
            rsv = rsv_prev
        rsv_prev = rsv
        k_cur = (rsv + 2.0 * k_prev) / 3.0
        d_cur = (k_cur + 2.0 * d_prev) / 3.0
        k_prev, d_prev = k_cur, d_cur
        K[t], D[t], J[t] = k_cur, d_cur, 3.0 * k_cur - 2.0 * d_cur
    return K, D, J


def _explicit_ema(x: np.ndarray, span: int):
    a = 2.0 / (span + 1.0)
    out = np.empty(len(x))
    prev = float(x[0])
    out[0] = prev
    for i in range(1, len(x)):
        prev = a * float(x[i]) + (1.0 - a) * prev
        out[i] = prev
    return out


def test_kdj_matches_explicit_recurrence():
    rng = np.random.default_rng(7)
    n = 800
    close = 20.0 + np.cumsum(rng.normal(0, 0.4, n))
    close[100:115] = close[100]  # force HHV==LLV flat stretch
    high = close + rng.uniform(0.0, 0.5, n)
    low = close - rng.uniform(0.0, 0.5, n)
    high[100:115] = close[100]
    low[100:115] = close[100]
    K, D, J, _ = kdj_arrays(high, low, close)
    k2, d2, j2 = _explicit_kdj(high, low, close)
    assert np.max(np.abs(K - k2)) < 1e-10
    assert np.max(np.abs(D - d2)) < 1e-10
    assert np.max(np.abs(J - j2)) < 1e-10


def test_macd_matches_explicit_recurrence():
    rng = np.random.default_rng(9)
    close = 50.0 + np.cumsum(rng.normal(0, 1.0, 900))
    m = macd_arrays(close)
    e12, e26 = _explicit_ema(close, 12), _explicit_ema(close, 26)
    dea = _explicit_ema(e12 - e26, 9)
    assert np.max(np.abs(m["ema12"] - e12)) < 1e-11
    assert np.max(np.abs(m["ema26"] - e26)) < 1e-11
    assert np.max(np.abs(m["dea"] - dea)) < 1e-11
    assert np.max(np.abs(m["bar"] - 2.0 * (e12 - e26 - dea))) < 1e-11


def _synth_stock_bars():
    # 420 trading days starting 2018-01-01, with random suspensions (dropped bars) and 2 fully skipped weeks
    all_dates = pd.bdate_range("2018-01-01", periods=420)
    rng = np.random.default_rng(123)
    keep = rng.random(len(all_dates)) > 0.08
    iso = all_dates.isocalendar()
    wk = iso.year.to_numpy() * 100 + iso.week.to_numpy()
    keep &= wk != wk[60]  # drop entire week containing bar 60
    keep &= wk != wk[250]
    dates = all_dates[keep]
    close = 30.0 + np.cumsum(rng.normal(0, 0.5, len(dates)))
    high = close + rng.uniform(0.05, 0.6, len(dates))
    low = close - rng.uniform(0.05, 0.6, len(dates))
    wkey = (dates.isocalendar().year.to_numpy() * 100 + dates.isocalendar().week.to_numpy()).astype(np.int64)
    return dates, high, low, close, wkey


def test_weekly_dyn_and_fri_match_brute_force():
    dates, h, l, c, wkey = _synth_stock_bars()
    res = weekly_feature_arrays_for_stock(wkey, h, l, c, min_prior_weeks=30)

    is_new = np.concatenate(([True], wkey[1:] != wkey[:-1]))
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(wkey))
    n_w = len(starts)
    day_wi = np.repeat(np.arange(n_w), ends - starts)
    w_h = np.maximum.reduceat(h, starts)
    w_l = np.minimum.reduceat(l, starts)
    w_c = c[ends - 1]

    kf, _, jf, _ = kdj_arrays(w_h, w_l, w_c)
    mf = macd_arrays(w_c)
    for j in range(len(c)):
        i = day_wi[j]
        if i < 30:
            assert np.isnan(res["wK_dyn"][j]) and np.isnan(res["wK_fri"][j])
            assert not res["wJup_dyn"][j] and not res["wJup_fri"][j]
            continue
        # W-FRI check vs completed weekly series
        assert abs(res["wK_fri"][j] - kf[i - 1]) < 1e-12
        assert abs(res["wJ_fri"][j] - jf[i - 1]) < 1e-12
        assert res["wJup_fri"][j] == bool(jf[i - 1] > jf[i - 2])
        assert res["wBarup_fri"][j] == bool(mf["bar"][i - 1] > mf["bar"][i - 2])
        # W-DYN brute force full sequence recompute on subset of days
    rng = np.random.default_rng(5)
    test_days = sorted(set(rng.choice(len(c), size=350, replace=False).tolist()) | set(range(30 * 5, 32 * 5)))
    for j in test_days:
        i = day_wi[j]
        if i < 30:
            continue
        # dynamic bar H/L within current week up to day j
        ws = starts[i]
        hd = np.max(h[ws : j + 1])
        ld = np.min(l[ws : j + 1])
        hh_seq = np.append(w_h[:i], hd)
        ll_seq = np.append(w_l[:i], ld)
        cc_seq = np.append(w_c[:i], c[j])
        kd, _, jd, _ = kdj_arrays(hh_seq, ll_seq, cc_seq)
        md = macd_arrays(cc_seq)
        assert abs(res["wK_dyn"][j] - kd[-1]) < 1e-9
        assert abs(res["wJ_dyn"][j] - jd[-1]) < 1e-9
        assert res["wJup_dyn"][j] == bool(jd[-1] > jf[i - 1])
        assert res["wBarup_dyn"][j] == bool(md["bar"][-1] > mf["bar"][i - 1])


def test_future_perturbation_invariance_weekly_and_daily():
    dates, h, l, c, wkey = _synth_stock_bars()
    base_w = weekly_feature_arrays_for_stock(wkey, h, l, c, min_prior_weeks=30)
    base_k = kdj_arrays(h, l, c)
    base_m = macd_arrays(c)

    h2, l2, c2 = h.copy(), l.copy(), c.copy()
    cut = 1000
    h2[cut + 1 :] = h2[cut + 1 :] * 3.7 + 10.0
    l2[cut + 1 :] = l2[cut + 1 :] * 2.9 + 5.0
    c2[cut + 1 :] = c2[cut + 1 :] * 4.1 - 2.0
    pert_w = weekly_feature_arrays_for_stock(wkey, h2, l2, c2, min_prior_weeks=30)
    pert_k = kdj_arrays(h2, l2, c2)
    pert_m = macd_arrays(c2)

    for k in base_w:
        a, b = base_w[k][: cut + 1], pert_w[k][: cut + 1]
        if a.dtype == bool:
            assert np.array_equal(a, b)
        else:
            assert np.allclose(a, b, equal_nan=True, atol=0, rtol=0)
    for a, b in zip(base_k, pert_k):
        assert np.allclose(a[: cut + 1], b[: cut + 1], atol=0, rtol=0)
    for k in base_m:
        assert np.allclose(base_m[k][: cut + 1], pert_m[k][: cut + 1], atol=0, rtol=0)


def test_align_share_capital():
    cd = pd.to_datetime(["2020-01-01", "2020-06-01", "2020-06-01"])
    ts = np.array([1e8, 1.2e8, 1.5e8])  # duplicate change_date keeps last -> 1.5e8
    qdates = pd.to_datetime(["2019-12-31", "2020-01-01", "2020-05-31", "2020-06-01", "2020-06-02"])
    out = align_share_capital(qdates.to_numpy(), cd.to_numpy(), ts)
    assert np.isnan(out[0])
    assert out[1] == 1e8 and out[2] == 1e8 and out[3] == 1.5e8 and out[4] == 1.5e8


def test_align_debt_ratio_pit_brute_force_and_future_perturbation():
    # Interleaved publication: 2019Q1 published late AFTER 2019Q2; plus restatement row for 2018Q4 with late pub_date
    rps = pd.to_datetime(["2018-09-30", "2018-12-31", "2018-12-31", "2019-03-31", "2019-06-30"])
    pds = pd.to_datetime(["2018-10-25", "2019-04-10", "2020-05-01", "2019-05-20", "2019-08-15"])
    drs = np.array([50.0, 55.0, 66.0, 52.0, 58.0])
    dates = pd.date_range("2018-01-01", "2021-01-01", freq="D")
    out_dr, out_rp = align_debt_ratio_pit(dates.to_numpy(), rps, pds, drs)

    uniq_rp = sorted(set(rps))
    for i, d in enumerate(dates):
        cand = []
        seen = {}
        for r, p, v in zip(rps, pds, drs):
            if p <= d and (r not in seen or p < seen[r][0]):
                seen[r] = (p, v)
        cand = [(r, pv[1]) for r, pv in seen.items()]
        if not cand:
            assert np.isnan(out_dr[i]) and np.isnat(out_rp[i])
        else:
            best_r, best_v = max(cand, key=lambda x: x[0])
            assert out_rp[i] == np.datetime64(best_r)
            assert out_dr[i] == best_v

    # specific checks: on 2019-05-25 latest published report_period must be 2019Q1 (pub 5/20), not Q4
    idx = list(dates).index(pd.Timestamp("2019-05-25"))
    assert out_rp[idx] == np.datetime64(pd.Timestamp("2019-03-31"))
    # on 2019-08-20 latest published is Q2 (6/30, pub 8/15)
    idx2 = list(dates).index(pd.Timestamp("2019-08-20"))
    assert out_rp[idx2] == np.datetime64(pd.Timestamp("2019-06-30")) and out_dr[idx2] == 58.0

    # future perturbation: add 2020+ report with huge pub_date; values <= 2019-12-31 unchanged
    rps2 = np.append(rps.to_numpy(), np.datetime64("2020-03-31"))
    pds2 = np.append(pds.to_numpy(), np.datetime64("2021-03-01"))
    drs2 = np.append(drs, 99.0)
    cut_mask = dates <= pd.Timestamp("2019-12-31")
    out_dr2, out_rp2 = align_debt_ratio_pit(dates.to_numpy(), rps2, pds2, drs2)
    assert np.allclose(out_dr[cut_mask], out_dr2[cut_mask], equal_nan=True)
    a_rp, b_rp = out_rp[cut_mask], out_rp2[cut_mask]
    assert np.all((a_rp == b_rp) | (np.isnat(a_rp) & np.isnat(b_rp)))


def test_cooldown_and_rhythms():
    codes = np.array(["A", "A", "A", "A", "B", "B"])
    cals = np.array([10, 12, 21, 32, 10, 31])
    keep, n_skip = cooldown_keep_indices(codes, cals, h=10)
    # A: 10 kept; 12 <= 20 skipped (last stays 10); 21 > 20 kept (last=21); 32 > 31 kept -> 3 kept
    assert keep.tolist() == [True, False, True, True, True, True]
    assert n_skip == 1

    mask = np.array([True, True, True, False])
    cc = np.array(["A", "A", "A", "B"])
    wk_last = np.array([False, True, False, False])
    assert candidate_indices_for_rhythm(mask, cc, wk_last, "R-DAY").tolist() == [0, 1, 2]
    assert candidate_indices_for_rhythm(mask, cc, wk_last, "R-FIRST").tolist() == [0]
    assert candidate_indices_for_rhythm(mask, cc, wk_last, "R-WEEK").tolist() == [1]

    feat = pd.DataFrame(
        {
            "code": ["A", "A", "B"],
            "cal_idx": [10, 25, 10],
            "float_mcap": [1e9, 1e9, 2e9],
        }
    )
    cal_dates = pd.bdate_range("2020-01-01", periods=40).to_numpy()
    # Boundary of j_next >= j + H + 1: for cal=10 next allowed is 10+14+1=25 -> h=14 keeps 25; h=15 skips 25
    sigs14, skip14 = select_signals_with_cooldown(
        feat, np.array([True, True, True]), "R-DAY", np.zeros(3, dtype=bool), cal_dates, h=14, variant_tag="T"
    )
    assert len(sigs14) == 3 and skip14["HOLDING_WINDOW"] == 0
    sigs, skip = select_signals_with_cooldown(
        feat, np.array([True, True, True]), "R-DAY", np.zeros(3, dtype=bool), cal_dates, h=15, variant_tag="T"
    )
    assert len(sigs) == 2 and skip["HOLDING_WINDOW"] == 1
    assert all(s["week_id"][4] == "-" and s["week_id"][5] == "W" for s in sigs)
    assert len({s["signal_id"] for s in sigs}) == 2


def test_family_b_anchors_and_trigger_window():
    # Build 2 stocks with 60 bars each (cal 0..59), codes interleaved then sorted by code
    codes = np.array(["A"] * 60 + ["B"] * 60)
    cals = np.arange(60).tolist() * 2
    pool = np.ones(120, dtype=bool)
    wk_os = np.zeros(120, dtype=bool)
    # A enters oversold at cal 2 (stays True 2..8, rises again False->True at 30)
    wk_os[2:9] = True
    wk_os[30:35] = True
    # B enters at cal 20
    wk_os[60 + 20 : 60 + 25] = True
    feat = pd.DataFrame({"code": codes, "cal_idx": cals, "float_mcap": np.full(120, 1e10)})
    anchors = build_family_b_anchors(feat, pool, wk_os, h=15)
    a_pairs = set(zip(anchors["code"], anchors["cal_idx"]))
    assert ("A", 2) in a_pairs and ("A", 30) in a_pairs and ("B", 20) in a_pairs
    assert ("A", 3) not in a_pairs

    # trigger condition True for A at cal 8 and 12 (first inside [2,12] is 8) and for A-second anchor at cal 41 (>30+10 -> outside -> -1)
    cond = np.zeros(120, dtype=bool)
    cond[8] = True
    cond[12] = True
    cond[41] = True  # 30+10=40 so 41 excluded!
    trows = np.flatnonzero(cond)
    tcals = feat["cal_idx"].to_numpy()[trows]
    tcodes = feat["code"].to_numpy()[trows]
    tr_rows, delays = first_trigger_rows_for_anchors(anchors, trows, tcals, tcodes, feat["cal_idx"].to_numpy(), wait_days=10)
    m = {(r["code"], r["cal_idx"]): (tr_rows[i], delays[i]) for i, (_, r) in enumerate(anchors.iterrows())}
    assert m[("A", 2)][0] == 8 and m[("A", 2)][1] == 6
    assert m[("A", 30)][0] == -1 and m[("A", 30)][1] == -1
    assert m[("B", 20)][0] == -1
