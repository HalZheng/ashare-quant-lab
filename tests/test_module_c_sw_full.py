from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aql.analysis.module_c_sw import START, compute_weekly_breadth
from aql.analysis.module_c_sw_full import (
    aggregate_breadth,
    build_membership_variants,
    compute_weekly_indicators,
    is_hs_equity_code,
    load_bars_compact,
    model_ladder_on_common_sample,
    rev_ratio_diagnostics,
)


def _make_synthetic_bars(n_days=700, seed=7):
    rng = np.random.default_rng(seed)
    # generate business days across a range covering START and pre-START warm-up
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    frames = []
    for k in range(40):
        code = f"{k:06d}" if k % 2 == 0 else f"{600000 + k}"
        price = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, size=n_days)))
        df = pd.DataFrame(
            {
                "code": code,
                "date": dates,
                "open": price * 0.99,
                "high": price * 1.01,
                "low": price * 0.98,
                "close": price,
                "adj_open": price * 0.99,
                "adj_high": price * 1.01,
                "adj_low": price * 0.98,
                "adj_close": price,
                "volume": rng.uniform(1e5, 1e6, size=n_days),
                "amount": price * 1e5,
                "float_shares": 1e8,
                "float_mcap": price * 1e8,
                "ipo_date": pd.Timestamp("2018-01-01"),
                "is_st": False,
                "flags_ok": True,
                "tradestatus": 1,
                "pct_chg": 0.0,
                "prev_close": price,
            }
        )
        # drop random blocks to simulate suspensions / non-week-last bars
        keep = rng.random(n_days) > 0.06
        if k == 3:
            keep[500:] = False  # delisted partway
        df = df.loc[keep].reset_index(drop=True)
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    return panel


def test_is_hs_equity_code():
    assert is_hs_equity_code("600000")
    assert is_hs_equity_code("000001")
    assert is_hs_equity_code("300750")
    assert is_hs_equity_code("302132")
    assert is_hs_equity_code("688981")
    assert not is_hs_equity_code("689009")  # CDR excluded
    assert not is_hs_equity_code("920001")  # BJ excluded
    assert not is_hs_equity_code("830001")


def test_lightweight_breadth_exactly_matches_v1_on_synthetic(tmp_path):
    panel = _make_synthetic_bars()
    p_parquet = tmp_path / "panel.parquet"
    panel.to_parquet(p_parquet, index=False)
    iv = pd.DataFrame({"code": pd.Series(dtype=str), "start_date": pd.Series(dtype="datetime64[ns]"), "end_date": pd.Series(dtype="datetime64[ns]")})
    iv_parquet = tmp_path / "iv.parquet"
    iv.to_parquet(iv_parquet, index=False)

    codes = sorted(panel["code"].unique())
    mem_rows = []
    for i, c in enumerate(codes):
        l1 = f"8010{(i % 4) + 10}"
        mem_rows.append({"symbol": c, "start_date": pd.Timestamp(START), "industry_code": "x", "l1_code": l1})
    mem = pd.DataFrame(mem_rows)

    g_v1, _ = compute_weekly_breadth(p_parquet, iv_parquet, mem, verbose=False)
    bars = load_bars_compact([p_parquet])
    wp = compute_weekly_indicators(bars)
    g_fast, _ = aggregate_breadth(wp, mem)

    merged = g_v1.merge(g_fast, on=["l1_code", "week_id"], how="outer", suffixes=("_v1", "_fast"), indicator=True)
    assert (merged["_merge"] == "both").all(), f"key mismatch: {(merged['_merge'] != 'both').sum()} rows"
    for col in ("n_valid", "n_oversold", "n_reversal", "n_members_mapped"):
        assert (merged[f"{col}_v1"] == merged[f"{col}_fast"]).all(), f"{col} differs"
    for col in ("os_ratio", "rev_ratio"):
        a, b = merged[f"{col}_v1"], merged[f"{col}_fast"]
        assert ((a.isna() & b.isna()) | np.isclose(a, b, atol=1e-12, equal_nan=True)).all(), f"{col} differs"


def test_build_membership_variants_drops_all_fallback(tmp_path):
    sw = tmp_path / "sw"
    sw.mkdir()
    mem = pd.DataFrame(
        {
            "symbol": ["600001", "300001", "688001"],
            "start_date": ["2021-07-30", "2015-01-05", "2022-05-10"],
            "industry_code": ["370101", "640101", "270101"],
            "l1_code": ["801150", "801890", "801080"],
            "taxonomy_clean": [True, False, True],
        }
    )
    comp = pd.DataFrame(
        {
            "symbol": ["600001", "300001", "688001", "300002"],
            "l1_code": ["801150", "801890", "801080", "801890"],
        }
    )
    mem.to_parquet(sw / "membership_mapped.parquet", index=False)
    comp.to_parquet(sw / "components.parquet", index=False)
    panel_codes = {"600001", "300001", "688001", "300002", "920001", "689009"}
    t_main, t_clean, stats = build_membership_variants(sw, panel_codes)
    # 920001 and 689009 excluded before v1 membership builder -> not in stats['panel_codes']
    assert stats["hs_equity_panel_codes"] == 4
    assert set(t_clean["symbol"]) == {"600001", "688001"}
    assert not t_clean["industry_code"].eq("").any()
    # main keeps 300001 (fallback) and 300002 (fallback), excludes BJ/CDR
    assert "300001" in set(t_main["symbol"]) and "300002" in set(t_main["symbol"])
    assert "920001" not in set(t_main["symbol"])


def test_diagnostics_and_ladder_smoke():
    rng = np.random.default_rng(3)
    rows = []
    for w in range(200):
        for j in range(10):
            d = 1.0 if (w % 20 < 3) else 0.0
            osr = float(rng.uniform(0, 0.5)) if (j < 8) else np.nan
            rev = float(rng.uniform(0.2, 0.8)) if (j < 5 and w % 20 < 3) else np.nan
            rows.append(
                {
                    "industry": f"8010{j:02d}",
                    "week_id": f"{2022 + w // 52}-W{(w % 52) + 1:02d}",
                    "week_idx": w,
                    "year": 2022 + w // 52,
                    "ret_rel": 0.01 * osr + 0.01 * rng.normal() if np.isfinite(osr) else 0.01 * rng.normal(),
                    "rsi14": 25.0 if d else 50.0,
                    "vol120": 0.25,
                    "regime_bin": 1.0 if w % 10 else 0.0,
                    "D": d,
                    "os_ratio": osr,
                    "rev_ratio": rev,
                    "D_x_OS": d * osr if np.isfinite(osr) else np.nan,
                    "D_x_Rev": d * rev if np.isfinite(rev) else np.nan,
                }
            )
    df = pd.DataFrame(rows)
    rd = rev_ratio_diagnostics(df)
    assert rd["n_rev_valid"] > 0 and rd["D_share_rev_valid"] > rd["D_share_base"]
    lad = model_ladder_on_common_sample(df, h=5)
    assert lad["status"] == "ok"
    assert abs(lad["models"]["M4_full_interactions"]["r2"] - lad["models"]["M6_full_minus_OS_int"]["r2"] - lad["delta_r2_OS_int_over_M5"]) < 1e-10
