from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aql.analysis.module_a_econ_pgrid import _g10_conds_of, _g7_block_from_trades
from aql.analysis.osratio_prereg_eval import (
    build_cap_weighted_indices,
    check_time_lock,
    run_evaluation,
)


def test_econ_pgrid_g10_negative_mdd_convention():
    s = {
        "cagr_nav": 0.06,
        "cagr_excess": 0.04,
        "cagr_excess_bcm": 0.01,
        "calmar": 0.6,
        "mdd_nav": -0.25,  # 25% drawdown -> MUST fail -20% cap
        "u": 0.15,
        "roic_ann": 0.10,
    }
    assert _g10_conds_of(s)["mdd_nav<=20%"] is False
    s["mdd_nav"] = -0.15
    assert all(_g10_conds_of(s).values())


def test_econ_pgrid_g7_low_utilization_binding():
    s_adj = {"u": 0.10, "mdd_nav": -0.15, "mdd_strategy": -0.45, "trades": []}
    s_ac = {"u": 0.10, "mdd_nav": -0.15, "mdd_strategy": -0.45, "trades": [{"pnl": 100.0, "entry_amount": 10000.0, "buy_fee": 5.0}]}
    g7 = _g7_block_from_trades(s_adj, s_ac, True)
    assert g7["binding"].startswith("MDD_strategy")
    assert g7["g7_conds"]["mdd_binding_ok"] is False


def test_time_lock_enforced_before_2030():
    cfg = json.loads(Path("reports/osratio_prereg/prereg_config_v1.json").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="TIME LOCK"):
        check_time_lock(cfg, now=datetime(2028, 6, 1), selftest=False)
    # selftest bypasses lock
    check_time_lock(cfg, now=datetime(2028, 6, 1), selftest=True)
    # after lock passes
    check_time_lock(cfg, now=datetime(2030, 4, 2), selftest=False)


def test_cap_weighted_indices_t_minus_1_weights_and_suspension_zero_return():
    # 2 stocks in industry 801010; relax min_n_c to 1 for 2-stock test
    cfg = {
        "warm_start_ew_or_cap_index": "2024-01-02",
        "industries_l1_31": ["801010"],
        "equity_universe": {"include_prefixes": ["00"], "exclude_prefixes": []},
        "cap_index_min_constituents": 1,
    }
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    bars = pd.DataFrame(
        [
            # A: 100 shares, day0 close 10 -> mcap 1000
            {"code": "000001", "date": dates[0], "open": 10, "close": 10, "adj_open": 10, "adj_close": 10, "float_shares": 100},
            # day1 close 11 (+10%)
            {"code": "000001", "date": dates[1], "open": 10.5, "close": 11, "adj_open": 10.5, "adj_close": 11, "float_shares": 100},
            # day2 SUSPENDED (no bar for A)
            # B: 100 shares, day0 close 20 -> mcap 2000
            {"code": "000002", "date": dates[0], "open": 20, "close": 20, "adj_open": 20, "adj_close": 20, "float_shares": 100},
            # day1 close 20 (0%)
            {"code": "000002", "date": dates[1], "open": 20, "close": 20, "adj_open": 20, "adj_close": 20, "float_shares": 100},
            # day2 close 22 (+10% vs day1 close 20)
            {"code": "000002", "date": dates[2], "open": 21, "close": 22, "adj_open": 21, "adj_close": 22, "float_shares": 100},
        ]
    )
    membership = pd.DataFrame(
        [
            {"symbol": "000001", "start_date": pd.Timestamp("2021-07-30"), "l1_code": "801010"},
            {"symbol": "000002", "start_date": pd.Timestamp("2021-07-30"), "l1_code": "801010"},
        ]
    )
    idx, _ = build_cap_weighted_indices(bars, np.array(dates, dtype="datetime64[ns]"), membership, cfg)
    s = idx["801010"].set_index("date")["ret_close"]
    # day1 weights from day0: wA=1000/3000, wB=2000/3000 -> 1/3*10% + 2/3*0% = 0.033333
    assert abs(s.loc[dates[1]] - (1.0 / 3.0) * 0.10) < 1e-12
    # day2 weights from day1 mcap: A mcap=1100, B mcap=2000 -> A is suspended so r_A=0, B r=10%
    # R = (1100/(1100+2000))*0 + (2000/3100)*0.10 = 2000/3100 * 0.10 (NOT amplified to 10%!)
    expected_day2 = (2000.0 / 3100.0) * 0.10
    assert abs(s.loc[dates[2]] - expected_day2) < 1e-12


def _make_synthetic_bundle(tmp_path: Path) -> dict[str, str]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2021-07-01", "2030-06-28")
    dates_np = dates.to_numpy(dtype="datetime64[ns]")
    l1_codes = [f"{801010 + i:06d}" for i in range(31)]
    l1_codes[0] = "801010"

    # synthetic benchmarks (random walk)
    r3 = rng.normal(0.0002, 0.01, size=len(dates))
    r8 = r3 * 1.05 + rng.normal(0.0, 0.004, size=len(dates))
    b300 = pd.DataFrame({"date": dates, "close": 3000 * np.cumprod(1 + r3)})
    b852 = pd.DataFrame({"date": dates, "close": 5000 * np.cumprod(1 + r8)})
    b300.to_parquet(tmp_path / "h300.parquet", index=False)
    b852.to_parquet(tmp_path / "h852.parquet", index=False)

    # synthetic bars: 10 stocks per industry = 310 stocks, weak signal on os_rel
    frames = []
    mem_rows = []
    for li, l1 in enumerate(l1_codes):
        for j in range(10):
            code = f"{(li * 10 + j) % 99 + 1:06d}"
            # ensure unique codes across all 310
            code = f"{(li * 100 + j):06d}"
            if code.startswith("00"):
                pass
            n = len(dates)
            ret = r3 * 0.8 + rng.normal(0.0, 0.012, size=n)
            close = 10 * np.cumprod(1 + ret)
            open_p = close * (1 + rng.normal(0, 0.003, size=n))
            fs = np.full(n, 5e7)
            frames.append(
                pd.DataFrame(
                    {
                        "code": code,
                        "date": dates,
                        "open": open_p,
                        "close": close,
                        "adj_open": open_p,
                        "adj_close": close,
                        "float_shares": fs,
                    }
                )
            )
            mem_rows.append({"symbol": code, "start_date": pd.Timestamp("2021-07-30"), "industry_code": f"{li+1}0101", "l1_code": l1})
    bars_df = pd.concat(frames, ignore_index=True)
    bars_df.to_parquet(tmp_path / "bars.parquet", index=False)
    pd.DataFrame(mem_rows).to_parquet(tmp_path / "frozen_clf.parquet", index=False)
    pd.DataFrame(
        {
            "date": dates,
            "rate_1w": np.full(len(dates), 0.018),
        }
    ).to_parquet(tmp_path / "cash.parquet", index=False)
    # dummy frozen manifest
    (tmp_path / "frozen_manifest.json").write_text(json.dumps({"code_files_sha256": {}, "data_files_sha256": {}}), encoding="utf-8")
    return {
        "bars": str(tmp_path / "bars.parquet"),
        "b852": str(tmp_path / "h852.parquet"),
        "b300": str(tmp_path / "h300.parquet"),
        "cash": str(tmp_path / "cash.parquet"),
        "manifest": str(tmp_path / "frozen_manifest.json"),
        "clf": str(tmp_path / "frozen_clf.parquet"),
    }


def test_prereg_selftest_end_to_end_and_guards(tmp_path, monkeypatch):
    import aql.analysis.osratio_prereg_eval as ev

    paths = _make_synthetic_bundle(tmp_path)
    # point script's bundle lookup to tmp synthetic frozen_clf and code2l1
    code2l1 = {f"{i+1}0101": f"{801010 + i:06d}" for i in range(31)}
    # override prepare_membership bundle loading via a custom runner in tmp
    cfg = json.loads(Path("reports/osratio_prereg/prereg_config_v1.json").read_text(encoding="utf-8"))
    cfg["industries_l1_31"] = [f"{801010 + i:06d}" for i in range(31)]
    # our generated l1 codes 801010 + i for i>15 collide with real 801xxx codes? In synthetic test only membership match matters:
    # keep unique 31 synthetic codes not conflicting: 900001..900031
    l1_test = [f"{900001 + i:06d}" for i in range(31)]
    cfg["industries_l1_31"] = l1_test
    cfg["n_valid_min"] = 8
    cfg["os_mkt_min_valid_industries"] = 20
    cfg["cap_index_min_constituents"] = 5
    # rebuild synthetic parquet with matching l1 codes
    bars = pd.read_parquet(paths["bars"])
    mem = pd.read_parquet(paths["clf"])
    uniq_old = sorted(mem["l1_code"].unique())
    mp = dict(zip(uniq_old, l1_test))
    mem["l1_code"] = mem["l1_code"].map(mp)
    mem["industry_code"] = [f"IC{i:04d}" for i in range(len(mem))]
    code2l1_test = dict(zip(mem["industry_code"], mem["l1_code"]))
    mem.to_parquet(tmp_path / "frozen_clf.parquet", index=False)
    (tmp_path / "code2l1_frozen.json").write_text(json.dumps(code2l1_test), encoding="utf-8")
    (tmp_path / "prereg_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # place frozen files where verify/bundle loader expects: patch Path read in run_evaluation via frozen_manifest bundle dir
    # run_evaluation looks at Path(frozen_manifest).parent / "frozen_bundle_v1"
    fb = tmp_path / "frozen_bundle_v1"
    fb.mkdir(exist_ok=True)
    (tmp_path / "frozen_clf.parquet").replace(fb / "clean_pit_membership_pre2027.parquet")
    (tmp_path / "code2l1_frozen.json").replace(fb / "code2l1_frozen.json")

    # guard 1: selftest cannot write to non-selftest out-dir
    with pytest.raises(ValueError, match="selftest"):
        ev.run_evaluation(
            cfg_path=tmp_path / "prereg_config.json",
            frozen_manifest_path=paths["manifest"],
            bars_files=[paths["bars"]],
            benchmark_852_path=paths["b852"],
            benchmark_300_path=paths["b300"],
            cash_rate_path=paths["cash"],
            out_dir=tmp_path / "official_report",
            selftest=True,
            now=datetime(2026, 12, 27),
        )

    # guard 2: non-selftest is blocked by time lock even on synthetic data
    with pytest.raises(RuntimeError, match="TIME LOCK"):
        ev.run_evaluation(
            cfg_path=tmp_path / "prereg_config.json",
            frozen_manifest_path=paths["manifest"],
            bars_files=[paths["bars"]],
            benchmark_852_path=paths["b852"],
            benchmark_300_path=paths["b300"],
            cash_rate_path=paths["cash"],
            out_dir=tmp_path / "selftest_blocked",
            selftest=False,
            now=datetime(2026, 12, 27),
        )

    # full end-to-end selftest on synthetic data
    out = tmp_path / "selftest_ok"
    rep = ev.run_evaluation(
        cfg_path=tmp_path / "prereg_config.json",
        frozen_manifest_path=paths["manifest"],
        bars_files=[paths["bars"]],
        benchmark_852_path=paths["b852"],
        benchmark_300_path=paths["b300"],
        cash_rate_path=paths["cash"],
        out_dir=out,
        selftest=True,
        now=datetime(2026, 12, 27),
    )
    assert rep["watermark"] == "SELFTEST_NOT_FOR_INFERENCE"
    assert set(rep["hypothesis_tests"].keys()) == {"T1_main_H60", "T2_confirm_H45", "T3_broad_H00300", "T4_no_mom"}
    assert isinstance(rep["final_verdict"], str) and len(rep["final_verdict"]) > 0
    assert (out / "osratio_prereg_eval_report.md").exists()
