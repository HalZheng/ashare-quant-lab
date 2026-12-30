"""CSI300/500 index-rebalance calendar event exploration (protocol: reports/csi_rebalance_explore_v1/protocol.json).

Exploratory only: no parameter scan, no baseline change, no preregistration sealing.
Reuses the frozen main-board panel, Context/simulate_account_portfolio and the
SPEC-v1.6.2 dual-ruler evaluator (_eval_combo). Inference uses Hansen-Hodrick
overlap-kernel covariance (ols_overlap_hh) with real PIT SW L1 industry groups.

Reproduce:
  PYTHONPATH=src .venv/Scripts/python.exe -m aql.analysis.csi_rebalance_explore --stage all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .holding_period_report_v1 import (
    SPAN_YEARS,
    _eval_combo,
    _load_index_daily_ret,
    _reset_ctx_for_budget,
    build_context_and_signals,
)
from .module_a_eval import EvalParams
from .module_a_nav_account import simulate_account_portfolio
from .module_c import _bh_fdr
from .panel_hac import hh_coef_summary, ols_overlap_hh

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "csi_rebalance_explore_v1"
PROTOCOL_SHA = "764341f41dad27a1a5dac1a3128fc65742a231ddfa2b7dfdf64698c2ee4cc5c2"
TDX_EVENTS = ROOT / "data" / "em_ref_v1" / "tdx_jcjl" / "tdx_jcjl_all_rows.parquet"
SW_CLF = ROOT / "data" / "sw_industry" / "classification.parquet"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_protocol() -> dict[str, Any]:
    p = OUT / "protocol.json"
    assert p.exists(), "protocol.json missing"
    got = _sha256(p)
    assert got == PROTOCOL_SHA, f"protocol changed: {got} != {PROTOCOL_SHA}"
    return json.loads(p.read_text(encoding="utf-8"))


def _industry_pit(events: pd.DataFrame) -> np.ndarray:
    clf = pd.read_parquet(SW_CLF)
    clf = clf[["symbol", "start_date", "industry_code"]].copy()
    clf["start_date"] = pd.to_datetime(clf["start_date"]).astype("datetime64[ns]")
    clf = clf.sort_values("start_date")
    left = events[["code", "date"]].rename(columns={"code": "symbol"}).copy()
    left["date"] = pd.to_datetime(left["date"]).astype("datetime64[ns]")
    left = left.sort_values("date")
    joined = pd.merge_asof(left, clf, left_on="date", right_on="start_date", by="symbol", direction="backward")
    ind = joined["industry_code"].fillna("").astype(str).str[:2].replace("", "UNK")
    return ind.to_numpy()


def _board_benchmark(ctx: Any, h: int, budget: float = 20_000.0) -> np.ndarray:
    """Daily-indexed equal-weight all-main-board H-day forward return minus round-trip fees.

    Pool = eligible_base on the most recent week-end <= entry day (strictly PIT).
    Close marks are forward-filled across suspensions, matching ctx.get_b_main_daily.
    """
    n_cal = len(ctx.cal_dates)
    codes = list(ctx.by_code.keys())
    n_codes = len(codes)
    code_to_j = {c: j for j, c in enumerate(codes)}
    close_mat = np.full((n_cal, n_codes), np.nan, dtype=np.float32)
    open_mat = np.full((n_cal, n_codes), np.nan, dtype=np.float32)
    for j, code in enumerate(codes):
        arr = ctx.by_code[code]
        ci = arr["cal_idx"]
        close_mat[ci, j] = arr["adj_close"].astype(np.float32)
        open_mat[ci, j] = arr["adj_open"].astype(np.float32)
    for i in range(1, n_cal):
        mask = np.isnan(close_mat[i])
        if mask.any():
            close_mat[i, mask] = close_mat[i - 1, mask]
    week_cal = np.searchsorted(ctx.cal_dates, ctx.week_last_dates).astype(int)
    pools: list[np.ndarray] = []
    for t in range(ctx.n_weeks):
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        elig_idx = idx[ctx.wp_eligible[idx]]
        cols = np.array([code_to_j.get(str(c), -1) for c in ctx.wp_code[elig_idx]], dtype=np.int32)
        pools.append(cols[cols >= 0])
    out = np.full(n_cal, np.nan, dtype=float)
    for d in range(n_cal - h + 1):
        t = int(np.searchsorted(week_cal, d, side="right")) - 1
        if t < 0:
            continue
        cols = pools[t]
        if len(cols) == 0:
            continue
        exit_cal = d + h - 1
        op = open_mat[d, cols]
        valid = np.isfinite(op) & (op > 0)
        cols, op = cols[valid], op[valid]
        if len(cols) == 0:
            continue
        path = close_mat[exit_cal, cols] / op
        gross = float(np.nanmean(path)) - 1.0
        if not np.isfinite(gross):
            continue
        d_en = pd.Timestamp(ctx.cal_dates[d]).date()
        d_ex = pd.Timestamp(ctx.cal_dates[exit_cal]).date()
        fee = (ctx.fee.cost("BUY", budget, d_en, "stock").total + ctx.fee.cost("SELL", budget, d_ex, "stock").total) / budget
        out[d] = gross - fee
    return out


def _hh_diagnostics(df: pd.DataFrame, h: int) -> dict[str, Any]:
    """Reproduce the industry-week completeness diagnostic used by ols_overlap_hh."""
    inds = sorted(df["industry"].unique())
    ind_map = {ind: i for i, ind in enumerate(inds)}
    uw = np.unique(df["week_idx"].to_numpy(dtype=int))
    tmp = pd.DataFrame({"w": df["week_idx"].to_numpy(dtype=int), "ind": df["industry"].map(ind_map).to_numpy(), "r": 1.0})
    piv = tmp.pivot(index="w", columns="ind", values="r").reindex(index=uw, columns=range(len(inds)))
    cnt = piv.notna().to_numpy().astype(float).T @ piv.notna().to_numpy().astype(float)
    return {
        "n_industries": len(inds),
        "n_industry_cols_cnt_gt5": int((np.diag(cnt) > 5).sum()),
        "frac_industry_weeks_cnt_gt5": float(np.mean(cnt > 5)) if cnt.size else 0.0,
        "G_weeks": int(len(uw)),
    }


def _fit_panel(
    events: pd.DataFrame,
    h: int,
    label: str,
    board: np.ndarray,
) -> dict[str, Any]:
    """Aggregate events to (week_idx, industry) and run HH overlap-kernel inference."""
    d = events.dropna(subset=["net", "log_mcap_z", "regime_bin"]).copy()
    d["ret_excess"] = d["net"].to_numpy() - board[d["entry_cal"].to_numpy()]
    d["week_idx"] = d["week_idx"].to_numpy(dtype=int)
    d["year"] = d["year"].to_numpy(dtype=int)
    agg = (
        d.groupby(["week_idx", "industry"], as_index=False)
        .agg(ret_excess=("ret_excess", "mean"), log_mcap_z=("log_mcap_z", "mean"), regime_bin=("regime_bin", "mean"), year=("year", "first"), n_events=("ret_excess", "size"))
        .sort_values(["week_idx", "industry"])
        .reset_index(drop=True)
    )
    fit = ols_overlap_hh(agg, ["log_mcap_z", "regime_bin"], "ret_excess", h)
    cs = hh_coef_summary(fit, "const")
    diag = _hh_diagnostics(agg, h)
    # naive weekly-cluster bootstrap CI on the raw event mean for descriptive contrast
    weeks = np.sort(d["week_idx"].unique())
    wk_means = d.groupby("week_idx")["ret_excess"].mean().reindex(weeks).to_numpy()
    rng = np.random.default_rng(20261230)
    boot = np.empty(2000, dtype=float)
    for i in range(2000):
        boot[i] = rng.choice(wk_means, size=len(wk_means), replace=True).mean()
    return {
        "label": label,
        "h": h,
        "n_events_executed": int(len(d)),
        "n_panel_rows": int(len(agg)),
        "mean_ret_excess_raw": float(d["ret_excess"].mean()),
        "median_ret_excess_raw": float(d["ret_excess"].median()),
        "mean_net_raw": float(d["net"].mean()),
        "mean_board_raw": float(board[d["entry_cal"].to_numpy()].mean()),
        "boot95_week_mean": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "hh_const": cs,
        "se_hh_over_se_cluster": float(cs["se_hh"] / cs["se_cluster"]) if cs["se_cluster"] > 0 else None,
        "hh_diagnostics": diag,
    }


def _account_summary(ctx: Any, p: EvalParams, signals: list[dict], outcomes: dict, actions_by_code: dict, name: str) -> dict[str, Any]:
    res = simulate_account_portfolio(ctx, name, int(p.h_main), signals, outcomes, p, Counter(), actions_by_code)
    nr, trs = res["nav_rows"], res["trades"]
    nav = np.array([r["nav_account"] for r in nr], dtype=float)
    inv = np.array([r["invested"] for r in nr], dtype=float)
    cint = np.array([r["cash_interest_cum"] for r in nr], dtype=float)
    buy_not = np.zeros(len(nr))
    dpos = {pd.Timestamp(r["date"]).normalize(): i for i, r in enumerate(nr)}
    for t in trs:
        buy_not[dpos[pd.Timestamp(t["entry_date"]).normalize()]] += float(t["entry_amount"])
    dates = pd.to_datetime(ctx.cal_dates).astype("datetime64[ns]").values
    b300 = _load_index_daily_ret("data/index/H00300.parquet", dates)
    b1000 = _load_index_daily_ret("data/index/H00852.parquet", dates)
    # _load_index_daily_ret sets valid[0]=False and cascades to valid[1]; H00300 actually
    # covers every trading day from 2010-01-04, so repair only that boundary artifact.
    b300 = (b300[0], np.concatenate([[False], np.ones(len(dates) - 1, dtype=bool)]))
    nets = [(t["proceeds"] - t["sell_fee"] + t["dividends_net"] - t["entry_amount"] - t["buy_fee"]) / t["entry_amount"] for t in trs]
    hurdles = [0.10 * float(t["holding_days"]) / 360.0 for t in trs]
    e_hurd = [n - h for n, h in zip(nets, hurdles)]
    wins = [x for x in e_hurd if x > 0]
    losses = [x for x in e_hurd if x <= 0]
    pf = float(sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else None
    pl_ratio = float(np.mean(wins) / abs(np.mean(losses))) if wins and losses and np.mean(losses) != 0 else None
    n_indep_weeks = int(len({s.get("week_id", s.get("week_idx")) for s in signals}))
    tsum = {
        "P": float(p.budget), "h": int(p.h_main), "n_trades": len(trs),
        "trades_per_year": len(trs) / SPAN_YEARS,
        "n_indep_weeks_signal": n_indep_weeks,
        "sum_pnl": float(sum(t["pnl"] for t in trs)),
        "mean_net": float(np.mean(nets)) if nets else 0.0,
        "mean_holding_days": float(np.mean([t["holding_days"] for t in trs])) if trs else 0.0,
        "roic_ann": float(sum(t["pnl"] for t in trs) / sum(t["entry_amount"] * t["holding_days"] for t in trs) * 242) if trs else 0.0,
        "u": float(np.mean(inv / p.initial_cash)),
    }
    row = _eval_combo(nav=nav, invested=inv, buy_notional=buy_not, dates=dates, trades_summary=tsum,
                      bench300=b300, bench1000=b1000, cash_interest_cum=cint)
    hq = row["holding_quality"]
    acc = row["account"]
    a_conds = {
        "cagr_idle10>=10%": acc["cagr_idle10"] >= 0.10,
        "mean_E_hurdle>0": (float(np.mean(e_hurd)) > 0) if e_hurd else False,
        "win_over_hurdle>=55%": (len(wins) / len(e_hurd) >= 0.55) if e_hurd else False,
        "mdd_idle10<=15%": abs(acc["mdd_idle10"]) <= 0.15,
        "trades_per_year<=10": tsum["trades_per_year"] <= 10.0,
        "indep_weeks>=30": n_indep_weeks >= 30,
        "pl_ratio>=1.3": (pl_ratio is not None and pl_ratio >= 1.3),
        "profit_factor>=1.3": (pf is not None and pf >= 1.3),
    }
    b_conds = {
        "B1_holding_cagr>10%": hq["holding_cagr_242"] > 0.10,
        "B1_excess_vs_H00300>0": hq["excess_cagr_300"] > 0,
        "B1_excess_vs_H00852>0": (hq["excess_cagr_1000"] is not None and hq["excess_cagr_1000"] > 0),
        "B2_indep_weeks>=30": n_indep_weeks >= 30,
        "B2_d_hold>=300": hq["d_hold"] >= 300,
        "B3_holding_mdd_disclosed": True,
    }
    row["a_group"] = {"conds": a_conds, "pass_all": all(a_conds.values()), "n_pass": sum(a_conds.values()),
                      "mean_E_hurdle": float(np.mean(e_hurd)) if e_hurd else None,
                      "win_over_hurdle": float(len(wins) / len(e_hurd)) if e_hurd else None,
                      "pl_ratio": pl_ratio, "profit_factor": pf}
    row["b_group"] = {"conds": b_conds, "pass_all": all(b_conds.values()), "n_pass": sum(b_conds.values())}
    row["skip_reasons"] = res["summary"].get("skip_reasons", {})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["event", "account", "all"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = _check_protocol()
    print("protocol sha256 OK", flush=True)

    ctx, p_base, _, signals_by, _, _ = build_context_and_signals(
        "data/stocks/panel.parquet",
        "reports/module_a_datacare_v1/module_a_frozen_config.json",
        "data/stocks/special_treatment/special_treatment_intervals.parquet",
        verbose=False,
    )
    p = replace(p_base, budget=20_000.0, max_positions=10)
    _reset_ctx_for_budget(ctx, p)
    from .pead_backtest import load_ca
    actions_by_code = load_ca()[0]
    print("context ready", flush=True)

    # Build event table from TDX adjustment calendar (PIT effective date = T, entry = T+1 open)
    tdx = pd.read_parquet(TDX_EVENTS)
    tdx["date"] = pd.to_datetime(tdx["date"])
    cal_dates = pd.to_datetime(ctx.cal_dates)
    date_to_cal = {d: i for i, d in enumerate(cal_dates)}
    panel_codes = set(ctx.by_code.keys())
    tdx = tdx[tdx["code"].isin(panel_codes)].copy()
    tdx["cal_idx"] = tdx["date"].map(date_to_cal)
    tdx = tdx.dropna(subset=["cal_idx"]).copy()
    tdx["cal_idx"] = tdx["cal_idx"].astype(int)
    tdx["event_type"] = np.where(tdx["direction"] == "I", "ADD", "DEL")
    tdx["idx_name"] = tdx["stock"].map({"000300": "HS300", "000905": "ZZ500"})
    tdx["signal_id"] = [f"REB_{r.idx_name}_{r.date.strftime('%Y%m%d')}_{r.code}" for r in tdx.itertuples()]
    tdx["week_idx"] = ((tdx["date"] - pd.Timestamp("2010-01-04")).dt.days // 7).astype(int)
    tdx["year"] = tdx["date"].dt.year.astype(int)
    iso = tdx["date"].dt.isocalendar()
    tdx["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(iso.year, iso.week)]
    tdx["industry"] = _industry_pit(tdx)
    # PIT float_mcap / adv20 at signal day T from frozen main-board panel (exact code+date)
    px = pd.read_parquet("data/stocks/panel.parquet", columns=["code", "date", "float_mcap"])
    px["date"] = pd.to_datetime(px["date"]).astype("datetime64[ns]")
    tdx["date"] = tdx["date"].astype("datetime64[ns]")
    tdx = tdx.merge(px.rename(columns={"date": "px_date"}), left_on=["code", "date"], right_on=["code", "px_date"], how="left").drop(columns=["px_date"])
    del px
    lm = np.log(tdx["float_mcap"].replace(0, np.nan))
    tdx["log_mcap_z"] = (lm - lm.mean()) / lm.std()
    reg = ctx.regime_daily.set_index("date")["regime"] if "date" in ctx.regime_daily.columns else None
    if reg is not None:
        tdx["regime"] = tdx["date"].map(reg)
        tdx["regime_bin"] = tdx["regime"].map({"ABOVE": 1.0, "BELOW": 0.0})
    else:
        tdx["regime_bin"] = np.nan
    tdx.to_parquet(OUT / "event_calendar.parquet", index=False)
    print("events", len(tdx), "ADD", int((tdx.event_type == "ADD").sum()), "DEL", int((tdx.event_type == "DEL").sum()), flush=True)

    event_out: dict[str, Any] = {"protocol_sha256": PROTOCOL_SHA, "n_events_main_panel": int(len(tdx))}
    if args.stage in ("event", "all"):
        boards: dict[int, np.ndarray] = {}
        for h in (20, 60):
            boards[h] = _board_benchmark(ctx, h)
        # cross-check H=60 board benchmark against frozen official b_main map
        ev_ref = pd.read_parquet("reports/module_a_datacare_v1/module_a_events.parquet")
        ref60 = ev_ref[ev_ref["h"] == 60].groupby("entry_cal")["b_main"].median()
        common = sorted(set(ref60.index) & set(np.flatnonzero(np.isfinite(boards[60]))))
        max_err = float(np.max(np.abs(boards[60][common] - ref60.reindex(common).to_numpy()))) if common else None
        event_out["board_benchmark_h60_vs_official_max_abs_err"] = max_err
        event_out["board_common_entry_cals"] = len(common)

        fits: list[dict[str, Any]] = []
        panels: list[pd.DataFrame] = []
        for h in (20, 60):
            outcomes = {r.signal_id: ctx.trade(r.code, r.cal_idx, h) for r in tdx.itertuples()}
            rows = []
            for r in tdx.itertuples():
                o = outcomes[r.signal_id]
                if o.get("status") != "EXECUTED":
                    continue
                rows.append({
                    "signal_id": r.signal_id, "code": r.code, "date": r.date, "week_idx": r.week_idx,
                    "week_id": r.week_id, "year": r.year, "industry": r.industry,
                    "event_type": r.event_type, "idx_name": r.idx_name,
                    "float_mcap": r.float_mcap, "log_mcap_z": r.log_mcap_z, "regime": r.regime,
                    "regime_bin": r.regime_bin, "entry_cal": o["entry_cal"], "exit_cal": o["exit_cal"],
                    "signal_date": o["signal_date"], "net": o["net"], "gross": o["gross"],
                    "holding_days": o["holding_days"], "exit_reason": o["exit_reason"],
                })
            df = pd.DataFrame(rows)
            df["ret_excess"] = df["net"] - boards[h][df["entry_cal"].to_numpy()]
            panels.append(df.assign(h=h))
            add = df[df.event_type == "ADD"]
            fits.append(_fit_panel(add, h, f"ADD_H{h}", boards[h]))
            fits.append(_fit_panel(df[df.event_type == "DEL"], h, f"DEL_H{h}", boards[h]))
            for idx_name in ("HS300", "ZZ500"):
                fits.append(_fit_panel(add[add.idx_name == idx_name], h, f"ADD_{idx_name}_H{h}", boards[h]))
            for reg_name in ("ABOVE", "BELOW"):
                fits.append(_fit_panel(add[add.regime == reg_name], h, f"ADD_{reg_name}_H{h}", boards[h]))
        full_panel = pd.concat(panels, ignore_index=True)
        full_panel.to_parquet(OUT / "event_panel.parquet", index=False)
        sub_off = full_panel[(full_panel.h == 60) & (full_panel.event_type == "ADD") & (full_panel.entry_cal.isin(ref60.index))].copy()
        sub_off["excess_official_bmain"] = sub_off["net"] - sub_off["entry_cal"].map(ref60)
        wk_off = sub_off.groupby("week_idx")["excess_official_bmain"].mean().to_numpy()
        rng_off = np.random.default_rng(20261231)
        boot_off = np.array([rng_off.choice(wk_off, size=len(wk_off), replace=True).mean() for _ in range(2000)])
        event_out["official_bmain_check"] = {
            "n ADD_H60 events with exact entry_cal match": int(len(sub_off)),
            "n_weeks": int(len(wk_off)),
            "mean_excess_official_bmain": float(sub_off["excess_official_bmain"].mean()),
            "boot95_week_mean": [float(np.percentile(boot_off, 2.5)), float(np.percentile(boot_off, 97.5))],
        }
        primary = [next(f for f in fits if f["label"] == k) for k in ("ADD_H60", "ADD_H20")]
        qs = _bh_fdr([f["hh_const"]["p_hh"] for f in primary])
        for f, q in zip(primary, qs):
            f["bh_q_hh_primary"] = float(q)
        event_out["fits"] = fits
        event_out["primary_decision"] = {
            "M1_ADD_H60_hh_p": primary[0]["hh_const"]["p_hh"],
            "M2_ADD_H20_hh_p": primary[1]["hh_const"]["p_hh"],
            "bh_q": qs,
            "both_sig_bh05": bool(all(q < 0.05 for q in qs)),
        }
        (OUT / "event_stats.json").write_text(json.dumps(event_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("event stage done; primary", event_out["primary_decision"], flush=True)

    if args.stage in ("account", "all"):
        h = 60
        add_rows = tdx[tdx.event_type == "ADD"].copy()
        sigs = [
            {"signal_id": r.signal_id, "code": r.code, "cal_idx": int(r.cal_idx), "week_idx": int(r.week_idx),
             "week_id": r.week_id, "float_mcap": r.float_mcap}
            for r in add_rows.itertuples()
        ]
        out_add = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in sigs}
        base_sigs = signals_by[("H3-MR-L", h)]
        out_base = {s["signal_id"]: ctx.trade(s["code"], s["cal_idx"], h) for s in base_sigs}
        combo_sigs = sorted(base_sigs + sigs, key=lambda s: (s["cal_idx"], s["code"]))
        out_combo = {**out_base, **out_add}
        acc = {
            "ADD_only_H60_P2w": _account_summary(ctx, p, sigs, out_add, actions_by_code, "ADD_only"),
            "BASELINE_H3MR_L_H60_P2w": _account_summary(ctx, p, base_sigs, out_base, actions_by_code, "H3-MR-L"),
            "COMBO_BASE_PLUS_ADD": _account_summary(ctx, p, combo_sigs, out_combo, actions_by_code, "COMBO"),
        }
        (OUT / "account_results.json").write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
        for k, v in acc.items():
            print(k, "A:", v["a_group"]["n_pass"], "/8", v["a_group"]["pass_all"],
                  "B:", v["b_group"]["n_pass"], "/6", v["b_group"]["pass_all"],
                  "cagr10:", round(v["account"]["cagr_idle10"], 4),
                  "mdd:", round(v["account"]["mdd_idle10"], 4),
                  "u:", round(v["u"], 4), flush=True)


if __name__ == "__main__":
    main()
