"""Stage-1 dissection backtest for the EastMoney 14-condition oversold formula.

Frozen protocol (hard SHA-256 locked at start):
  reports/em_oversold_dissect_v1/protocol_spec.json
  reports/em_oversold_dissect_v1/protocol_amendment_1.json
  reports/em_oversold_dissect_v1/protocol_amendment_2.json

Writes ONLY new result files into reports/em_oversold_dissect_v1/ (never modifies protocol files,
frozen panels, frozen CA caches, or sealed OS_rel preregistration).

Run (self-check only, NO target backtest):
  PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_dissect --selfcheck-only
Run (full frozen protocol grid):
  PYTHONPATH=src .venv/Scripts/python.exe -u -m aql.analysis.em_oversold_dissect
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.corporate_actions import dividend_tax_rate, load_actions
from ..data.special_treatment import apply_delist_overlay, load_intervals
from ..metrics import TRADING_DAYS, max_drawdown, payoff_ratio, profit_factor
from .em_signals import (
    build_family_b_anchors,
    first_trigger_rows_for_anchors,
    rows_to_signal_dicts,
    select_signals_with_cooldown,
)
from .holding_period_metrics import (
    benchmark_cagr_on_mask,
    classify_holding_quality,
    compressed_holding_series,
    holding_cagr_from_mask,
    natural_days_in_active_spans,
    roic_ann_from_arrays,
)
from .holding_period_report_v1 import _load_index_daily_ret, _nav_with_main_interest
from .module_a_econ_pgrid import _reset_ctx_for_budget
from .module_a_eval import (
    Context,
    _breadth_arrays,
    _trigger_from_arrays,
    breadth_masks,
    load_panel_compact,
    select_h3_signals,
)
from .module_a_nav_account import _load_frozen_config, simulate_account_portfolio
from .pead_backtest import load_ca
from .v16_baseline_recalc import judge_v16, summarize_cell_trades

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "reports" / "em_oversold_dissect_v1"

EXPECTED_SHA256 = {
    "protocol_spec.json": "da6f43f94746e8b739e084391f20baeb6a411a4411843389cc70fdd7eea602a9",
    "protocol_spec.md": "eb3690e0f368e21466a737526ab114b4db2a6daca1a3168f5d57ff7b25273cfd",
    "protocol_amendment_1.json": "e884b20a7b91fd43537a44344447228dd4de3ececb6970162d23a3af56dbc44f",
    "protocol_amendment_2.json": "532817917f6a3d099421cfefd8185bf1b203c6a4b96e79f18ecf46018ebd8ff8",
}
EXPECTED_PANEL_SHA = "5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db"
EXPECTED_OSREL_MANIFEST_SHA = "1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112"

HS_ALL = [60, 45, 20]
H_PRIMARY = 60
RHYTHMS_ALL = ["R-WEEK", "R-DAY", "R-FIRST"]
RHYTHMS_MAIN = ["R-WEEK", "R-DAY"]
P_MAIN, MP_MAIN = 20_000.0, 10
P_CTRL, MP_CTRL = 10_000.0, 20
INITIAL_CASH = 200_000.0
SPAN_YEARS = 17.0
N_BOOT = 10_000
SEED = 42
HOLM_ALPHA = 0.05

RECIPES_11 = [
    "POOL_BASE", "POOL_BASE_DEBT", "FULL", "NO_DEBT",
    "DROP_WK_OS", "DROP_WK_TURN", "DROP_D_TURN", "DROP_MA10", "DROP_VOL_EXP",
    "OS_LEFT", "OS_D_CORE",
]

FAMILY_A_COMPS = [
    {"id": "M_DEBT", "positive_is": "保留负债率<65%有益", "A": "FULL", "B": "NO_DEBT"},
    {"id": "M_WK_OS", "positive_is": "保留周线超卖有益", "A": "NO_DEBT", "B": "DROP_WK_OS"},
    {"id": "M_WK_TURN", "positive_is": "保留周线拐头有益", "A": "NO_DEBT", "B": "DROP_WK_TURN"},
    {"id": "M_D_TURN", "positive_is": "保留日线拐头有益", "A": "NO_DEBT", "B": "DROP_D_TURN"},
    {"id": "M_MA10", "positive_is": "保留收盘>MA10有益", "A": "NO_DEBT", "B": "DROP_MA10"},
    {"id": "M_VOL_EXP", "positive_is": "保留量能放大有益", "A": "NO_DEBT", "B": "DROP_VOL_EXP"},
]

BASELINE_ZERO_YEARS = [2014, 2015, 2016, 2019, 2020, 2023, 2025]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_hashes() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for name, exp in EXPECTED_SHA256.items():
        got = sha256_file(OUT_DIR / name)
        if got != exp:
            raise SystemExit(f"HASH MISMATCH on {name}: expected {exp}, got {got}. Refusing to run.")
        res[name] = got
    sha_file_txt = (OUT_DIR / "protocol_amendment_2.sha256").read_text(encoding="ascii").strip()
    if sha_file_txt != EXPECTED_SHA256["protocol_amendment_2.json"]:
        raise SystemExit("protocol_amendment_2.sha256 does not match expected hash")
    if sha256_file(ROOT / "data" / "stocks" / "panel.parquet") != EXPECTED_PANEL_SHA:
        raise SystemExit("Frozen panel.parquet SHA-256 mismatch! Aborting.")
    if sha256_file(ROOT / "reports" / "osratio_prereg" / "frozen_manifest.json") != EXPECTED_OSREL_MANIFEST_SHA:
        raise SystemExit("Sealed OS_rel frozen_manifest.json SHA-256 mismatch! Aborting.")
    res["data/stocks/panel.parquet"] = EXPECTED_PANEL_SHA
    res["reports/osratio_prereg/frozen_manifest.json"] = EXPECTED_OSREL_MANIFEST_SHA
    return res


def load_merged_ca() -> tuple[dict[str, pd.DataFrame], set[str], set[str], dict[str, Any]]:
    """In-memory merge: existing load_ca() caches preferred, new mainboard CA parquet fills missing keys."""
    actions_base, cached_base, base_meta = load_ca()
    new_ca_path = ROOT / "data" / "em_ref_v1" / "corporate_actions" / "corporate_actions.parquet"
    new_man_path = new_ca_path.parent / "corporate_actions_manifest.json"
    new_man = json.loads(new_man_path.read_text(encoding="utf-8"))
    new_cached = set(new_man.get("codes_cached", []))
    new_failed = set(new_man.get("codes_failed", []))
    new_loaded = load_actions(new_ca_path)

    base_frames = [g for _, g in sorted(actions_base.items(), key=lambda kv: kv[0])]
    base_df = pd.concat(base_frames, ignore_index=True) if base_frames else new_loaded.iloc[0:0].copy()
    comb = pd.concat([base_df, new_loaded], ignore_index=True).drop_duplicates(
        subset=["code", "ex_date", "record_date"], keep="first"
    )
    by_code = {str(c): g for c, g in comb.groupby("code", sort=False)}
    failed_all = new_failed - cached_base
    cached_all = (set(cached_base) | new_cached) - failed_all
    meta = {
        "base_cached_n": len(cached_base),
        "new_cached_n": len(new_cached),
        "merged_cached_n": len(cached_all),
        "merged_failed_n": len(failed_all),
        "base_rows": int(len(base_df)),
        "new_rows": int(len(new_loaded)),
        "merged_dedup_rows": int(len(comb)),
        "base_meta_dirs": {k: v for k, v in base_meta.items() if isinstance(v, dict)},
    }
    return by_code, cached_all, failed_all, meta


def build_ctx() -> tuple[Context, Any]:
    _, p_base, _ = _load_frozen_config(ROOT / "reports" / "module_a_datacare_v1" / "module_a_frozen_config.json")
    panel = load_panel_compact(ROOT / "data" / "stocks" / "panel.parquet")
    iv = load_intervals(ROOT / "data" / "stocks" / "special_treatment" / "special_treatment_intervals.parquet")
    panel, _ = apply_delist_overlay(panel, iv)
    ctx = Context(panel, p_base, verbose=False, assume_sorted=True)
    del panel
    return ctx, p_base


def get_baseline_h3mrl_h60(ctx: Context, p_base: Any) -> list[dict[str, Any]]:
    elig, oversold, reversal, h2 = breadth_masks(ctx)
    ba = _breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig = _trigger_from_arrays("H3-MR-L", ba, p_base)
    sigs, _, _ = select_h3_signals(ctx, h2, trig, "H3-MR-L", 60, p_base, liquidity="exclude_bottom_20pct_adv20")
    for s in sigs:
        s["signal_id"] = f"H3-MR-L|H60|{s['signal_date']}|{s['code']}"
    return sigs


class FastCALedger:
    """Exact per-trade NAV_account PnL replication matching simulate_account_portfolio."""

    def __init__(self, ctx: Context, actions_by_code: dict[str, pd.DataFrame]) -> None:
        self.ctx = ctx
        self.cal_ts = pd.to_datetime(ctx.cal_dates).normalize()
        self.cal_ns = self.cal_ts.values.astype("datetime64[ns]").astype(np.int64)
        date_to_cal = {pd.Timestamp(d).normalize(): i for i, d in enumerate(self.cal_ts)}
        self.ca: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for code, g in actions_by_code.items():
            if g is None or len(g) == 0:
                continue
            ex_ts = pd.to_datetime(g["ex_date"]).values.astype("datetime64[ns]")
            rec_ts = pd.to_datetime(g["record_date"]).values.astype("datetime64[ns]")
            order = np.argsort(ex_ts, kind="mergesort")
            ex_ts = ex_ts[order]
            rec_ts = rec_ts[order]
            cash = g["cash_per_share"].to_numpy(dtype=float)[order]
            shfac = g["share_factor"].to_numpy(dtype=float)[order]
            ex_cal = np.full(len(ex_ts), -1, dtype=np.int64)
            for k, t in enumerate(pd.DatetimeIndex(ex_ts)):
                ci = date_to_cal.get(t)
                if ci is not None:
                    ex_cal[k] = ci
            rec_ns = rec_ts.astype("datetime64[ns]").astype(np.int64)
            self.ca[code] = (ex_cal, rec_ns, cash, shfac)
        self.pnl_cache: dict[tuple[str, int, int], tuple[float, float, float, int] | None] = {}

    def clear_cache(self) -> None:
        self.pnl_cache.clear()

    def compute_one(self, code: str, sig_cal: int, h: int) -> tuple[tuple[float, float, float, int] | None, dict[str, Any]]:
        key = (code, sig_cal, h)
        if key in self.pnl_cache:
            return self.pnl_cache[key], self.ctx.trade(code, sig_cal, h)
        res = self.ctx.trade(code, sig_cal, h)
        if res.get("status") != "EXECUTED":
            self.pnl_cache[key] = None
            return None, res

        entry_cal = int(res["entry_cal"])
        exit_cal = int(res["exit_cal"])
        entry_ns = self.cal_ns[entry_cal]
        exit_ns = self.cal_ns[exit_cal]
        entry_ts = pd.Timestamp(self.cal_ts[entry_cal])
        exit_ts = pd.Timestamp(self.cal_ts[exit_cal])
        hold_cal_days = int((exit_ts - entry_ts).days)
        tax_rate = dividend_tax_rate(exit_ts, hold_cal_days)

        sh = int(res["shares"])
        div_net = 0.0
        div_gross = 0.0
        ca_arr = self.ca.get(code)
        if ca_arr is not None:
            ex_cal, rec_ns, cash, shfac = ca_arr
            m = (ex_cal >= entry_cal) & (ex_cal <= exit_cal) & (rec_ns >= entry_ns) & (rec_ns < exit_ns)
            for k in np.flatnonzero(m):
                gross = sh * float(cash[k])
                net = gross * (1.0 - tax_rate)
                div_gross += gross
                div_net += net
                if float(shfac[k]) != 1.0:
                    sh = int(np.floor(sh * float(shfac[k]) + 1e-9))

        proceeds = sh * float(res["exit_close_raw"])
        sell_fee = float(self.ctx.fee.cost("SELL", proceeds, exit_ts.date(), "stock").total)
        entry_amount = float(res["notional"])
        buy_fee = float(res["buy_fee"])
        pnl_ca = proceeds - sell_fee + div_net - entry_amount - buy_fee
        out = (pnl_ca, div_net, div_gross, sh)
        self.pnl_cache[key] = out
        return out, res


def trade_e_from_parts(pnl: float, entry_amount: float, buy_fee: float, hd: int) -> tuple[float, float]:
    nr = pnl / (entry_amount + buy_fee)
    return nr, nr - 0.10 * hd / 360.0


def e_for_signal(ledger: FastCALedger, code: str, cal: int, h: int) -> tuple[float | None, str, float | None]:
    """Returns (E_hurdle or None, status, net_return or None)."""
    out, res = ledger.compute_one(code, cal, h)
    st = res.get("status", "UNKNOWN")
    if out is None:
        return None, st, None
    nr, e_h = trade_e_from_parts(out[0], float(res["notional"]), float(res["buy_fee"]), int(res["holding_days"]))
    return e_h, st, nr


def evaluate_signals(
    ctx: Context,
    sigs: list[dict[str, Any]],
    h: int,
    ledger: FastCALedger,
) -> tuple[pd.DataFrame, Counter]:
    if not sigs:
        return pd.DataFrame(
            columns=["code", "signal_date", "cal_idx", "week_id", "entry_cal", "exit_cal", "holding_days",
                     "entry_amount", "buy_fee", "pnl", "div_net", "net_return", "E_hurdle"]
        ), Counter()

    uniq_pairs = sorted({(str(s["code"]), int(s["cal_idx"])) for s in sigs})
    pair_map: dict[tuple[str, int], tuple[Any, ...] | None] = {}
    for code, cal in uniq_pairs:
        out, res = ledger.compute_one(code, cal, h)
        if out is None:
            pair_map[(code, cal)] = None
        else:
            pnl_ca = out[0]
            div_net = out[1]
            entry_amount = float(res["notional"])
            buy_fee = float(res["buy_fee"])
            hd = int(res["holding_days"])
            net_ret, e_h = trade_e_from_parts(pnl_ca, entry_amount, buy_fee, hd)
            pair_map[(code, cal)] = (
                int(res["entry_cal"]), int(res["exit_cal"]), hd, entry_amount, buy_fee, pnl_ca, div_net, net_ret, e_h,
            )

    full_status: Counter = Counter()
    rows: list[tuple] = []
    for s in sigs:
        code = str(s["code"])
        cal = int(s["cal_idx"])
        pm = pair_map.get((code, cal))
        if pm is None:
            r = ctx.trade(code, cal, h)
            full_status[r.get("status", "UNKNOWN")] += 1
        else:
            full_status["EXECUTED"] += 1
            rows.append((code, s["signal_date"], cal, s["week_id"], *pm))
    exec_df = pd.DataFrame(
        rows,
        columns=["code", "signal_date", "cal_idx", "week_id", "entry_cal", "exit_cal", "holding_days",
                 "entry_amount", "buy_fee", "pnl", "div_net", "net_return", "E_hurdle"],
    )
    return exec_df, full_status


def add_trade_e_columns(tr: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    if len(tr) == 0:
        for c in ["net_return", "hurdle", "E_hurdle", "E_hurdle_242", "hurdle_242"]:
            tr[c] = pd.Series(dtype=float)
        tr["week_id"] = pd.Series(dtype=str)
        return tr
    sd = pd.to_datetime(tr["signal_date"]).astype("datetime64[ns]")
    iso = sd.dt.isocalendar()
    tr["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(iso.year, iso.week)]
    tr["net_return"] = tr["pnl"] / (tr["entry_amount"] + tr["buy_fee"])
    tr["hurdle"] = 0.10 * tr["holding_days"] / 360.0
    tr["E_hurdle"] = tr["net_return"] - tr["hurdle"]
    tr["hurdle_242"] = 0.10 * tr["holding_days"] / float(TRADING_DAYS)
    tr["E_hurdle_242"] = tr["net_return"] - tr["hurdle_242"]
    return tr


def signal_summary_from_exec(exec_df: pd.DataFrame, n_emitted: int, n_weeks_emitted: int, status_cnt: Counter, sel_skip: Counter) -> dict[str, Any]:
    n_exec = int(len(exec_df))
    n_wk_exec = int(exec_df["week_id"].nunique()) if n_exec else 0
    non_exec_status = {str(k): int(v) for k, v in status_cnt.items() if k != "EXECUTED" and v > 0}
    base: dict[str, Any] = {
        "n_emitted": int(n_emitted),
        "n_sig_exec": n_exec,
        "n_weeks_emitted": int(n_weeks_emitted),
        "n_weeks_sig_exec": n_wk_exec,
        "signal_skip_status": non_exec_status,
        "selection_skip_HOLDING_WINDOW": int(sel_skip.get("HOLDING_WINDOW", 0)),
    }
    if n_exec == 0:
        return {
            **base, "sig_mean_E_hurdle": None, "sig_mean_net": None, "sig_win_hurdle": None,
            "sig_week_mean_E_hurdle": None, "sig_payoff": None, "sig_profit_factor": None,
        }
    e = exec_df["E_hurdle"].to_numpy(dtype=float)
    nr = exec_df["net_return"].to_numpy(dtype=float)
    wk_means = exec_df.groupby("week_id")["E_hurdle"].mean()
    wins, losses = nr[nr > 0], nr[nr < 0]
    return {
        **base,
        "sig_mean_E_hurdle": float(e.mean()),
        "sig_mean_net": float(nr.mean()),
        "sig_win_hurdle": float((e > 0).mean()),
        "sig_week_mean_E_hurdle": float(wk_means.mean()),
        "sig_payoff": float(payoff_ratio(nr)) if len(wins) and len(losses) else None,
        "sig_profit_factor": float(profit_factor(nr)) if len(losses) else None,
    }


def _subperiod_holding_stats(
    cal_dates_ts: pd.DatetimeIndex,
    active: np.ndarray,
    base_arr: np.ndarray,
    p_stock: np.ndarray,
    b300_r: np.ndarray,
    b300_v: np.ndarray,
) -> dict[str, Any]:
    years = cal_dates_ts.year.values
    masks: dict[str, np.ndarray] = {
        "2010-2018": years <= 2018,
        "2019-2026": years >= 2019,
        "zero_signal_years_combined": np.isin(years, BASELINE_ZERO_YEARS),
    }
    for zy in BASELINE_ZERO_YEARS:
        masks[f"zero_year_{zy}"] = years == zy
    out: dict[str, Any] = {}
    for name, ym in masks.items():
        m = active & ym
        hs = holding_cagr_from_mask(p_stock, base_arr, m, TRADING_DAYS)
        bm3 = benchmark_cagr_on_mask(b300_r, m & b300_v, TRADING_DAYS)["bench_cagr"] if m.sum() else 0.0
        out[name] = {
            "d_hold": int(hs["d_hold"]),
            "holding_cagr_242": float(hs["holding_cagr"]),
            "holding_mdd": float(hs["holding_mdd"]),
            "bench_cagr_300_same_days": float(bm3),
            "excess_cagr_300_same_days": float(hs["holding_cagr"] - bm3) if hs["d_hold"] > 0 else None,
        }
    return out


def account_eval(
    ctx: Context,
    tag: str,
    h: int,
    sigs: list[dict[str, Any]],
    sel_skip: Counter,
    p_cur: Any,
    actions_by_code: dict[str, pd.DataFrame],
    ca_cached: set[str],
    ca_failed: set[str],
    ledger: FastCALedger,
    bench: dict[str, tuple[np.ndarray, np.ndarray]],
    cal_dates_ts: pd.DatetimeIndex,
    do_clean_rerun: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    outcomes = {s["signal_id"]: ctx.trade(s["code"], int(s["cal_idx"]), h) for s in sigs}
    res = simulate_account_portfolio(ctx, tag, h, sigs, outcomes, p_cur, Counter(sel_skip), actions_by_code)
    summary, tr_df = _summarize_one_account(
        ctx, h, sigs, res, p_cur, actions_by_code, ca_cached, ca_failed, ledger, bench, cal_dates_ts
    )

    n_ufj = int(summary["ca_audit"]["n_trades_with_unmatched_factor_jump"])
    ca_cov_ok = bool(summary["ca_audit"]["ca_coverage_ge_95"])
    if do_clean_rerun and n_ufj > 0 and len(tr_df) > 0:
        trs = res["trades"]
        uflags = summary.pop("_ufj_flags")
        bad_keys = {
            (str(t["code"]), str(pd.Timestamp(t["signal_date"]).date()))
            for t, is_bad in zip(trs, uflags) if is_bad
        }
        sigs_clean = [s for s in sigs if (str(s["code"]), str(pd.Timestamp(s["signal_date"]).date())) not in bad_keys]
        outcomes_c = {s["signal_id"]: ctx.trade(s["code"], int(s["cal_idx"]), h) for s in sigs_clean}
        res_c = simulate_account_portfolio(ctx, tag + "_cleanCA", h, sigs_clean, outcomes_c, p_cur, Counter(sel_skip), actions_by_code)
        summ_c, _ = _summarize_one_account(
            ctx, h, sigs_clean, res_c, p_cur, actions_by_code, ca_cached, ca_failed, ledger, bench, cal_dates_ts
        )
        clean_ca_cov_ok = bool(summ_c["ca_audit"]["ca_coverage_ge_95"])
        clean_all_ok = bool(clean_ca_cov_ok and summ_c["a_group_strict_pass_all"] and summ_c["b1_pass"] and summ_c["b2_pass"])
        clean_info = {
            "clean_rerun_performed": True,
            "n_removed_signals": len(sigs) - len(sigs_clean),
            "clean_ca_coverage": summ_c["ca_audit"]["ca_coverage"],
            "clean_ca_cov_ok": clean_ca_cov_ok,
            "clean_account": summ_c["account"],
            "clean_holding_quality": summ_c["holding_quality"],
            "clean_a_group_pass_all": summ_c["a_group"]["pass_all"],
            "clean_a_group_pass_all_strict": summ_c["a_group_strict_pass_all"],
            "clean_b1_pass": summ_c["b1_pass"],
            "clean_b2_pass": summ_c["b2_pass"],
            "clean_b1_b2_pass": summ_c["b1_pass"] and summ_c["b2_pass"],
            "clean_all_gate_pass": clean_all_ok,
            "clean_n_trades": int(summ_c["n_trades"]),
        }
    else:
        if n_ufj == 0:
            reason = "zero unmatched_factor_jump trades, clean ledger identical to main ledger"
        else:
            reason = "clean rerun skipped (do_clean_rerun=False for non-primary grid cell)"
        clean_info = {
            "clean_rerun_performed": False,
            "clean_identical_reason": reason,
            "clean_ca_coverage": summary["ca_audit"]["ca_coverage"],
            "clean_ca_cov_ok": ca_cov_ok,
            "clean_account": summary["account"],
            "clean_holding_quality": summary["holding_quality"],
            "clean_a_group_pass_all": summary["a_group"]["pass_all"],
            "clean_a_group_pass_all_strict": summary["a_group_strict_pass_all"],
            "clean_b1_pass": summary["b1_pass"],
            "clean_b2_pass": summary["b2_pass"],
            "clean_b1_b2_pass": summary["b1_pass"] and summary["b2_pass"],
            "clean_all_gate_pass": bool(ca_cov_ok and summary["a_group_strict_pass_all"] and summary["b1_pass"] and summary["b2_pass"]),
            "clean_n_trades": int(summary["n_trades"]),
        }
    summary["clean_ca_sensitivity"] = clean_info
    summary.pop("_trades_with_ufj_flag", None)
    summary.pop("_ufj_flags", None)
    return summary, tr_df


def _summarize_one_account(
    ctx: Context,
    h: int,
    sigs: list[dict[str, Any]],
    res: dict[str, Any],
    p_cur: Any,
    actions_by_code: dict[str, pd.DataFrame],
    ca_cached: set[str],
    ca_failed: set[str],
    ledger: FastCALedger,
    bench: dict[str, tuple[np.ndarray, np.ndarray]],
    cal_dates_ts: pd.DatetimeIndex,
) -> tuple[dict[str, Any], pd.DataFrame]:
    nr, trs = res["nav_rows"], res["trades"]
    n = len(nr)
    nav_s = np.array([r["nav_account"] for r in nr], dtype=float)
    inv = np.array([r["invested"] for r in nr], dtype=float)
    cint = np.array([r["cash_interest_cum"] for r in nr], dtype=float)
    interest_orig = np.diff(np.concatenate([[0.0], cint]))
    cash = nav_s - inv
    dates = cal_dates_ts.values.astype("datetime64[ns]")

    nav10 = _nav_with_main_interest(cash, interest_orig, inv, p_cur.initial_cash)
    cagr10 = float((nav10[-1] / nav10[0]) ** (TRADING_DAYS / (n - 1)) - 1.0) if n > 1 and nav10[0] > 0 and nav10[-1] > 0 else 0.0
    mdd10 = float(max_drawdown(nav10)) if n > 0 else 0.0
    cagr_sh = float((nav_s[-1] / nav_s[0]) ** (TRADING_DAYS / (n - 1)) - 1.0) if n > 1 and nav_s[0] > 0 and nav_s[-1] > 0 else 0.0
    mdd_sh = float(max_drawdown(nav_s)) if n > 0 else 0.0

    buy_not = np.zeros(n)
    dpos = {pd.Timestamp(d).normalize(): i for i, d in enumerate(cal_dates_ts)}
    for t in trs:
        buy_not[dpos[pd.Timestamp(t["entry_date"]).normalize()]] += float(t["entry_amount"])
    s = compressed_holding_series(nav_s, inv, buy_not, initial_cash=p_cur.initial_cash, interest_daily=interest_orig)
    active, base_arr, p_stock = s["active"], s["base"], s["p_stock"]
    hc = holding_cagr_from_mask(p_stock, base_arr, active, TRADING_DAYS)
    n_cal = natural_days_in_active_spans(dates, active)
    cagr_cal = hc["mult"] ** (365.25 / n_cal) - 1.0 if n_cal > 0 and hc["mult"] > 0 else 0.0

    b300_r, b300_v = bench["300"]
    m300 = active & b300_v
    bm300 = benchmark_cagr_on_mask(b300_r, m300, TRADING_DAYS)["bench_cagr"] if m300.sum() else 0.0
    h300_win = holding_cagr_from_mask(p_stock, base_arr, m300, TRADING_DAYS)["holding_cagr"] if m300.sum() else 0.0
    exc300 = h300_win - bm300

    b905_r, b905_v = bench["905"]
    m905 = active & b905_v
    bm905 = benchmark_cagr_on_mask(b905_r, m905, TRADING_DAYS)["bench_cagr"] if m905.sum() else 0.0
    h905_win = holding_cagr_from_mask(p_stock, base_arr, m905, TRADING_DAYS)["holding_cagr"] if m905.sum() else 0.0
    exc905 = h905_win - bm905

    b1000_r, b1000_v = bench["1000"]
    m1000 = active & b1000_v
    bm1000 = benchmark_cagr_on_mask(b1000_r, m1000, TRADING_DAYS)["bench_cagr"] if m1000.sum() else 0.0
    h1000_win = holding_cagr_from_mask(p_stock, base_arr, m1000, TRADING_DAYS)["holding_cagr"] if m1000.sum() else None
    exc1000 = (h1000_win - bm1000) if h1000_win is not None else None

    subperiods_account = _subperiod_holding_stats(cal_dates_ts, active, base_arr, p_stock, b300_r, b300_v)

    n_wk_emitted = len({s_["week_id"] for s_ in sigs}) if sigs else 0
    exec_sig_weeks = set()
    for s_ in sigs:
        oc = ctx.trade(s_["code"], int(s_["cal_idx"]), h)
        if oc.get("status") == "EXECUTED":
            exec_sig_weeks.add(s_["week_id"])
    n_wk_sig_exec = len(exec_sig_weeks)
    sig_week_by_key = {(str(s_["code"]), str(pd.Timestamp(s_["signal_date"]).date())): s_["week_id"] for s_ in sigs}
    n_wk_traded = len({sig_week_by_key.get((str(t["code"]), str(pd.Timestamp(t["signal_date"]).date())), "") for t in trs}) if trs else 0

    tr_df = add_trade_e_columns(pd.DataFrame(trs)) if trs else add_trade_e_columns(pd.DataFrame(columns=["pnl", "entry_amount", "buy_fee", "holding_days", "signal_date"]))

    max_pnl_recon_err = 0.0
    for t in trs:
        cal_sig = int(dpos[pd.Timestamp(t["signal_date"]).normalize()])
        out, _ = ledger.compute_one(str(t["code"]), cal_sig, h)
        if out is not None:
            max_pnl_recon_err = max(max_pnl_recon_err, abs(float(out[0]) - float(t["pnl"])))
    if max_pnl_recon_err >= 1e-4:
        raise AssertionError(f"pnl_ca reconciliation failed: max abs error {max_pnl_recon_err} >= 1e-4")

    span_exact = (pd.Timestamp(cal_dates_ts[-1]) - pd.Timestamp(cal_dates_ts[0])).days / 365.25
    if len(tr_df):
        st_tr = summarize_cell_trades(tr_df, n_wk_sig_exec, SPAN_YEARS)
    else:
        st_tr = {
            "mean_net": 0.0, "mean_E_hurdle": 0.0, "win_hurdle": 0.0, "payoff": None, "profit_factor": None,
            "mean_holding_days": 0.0, "n_clusters": 0,
        }
    st_for_judge = {
        "cagr_nav": cagr10, "mdd_nav": mdd10,
        "mean_E_hurdle": st_tr["mean_E_hurdle"], "win_hurdle": st_tr["win_hurdle"],
        "trades_per_year": len(tr_df) / SPAN_YEARS, "n_clusters_signal": n_wk_sig_exec,
        "payoff": st_tr["payoff"], "profit_factor": st_tr["profit_factor"],
    }
    v_a = judge_v16(st_for_judge)
    v_a_sh = judge_v16({**st_for_judge, "cagr_nav": cagr_sh, "mdd_nav": mdd_sh})
    a_strict_pass = bool(v_a["pass_all"] and n_wk_emitted >= 30 and n_wk_sig_exec >= 30)

    b1_pass = bool(hc["holding_cagr"] > 0.10 and exc300 > 0.0)
    b2_pass = bool(n_wk_emitted >= 30 and n_wk_sig_exec >= 30 and hc["d_hold"] >= 300)
    label_cls = classify_holding_quality(
        excess_cagr_300=exc300, excess_cagr_1000=None, d_hold=int(hc["d_hold"]),
        n_indep_weeks=int(min(n_wk_emitted, n_wk_sig_exec)), account_cagr10=cagr10, holding_cagr_242=float(hc["holding_cagr"]),
    )

    ca_cov = (sum(1 for t in trs if str(t["code"]) in ca_cached and str(t["code"]) not in ca_failed) / len(trs)) if trs else None
    ufj_flags: list[bool] = []
    ufj_events_sample: list[dict[str, Any]] = []
    if trs:
        date_to_cal = {pd.Timestamp(d).normalize(): i for i, d in enumerate(cal_dates_ts)}
        cal_ts_norm = cal_dates_ts.normalize()
        factor_cache: dict[str, tuple[np.ndarray, np.ndarray, set]] = {}
        for t in trs:
            code = str(t["code"])
            if code not in factor_cache:
                arr = ctx.by_code.get(code)
                if arr is None:
                    factor_cache[code] = (np.array([]), np.array([]), set())
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        fac = np.asarray(arr["adj_close"], dtype=float) / np.asarray(arr["close"], dtype=float)
                    c_arr = np.asarray(arr["cal_idx"], dtype=np.int64)
                    acts = actions_by_code.get(code)
                    ex_set = set(pd.DatetimeIndex(acts["ex_date"]).normalize().tolist()) if acts is not None and len(acts) else set()
                    factor_cache[code] = (c_arr, fac, ex_set)
            c_arr, fac, ex_set = factor_cache[code]
            if len(c_arr) == 0:
                ufj_flags.append(False)
                continue
            ec = date_to_cal[pd.Timestamp(t["entry_date"]).normalize()]
            xc = date_to_cal[pd.Timestamp(t["exit_date"]).normalize()]
            i0 = int(np.searchsorted(c_arr, ec, side="right"))
            i1 = int(np.searchsorted(c_arr, xc, side="right"))
            bad = False
            for i in range(i0, min(i1, len(c_arr))):
                if i - 1 < 0:
                    continue
                f0, f1 = fac[i - 1], fac[i]
                if np.isfinite(f0) and np.isfinite(f1) and f0 > 0 and abs(f1 / f0 - 1.0) > 1e-6:
                    d_ex = cal_ts_norm[c_arr[i]]
                    if d_ex not in ex_set:
                        bad = True
                        if len(ufj_events_sample) < 20:
                            ufj_events_sample.append({"code": code, "jump_date": str(d_ex.date()), "signal_date": str(pd.Timestamp(t["signal_date"]).date()), "factor_ratio": float(f1 / f0)})
            ufj_flags.append(bad)
    else:
        ufj_flags = [False] * len(trs)
    n_ufj_tr = sum(1 for x in ufj_flags if x)

    roic = roic_ann_from_arrays([t["pnl"] for t in trs], [t["entry_amount"] for t in trs], [t["holding_days"] for t in trs], TRADING_DAYS) if trs else 0.0
    mean_net = float(np.mean([(t["proceeds"] - t["sell_fee"] + t["dividends_net"] - t["entry_amount"] - t["buy_fee"]) / t["entry_amount"] for t in trs])) if trs else 0.0

    summary: dict[str, Any] = {
        "h": int(h), "P": float(p_cur.budget), "max_positions": int(p_cur.max_positions),
        "n_trades": int(len(tr_df)),
        "n_trades_per_year_17": float(len(tr_df) / SPAN_YEARS),
        "n_trades_per_year_exact_cal": float(len(tr_df) / span_exact),
        "n_weeks_emitted": int(n_wk_emitted), "n_weeks_sig_exec": int(n_wk_sig_exec), "n_weeks_traded": int(n_wk_traded),
        "n_indep_weeks_signal": int(n_wk_sig_exec),
        "mean_net": mean_net, "mean_E_hurdle": float(st_tr["mean_E_hurdle"]), "win_hurdle": float(st_tr["win_hurdle"]),
        "payoff": st_tr["payoff"], "profit_factor": st_tr["profit_factor"], "mean_holding_days": float(st_tr["mean_holding_days"]),
        "roic_ann": float(roic), "u": float(np.mean(inv / p_cur.initial_cash)) if n else 0.0, "sum_pnl": float(sum(t["pnl"] for t in trs)),
        "account": {
            "cagr_idle10": cagr10, "mdd_idle10": mdd10,
            "cagr_idle_shibor": cagr_sh, "mdd_idle_shibor": mdd_sh,
            "final_nav_idle10": float(nav10[-1]) if n else p_cur.initial_cash,
            "final_nav_shibor": float(nav_s[-1]) if n else p_cur.initial_cash,
        },
        "holding_quality": {
            "holding_cagr_242": float(hc["holding_cagr"]),
            "holding_cagr_cal365": float(cagr_cal),
            "holding_mdd": float(hc["holding_mdd"]),
            "d_hold": int(hc["d_hold"]),
            "time_in_market": float(hc["d_hold"] / n) if n else 0.0,
            "u": float(np.mean(inv / p_cur.initial_cash)) if n else 0.0,
            "bench_cagr_300": float(bm300), "excess_cagr_300": float(exc300),
            "bench_cagr_500": float(bm905),
            "holding_cagr_500_win": float(h905_win) if m905.sum() else None,
            "excess_cagr_500": float(exc905) if m905.sum() else None,
            "bench_cagr_1000": float(bm1000),
            "holding_cagr_1000_win": float(h1000_win) if h1000_win is not None else None,
            "excess_cagr_1000": float(exc1000) if exc1000 is not None else None,
            "d_hold_1000_common": int(m1000.sum()),
            "deep_mdd_warning_below_minus35": bool(hc["holding_mdd"] < -0.35),
        },
        "subperiods_account": subperiods_account,
        "b1_pass": b1_pass, "b2_pass": b2_pass, "b3_disclosed": True, "quality_label": label_cls,
        "a_group": v_a, "a_group_shibor_idle": v_a_sh, "a_group_strict_pass_all": a_strict_pass,
        "ca_audit": {
            "ca_coverage": ca_cov, "ca_coverage_ge_95": bool(ca_cov is not None and ca_cov >= 0.95),
            "n_trades_with_unmatched_factor_jump": int(n_ufj_tr),
            "unmatched_factor_jump_events_sample": ufj_events_sample,
        },
        "pnl_reconciliation_max_abs_err": float(max_pnl_recon_err),
        "skip_reasons": {str(k): int(v) for k, v in res["summary"]["skip_reasons"].items()},
        "_ufj_flags": ufj_flags,
    }
    return summary, tr_df


def _week_mean_stats(exec_df: pd.DataFrame, mask: np.ndarray | None = None) -> tuple[float | None, int]:
    sub = exec_df if mask is None else exec_df[mask]
    if len(sub) == 0:
        return None, 0
    wk = sub.groupby("week_id")["E_hurdle"].mean()
    return float(wk.mean()), int(len(wk))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    ps = [float(p) if (p is not None and np.isfinite(p)) else 1.0 for p in pvals]
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * ps[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def _emp_p_two(vals: np.ndarray, n_boot: int) -> float:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    n_le0 = int((vals <= 0).sum())
    n_ge0 = int((vals >= 0).sum())
    return float(min(1.0, 2.0 * min((n_le0 + 1) / (n_boot + 1), (n_ge0 + 1) / (n_boot + 1))))


def bootstrap_diff(
    execA: pd.DataFrame,
    execB: pd.DataFrame,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired ISO-week cluster bootstrap of week-mean diff and simple-mean diff.

    Multinomial(m, 1/m) cluster counts are the exact count distribution of resampling m clusters with replacement.
    Same drawn cluster weights applied to A and B; each week occurrence gets equal weight.
    """
    u_weeks = sorted(set(execA["week_id"].unique()) | set(execB["week_id"].unique()))
    m = len(u_weeks)
    base_meta = {
        "n_weeks_union": int(m), "n_weeks_A": int(execA["week_id"].nunique()), "n_weeks_B": int(execB["week_id"].nunique()),
        "n_boot": n_boot,
    }
    if m == 0 or len(execA) == 0 or len(execB) == 0:
        return {
            **base_meta, "diff_week_mean": None, "wk_mean_A": None, "wk_mean_B": None,
            "p_two_sided_week_mean": None, "ci95_week_mean": [None, None],
            "diff_simple_mean": None, "p_two_sided_simple_mean": None,
        }

    ga = execA.groupby("week_id")["E_hurdle"].agg(["mean", "count"]).reindex(u_weeks)
    gb = execB.groupby("week_id")["E_hurdle"].agg(["mean", "count"]).reindex(u_weeks)
    meanE_A = ga["mean"].fillna(0.0).to_numpy(dtype=float)
    has_A = (ga["count"].fillna(0.0).to_numpy(dtype=float) > 0).astype(float)
    cnt_A = ga["count"].fillna(0.0).to_numpy(dtype=float)
    sum_A = meanE_A * cnt_A

    meanE_B = gb["mean"].fillna(0.0).to_numpy(dtype=float)
    has_B = (gb["count"].fillna(0.0).to_numpy(dtype=float) > 0).astype(float)
    cnt_B = gb["count"].fillna(0.0).to_numpy(dtype=float)
    sum_B = meanE_B * cnt_B

    Wb = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot).astype(np.float64)
    den_A = Wb @ has_A
    den_B = Wb @ has_B
    ok_rows = (den_A > 0) & (den_B > 0)
    d_wk = ((Wb @ meanE_A)[ok_rows] / den_A[ok_rows]) - ((Wb @ meanE_B)[ok_rows] / den_B[ok_rows])

    den_cA = Wb @ cnt_A
    den_cB = Wb @ cnt_B
    ok_c = (den_cA > 0) & (den_cB > 0)
    d_sm = ((Wb @ sum_A)[ok_c] / den_cA[ok_c]) - ((Wb @ sum_B)[ok_c] / den_cB[ok_c])

    pt_wk_A = float(meanE_A[has_A > 0].mean())
    pt_wk_B = float(meanE_B[has_B > 0].mean())
    lo, hi = np.percentile(d_wk, [2.5, 97.5]) if len(d_wk) else (np.nan, np.nan)
    return {
        **base_meta,
        "diff_week_mean": pt_wk_A - pt_wk_B, "wk_mean_A": pt_wk_A, "wk_mean_B": pt_wk_B,
        "p_two_sided_week_mean": _emp_p_two(d_wk, n_boot),
        "ci95_week_mean": [float(lo) if np.isfinite(lo) else None, float(hi) if np.isfinite(hi) else None],
        "diff_simple_mean": float(execA["E_hurdle"].mean() - execB["E_hurdle"].mean()),
        "p_two_sided_simple_mean": _emp_p_two(d_sm, n_boot),
    }


def nonoverlap_batch_stats(
    execA: pd.DataFrame, execB: pd.DataFrame, h: int, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, df in (("A", execA), ("B", execB)):
        if len(df) == 0:
            out[name] = {"n_nonempty_batches": 0, "mean_batch_E": None, "ci95": [None, None]}
            continue
        b = (df["cal_idx"].to_numpy(dtype=np.int64) // int(h)).astype(np.int64)
        g = pd.DataFrame({"b": b, "e": df["E_hurdle"].to_numpy(dtype=float)}).groupby("b")["e"].agg(["mean", "count"])
        means = g["mean"].to_numpy(dtype=float)
        nb = len(means)
        Wb = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=n_boot).astype(np.float64)
        m_b = (Wb @ means) / np.maximum(Wb.sum(axis=1), 1.0)
        out[name] = {
            "n_nonempty_batches": int(nb), "mean_batch_E": float(means.mean()),
            "ci95": [float(np.percentile(m_b, 2.5)), float(np.percentile(m_b, 97.5))],
        }

    if len(execA) and len(execB):
        ba = execA["cal_idx"].to_numpy(dtype=np.int64) // int(h)
        bb = execB["cal_idx"].to_numpy(dtype=np.int64) // int(h)
        ga = pd.DataFrame({"b": ba, "e": execA["E_hurdle"].to_numpy(float)}).groupby("b")["e"].mean()
        gb = pd.DataFrame({"b": bb, "e": execB["E_hurdle"].to_numpy(float)}).groupby("b")["e"].mean()
        common = sorted(set(ga.index) & set(gb.index))
        if common:
            diffs = (ga.loc[common] - gb.loc[common]).to_numpy(dtype=float)
            # bootstrap over common batches for CI
            Wb = rng.multinomial(len(common), np.full(len(common), 1.0 / len(common)), size=n_boot).astype(np.float64)
            mb = (Wb @ diffs) / np.maximum(Wb.sum(axis=1), 1.0)
            out["paired_common_batches"] = {
                "n_common_batches": int(len(common)), "mean_batch_diff": float(diffs.mean()),
                "ci95_mean_diff": [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))],
            }
        else:
            out["paired_common_batches"] = {"n_common_batches": 0, "mean_batch_diff": None, "ci95_mean_diff": [None, None]}
    else:
        out["paired_common_batches"] = {"n_common_batches": 0, "mean_batch_diff": None, "ci95_mean_diff": [None, None]}
    return out


def paired_cluster_boot_mean(
    d_vals: np.ndarray, clusters: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, Any]:
    uniq, inv = np.unique(clusters, return_inverse=True)
    m = len(uniq)
    if len(d_vals) == 0 or m == 0:
        return {"mean": None, "p_two_sided": None, "ci95": [None, None], "n_paired": int(len(d_vals)), "n_clusters": int(m), "n_boot": n_boot}
    sums = np.bincount(inv, weights=d_vals, minlength=m).astype(float)
    cnts = np.bincount(inv, minlength=m).astype(float)
    Wb = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot).astype(np.float64)
    den = Wb @ cnts
    means_b = (Wb @ sums)[den > 0] / den[den > 0]
    lo, hi = np.percentile(means_b, [2.5, 97.5])
    return {
        "mean": float(d_vals.mean()),
        "p_two_sided": _emp_p_two(means_b, n_boot),
        "ci95": [float(lo), float(hi)],
        "n_paired": int(len(d_vals)), "n_clusters": int(m), "n_boot": n_boot,
    }


def run_selfcheck(
    ctx: Context,
    p_base: Any,
    actions_by_code: dict[str, pd.DataFrame],
    ca_cached: set[str],
    ca_failed: set[str],
    feat: pd.DataFrame,
    cal_dates_feat: np.ndarray,
) -> dict[str, Any]:
    ctx_cal_ts = pd.to_datetime(ctx.cal_dates).astype("datetime64[ns]")
    assert len(cal_dates_feat) == len(ctx_cal_ts) and np.array_equal(np.asarray(cal_dates_feat, dtype="datetime64[ns]"), ctx_cal_ts.values), "features_main calendar != ctx calendar"
    assert np.array_equal(
        feat["cal_idx"].to_numpy(dtype=np.int64),
        feat["date"].map({pd.Timestamp(d): i for i, d in enumerate(ctx_cal_ts)}).to_numpy(dtype=np.int64),
    ), "features_main cal_idx mismatch"

    ledger = FastCALedger(ctx, actions_by_code)
    p_cur = replace(p_base, budget=P_MAIN, max_positions=MP_MAIN)
    _reset_ctx_for_budget(ctx, p_cur)
    ledger.clear_cache()

    sigs = get_baseline_h3mrl_h60(ctx, p_base)
    dates = ctx_cal_ts.values.astype("datetime64[ns]")
    bench = {
        "300": _load_index_daily_ret("data/index/H00300.parquet", dates),
        "1000": _load_index_daily_ret("data/index/H00852.parquet", dates),
        "905": _load_index_daily_ret("data/index/H00905.parquet", dates),
    }
    summary, _ = account_eval(
        ctx, "H3-MR-L", 60, sigs, Counter(), p_cur, actions_by_code, ca_cached, ca_failed,
        ledger, bench, ctx_cal_ts, do_clean_rerun=False,
    )
    ref_all = json.loads((ROOT / "reports" / "holding_period_metrics_v1" / "holding_period_report.json").read_text(encoding="utf-8"))
    rref = next(c for c in ref_all["combos"] if c["P"] == 20000.0 and c["h"] == 60)
    diffs = {
        "cagr_idle10": abs(summary["account"]["cagr_idle10"] - rref["account"]["cagr_idle10"]),
        "mdd_idle10": abs(summary["account"]["mdd_idle10"] - rref["account"]["mdd_idle10"]),
        "cagr_idle_shibor": abs(summary["account"]["cagr_idle_shibor"] - rref["account"]["cagr_idle_shibor"]),
        "mdd_idle_shibor": abs(summary["account"]["mdd_idle_shibor"] - rref["account"]["mdd_idle_shibor"]),
        "holding_cagr_242": abs(summary["holding_quality"]["holding_cagr_242"] - rref["holding_quality"]["holding_cagr_242"]),
        "holding_mdd": abs(summary["holding_quality"]["holding_mdd"] - rref["holding_quality"]["holding_mdd"]),
        "time_in_market": abs(summary["holding_quality"]["time_in_market"] - rref["holding_quality"]["time_in_market"]),
        "excess_cagr_300": abs(summary["holding_quality"]["excess_cagr_300"] - rref["holding_quality"]["excess_cagr_300"]),
        "bench_cagr_300": abs(summary["holding_quality"]["bench_cagr_300"] - rref["holding_quality"]["bench_cagr_300"]),
        "excess_cagr_1000": abs(summary["holding_quality"]["excess_cagr_1000"] - rref["holding_quality"]["excess_cagr_1000"]),
        "n_trades": abs(summary["n_trades"] - rref["n_trades"]),
        "d_hold": abs(summary["holding_quality"]["d_hold"] - rref["holding_quality"]["d_hold"]),
    }
    max_diff = max(float(v) for v in diffs.values())
    if max_diff >= 1e-9:
        raise SystemExit(f"BASELINE SELFCHECK FAILED: max diff {max_diff} >= 1e-9 -> {diffs}")

    exec_df, st_cnt = evaluate_signals(ctx, sigs, 60, ledger)
    s_sum = signal_summary_from_exec(exec_df, len(sigs), len({s["week_id"] for s in sigs}), st_cnt, Counter())
    return {
        "passed": True,
        "baseline_max_abs_diff_vs_official_holding_report": max_diff,
        "baseline_diffs_detail": diffs,
        "baseline_account_full_summary": {k: v for k, v in summary.items() if k != "skip_reasons"},
        "baseline_signal_layer_pnl_recon_max_err": summary["pnl_reconciliation_max_abs_err"],
        "baseline_signal_summary": s_sum,
        "ca_audit_on_baseline": summary["ca_audit"],
    }


def _build_signal_layers_for_year_rows(exec_df: pd.DataFrame, years_arr: np.ndarray) -> dict[str, Any]:
    masks = {"2010-2018": years_arr <= 2018, "2019-2026": years_arr >= 2019, "zero_signal_years_combined": np.isin(years_arr, BASELINE_ZERO_YEARS)}
    for zy in BASELINE_ZERO_YEARS:
        masks[f"zero_year_{zy}"] = years_arr == zy
    out: dict[str, Any] = {}
    for k, m in masks.items():
        sub = exec_df[m]
        wm, nwk = _week_mean_stats(sub)
        n_ex = int(len(sub))
        out[k] = {
            "n_sig_exec": n_ex,
            "n_weeks_sig_exec": int(sub["week_id"].nunique()) if n_ex else 0,
            "sig_mean_E_hurdle": float(sub["E_hurdle"].mean()) if n_ex else None,
            "sig_week_mean_E_hurdle": wm,
            "sig_win_hurdle": float((sub["E_hurdle"] > 0).mean()) if n_ex else None,
            "underpowered_n_weeks_lt30": bool(nwk < 30),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    hash_info = verify_all_hashes()
    print(f"[gate] all protocol/data/sealed hashes verified ({time.time()-t0:.1f}s)", flush=True)

    tdx_rep = json.loads((ROOT / "data/em_ref_v1/csi_cons_final/tdx_csi800_build_report.json").read_text(encoding="utf-8"))
    assert tdx_rep.get("published") is True
    mem_p = ROOT / "data/em_ref_v1/csi_cons_final/csi300_500_daily_membership.parquet"
    assert sha256_file(mem_p) == tdx_rep["output_parquet_sha256"], "membership parquet SHA mismatch"

    feat_manifest = json.loads((ROOT / "data/em_ref_v1/features_main_manifest.json").read_text(encoding="utf-8"))
    feat_p = ROOT / "data/em_ref_v1/features_main.parquet"
    assert sha256_file(feat_p) == feat_manifest["file_sha256"], "features_main SHA mismatch vs manifest"

    print("[load] loading features_main and CSI800 daily membership...", flush=True)
    feat_cols = [
        "code", "date", "cal_idx", "close", "adj_close", "volume", "vol_ma5", "vol_ma20", "vol_rank_pct",
        "float_shares", "float_mcap", "is_st", "delist_period", "flags_ok", "tradestatus", "listed_days", "daily_count",
        "total_mcap", "debt_ratio", "dJ", "dDIF", "dMACDbar", "ma10",
        "wK_dyn", "wJ_dyn", "wJup_dyn", "wBarup_dyn", "wK_fri", "wJ_fri", "wJup_fri", "wBarup_fri",
    ]
    feat = pd.read_parquet(feat_p, columns=feat_cols)
    feat["code"] = feat["code"].astype(str)
    feat = feat.sort_values(["code", "cal_idx"], kind="mergesort").reset_index(drop=True)
    cal_dates_feat = np.unique(feat["date"].values.astype("datetime64[ns]"))
    assert len(feat) == 10_556_018

    mem_df = pd.read_parquet(mem_p, columns=["date", "code", "in_hs300", "in_zz500"])
    mem_df["date"] = pd.to_datetime(mem_df["date"]).astype("datetime64[ns]")
    mem_df["code"] = mem_df["code"].astype(str)
    mem_df = mem_df[mem_df["code"].str[:2].isin(["60", "00"])][["date", "code", "in_hs300", "in_zz500"]].copy()
    order_before = feat[["code", "date"]].copy()
    feat = feat.merge(mem_df, on=["date", "code"], how="left", sort=False)
    assert len(feat) == len(order_before)
    assert (feat["code"].to_numpy() == order_before["code"].to_numpy()).all() and (feat["date"].to_numpy() == order_before["date"].to_numpy()).all(), "merge reordered rows!"
    del order_before, mem_df

    in_csi800 = (feat["in_hs300"].fillna(False).astype(bool) | feat["in_zz500"].fillna(False).astype(bool)).to_numpy(dtype=bool)
    feat = feat.drop(columns=["in_hs300", "in_zz500"])
    assert not in_csi800[feat["code"].to_numpy() == "000043"].any(), "000043 in CSI800 unexpectedly"
    print(f"[load] features + CSI800 mask ready ({time.time()-t0:.1f}s); CSI800 member mainboard rows={int(in_csi800.sum()):,}", flush=True)

    actions_by_code, ca_cached, ca_failed, ca_meta = load_merged_ca()
    ctx, p_base = build_ctx()
    print(f"[ctx] Context ready ({time.time()-t0:.1f}s)", flush=True)

    selfcheck = run_selfcheck(ctx, p_base, actions_by_code, ca_cached, ca_failed, feat, cal_dates_feat)
    print(f"[selfcheck] PASSED max_diff={selfcheck['baseline_max_abs_diff_vs_official_holding_report']:.3e}, pnl_recon={selfcheck['baseline_signal_layer_pnl_recon_max_err']:.3e}", flush=True)
    selfcheck_out = {"hash_verified": hash_info, "ca_merge": ca_meta, "selfcheck": selfcheck, "elapsed_sec": round(time.time() - t0, 2)}
    (OUT_DIR / "selfcheck_result.json").write_text(json.dumps(selfcheck_out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if args.selfcheck_only:
        print("[selfcheck] --selfcheck-only exiting without running target strategies.", flush=True)
        return

    cal_dates_ts = pd.to_datetime(ctx.cal_dates).astype("datetime64[ns]")
    cal_dates_np = cal_dates_ts.values.astype("datetime64[ns]")
    date_to_cal = {pd.Timestamp(d).normalize(): i for i, d in enumerate(cal_dates_ts)}
    bench = {
        "300": _load_index_daily_ret("data/index/H00300.parquet", cal_dates_np),
        "1000": _load_index_daily_ret("data/index/H00852.parquet", cal_dates_np),
        "905": _load_index_daily_ret("data/index/H00905.parquet", cal_dates_np),
    }

    codes_arr = feat["code"].to_numpy()
    cal_arr = feat["cal_idx"].to_numpy(dtype=np.int64)
    close_arr = feat["close"].to_numpy(dtype=float)
    vol_arr = feat["volume"].to_numpy(dtype=float)
    flsh_arr = feat["float_shares"].to_numpy(dtype=float)
    e0 = (
        in_csi800
        & ~feat["is_st"].to_numpy(dtype=bool)
        & ~feat["delist_period"].to_numpy(dtype=bool)
        & feat["flags_ok"].to_numpy(dtype=bool)
        & (feat["tradestatus"].to_numpy(dtype=np.int64) == 1)
        & (feat["listed_days"].to_numpy(dtype=float) >= 365.0)
        & (feat["daily_count"].to_numpy(dtype=np.int64) >= 120)
        & np.isfinite(close_arr) & (close_arr > 0)
        & np.isfinite(flsh_arr) & (flsh_arr > 0)
        & np.isfinite(vol_arr) & (vol_arr > 0)
    )
    price4 = close_arr > 4.0
    liq60 = feat["vol_rank_pct"].to_numpy(dtype=float) >= 0.40
    m80 = feat["total_mcap"].to_numpy(dtype=float) > 8_000_000_000.0
    debt = feat["debt_ratio"].to_numpy(dtype=float) < 65.0
    pool_base = e0 & price4 & liq60 & m80
    pool_base_debt = pool_base & debt

    dJ = feat["dJ"].to_numpy(dtype=float)
    prev_dJ = np.full(len(dJ), np.nan)
    prev_dJ[1:] = np.where(codes_arr[1:] == codes_arr[:-1], dJ[:-1], np.nan)
    dJ_up = dJ > prev_dJ

    dDIF = feat["dDIF"].to_numpy(dtype=float)
    prev_dDIF = np.full(len(dDIF), np.nan)
    prev_dDIF[1:] = np.where(codes_arr[1:] == codes_arr[:-1], dDIF[:-1], np.nan)
    dDIF_up = dDIF > prev_dDIF

    dBar = feat["dMACDbar"].to_numpy(dtype=float)
    prev_dBar = np.full(len(dBar), np.nan)
    prev_dBar[1:] = np.where(codes_arr[1:] == codes_arr[:-1], dBar[:-1], np.nan)
    dBar_up = dBar > prev_dBar

    ma10_pos = feat["adj_close"].to_numpy(dtype=float) > feat["ma10"].to_numpy(dtype=float)
    vol_exp = feat["vol_ma5"].to_numpy(dtype=float) > feat["vol_ma20"].to_numpy(dtype=float)

    wl_cal = np.zeros(len(cal_dates_ts), dtype=bool)
    for wd in ctx.week_last_dates:
        wl_cal[date_to_cal[pd.Timestamp(wd).normalize()]] = True
    is_market_week_last_row = wl_cal[cal_arr]

    iso_cal = cal_dates_ts.isocalendar()
    wk_id_by_cal = np.array([f"{y}-W{w:02d}" for y, w in zip(iso_cal.year, iso_cal.week)], dtype=object)

    def build_blocks(wmode: str, macd_mode: str) -> dict[str, Any]:
        if wmode == "dyn":
            wk_os = (feat["wK_dyn"].to_numpy(dtype=float) < 25.0) & (feat["wJ_dyn"].to_numpy(dtype=float) < 15.0)
            wk_turn = feat["wJup_dyn"].to_numpy(dtype=bool) & feat["wBarup_dyn"].to_numpy(dtype=bool)
        else:
            wk_os = (feat["wK_fri"].to_numpy(dtype=float) < 25.0) & (feat["wJ_fri"].to_numpy(dtype=float) < 15.0)
            wk_turn = feat["wJup_fri"].to_numpy(dtype=bool) & feat["wBarup_fri"].to_numpy(dtype=bool)
        dMACD_up = dDIF_up if macd_mode == "DIF" else dBar_up
        d_turn = dJ_up & dMACD_up
        masks = {
            "POOL_BASE": pool_base,
            "POOL_BASE_DEBT": pool_base_debt,
            "FULL": pool_base_debt & wk_os & wk_turn & d_turn & ma10_pos & vol_exp,
            "NO_DEBT": pool_base & wk_os & wk_turn & d_turn & ma10_pos & vol_exp,
            "DROP_WK_OS": pool_base & wk_turn & d_turn & ma10_pos & vol_exp,
            "DROP_WK_TURN": pool_base & wk_os & d_turn & ma10_pos & vol_exp,
            "DROP_D_TURN": pool_base & wk_os & wk_turn & ma10_pos & vol_exp,
            "DROP_MA10": pool_base & wk_os & wk_turn & d_turn & vol_exp,
            "DROP_VOL_EXP": pool_base & wk_os & wk_turn & d_turn & ma10_pos,
            "OS_LEFT": pool_base & wk_os,
            "OS_D_CORE": pool_base & wk_os & d_turn & ma10_pos,
        }
        return {"masks": masks, "wk_os": wk_os, "d_turn": d_turn}

    variant_specs = [
        ("main", "dyn", "DIF"),
        ("robust_WFRI_DIF", "fri", "DIF"),
        ("robust_WDYN_BAR", "dyn", "BAR"),
    ]

    signal_rows: list[dict[str, Any]] = []
    account_rows: list[dict[str, Any]] = []
    exec_store: dict[tuple[str, str, str, int, float], pd.DataFrame] = {}
    acct_detail_store: dict[tuple[str, str, str, int, float], dict[str, Any]] = {}
    sig_meta_store: dict[tuple[str, str, str, int, float], dict[str, Any]] = {}
    acct_trades_frames: list[pd.DataFrame] = []

    ledger = FastCALedger(ctx, actions_by_code)
    p_configs = [("P2w", P_MAIN, MP_MAIN), ("P1w", P_CTRL, MP_CTRL)]

    for var_id, wmode, macd_mode in variant_specs:
        blocks_info = build_blocks(wmode, macd_mode)
        masks = blocks_info["masks"]
        for h in HS_ALL:
            for rhythm in RHYTHMS_ALL:
                sigs_by_rec: dict[str, list[dict[str, Any]]] = {}
                skip_by_rec: dict[str, Counter] = {}
                n_wk_em_by_rec: dict[str, int] = {}
                for rec in RECIPES_11:
                    vtag = f"{var_id}|{rec}|{rhythm}"
                    sigs, skip = select_signals_with_cooldown(feat, masks[rec], rhythm, is_market_week_last_row, cal_dates_np, h, vtag)
                    sigs_by_rec[rec] = sigs
                    skip_by_rec[rec] = skip
                    n_wk_em_by_rec[rec] = len({s["week_id"] for s in sigs})

                p_list = p_configs if var_id == "main" else [p_configs[0]]
                for p_tag, P_val, mp_val in p_list:
                    p_cur = replace(p_base, budget=P_val, max_positions=mp_val)
                    _reset_ctx_for_budget(ctx, p_cur)
                    ledger.clear_cache()

                    # Signal layer
                    for rec in RECIPES_11:
                        sigs = sigs_by_rec[rec]
                        exec_df, st_cnt = evaluate_signals(ctx, sigs, h, ledger)
                        ssum = signal_summary_from_exec(exec_df, len(sigs), n_wk_em_by_rec[rec], st_cnt, skip_by_rec[rec])
                        signal_rows.append({"variant": var_id, "recipe": rec, "rhythm": rhythm, "h": h, "P": P_val, **ssum})
                        exec_store[(var_id, rec, rhythm, h, P_val)] = exec_df
                        sig_meta_store[(var_id, rec, rhythm, h, P_val)] = ssum

                    # Account layer
                    for rec in RECIPES_11:
                        tag = f"{var_id}|{rec}|{rhythm}"
                        do_clean = (var_id == "main" and P_val == P_MAIN)
                        asum, atr_df = account_eval(
                            ctx, tag, h, sigs_by_rec[rec], skip_by_rec[rec], p_cur, actions_by_code, ca_cached, ca_failed,
                            ledger, bench, cal_dates_ts, do_clean_rerun=do_clean,
                        )
                        acct_detail_store[(var_id, rec, rhythm, h, P_val)] = asum
                        account_rows.append({
                            "variant": var_id, "recipe": rec, "rhythm": rhythm, "h": h, "P": P_val,
                            "n_trades": asum["n_trades"], "n_trades_per_year_17": asum["n_trades_per_year_17"],
                            "n_trades_per_year_exact_cal": asum["n_trades_per_year_exact_cal"],
                            "n_weeks_emitted": asum["n_weeks_emitted"], "n_weeks_sig_exec": asum["n_weeks_sig_exec"], "n_weeks_traded": asum["n_weeks_traded"],
                            "mean_net": asum["mean_net"], "mean_E_hurdle": asum["mean_E_hurdle"], "win_hurdle": asum["win_hurdle"],
                            "payoff": asum["payoff"], "profit_factor": asum["profit_factor"], "roic_ann": asum["roic_ann"], "u": asum["u"],
                            **asum["account"],
                            **{f"hq_{k}": v for k, v in asum["holding_quality"].items()},
                            "a_n_pass": asum["a_group"]["n_pass"], "a_pass_all": asum["a_group"]["pass_all"],
                            "a_failed": ",".join(asum["a_group"]["failed"]),
                            "a_shibor_n_pass": asum["a_group_shibor_idle"]["n_pass"], "a_shibor_pass_all": asum["a_group_shibor_idle"]["pass_all"],
                            "a_strict_pass_all": asum["a_group_strict_pass_all"],
                            "b1_pass": asum["b1_pass"], "b2_pass": asum["b2_pass"], "quality_label": asum["quality_label"],
                            "ca_coverage": asum["ca_audit"]["ca_coverage"],
                            "n_trades_ufj": asum["ca_audit"]["n_trades_with_unmatched_factor_jump"],
                            "pnl_recon_err": asum["pnl_reconciliation_max_abs_err"],
                            "clean_a_strict_pass": asum["clean_ca_sensitivity"]["clean_a_group_pass_all_strict"],
                            "clean_b1b2_pass": asum["clean_ca_sensitivity"]["clean_b1_b2_pass"],
                            "clean_all_gate_pass": asum["clean_ca_sensitivity"]["clean_all_gate_pass"],
                            "skip_reasons_json": json.dumps(asum["skip_reasons"], ensure_ascii=False),
                            "a_group_items_json": json.dumps(asum["a_group"]["items"], ensure_ascii=False),
                        })
                        if var_id == "main":
                            atr_save = atr_df.copy()
                            atr_save["variant"] = var_id
                            atr_save["recipe"] = rec
                            atr_save["rhythm"] = rhythm
                            atr_save["h"] = h
                            atr_save["P"] = P_val
                            acct_trades_frames.append(atr_save)

            # Checkpoint summaries and bound trade_cache memory after each H
            ctx.trade_cache.clear()
            pd.DataFrame(signal_rows).to_parquet(OUT_DIR / "_checkpoint_signal_summary.parquet", index=False)
            pd.DataFrame(account_rows).to_parquet(OUT_DIR / "_checkpoint_account_summary.parquet", index=False)
            print(f"[grid] finished variant={var_id} h={h} ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(signal_rows).to_parquet(OUT_DIR / "signal_layer_summary_all.parquet", index=False)
    pd.DataFrame(account_rows).to_parquet(OUT_DIR / "account_layer_summary_all.parquet", index=False)
    pd.concat(acct_trades_frames, ignore_index=True).to_parquet(OUT_DIR / "account_trades_main.parquet", index=False)

    # Save main H60 signal-level executed trades parquet
    frames_h60 = []
    for (var_id, rec, rhythm, hh, P_val), df in exec_store.items():
        if var_id == "main" and hh == H_PRIMARY and P_val == P_MAIN:
            d = df.copy()
            d["recipe"] = rec
            d["rhythm"] = rhythm
            frames_h60.append(d)
    pd.concat(frames_h60, ignore_index=True).to_parquet(OUT_DIR / "signal_exec_trades_h60_main.parquet", index=False)

    # ---------------- Inference ----------------
    rng = np.random.default_rng(SEED)

    family_specs: list[tuple[str, str, int, list[str], bool]] = []
    for h in HS_ALL:
        family_specs.append((f"main_H{h}_RW_RD", "main", h, RHYTHMS_MAIN, h == H_PRIMARY))
        family_specs.append((f"robust_WFRI_DIF_H{h}", "robust_WFRI_DIF", h, RHYTHMS_MAIN, False))
        family_specs.append((f"robust_WDYN_BAR_H{h}", "robust_WDYN_BAR", h, RHYTHMS_MAIN, False))
        family_specs.append((f"R_FIRST_main_H{h}", "main", h, ["R-FIRST"], False))

    famA_rows: list[dict[str, Any]] = []
    for fam_id, var_id, h, rhythms_f, is_primary in family_specs:
        tmp: list[dict[str, Any]] = []
        p_list_raw = []
        for rhythm in rhythms_f:
            for comp in FAMILY_A_COMPS:
                execA = exec_store[(var_id, comp["A"], rhythm, h, P_MAIN)]
                execB = exec_store[(var_id, comp["B"], rhythm, h, P_MAIN)]
                boot = bootstrap_diff(execA, execB, rng, N_BOOT)
                yrA = pd.to_datetime(execA["signal_date"]).dt.year.to_numpy() if len(execA) else np.array([], dtype=int)
                yrB = pd.to_datetime(execB["signal_date"]).dt.year.to_numpy() if len(execB) else np.array([], dtype=int)
                wA1, nA1 = _week_mean_stats(execA, yrA <= 2018)
                wB1, nB1 = _week_mean_stats(execB, yrB <= 2018)
                wA2, nA2 = _week_mean_stats(execA, yrA >= 2019)
                wB2, nB2 = _week_mean_stats(execB, yrB >= 2019)
                sub1_diff = (wA1 - wB1) if (wA1 is not None and wB1 is not None) else None
                sub2_diff = (wA2 - wB2) if (wA2 is not None and wB2 is not None) else None
                nonov = nonoverlap_batch_stats(execA, execB, h, rng, N_BOOT)
                nonov_diff = nonov["paired_common_batches"]["mean_batch_diff"]
                p_raw = boot["p_two_sided_week_mean"]
                p_list_raw.append(p_raw if p_raw is not None else 1.0)
                tmp.append({
                    "family_id": fam_id, "variant": var_id, "h": h, "rhythm": rhythm, "is_primary_family": is_primary,
                    "comp_id": comp["id"], "positive_is": comp["positive_is"], "A": comp["A"], "B": comp["B"],
                    **boot,
                    "sub1_2010_2018_diff_wk": sub1_diff, "sub1_n_wk_A": nA1, "sub1_n_wk_B": nB1,
                    "sub2_2019_2026_diff_wk": sub2_diff, "sub2_n_wk_A": nA2, "sub2_n_wk_B": nB2,
                    "sign_flip_across_subperiods": bool(
                        sub1_diff is not None and sub2_diff is not None and ((sub1_diff > 0) != (sub2_diff > 0)) and sub1_diff != 0 and sub2_diff != 0
                    ),
                    "nonoverlap_mean_batch_diff": nonov_diff,
                    "nonoverlap_detail": nonov,
                    "n_exec_A": int(len(execA)), "n_exec_B": int(len(execB)),
                })
        holm_ps = holm_adjust(p_list_raw)
        for row, ph in zip(tmp, holm_ps):
            row["p_holm"] = ph
            row["holm_alpha"] = HOLM_ALPHA
            d_wk = row["diff_week_mean"]
            s1 = row["sub1_2010_2018_diff_wk"]
            s2 = row["sub2_2019_2026_diff_wk"]
            nov = row["nonoverlap_mean_batch_diff"]
            if d_wk is not None and ph is not None and ph < HOLM_ALPHA and d_wk > 0 and s1 is not None and s2 is not None and s1 > 0 and s2 > 0 and nov is not None and nov > 0:
                row["marginal_label"] = "Supported-Marginal"
            elif d_wk is not None and ph is not None and ph < HOLM_ALPHA and d_wk < 0 and s1 is not None and s2 is not None and s1 < 0 and s2 < 0:
                row["marginal_label"] = "Negative-Marginal"
            else:
                row["marginal_label"] = "Inconclusive"
            famA_rows.append(row)
        print(f"[inference] Family A family {fam_id} done ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame([{k: v for k, v in r.items() if k != "nonoverlap_detail"} for r in famA_rows]).to_parquet(
        OUT_DIR / "family_a_comparisons.parquet", index=False
    )

    # Pool baseline comparisons: main variant, rhythms R-WEEK & R-DAY, H 60/45/20, 10 non-POOL_BASE recipes vs POOL_BASE per (rhythm, h) Holm family
    poolbase_rows: list[dict[str, Any]] = []
    non_self_recipes = [r for r in RECIPES_11 if r != "POOL_BASE"]
    for h in HS_ALL:
        for rhythm in RHYTHMS_MAIN:
            tmp = []
            p_list = []
            execB = exec_store[("main", "POOL_BASE", rhythm, h, P_MAIN)]
            for rec in non_self_recipes:
                execA = exec_store[("main", rec, rhythm, h, P_MAIN)]
                boot = bootstrap_diff(execA, execB, rng, N_BOOT)
                yrA = pd.to_datetime(execA["signal_date"]).dt.year.to_numpy() if len(execA) else np.array([], dtype=int)
                yrB = pd.to_datetime(execB["signal_date"]).dt.year.to_numpy() if len(execB) else np.array([], dtype=int)
                wA1, _ = _week_mean_stats(execA, yrA <= 2018)
                wB1, _ = _week_mean_stats(execB, yrB <= 2018)
                wA2, _ = _week_mean_stats(execA, yrA >= 2019)
                wB2, _ = _week_mean_stats(execB, yrB >= 2019)
                s1 = (wA1 - wB1) if (wA1 is not None and wB1 is not None) else None
                s2 = (wA2 - wB2) if (wA2 is not None and wB2 is not None) else None
                p_raw = boot["p_two_sided_week_mean"]
                p_list.append(p_raw if p_raw is not None else 1.0)
                tmp.append({
                    "family_id": f"poolbase_{rhythm}_H{h}", "recipe": rec, "baseline": "POOL_BASE", "rhythm": rhythm, "h": h,
                    **boot, "sub1_diff": s1, "sub2_diff": s2, "n_exec_recipe": int(len(execA)), "n_exec_poolbase": int(len(execB)),
                })
            holm_ps = holm_adjust(p_list)
            for row, ph in zip(tmp, holm_ps):
                row["p_holm"] = ph
                row["beat_pool_sig_positive"] = bool(
                    ph is not None and ph < HOLM_ALPHA and row["diff_week_mean"] is not None and row["diff_week_mean"] > 0
                    and row["sub1_diff"] is not None and row["sub1_diff"] > 0 and row["sub2_diff"] is not None and row["sub2_diff"] > 0
                )
                poolbase_rows.append(row)
    pd.DataFrame(poolbase_rows).to_parquet(OUT_DIR / "poolbase_comparisons.parquet", index=False)
    print(f"[inference] pool-baseline comparisons done ({time.time()-t0:.1f}s)", flush=True)

    # ---------------- Family B ----------------
    fb_rows: list[dict[str, Any]] = []
    fb_acct_rows: list[dict[str, Any]] = []
    fb_anchor_frames: list[pd.DataFrame] = []
    fb_detail_store: dict[int, list[dict[str, Any]]] = {}

    blocks_main = build_blocks("dyn", "DIF")
    wk_os_main = blocks_main["wk_os"]
    d_turn_main = blocks_main["d_turn"]
    c1_trigger_mask = pool_base & d_turn_main & ma10_pos
    c2_trigger_mask = blocks_main["masks"]["NO_DEBT"]

    trig_cals_all = cal_arr  # sorted by (code, cal_idx)
    codes_all = codes_arr

    fb_h_pvals: dict[int, dict[str, float]] = {}
    fb_paired_data: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    for h in HS_ALL:
        anchors = build_family_b_anchors(feat, pool_base, wk_os_main, h)
        a_rows_pos = anchors["anchor_row_pos"].to_numpy(dtype=np.int64)
        a_cals = anchors["cal_idx"].to_numpy(dtype=np.int64)
        a_codes = anchors["code"].astype(str).to_numpy()
        n_anchors = len(anchors)

        c1_rows_all = np.flatnonzero(c1_trigger_mask)
        c2_rows_all = np.flatnonzero(c2_trigger_mask)
        t_c1, delay_c1 = first_trigger_rows_for_anchors(anchors, c1_rows_all, trig_cals_all[c1_rows_all], codes_all[c1_rows_all], trig_cals_all, wait_days=10)
        t_c2, delay_c2 = first_trigger_rows_for_anchors(anchors, c2_rows_all, trig_cals_all[c2_rows_all], codes_all[c2_rows_all], trig_cals_all, wait_days=10)

        # Signal dicts per anchor for L0 and C (C only has a signal on trigger days)
        sigs_L0 = rows_to_signal_dicts(feat, a_rows_pos, cal_dates_np, h, f"FB_L0_H{h}")
        sigs_C1_list: list[dict | None] = []
        sigs_C2_list: list[dict | None] = []
        valid_c1_idx = [i for i in range(n_anchors) if t_c1[i] >= 0]
        valid_c2_idx = [i for i in range(n_anchors) if t_c2[i] >= 0]
        rows_c1_pos = np.array([int(t_c1[i]) for i in valid_c1_idx], dtype=np.int64)
        rows_c2_pos = np.array([int(t_c2[i]) for i in valid_c2_idx], dtype=np.int64)
        sig_c1_objs = rows_to_signal_dicts(feat, rows_c1_pos, cal_dates_np, h, f"FB_C1_H{h}") if len(rows_c1_pos) else []
        sig_c2_objs = rows_to_signal_dicts(feat, rows_c2_pos, cal_dates_np, h, f"FB_C2_H{h}") if len(rows_c2_pos) else []
        c1_map = {ai: s for ai, s in zip(valid_c1_idx, sig_c1_objs)}
        c2_map = {ai: s for ai, s in zip(valid_c2_idx, sig_c2_objs)}

        _reset_ctx_for_budget(ctx, replace(p_base, budget=P_MAIN, max_positions=MP_MAIN))
        ledger.clear_cache()

        paired_rows: list[dict[str, Any]] = []
        E_L0_all: list[float] = []
        E_C1_all: list[float] = []
        E_C2_all: list[float] = []
        l0_non_exec_status: Counter = Counter()
        c1_non_exec_when_trig: Counter = Counter()
        c2_non_exec_when_trig: Counter = Counter()
        n_c1_not_trig = 0
        n_c2_not_trig = 0

        for i in range(n_anchors):
            code = str(a_codes[i])
            cal_a = int(a_cals[i])
            e_l0, st_l0, _ = e_for_signal(ledger, code, cal_a, h)
            if st_l0 != "EXECUTED":
                l0_non_exec_status[st_l0] += 1
            else:
                E_L0_all.append(float(e_l0))

            # C1
            if t_c1[i] < 0:
                e_c1 = 0.0
                c1_trig = False
                n_c1_not_trig += 1
            else:
                c1_trig = True
                e_c1_raw, st_c1, _ = e_for_signal(ledger, code, int(cal_arr[int(t_c1[i])]), h)
                if e_c1_raw is None:
                    e_c1 = 0.0
                    c1_non_exec_when_trig[st_c1] += 1
                else:
                    e_c1 = float(e_c1_raw)
                    E_C1_all.append(float(e_c1_raw))
            # C2
            if t_c2[i] < 0:
                e_c2 = 0.0
                c2_trig = False
                n_c2_not_trig += 1
            else:
                c2_trig = True
                e_c2_raw, st_c2, _ = e_for_signal(ledger, code, int(cal_arr[int(t_c2[i])]), h)
                if e_c2_raw is None:
                    e_c2 = 0.0
                    c2_non_exec_when_trig[st_c2] += 1
                else:
                    e_c2 = float(e_c2_raw)
                    E_C2_all.append(float(e_c2_raw))

            if st_l0 == "EXECUTED" and e_l0 is not None:
                paired_rows.append({
                    "anchor_idx": i, "code": code, "anchor_cal_idx": cal_a, "anchor_signal_date": str(pd.Timestamp(cal_dates_ts[cal_a]).date()),
                    "anchor_week_id": str(wk_id_by_cal[cal_a]), "E_L0": float(e_l0),
                    "C1_triggered": bool(c1_trig), "C1_delay_cal": int(delay_c1[i]) if c1_trig else None, "E_C1": float(e_c1), "d_E_C1": float(e_c1) - float(e_l0),
                    "C2_triggered": bool(c2_trig), "C2_delay_cal": int(delay_c2[i]) if c2_trig else None, "E_C2": float(e_c2), "d_E_C2": float(e_c2) - float(e_l0),
                })

        pdf = pd.DataFrame(paired_rows)
        fb_detail_store[h] = paired_rows
        if h == H_PRIMARY and len(pdf):
            pdf.to_parquet(OUT_DIR / "family_b_anchors_paired_h60.parquet", index=False)

        clusters = pdf["anchor_week_id"].to_numpy() if len(pdf) else np.array([])
        boot_c1 = paired_cluster_boot_mean(pdf["d_E_C1"].to_numpy(dtype=float) if len(pdf) else np.array([]), clusters, rng, N_BOOT)
        boot_c2 = paired_cluster_boot_mean(pdf["d_E_C2"].to_numpy(dtype=float) if len(pdf) else np.array([]), clusters, rng, N_BOOT)
        fb_h_pvals[h] = {"C1_vs_L0": boot_c1["p_two_sided"] or 1.0, "C2_vs_L0": boot_c2["p_two_sided"] or 1.0}
        fb_paired_data[("C1_vs_L0", h)] = (pdf["d_E_C1"].to_numpy(dtype=float), clusters)
        fb_paired_data[("C2_vs_L0", h)] = (pdf["d_E_C2"].to_numpy(dtype=float), clusters)

        # Account layer for L0, C1, C2 at this H and both P
        sigs_c1_all = [c1_map[i] for i in sorted(c1_map.keys())]
        sigs_c2_all = [c2_map[i] for i in sorted(c2_map.keys())]
        fb_sig_lists = [("L0", sigs_L0, Counter()), ("C1", sigs_c1_all, Counter()), ("C2", sigs_c2_all, Counter())]
        acct_fb_by_key: dict[tuple[str, float], dict[str, Any]] = {}
        for p_tag, P_val, mp_val in p_configs:
            p_cur = replace(p_base, budget=P_val, max_positions=mp_val)
            _reset_ctx_for_budget(ctx, p_cur)
            ledger.clear_cache()
            for fb_name, s_list, sk in fb_sig_lists:
                asum, _ = account_eval(
                    ctx, f"FB_{fb_name}", h, s_list, sk, p_cur, actions_by_code, ca_cached, ca_failed,
                    ledger, bench, cal_dates_ts, do_clean_rerun=(P_val == P_MAIN and h == H_PRIMARY),
                )
                acct_fb_by_key[(fb_name, P_val)] = asum
                fb_acct_rows.append({
                    "family_b_signal": fb_name, "h": h, "P": P_val, "n_trades": asum["n_trades"],
                    "n_weeks_emitted": asum["n_weeks_emitted"], "n_weeks_sig_exec": asum["n_weeks_sig_exec"], "n_weeks_traded": asum["n_weeks_traded"],
                    "mean_E_hurdle": asum["mean_E_hurdle"], "win_hurdle": asum["win_hurdle"], "u": asum["u"],
                    **asum["account"], **{f"hq_{k}": v for k, v in asum["holding_quality"].items()},
                    "a_n_pass": asum["a_group"]["n_pass"], "a_pass_all": asum["a_group"]["pass_all"], "a_strict_pass_all": asum["a_group_strict_pass_all"],
                    "b1_pass": asum["b1_pass"], "b2_pass": asum["b2_pass"], "quality_label": asum["quality_label"],
                    "ca_coverage": asum["ca_audit"]["ca_coverage"],
                })

        # Note ledger cache was cleared for account P loops; compute pair bootstrap already done above (uses d arrays, independent of ledger).

        def rate(x: int) -> float:
            return float(x / n_anchors) if n_anchors else 0.0

        delays_c1 = [r["C1_delay_cal"] for r in paired_rows if r["C1_triggered"] and r["C1_delay_cal"] is not None]
        delays_c2 = [r["C2_delay_cal"] for r in paired_rows if r["C2_triggered"] and r["C2_delay_cal"] is not None]
        # Also descriptive trigger delays on ALL anchors (not only paired) computed from t arrays directly
        all_delays_c1 = [int(delay_c1[i]) for i in range(n_anchors) if t_c1[i] >= 0]
        all_delays_c2 = [int(delay_c2[i]) for i in range(n_anchors) if t_c2[i] >= 0]

        fb_rows.append({
            "h": h, "n_anchors": n_anchors,
            "n_l0_exec_all": len(E_L0_all), "n_l0_non_exec": n_anchors - len(E_L0_all),
            "l0_non_exec_status": dict(l0_non_exec_status),
            "l0_mean_E_nonpaired": float(np.mean(E_L0_all)) if E_L0_all else None,
            "c1_not_triggered_n": n_c1_not_trig, "c1_trigger_rate_all": rate(n_anchors - n_c1_not_trig),
            "c1_trig_not_exec_rate_all": float(sum(c1_non_exec_when_trig.values()) / n_anchors) if n_anchors else 0.0,
            "c1_mean_delay_cal_all_trig": float(np.mean(all_delays_c1)) if all_delays_c1 else None,
            "c2_not_triggered_n": n_c2_not_trig, "c2_trigger_rate_all": rate(n_anchors - n_c2_not_trig),
            "c2_trig_not_exec_rate_all": float(sum(c2_non_exec_when_trig.values()) / n_anchors) if n_anchors else 0.0,
            "c2_mean_delay_cal_all_trig": float(np.mean(all_delays_c2)) if all_delays_c2 else None,
            "n_paired_l0_exec": int(len(pdf)), "n_paired_weeks": int(pdf["anchor_week_id"].nunique()) if len(pdf) else 0,
            "paired_mean_E_L0": float(pdf["E_L0"].mean()) if len(pdf) else None,
            "paired_mean_E_C1_including_zero_for_untrig": float(pdf["E_C1"].mean()) if len(pdf) else None,
            "paired_mean_E_C2_including_zero_for_untrig": float(pdf["E_C2"].mean()) if len(pdf) else None,
            "boot_C1_vs_L0": boot_c1, "boot_C2_vs_L0": boot_c2,
            "account_by_name_P": {
                f"{k[0]}_P{int(k[1])}": {
                    "n_trades": v["n_trades"], "cagr_idle10": v["account"]["cagr_idle10"], "mdd_idle10": v["account"]["mdd_idle10"],
                    "holding_cagr_242": v["holding_quality"]["holding_cagr_242"], "holding_mdd": v["holding_quality"]["holding_mdd"],
                    "time_in_market": v["holding_quality"]["time_in_market"], "d_hold": v["holding_quality"]["d_hold"],
                    "excess_cagr_300": v["holding_quality"]["excess_cagr_300"], "a_pass_all": v["a_group"]["pass_all"],
                    "b1_pass": v["b1_pass"], "b2_pass": v["b2_pass"], "quality_label": v["quality_label"],
                } for k, v in acct_fb_by_key.items()
            },
        })
        ctx.trade_cache.clear()
        print(f"[Family B] h={h} done n_anchors={n_anchors} paired={len(pdf)} ({time.time()-t0:.1f}s)", flush=True)

    # Holm for Family B: primary H60 2 tests; secondary H45+H20 combined 4 tests
    p_prim = [fb_h_pvals[60]["C1_vs_L0"], fb_h_pvals[60]["C2_vs_L0"]]
    ph_prim = holm_adjust(p_prim)
    fb_holm_map: dict[tuple[int, str], float] = {(60, "C1_vs_L0"): ph_prim[0], (60, "C2_vs_L0"): ph_prim[1]}
    p_sec = [
        fb_h_pvals[45]["C1_vs_L0"], fb_h_pvals[45]["C2_vs_L0"],
        fb_h_pvals[20]["C1_vs_L0"], fb_h_pvals[20]["C2_vs_L0"],
    ]
    ph_sec = holm_adjust(p_sec)
    for (hh, k), pv in zip([(45, "C1_vs_L0"), (45, "C2_vs_L0"), (20, "C1_vs_L0"), (20, "C2_vs_L0")], ph_sec):
        fb_holm_map[(hh, k)] = pv

    for r in fb_rows:
        hh = r["h"]
        r["C1_vs_L0_p_holm"] = fb_holm_map[(hh, "C1_vs_L0")]
        r["C2_vs_L0_p_holm"] = fb_holm_map[(hh, "C2_vs_L0")]
        r["holm_family"] = "primary_H60_2tests" if hh == 60 else "secondary_H45_H20_4tests"

    pd.DataFrame(fb_acct_rows).to_parquet(OUT_DIR / "family_b_account_summary.parquet", index=False)

    # ---------------- Subperiod & zero-year tables ----------------
    signal_subperiod_rows: list[dict[str, Any]] = []
    account_subperiod_rows: list[dict[str, Any]] = []
    for h in HS_ALL:
        for rhythm in RHYTHMS_MAIN:
            for rec in RECIPES_11:
                exec_df = exec_store[("main", rec, rhythm, h, P_MAIN)]
                yrs = pd.to_datetime(exec_df["signal_date"]).dt.year.to_numpy() if len(exec_df) else np.array([], dtype=int)
                for seg, sstats in _build_signal_layers_for_year_rows(exec_df, yrs).items():
                    signal_subperiod_rows.append({"recipe": rec, "rhythm": rhythm, "h": h, "segment": seg, **sstats})
                asum = acct_detail_store[("main", rec, rhythm, h, P_MAIN)]
                for seg, astats in asum["subperiods_account"].items():
                    account_subperiod_rows.append({"recipe": rec, "rhythm": rhythm, "h": h, "segment": seg, **astats})
    pd.DataFrame(signal_subperiod_rows).to_parquet(OUT_DIR / "signal_subperiod_zero_year_stats.parquet", index=False)
    pd.DataFrame(account_subperiod_rows).to_parquet(OUT_DIR / "account_subperiod_zero_year_stats.parquet", index=False)

    # ---------------- Verdicts ----------------
    # Part labels from primary H60 main family (R-WEEK & R-DAY)
    part_labels_main_h60 = []
    for r in famA_rows:
        if r["is_primary_family"] and r["rhythm"] in RHYTHMS_MAIN:
            part_labels_main_h60.append({
                "comp_id": r["comp_id"], "rhythm": r["rhythm"], "positive_is": r["positive_is"],
                "A": r["A"], "B": r["B"], "diff_week_mean": r["diff_week_mean"], "p_raw": r["p_two_sided_week_mean"],
                "p_holm": r["p_holm"], "sub1_diff": r["sub1_2010_2018_diff_wk"], "sub2_diff": r["sub2_2019_2026_diff_wk"],
                "nonoverlap_diff": r["nonoverlap_mean_batch_diff"], "marginal_label": r["marginal_label"],
            })

    poolbase_lookup = {(r["rhythm"], r["h"], r["recipe"]): r for r in poolbase_rows}
    clue_rows: list[dict[str, Any]] = []
    cells_to_eval = [("R-WEEK", 60), ("R-DAY", 60), ("R-WEEK", 45), ("R-DAY", 45)]
    for rec in RECIPES_11:
        cell_results = []
        for rhythm, h in cells_to_eval:
            asum = acct_detail_store[("main", rec, rhythm, h, P_MAIN)]
            gate_a_b_clean = bool(
                asum["a_group_strict_pass_all"] and asum["b1_pass"] and asum["b2_pass"]
                and asum["clean_ca_sensitivity"]["clean_all_gate_pass"]
            )
            pb = poolbase_lookup.get((rhythm, h, rec))
            gate_pool = bool(pb["beat_pool_sig_positive"]) if pb is not None else False
            cell_ok = bool(gate_a_b_clean and gate_pool)
            cell_results.append({
                "rhythm": rhythm, "h": h, "cell_clue_eligible": cell_ok,
                "gate1_acct_AB_clean_pass": gate_a_b_clean,
                "a_strict_pass": asum["a_group_strict_pass_all"], "a_failed": asum["a_group"]["failed"],
                "a_n_pass": asum["a_group"]["n_pass"], "b1_pass": asum["b1_pass"], "b2_pass": asum["b2_pass"],
                "clean_all_gate_pass": asum["clean_ca_sensitivity"]["clean_all_gate_pass"],
                "holding_cagr_242": asum["holding_quality"]["holding_cagr_242"], "excess_cagr_300": asum["holding_quality"]["excess_cagr_300"],
                "holding_mdd": asum["holding_quality"]["holding_mdd"], "d_hold": asum["holding_quality"]["d_hold"],
                "time_in_market": asum["holding_quality"]["time_in_market"],
                "n_weeks_emitted": asum["n_weeks_emitted"], "n_weeks_sig_exec": asum["n_weeks_sig_exec"], "n_weeks_traded": asum["n_weeks_traded"],
                "gate2_poolbase_holm_pass": gate_pool,
                "poolbase_diff_week_mean": pb["diff_week_mean"] if pb else None,
                "poolbase_p_holm": pb["p_holm"] if pb else None,
            })
        all4 = all(c["cell_clue_eligible"] for c in cell_results)
        clue_rows.append({
            "recipe": rec,
            "structure_clue_label_conservative_all4": "Clue-Eligible-For-PreregDraft" if all4 else "No-Prereg-Candidate",
            "n_cells_eligible_of_4": sum(int(c["cell_clue_eligible"]) for c in cell_results),
            "any_cell_eligible": any(c["cell_clue_eligible"] for c in cell_results),
            "eligible_cells": [f"{c['rhythm']}_H{c['h']}" for c in cell_results if c["cell_clue_eligible"]],
            "cells": cell_results,
        })

    baseline_summary_out = selfcheck["baseline_account_full_summary"]
    baseline_summary_out.pop("_ufj_flags", None)

    # Remove checkpoints on success
    for cp in [OUT_DIR / "_checkpoint_signal_summary.parquet", OUT_DIR / "_checkpoint_account_summary.parquet"]:
        if cp.exists():
            cp.unlink()

    sig_sum_df = pd.DataFrame(signal_rows)
    acct_sum_df = pd.DataFrame(account_rows)
    famA_out = [{k: v for k, v in r.items() if k != "nonoverlap_detail"} for r in famA_rows]

    # Extract full Family A detail (including nonoverlap detail) into master JSON
    master = {
        "study_id": "em_oversold_dissect_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "protocol_sha256_verified": hash_info,
        "ca_merge_meta": ca_meta,
        "scope_and_disclosures": {
            "stock_universe": "沪深主板 60/00 only (东财原句『非科创板或北交所』字面含创业板 30，本版按用户拍板不含创业板)",
            "csi800_source": "TDX F9 精确日度调入调出 + 2026-12-29 官方锚点双射倒推 + 官方交叉验证（详见 protocol_amendment_2.json）",
            "signal_layer_primary_P": P_MAIN,
            "independent_weeks_rule": "A6/B2 晋级线索从严要求 n_weeks_emitted>=30 且 n_weeks_sig_exec>=30；同时披露 n_weeks_traded",
            "signal_layer_poolbase_family_definition": "每个 (rhythm in {R-WEEK, R-DAY}, H in {60,45,20}) 下 10 个非 POOL_BASE 配方分别与同节奏同 H 的 POOL_BASE 对比（10 检验 Holm α=0.05，共 6 族，主 H60 两族、附 H45/H20 四族），事先写死",
            "clue_structure_label_rule": "primary label 'Clue-Eligible-For-PreregDraft' 采用从严解释：主口径 W-DYN+DIF 下 4 个固定格 (R-WEEK/R-DAY × H60/H45) 全部同时通过 gate1(A严格8项+B1+B2+干净CA账本同过) 与 gate2(相对POOL_BASE周均E_hurdle 10检验族Holm p<0.05且效应>0且2010-2018与2019-2026分段周均差均>0)；同时并列披露每个单格是否过、通过格数与通过格清单，绝不隐藏单格过的情况",
            "bootstrap_method": "ISO 周整簇 bootstrap，multinomial(m, 1/m) 抽簇权重（与有放回抽 m 个周的簇计数分布严格等价，配对 A/B 共用同一组抽中周，每周出现等权），n_boot=10000，seed=42 顺序生成；双侧经验 p = min(1, 2*min((n_le0+1)/(n_boot+1),(n_ge0+1)/(n_boot+1)))",
            "code_defect_fixed_and_verified": "建链过程中发现 csi_cons_engine.compose_daily_membership 旧版前向公式误写为 (s-A)|R，已改为 (s-R)|A 并配单测；csi_tdx_membership 使用显式 (s-R)|A 且前向双射断言 0 违规",
        },
        "selfcheck": {
            "passed": selfcheck["passed"],
            "baseline_max_abs_diff_vs_official_holding_report": selfcheck["baseline_max_abs_diff_vs_official_holding_report"],
            "baseline_signal_layer_pnl_recon_max_err": selfcheck["baseline_signal_layer_pnl_recon_max_err"],
            "baseline_account_summary": baseline_summary_out,
            "baseline_signal_summary": selfcheck["baseline_signal_summary"],
        },
        "part_marginal_labels_primary_H60": part_labels_main_h60,
        "structure_clue_verdicts": clue_rows,
        "family_b_results": fb_rows,
        "family_b_holm": {
            "primary_H60": {"C1_vs_L0_p_holm": fb_holm_map[(60, "C1_vs_L0")], "C2_vs_L0_p_holm": fb_holm_map[(60, "C2_vs_L0")]},
            "secondary_H45_H20": {f"{k}_H{h}_p_holm": fb_holm_map[(h, k)] for h in (45, 20) for k in ("C1_vs_L0", "C2_vs_L0")},
        },
        "family_a_comparisons": famA_out,
        "poolbase_comparisons": poolbase_rows,
        "signal_subperiod_zero_year_stats": signal_subperiod_rows,
        "account_subperiod_zero_year_stats": account_subperiod_rows,
        "summary_counts": {
            "n_signal_layer_rows": int(len(sig_sum_df)),
            "n_account_layer_rows": int(len(acct_sum_df)),
            "n_family_a_rows": int(len(famA_rows)),
            "n_poolbase_rows": int(len(poolbase_rows)),
            "n_clue_eligible_conservative": int(sum(1 for c in clue_rows if c["structure_clue_label_conservative_all4"] == "Clue-Eligible-For-PreregDraft")),
            "n_recipes_with_any_cell_eligible": int(sum(1 for c in clue_rows if c["any_cell_eligible"])),
            "n_recipes_with_p2w_h60_strict_AB_pass": int(sum(1 for c in clue_rows for cell in c["cells"] if cell["h"] == 60 and cell["gate1_acct_AB_clean_pass"])),
        },
    }
    # Drop non-JSON-serializable leftovers if any
    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.floating, float)):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, np.ndarray):
            return _clean(obj.tolist())
        return obj

    master_clean = _clean(master)
    (OUT_DIR / "dissect_results.json").write_text(json.dumps(master_clean, ensure_ascii=False, indent=2), encoding="utf-8")

    # Manifest with SHA-256 of produced artifacts
    produced = [
        "selfcheck_result.json", "dissect_results.json",
        "signal_layer_summary_all.parquet", "account_layer_summary_all.parquet", "account_trades_main.parquet",
        "signal_exec_trades_h60_main.parquet", "family_a_comparisons.parquet", "poolbase_comparisons.parquet",
        "family_b_account_summary.parquet", "family_b_anchors_paired_h60.parquet",
        "signal_subperiod_zero_year_stats.parquet", "account_subperiod_zero_year_stats.parquet",
    ]
    manifest = {
        "generated_at": master["generated_at"], "study_id": "em_oversold_dissect_v1", "elapsed_sec": master["elapsed_sec"],
        "protocol_hashes_verified": hash_info,
        "output_files": {name: {"sha256": sha256_file(OUT_DIR / name), "bytes": (OUT_DIR / name).stat().st_size} for name in produced if (OUT_DIR / name).exists()},
    }
    (OUT_DIR / "dissect_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] all protocol outputs written in {time.time()-t0:.1f}s. summary_counts={master['summary_counts']}", flush=True)


if __name__ == "__main__":
    main()
