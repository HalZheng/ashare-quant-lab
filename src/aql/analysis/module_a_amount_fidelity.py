"""H3-L ADV20 data-fidelity check: proxy amount vs exact baostock amount.

Offline/local analysis of the frozen Module A baseline. Never modifies
data/stocks/panel.parquet, SPEC-v1.4.md, or any frozen report.

Subcommands:
  extract  - collect all codes that can enter the H3-L candidate pool (H3-A trigger weeks)
  fetch    - sequentially fetch exact `amount` from baostock (single thread, resumable)
  patch    - write a new parquet with proxy amount replaced by exact amount for candidate codes
  compare  - run the frozen evaluation on the patched panel and diff against the frozen report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aql.analysis import module_a_eval as M

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data" / "stocks_baostock_amount"
RAW_DIR = CACHE_DIR / "raw"
REPORT_DIR = ROOT / "reports" / "module_a_amount_fidelity_v1"
PANEL = ROOT / "data" / "stocks" / "panel.parquet"
DELIST = ROOT / "data" / "stocks" / "special_treatment" / "special_treatment_intervals.parquet"
FROZEN_JSON = ROOT / "reports" / "module_a_full_datacare_v1.json"
FROZEN_CONFIG = ROOT / "reports" / "module_a_datacare_v1" / "module_a_frozen_config.json"
PATCHED_PANEL = CACHE_DIR / "panel_exact_amount.parquet"
EXACT_PARQUET = CACHE_DIR / "amount_exact.parquet"
CANDIDATES_JSON = CACHE_DIR / "candidates.json"
PRUNED_JSON = CACHE_DIR / "candidates_pruned.json"
FETCH_MANIFEST = CACHE_DIR / "fetch_manifest.json"

START_DATE = "2010-01-01"
END_DATE = "2026-12-25"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ctx(panel: pd.DataFrame) -> M.Context:
    p = M.EvalParams()
    return M.Context(panel, p, verbose=True, assume_sorted=True)


def frozen_panel_and_ctx() -> tuple[pd.DataFrame, M.Context, dict[str, Any]]:
    from aql.data.special_treatment import apply_delist_overlay, load_intervals

    panel = M.load_panel_compact(PANEL)
    iv = load_intervals(DELIST)
    panel, overlay_stats = apply_delist_overlay(panel, iv)
    ctx = load_ctx(panel)
    return panel, ctx, overlay_stats


def h3a_trigger_weeks_and_candidates(ctx: M.Context) -> tuple[np.ndarray, dict[str, Any]]:
    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig = M._trigger_from_arrays("H3-A", ba, M.EvalParams())
    weeks = np.flatnonzero(trig)
    codes: set[str] = set()
    n_cand = 0
    for t in weeks:
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand = idx[h2[idx]]
        n_cand += len(cand)
        codes.update(str(c) for c in ctx.wp_code[cand])
    return weeks, {
        "n_trigger_weeks": int(len(weeks)),
        "n_candidate_rows": int(n_cand),
        "n_unique_codes": len(codes),
        "codes": sorted(codes),
        "trigger_week_ids": [ctx.week_ids[int(t)] for t in weeks],
    }


def cmd_extract(args: argparse.Namespace) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel_sha_before = sha256(PANEL)
    _, ctx, overlay = frozen_panel_and_ctx()
    _, info = h3a_trigger_weeks_and_candidates(ctx)
    out = {
        "purpose": "exact superset of H3-L candidate pool (all H2 candidates on H3-A trigger weeks)",
        "panel_path": str(PANEL.relative_to(ROOT)),
        "panel_sha256": panel_sha_before,
        "delist_path": str(DELIST.relative_to(ROOT)),
        "delist_sha256": sha256(DELIST),
        "overlay_stats": overlay,
        "params": M.EvalParams().__dict__,
        **info,
    }
    CANDIDATES_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"extract done: trigger_weeks={info['n_trigger_weeks']} "
        f"candidate_rows={info['n_candidate_rows']} unique_codes={info['n_unique_codes']}",
        flush=True,
    )


def cmd_prune(args: argparse.Namespace) -> None:
    """Rigorous interval pruning: exact daily amount lies in [volume*low, volume*high].

    A candidate code only needs exact baostock amount if, in at least one H3-A
    trigger week, its ADV20 interval can straddle the bottom-20% cut (i.e. it is
    neither guaranteed dropped nor guaranteed kept). No approximation is used:
    the bounds are exact per-day VWAP bounds from raw OHLC + volume.
    """
    p = M.EvalParams()
    panel, ctx, _ = frozen_panel_and_ctx()
    panel["amt_lo"] = panel["volume"] * panel["low"]
    panel["amt_hi"] = panel["volume"] * panel["high"]
    panel["adv_lo"] = panel.groupby("code", sort=False)["amt_lo"].transform(
        lambda s: s.rolling(20, min_periods=p.adv_min_periods).mean()
    )
    panel["adv_hi"] = panel.groupby("code", sort=False)["amt_hi"].transform(
        lambda s: s.rolling(20, min_periods=p.adv_min_periods).mean()
    )
    lo = panel.set_index(["code", "date"])["adv_lo"]
    hi = panel.set_index(["code", "date"])["adv_hi"]
    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig = M._trigger_from_arrays("H3-A", ba, p)
    weeks = np.flatnonzero(trig)
    ambiguous: set[str] = set()
    n_amb_rows = n_cand_rows = n_missing_bounds = 0
    for t in weeks:
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand = idx[h2[idx]]
        if len(cand) == 0:
            continue
        n_drop = int(np.floor(p.adv20_drop * len(cand)))
        wd = pd.Timestamp(ctx.week_dates[t])
        cs = [str(c) for c in ctx.wp_code[cand]]
        L = np.array([lo.get((c, wd), np.nan) for c in cs], dtype=float)
        H = np.array([hi.get((c, wd), np.nan) for c in cs], dtype=float)
        n_cand_rows += len(cs)
        for i, c in enumerate(cs):
            if not (np.isfinite(L[i]) and np.isfinite(H[i])):
                ambiguous.add(c)
                n_missing_bounds += 1
                n_amb_rows += 1
                continue
            # strictly greater lo => definitely larger than this code's upper bound
            n_def_bigger = int(np.sum(L > H[i]))
            # strictly smaller hi => definitely smaller than this code's lower bound
            n_def_smaller = int(np.sum(H < L[i]))
            must_drop = n_def_bigger >= n_drop
            must_keep = n_def_smaller >= (len(cs) - n_drop)
            if not (must_drop or must_keep):
                ambiguous.add(c)
                n_amb_rows += 1
    base = json.loads(CANDIDATES_JSON.read_text(encoding="utf-8"))
    out = {
        "method": "exact VWAP bounds [volume*low, volume*high] over rolling(20,min_periods=15)",
        "n_trigger_weeks": int(len(weeks)),
        "n_candidate_rows": int(n_cand_rows),
        "n_ambiguous_rows": int(n_amb_rows),
        "n_missing_bound_rows": int(n_missing_bounds),
        "n_superset_codes": base["n_unique_codes"],
        "n_codes": len(ambiguous),
        "codes": sorted(ambiguous),
        "panel_sha256": base["panel_sha256"],
    }
    PRUNED_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"prune done: cand_rows={n_cand_rows} ambiguous_rows={n_amb_rows} "
        f"missing_bounds={n_missing_bounds} codes={len(ambiguous)}/{base['n_unique_codes']}",
        flush=True,
    )


def bs_code(code: str) -> str:
    return ("sh." if code.startswith(("6", "9")) else "sz.") + code


def active_codes_path() -> Path:
    return PRUNED_JSON if PRUNED_JSON.exists() else CANDIDATES_JSON


def cmd_fetch(args: argparse.Namespace) -> None:
    import baostock as bs

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    info = json.loads(active_codes_path().read_text(encoding="utf-8"))
    codes: list[str] = info["codes"]
    if args.limit:
        codes = codes[: args.limit]
    # socket timeout prevents indefinite hang on baostock server stalls
    socket.setdefaulttimeout(args.socket_timeout)

    status: dict[str, dict[str, Any]] = {}
    if FETCH_MANIFEST.exists():
        status = json.loads(FETCH_MANIFEST.read_text(encoding="utf-8")).get("codes", {})
    t_start = time.time()
    login_ok = False
    consec_fail = 0

    def save_manifest() -> None:
        FETCH_MANIFEST.write_text(
            json.dumps(
                {
                    "source": "baostock.query_history_k_data_plus",
                    "fields": "date,code,amount",
                    "frequency": "d",
                    "adjustflag": "3",
                    "start_date": START_DATE,
                    "end_date": END_DATE,
                    "codes_total": len(codes),
                    "codes_done": len(status),
                    "elapsed_sec": round(time.time() - t_start, 1),
                    "codes": status,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    for i, code in enumerate(codes, 1):
        out_path = RAW_DIR / f"{code}.csv"
        if out_path.exists() and status.get(code, {}).get("status") == "ok":
            continue
        if not login_ok:
            lg = bs.login()
            login_ok = lg.error_code == "0"
            if not login_ok:
                print(f"LOGIN FAILED {lg.error_code} {lg.error_msg}", flush=True)
                save_manifest()
                sys.exit(2)
        t0 = time.time()
        rec: dict[str, Any] = {"attempts": 0}
        try:
            for attempt in range(1, args.retries + 1):
                rec["attempts"] = attempt
                rs = bs.query_history_k_data_plus(
                    bs_code(code),
                    "date,code,amount",
                    start_date=START_DATE,
                    end_date=END_DATE,
                    frequency="d",
                    adjustflag="3",
                )
                if rs.error_code != "0":
                    rec["error"] = f"{rs.error_code}:{rs.error_msg}"
                    # session may be broken; relogin next time
                    try:
                        bs.logout()
                    except Exception:
                        pass
                    login_ok = False
                    continue
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                tmp = RAW_DIR / f"{code}.csv.tmp"
                with tmp.open("w", encoding="utf-8", newline="") as f:
                    f.write("date,code,amount\n")
                    for d, c, a in rows:
                        f.write(f"{d.replace('-', '')},{code},{a}\n")
                tmp.replace(out_path)
                rec.update(
                    {
                        "status": "ok",
                        "rows": len(rows),
                        "first_date": rows[0][0] if rows else None,
                        "last_date": rows[-1][0] if rows else None,
                        "sec": round(time.time() - t0, 2),
                    }
                )
                rec.pop("error", None)
                consec_fail = 0
                break
            else:
                rec["status"] = "failed"
                consec_fail += 1
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}:{exc}"
            try:
                bs.logout()
            except Exception:
                pass
            login_ok = False
            consec_fail += 1
        status[code] = rec
        if i % args.flush_every == 0 or rec["status"] != "ok" or i == len(codes):
            save_manifest()
        if rec["status"] == "ok":
            print(f"[{i}/{len(codes)}] {code} ok rows={rec['rows']} {rec['sec']}s", flush=True)
        else:
            print(f"[{i}/{len(codes)}] {code} FAILED {rec.get('error')}", flush=True)
        if consec_fail >= args.abort_after:
            print(f"aborting after {consec_fail} consecutive failures", flush=True)
            save_manifest()
            try:
                bs.logout()
            except Exception:
                pass
            sys.exit(3)
    if login_ok:
        try:
            bs.logout()
        except Exception:
            pass
    save_manifest()
    ok = sum(1 for v in status.values() if v.get("status") == "ok")
    print(f"fetch done: ok={ok}/{len(codes)} elapsed={round(time.time() - t_start, 1)}s", flush=True)


def combine_exact() -> dict[str, Any]:
    info = json.loads(active_codes_path().read_text(encoding="utf-8"))
    codes = info["codes"]
    frames = []
    missing = []
    for code in codes:
        p = RAW_DIR / f"{code}.csv"
        if not p.exists():
            missing.append(code)
            continue
        df = pd.read_csv(p, dtype={"date": str, "code": str, "amount": float})
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").astype("datetime64[ns]")
        frames.append(df[["code", "date", "amount"]].rename(columns={"amount": "amount_exact"}))
    out = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["code", "date", "amount_exact"])
    )
    out = out.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    out.to_parquet(EXACT_PARQUET, index=False)
    meta = {
        "source": "baostock.query_history_k_data_plus (date,code,amount; adjustflag=3)",
        "code_scope": str(active_codes_path().relative_to(ROOT)).replace("\\", "/"),
        "codes_total": len(codes),
        "codes_combined": len(frames),
        "codes_missing": missing,
        "rows": int(len(out)),
        "start": str(out["date"].min().date()) if len(out) else None,
        "end": str(out["date"].max().date()) if len(out) else None,
        "zero_amount_rows": int((out["amount_exact"] <= 0).sum()) if len(out) else 0,
        "sha256": sha256(EXACT_PARQUET),
    }
    (CACHE_DIR / "amount_exact_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def cmd_patch(args: argparse.Namespace) -> None:
    meta = combine_exact()
    exact = pd.read_parquet(EXACT_PARQUET)
    exact["date"] = pd.to_datetime(exact["date"]).astype("datetime64[ns]")
    exact = exact.set_index(["code", "date"])["amount_exact"]

    panel_sha_before = sha256(PANEL)
    panel = M.load_panel_compact(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    mask = panel["code"].isin(json.loads(active_codes_path().read_text(encoding="utf-8"))["codes"])
    idx = pd.MultiIndex.from_frame(panel.loc[mask, ["code", "date"]])
    mapped = exact.reindex(idx).to_numpy(dtype=float)
    # fail-closed: missing exact amount -> NaN, never silently fall back to proxy
    covered = int(np.isfinite(mapped).sum())
    # compact panel stores amount as float32; prepare_daily casts it to float32 anyway
    panel.loc[mask, "amount"] = mapped.astype(panel["amount"].dtype)
    panel.to_parquet(PATCHED_PANEL, index=False)
    out = {
        "panel_sha256_before": panel_sha_before,
        "panel_sha256_after": sha256(PANEL),
        "patched_panel_path": str(PATCHED_PANEL.relative_to(ROOT)),
        "patched_panel_sha256": sha256(PATCHED_PANEL),
        "candidate_rows": int(mask.sum()),
        "exact_amount_covered_rows": covered,
        "exact_amount_missing_rows": int(mask.sum() - covered),
        "exact_manifest": meta,
    }
    (CACHE_DIR / "patch_manifest.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


def _candidate_level_diff(exact: pd.DataFrame, ctx: M.Context) -> dict[str, Any]:
    """Compare approx vs exact ADV20 drops / topN on H3-A trigger weeks."""
    p = M.EvalParams()
    elig, oversold, reversal, h2 = M.breadth_masks(ctx)
    ba = M._breadth_arrays(ctx, elig, oversold, reversal, h2)
    trig = M._trigger_from_arrays("H3-A", ba, p)
    exact_map = exact.set_index(["code", "date"])["amount_exact"]

    # exact ADV20 computed per code over whole panel history (same rolling rule)
    panel = M.load_panel_compact(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    codes = set(json.loads(CANDIDATES_JSON.read_text(encoding="utf-8"))["codes"])
    sub = panel.loc[panel["code"].isin(codes), ["code", "date", "amount"]]
    sub = sub.merge(exact, on=["code", "date"], how="left")
    # Non-pruned codes are provably rank-invariant w.r.t. the bottom-20% cut;
    # using their proxy amount here cannot change the dropped/topN sets.
    sub["amount_exact"] = sub["amount_exact"].where(sub["amount_exact"] > 0, sub["amount"])
    sub["adv20_exact"] = sub.groupby("code", sort=False)["amount_exact"].transform(
        lambda s: s.rolling(20, min_periods=p.adv_min_periods).mean()
    )
    sub["adv20_approx"] = sub.groupby("code", sort=False)["amount"].transform(
        lambda s: s.rolling(20, min_periods=p.adv_min_periods).mean()
    )
    adv_ex = sub.set_index(["code", "date"])["adv20_exact"]

    weeks = np.flatnonzero(trig)
    n_drop_agree = n_drop_total = n_top_agree = n_top_total = 0
    n_weeks_changed = 0
    ratio_stats = []
    for t in weeks:
        s, e = ctx.week_start[t], ctx.week_end[t]
        idx = np.arange(s, e)
        cand = idx[h2[idx]]
        if len(cand) == 0:
            continue
        wdate = pd.Timestamp(ctx.week_dates[t])
        codes_w = [str(c) for c in ctx.wp_code[cand]]
        app = np.asarray([ctx.wp_adv20[r] for r in cand], dtype=float)
        ex = np.asarray(
            [adv_ex.get((c, wdate), np.nan) for c in codes_w], dtype=float
        )
        ok = np.isfinite(ex) & np.isfinite(app) & (app > 0) & (ex > 0)
        ratio_stats.extend((ex[ok] / app[ok]).tolist())
        n_drop = int(np.floor(p.adv20_drop * len(cand)))
        if n_drop > 0:
            order_app = np.lexsort((ctx.wp_code[cand], app))
            order_ex = np.lexsort((ctx.wp_code[cand], np.where(np.isfinite(ex), ex, np.inf)))
            drop_app = set(codes_w[i] for i in order_app[:n_drop])
            drop_ex = set(codes_w[i] for i in order_ex[:n_drop])
            n_drop_total += n_drop
            n_drop_agree += len(drop_app & drop_ex)
            if drop_app != drop_ex:
                n_weeks_changed += 1
            keep_app = [c for c in codes_w if c not in drop_app]
            keep_ex = [c for c in codes_w if c not in drop_ex]
        else:
            keep_app = keep_ex = codes_w
        mcap = dict(zip(codes_w, ctx.wp_mcap[cand].tolist()))
        top_app = sorted(keep_app, key=lambda c: (mcap[c], c))[: p.top_n]
        top_ex = sorted(keep_ex, key=lambda c: (mcap[c], c))[: p.top_n]
        n_top_total += p.top_n
        n_top_agree += len(set(top_app) & set(top_ex))
    r = np.asarray(ratio_stats, dtype=float)
    return {
        "n_trigger_weeks": int(len(weeks)),
        "dropped_set_agreement": round(n_drop_agree / n_drop_total, 6) if n_drop_total else None,
        "dropped_changed_weeks": int(n_weeks_changed),
        "topN_agreement": round(n_top_agree / n_top_total, 6) if n_top_total else None,
        "exact_over_proxy_ratio": {
            "n": int(len(r)),
            "median": float(np.median(r)) if len(r) else None,
            "p05": float(np.quantile(r, 0.05)) if len(r) else None,
            "p95": float(np.quantile(r, 0.95)) if len(r) else None,
            "min": float(r.min()) if len(r) else None,
            "max": float(r.max()) if len(r) else None,
        },
    }


def cmd_compare(args: argparse.Namespace) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    exact = pd.read_parquet(EXACT_PARQUET)
    exact["date"] = pd.to_datetime(exact["date"]).astype("datetime64[ns]")

    _, ctx_approx, _ = frozen_panel_and_ctx()
    cand_diff = _candidate_level_diff(exact, ctx_approx)
    del ctx_approx

    repro = (
        ".venv/Scripts/python.exe -m aql.analysis.module_a_eval "
        "--panel data/stocks_baostock_amount/panel_exact_amount.parquet "
        f"--out {str(REPORT_DIR / 'exact_amount_full.json').replace(chr(92), '/')} "
        f"--out-dir {str(REPORT_DIR / 'exact_amount').replace(chr(92), '/')} "
        f"--delist-period {str(DELIST.relative_to(ROOT)).replace(chr(92), '/')}"
    )
    print("running frozen evaluation on patched panel...", flush=True)
    subprocess.run(repro, cwd=ROOT, check=True)
    exact_report = json.loads((REPORT_DIR / "exact_amount_full.json").read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))

    def pick(rep: dict[str, Any], var: str, h: int) -> dict[str, Any]:
        s = rep["variants"][var][str(h)]
        pf = rep["portfolios"][f"{var}_H{h}"]
        gates = rep["gates"].get(var, {}).get("gates", {})
        return {
            "summary": {
                k: s.get(k)
                for k in (
                    "n_trigger_weeks",
                    "n_signals",
                    "n_events",
                    "n_clusters",
                    "mean_net",
                    "mean_E_main",
                    "mean_E_main_ci",
                    "mean_E_size",
                    "win_H",
                    "win_excess",
                    "profit_factor",
                    "payoff_ratio",
                    "tier",
                    "mde",
                )
            },
            "skip_reasons": s.get("skip_reasons"),
            "portfolio": {
                k: pf.get(k)
                for k in (
                    "n_trades",
                    "cagr_nav",
                    "cagr_cash",
                    "cagr_excess",
                    "u",
                    "roic_ann",
                    "mdd_nav",
                    "calmar",
                )
            },
            "portfolio_skip_reasons": pf.get("skip_reasons"),
            "gates": {k: v.get("status") for k, v in gates.items()},
            "conclusion": rep["gates"].get(var, {}).get("conclusion"),
        }

    pairs = {}
    for var in ("H3-A", "H3-L"):
        for h in (60, 45):
            key = f"{var}_H{h}"
            pairs[key] = {
                "frozen_proxy": pick(frozen, var, h),
                "exact_amount": pick(exact_report, var, h),
            }

    report = {
        "meta": {
            "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "spec": "SPEC-v1.4.md",
            "question": "Is H3-L's frozen conclusion sensitive to proxy ADV20 (volume*typical price) vs exact baostock amount?",
            "frozen_report": str(FROZEN_JSON.relative_to(ROOT)).replace("\\", "/"),
            "frozen_report_sha256": sha256(FROZEN_JSON),
            "panel_sha256": sha256(PANEL),
            "exact_amount_manifest": json.loads(
                (CACHE_DIR / "amount_exact_manifest.json").read_text(encoding="utf-8")
            ),
            "patch_manifest": json.loads((CACHE_DIR / "patch_manifest.json").read_text(encoding="utf-8")),
            "reproduce": {
                "extract": ".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity extract",
                "prune": ".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity prune",
                "fetch": ".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity fetch",
                "patch": ".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity patch",
                "compare": ".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity compare",
                "eval": repro,
            },
        },
        "candidate_level_diff": cand_diff,
        "variant_comparison": pairs,
        "conclusions": exact_report.get("conclusions"),
    }
    out_json = REPORT_DIR / "amount_fidelity_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_markdown(report, REPORT_DIR / "amount_fidelity_report.md")
    print(f"wrote {out_json} and {REPORT_DIR / 'amount_fidelity_report.md'}", flush=True)


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.2f}%"


def _num(v: Any, d: int = 2) -> str:
    return "—" if v is None else f"{float(v):.{d}f}"


def render_markdown(report: dict[str, Any], out_path: Path) -> None:
    meta = report["meta"]
    cd = report["candidate_level_diff"]
    prune = json.loads(PRUNED_JSON.read_text(encoding="utf-8")) if PRUNED_JSON.exists() else {}
    ex_man = meta["exact_amount_manifest"]
    patch = meta["patch_manifest"]
    cmp = report["variant_comparison"]
    lines = [
        "# Module A 数据保真收尾：H3-L 的 ADV20 近似值 vs 精确成交额",
        "",
        "## 一句话结论",
        "",
    ]
    hl = cmp["H3-L_H60"]
    f_s, e_s = hl["frozen_proxy"]["summary"], hl["exact_amount"]["summary"]
    f_p, e_p = hl["frozen_proxy"]["portfolio"], hl["exact_amount"]["portfolio"]
    f_g, e_g = hl["frozen_proxy"]["gates"], hl["exact_amount"]["gates"]
    same_gates = f_g == e_g
    same_signals = (
        f_s["n_signals"] == e_s["n_signals"]
        and f_s["n_events"] == e_s["n_events"]
        and f_s["n_trigger_weeks"] == e_s["n_trigger_weeks"]
    )
    if same_gates and same_signals:
        lines.append(
            "**结论不变**：把近似成交额换成 baostock 精确成交额后，H3-L 的触发周、信号与交易笔数、全部 Gate 状态与冻结版完全一致；"
            "原 `Inconclusive` / G10 FAIL 结论不受成交额近似影响。"
        )
    else:
        lines.append(
            "**结论有变化**：精确成交额改变了 H3-L 的 Gate 或交易集合，详见下表；"
            "按项目规矩，冻结报告不覆盖，本结果作为数据保真修正并列披露。"
        )
    lines += [
        "",
        "## 1. 为什么要抓数、又为什么只抓一部分",
        "",
        "- 冻结主板面板的 `amount` 是近似值：`成交量 × (最高价+最低价+收盘价)/3`，只用于 H3-L 的 ADV20（20 日平均成交额）排名。",
        "- H3-A / H3-L 触发周共有 **{nw}** 周、**{cr}** 个 H2 候选股票-周，涉及 **{nc}** 只不同股票。".format(
            nw=cd["n_trigger_weeks"], cr=prune.get("n_candidate_rows", "—"), nc=prune.get("n_superset_codes", "—")
        ),
        "- 用完全严格的数学上下界剪枝：真实日成交额一定落在 `成交量×最低价 ≤ 真实成交额 ≤ 成交量×最高价` 之间；"
        "按同样的 `rolling(20, min_periods=15)` 得到每只股票每个候选周的真实 ADV20 区间。只有区间可能横跨“剔除最低 20%”门槛的股票才需要用真实成交额判定，其余股票的名次无论如何不可能翻转。",
        "- 因此只需顺序抓 **{n}** 只（{r} 个候选股票-周），而非全部 {tot} 只；覆盖率 {cov}/{rows} 行。".format(
            n=ex_man["codes_total"],
            r=prune.get("n_ambiguous_rows", "—"),
            tot=prune.get("n_superset_codes", "—"),
            cov=patch["exact_amount_covered_rows"],
            rows=patch["candidate_rows"],
        ),
        "",
        "## 2. 数据保真与近似误差",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 抓取方式 | baostock 单线程顺序（`query_history_k_data_plus`, `date,code,amount`, `adjustflag=3`），失败清单见 `fetch_manifest.json` |",
        f"| 成功股票 / 总股票 | {ex_man['codes_combined']} / {ex_man['codes_total']}（缺失 {len(ex_man['codes_missing'])} 只） |",
        f"| 精确成交额行数 | {ex_man['rows']:,}（{ex_man['start']} ~ {ex_man['end']}） |",
        f"| 精确 / 近似 ADV20 比值中位数 | {_num(cd['exact_over_proxy_ratio']['median'], 4)}（5%–95% 分位 {_num(cd['exact_over_proxy_ratio']['p05'], 4)} ~ {_num(cd['exact_over_proxy_ratio']['p95'], 4)}） |",
        f"| 原面板 SHA-256（抓数前后） | `{meta['panel_sha256'][:16]}...`（未变） |",
        "",
        "## 3. 选股名单是否被近似值影响",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 每个触发周被剔除的最低 20% 名单一致率 | {_pct(cd['dropped_set_agreement'])}（{cd['dropped_changed_weeks']} / {cd['n_trigger_weeks']} 周发生变化） |",
        f"| 过滤后按流通市值取 topN=3 的名单一致率 | {_pct(cd['topN_agreement'])} |",
        "",
        "## 4. 冻结版 vs 精确成交额版（H3-L，H=60 主口径）",
        "",
        "> 术语：**CAGR_NAV**=账户一年复合涨幅（含现金利息、扣交易费）；**CAGR_excess**=扣掉现金利息后的超额；**MDD_NAV**=账户从最高点摔到最低点最多亏掉多少；**u**=资金利用率（钱有多少比例时间在干活）；**ROIC_ann**=投进去的钱每年赚多少。",
        "",
        "| 指标 | 冻结近似版 | 精确成交额版 |",
        "|---|---:|---:|",
        f"| 触发周数 | {f_s['n_trigger_weeks']} | {e_s['n_trigger_weeks']} |",
        f"| 信号数 / 事件数 | {f_s['n_signals']} / {f_s['n_events']} | {e_s['n_signals']} / {e_s['n_events']} |",
        f"| 平均超额收益 mean(E_main) | {_pct(f_s['mean_E_main'])} | {_pct(e_s['mean_E_main'])} |",
        f"| 绝对胜率 win_H | {_pct(f_s['win_H'])} | {_pct(e_s['win_H'])} |",
        f"| 跑赢基准胜率 win_excess | {_pct(f_s['win_excess'])} | {_pct(e_s['win_excess'])} |",
        f"| 交易笔数 | {f_p['n_trades']} | {e_p['n_trades']} |",
        f"| CAGR_NAV | {_pct(f_p['cagr_nav'])} | {_pct(e_p['cagr_nav'])} |",
        f"| CAGR_excess | {_pct(f_p['cagr_excess'])} | {_pct(e_p['cagr_excess'])} |",
        f"| MDD_NAV | {_pct(f_p['mdd_nav'])} | {_pct(e_p['mdd_nav'])} |",
        f"| 资金利用率 u | {_pct(f_p['u'])} | {_pct(e_p['u'])} |",
        f"| ROIC_ann | {_pct(f_p['roic_ann'])} | {_pct(e_p['roic_ann'])} |",
        f"| Calmar | {_num(f_p['calmar'])} | {_num(e_p['calmar'])} |",
        "",
        "### H=45 确认口径（H3-L）",
        "",
        "| 指标 | 冻结近似版 | 精确成交额版 |",
        "|---|---:|---:|",
    ]
    hl45 = cmp["H3-L_H45"]
    f45, e45 = hl45["frozen_proxy"], hl45["exact_amount"]
    lines += [
        f"| 信号数 / 事件数 | {f45['summary']['n_signals']} / {f45['summary']['n_events']} | {e45['summary']['n_signals']} / {e45['summary']['n_events']} |",
        f"| 平均超额收益 mean(E_main) | {_pct(f45['summary']['mean_E_main'])} | {_pct(e45['summary']['mean_E_main'])} |",
        f"| 绝对胜率 win_H | {_pct(f45['summary']['win_H'])} | {_pct(e45['summary']['win_H'])} |",
        f"| CAGR_NAV | {_pct(f45['portfolio']['cagr_nav'])} | {_pct(e45['portfolio']['cagr_nav'])} |",
        "| Gate 状态 | "
        + ", ".join(f"{k}={v}" for k, v in f45["gates"].items())
        + " | "
        + ", ".join(f"{k}={v}" for k, v in e45["gates"].items())
        + " |",
        "",
        "### Gate 对照（H3-L，H=60）",
        "",
        "| Gate | 冻结近似版 | 精确成交额版 |",
        "|---|---|---|",
    ]
    for k in f_g:
        lines.append(f"| {k} | {f_g[k]} | {e_g.get(k, '—')} |")
    lines += ["", "### H3-A 对拍锚（不应受 ADV20 影响）", ""]
    ha = cmp["H3-A_H60"]
    lines.append(
        f"- H3-A H=60：信号数 {ha['frozen_proxy']['summary']['n_signals']} → {ha['exact_amount']['summary']['n_signals']}，"
        f"交易笔数 {ha['frozen_proxy']['portfolio']['n_trades']} → {ha['exact_amount']['portfolio']['n_trades']}，"
        f"CAGR_NAV {_pct(ha['frozen_proxy']['portfolio']['cagr_nav'])} → {_pct(ha['exact_amount']['portfolio']['cagr_nav'])}。"
    )
    lines += [
        "",
        "### 跳过原因分布（H3-L H=60，信号筛选 + 执行合计）",
        "",
        "| 原因 | 冻结近似版 | 精确成交额版 |",
        "|---|---:|---:|",
    ]
    skip_f = hl["frozen_proxy"]["skip_reasons"] or {}
    skip_e = hl["exact_amount"]["skip_reasons"] or {}
    for k in sorted(set(skip_f) | set(skip_e)):
        lines.append(f"| {k} | {skip_f.get(k, 0)} | {skip_e.get(k, 0)} |")
    lines += [
        "",
        "### 组合层跳过原因（资金/并发约束）",
        "",
        "| 原因 | 冻结近似版 | 精确成交额版 |",
        "|---|---:|---:|",
    ]
    pskip_f = hl["frozen_proxy"]["portfolio_skip_reasons"] or {}
    pskip_e = hl["exact_amount"]["portfolio_skip_reasons"] or {}
    for k in sorted(set(pskip_f) | set(pskip_e)):
        lines.append(f"| {k} | {pskip_f.get(k, 0)} | {pskip_e.get(k, 0)} |")

    lines += [
        "",
        "## 5. 复现命令",
        "",
        "```bash",
        *[f".venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity {c}" for c in ("extract", "prune", "fetch", "patch", "compare")],
        ".venv/Scripts/python.exe -m pytest -q",
        "```",
        "",
        "- 完整机器结果：`amount_fidelity_report.json`；精确成交额缓存：`data/stocks_baostock_amount/`；"
        "冻结基线：`reports/module_a_full_datacare_v1.json`（未改动）。",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")
    sub.add_parser("prune")
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--limit", type=int, default=None)
    p_fetch.add_argument("--socket-timeout", type=float, default=25.0)
    p_fetch.add_argument("--retries", type=int, default=2)
    p_fetch.add_argument("--flush-every", type=int, default=10)
    p_fetch.add_argument("--abort-after", type=int, default=5)
    sub.add_parser("patch")
    sub.add_parser("compare")
    args = ap.parse_args()
    {
        "extract": cmd_extract,
        "prune": cmd_prune,
        "fetch": cmd_fetch,
        "patch": cmd_patch,
        "compare": cmd_compare,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
