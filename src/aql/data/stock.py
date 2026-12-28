from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

MAIN_BOARD_PREFIXES = ("60", "00")
NONMAIN_HS_PREFIXES = ("30", "68")  # ChiNext (incl. 301/302) + STAR Market (excl. 689 CDR)
ST_RULE_2026 = date(2026, 7, 6)
CYB_REGISTRATION_20PCT = pd.Timestamp("2020-08-24")
RAW_COLS = ["date", "open", "high", "low", "close", "volume", "adj_factor", "outstanding_share", "adj_open", "adj_high", "adj_low", "adj_close", "amount", "turnover", "code"]


def board_of_code(code: str) -> str:
    code = str(code)
    if code.startswith("60"):
        return "SH_MAIN"
    if code.startswith("00"):
        return "SZ_MAIN"
    if code.startswith("30"):
        return "CYB"
    if code.startswith("68"):
        return "KCB"
    return "OTHER"


def sina_symbol(code: str) -> str:
    return ("sh" if code.startswith("6") else "sz") + code


def bs_symbol(code: str) -> str:
    return ("sh." if code.startswith("6") else "sz.") + code


def fetch_stock_basic(
    cache_path: str | Path | None = None,
    force: bool = False,
    prefixes: tuple[str, ...] = MAIN_BOARD_PREFIXES,
) -> pd.DataFrame:
    path = Path(cache_path) if cache_path else None
    if path and path.exists() and not force:
        df = pd.read_csv(path, dtype={"code": str})
        for col in ("ipo_date", "out_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
        return df

    import baostock as bs

    bs.login()
    try:
        rs = bs.query_stock_basic()
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()
    df = pd.DataFrame(rows, columns=rs.fields)
    df = df[df["type"].astype(str) == "1"].copy()
    df["code"] = df["code"].astype(str).str.split(".").str[1]
    df = df[df["code"].str.startswith(tuple(prefixes))].copy()
    if tuple(prefixes) == NONMAIN_HS_PREFIXES:
        df = df[~df["code"].str.startswith("689")].copy()
    df["ipo_date"] = pd.to_datetime(df["ipoDate"], errors="coerce").dt.date
    df["out_date"] = pd.to_datetime(df["outDate"], errors="coerce").dt.date
    df["status"] = pd.to_numeric(df["status"], errors="coerce").fillna(0).astype(int)
    df["board"] = df["code"].map(board_of_code)
    out = df[["code", "code_name", "ipo_date", "out_date", "status", "board"]].sort_values("code").reset_index(drop=True)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    return out


def _sina_get_json(url: str, params: dict | None = None, timeout: float = 30.0, tries: int = 3):
    import requests

    for attempt in range(tries):
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0"},
                proxies={"http": None, "https": None},
            )
            resp.raise_for_status()
            text = resp.text.strip()
            if not text:
                raise ValueError("empty body")
            return resp.json()
        except Exception:
            if attempt + 1 < tries:
                time.sleep(1.5 * (attempt + 1))
    return None


def fetch_sina_http(code: str, start: str = "20100101", end: str = "20261231") -> pd.DataFrame:
    """Direct Sina HTTP panel (thread-safe, no py_mini_racer).

    Uses three plain endpoints:
      - CN_MarketData.getKLineData: full-history raw OHLCV (shares)
      - qfq.js: forward adjustment factors (qfq_price = raw_price * adj_factor)
      - StockService.getAmountBySymbol: historical outstanding shares (万股)
    amount is proxied by volume * typical price; H3-L only uses ADV20 ranking.
    """
    import requests

    s = sina_symbol(code)
    rows = _sina_get_json(
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
        params={"symbol": s, "scale": 240, "ma": "no", "datalen": 5000},
    )
    if rows is None:
        raise RuntimeError(f"sina kline fetch failed for {code}")
    if len(rows) == 0:
        return pd.DataFrame(columns=RAW_COLS)
    df = pd.DataFrame(rows).rename(columns={"day": "date"})
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    try:
        qfq = requests.get(f"https://finance.sina.com.cn/realstock/company/{s}/qfq.js", timeout=20)
        txt = qfq.text.split("/*")[0]
        obj = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
        fac = pd.DataFrame(obj["data"])
        fac["date"] = pd.to_datetime(fac["d"])
        fac["adj_factor"] = 1.0 / pd.to_numeric(fac["f"], errors="coerce")
        fac = fac[["date", "adj_factor"]].dropna().sort_values("date")
        df = pd.merge_asof(df, fac, on="date", direction="backward")
        df["adj_factor"] = df["adj_factor"].fillna(1.0)
    except Exception:
        df["adj_factor"] = 1.0

    try:
        sh_url = (
            f"https://stock.finance.sina.com.cn/stock/api/jsonp.php/var%20KKE_ShareAmount_{s}=/"
            f"StockService.getAmountBySymbol?_=20&symbol={s}"
        )
        sh = requests.get(sh_url, timeout=20)
        t = sh.text
        arr = json.loads(t[t.find("[") : t.rfind("]") + 1])
        shares = pd.DataFrame(arr)
        shares["date"] = pd.to_datetime(shares["date"])
        shares["outstanding_share"] = pd.to_numeric(shares["amount"], errors="coerce") * 10000.0
        shares = shares[["date", "outstanding_share"]].dropna().sort_values("date")
        df = pd.merge_asof(df, shares, on="date", direction="backward")
    except Exception:
        df["outstanding_share"] = np.nan

    for col in ("open", "high", "low", "close"):
        df["adj_" + col] = df[col] * df["adj_factor"]
    df["amount"] = df["volume"] * (df["high"] + df["low"] + df["close"]) / 3.0
    df["turnover"] = df["volume"] / df["outstanding_share"]
    df["code"] = code
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    return df[RAW_COLS].sort_values("date").reset_index(drop=True)


def fetch_sina_daily(code: str, adjust: str = "", start: str = "20100101", end: str = "20261231") -> pd.DataFrame:
    """Compatibility wrapper; adjust is ignored because fetch_sina_http returns both."""
    df = fetch_sina_http(code, start, end)
    if adjust in ("qfq", "hfq"):
        return df[["date", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "amount", "outstanding_share", "turnover", "code"]].rename(
            columns={"adj_open": "open", "adj_high": "high", "adj_low": "low", "adj_close": "close"}
        )
    return df[["date", "open", "high", "low", "close", "volume", "amount", "outstanding_share", "turnover", "code"]]


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _read_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def fetch_baostock_flags(
    codes: list[str],
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    cache_dir: str | Path | None = None,
    progress_every: int = 100,
) -> pd.DataFrame:
    """Historical isST flags from baostock (sequential: baostock is not thread-safe).

    Only `date,isST` is fetched (about 1.2s per code); preclose/pctChg/tradestatus are
    derived from the Sina bars in build_stock_panel. Per-code parquet cache makes the
    long sequential pull resumable.
    """
    import baostock as bs

    cdir = Path(cache_dir) if cache_dir else None
    cached: list[pd.DataFrame] = []
    missing: list[str] = []
    for code in codes:
        df = _read_cache(cdir / f"{code}.parquet") if cdir else None
        if df is not None:
            if len(df):
                cached.append(df)
        else:
            missing.append(code)
    if not missing:
        return pd.concat(cached, ignore_index=True) if cached else pd.DataFrame(columns=["code", "date", "is_st"])

    t0 = time.time()
    bs.login()
    done = 0
    try:
        for code in missing:
            rows = []
            fields = ""
            for attempt in range(2):
                try:
                    rs = bs.query_history_k_data_plus(
                        bs_symbol(code),
                        "date,isST",
                        start_date=start,
                        end_date=end,
                        frequency="d",
                        adjustflag="3",
                    )
                    fields = ",".join(rs.fields) if rs.fields else ""
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code != "0":
                        raise RuntimeError(f"baostock error {rs.error_code}: {rs.error_msg}")
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(1.0)
                    else:
                        rows = []
            if rows:
                df = pd.DataFrame(rows, columns=fields.split(","))
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df["is_st"] = df["isST"].astype(str).eq("1")
                df["code"] = code
                out = df[["code", "date", "is_st"]].dropna(subset=["date"]).reset_index(drop=True)
            else:
                out = pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"), "is_st": pd.Series(dtype=bool)})
            if cdir:
                _atomic_write_parquet(out, cdir / f"{code}.parquet")
            if len(out):
                cached.append(out)
            done += 1
            if progress_every and done % progress_every == 0:
                elapsed = time.time() - t0
                print(f"  flags {done}/{len(missing)} ({elapsed:.0f}s, {elapsed / done:.2f}s/code)", flush=True)
    finally:
        bs.logout()
    if not cached:
        return pd.DataFrame(columns=["code", "date", "is_st"])
    return pd.concat(cached, ignore_index=True)


def fetch_baostock_turn(
    codes: list[str],
    start: str = "2010-01-01",
    end: str = "2026-12-31",
    cache_dir: str | Path | None = None,
    progress_every: int = 50,
) -> pd.DataFrame:
    """Historical turnover rate (turn, %) for codes missing Sina outstanding shares (delisted).

    float_shares is derived as volume / (turn / 100); used only as a fallback when Sina
    getAmountBySymbol has no history. Per-code cache makes it resumable.
    """
    import baostock as bs

    cdir = Path(cache_dir) if cache_dir else None
    cached: list[pd.DataFrame] = []
    missing: list[str] = []
    for code in codes:
        df = _read_cache(cdir / f"{code}.parquet") if cdir else None
        if df is not None:
            if len(df):
                cached.append(df)
        else:
            missing.append(code)
    if not missing:
        return pd.concat(cached, ignore_index=True) if cached else pd.DataFrame(columns=["code", "date", "turn"])

    t0 = time.time()
    bs.login()
    done = 0
    try:
        for code in missing:
            rows = []
            fields = ""
            for attempt in range(2):
                try:
                    rs = bs.query_history_k_data_plus(
                        bs_symbol(code),
                        "date,turn",
                        start_date=start,
                        end_date=end,
                        frequency="d",
                        adjustflag="3",
                    )
                    fields = ",".join(rs.fields) if rs.fields else ""
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code != "0":
                        raise RuntimeError(f"baostock error {rs.error_code}: {rs.error_msg}")
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(1.0)
                    else:
                        rows = []
            if rows:
                df = pd.DataFrame(rows, columns=fields.split(","))
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df["turn"] = pd.to_numeric(df["turn"], errors="coerce")
                df["code"] = code
                out = df[["code", "date", "turn"]].dropna(subset=["date"]).reset_index(drop=True)
            else:
                out = pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"), "turn": pd.Series(dtype=float)})
            if cdir:
                _atomic_write_parquet(out, cdir / f"{code}.parquet")
            if len(out):
                cached.append(out)
            done += 1
            if progress_every and done % progress_every == 0:
                elapsed = time.time() - t0
                print(f"  turn {done}/{len(missing)} ({elapsed:.0f}s, {elapsed / done:.2f}s/code)", flush=True)
    finally:
        bs.logout()
    if not cached:
        return pd.DataFrame(columns=["code", "date", "turn"])
    return pd.concat(cached, ignore_index=True)


def _fetch_one_cached(args: tuple[str, str, str, str | None]) -> tuple[str, pd.DataFrame, bool]:
    code, start, end, cache_dir = args
    path = Path(cache_dir) / f"{code}.parquet" if cache_dir else None
    if path is not None:
        cached = _read_cache(path)
        if cached is not None:
            return code, cached, True
    try:
        df = fetch_sina_http(code, start, end)
        ok = True
    except Exception:
        return code, pd.DataFrame(columns=RAW_COLS), False
    if path is not None:
        _atomic_write_parquet(df, path)
    return code, df, ok


def build_stock_panel(
    codes: list[str],
    basic: pd.DataFrame,
    start: str = "20100101",
    end: str = "20261231",
    with_flags: bool = True,
    max_workers: int = 4,
    cache_dir: str | Path | None = None,
    progress_every: int = 200,
    board_aware: bool = False,
) -> pd.DataFrame:
    root = Path(cache_dir) if cache_dir else None
    raw_dir = str(root / "_cache" / "raw") if root else None
    flags_dir = root / "_cache" / "flags" if root else None

    tasks = [(c, start, end, raw_dir) for c in codes]
    raw_map: dict[str, pd.DataFrame] = {}
    failed: list[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, (code, raw, ok) in enumerate(ex.map(_fetch_one_cached, tasks), start=1):
            if not ok:
                failed.append(code)
            raw_map[code] = raw
            if progress_every and i % progress_every == 0:
                print(f"  sina {i}/{len(codes)} ({time.time() - t0:.0f}s, failed={len(failed)})", flush=True)

    nonempty_codes = [c for c in codes if len(raw_map.get(c, [])) > 0]
    flags = None
    if with_flags and nonempty_codes:
        flags = fetch_baostock_flags(
            nonempty_codes,
            start=f"{start[:4]}-{start[4:6]}-{start[6:]}",
            end=f"{end[:4]}-{end[4:6]}-{end[6:]}",
            cache_dir=flags_dir,
        )
    ipo_map = dict(zip(basic["code"], basic["ipo_date"]))
    flags_by_code: dict[str, pd.DataFrame] = {}
    has_flags = flags is not None
    if flags is not None and len(flags):
        flags_by_code = {str(c): g for c, g in flags.groupby("code", sort=False)}
    del flags
    need_turn = [c for c in nonempty_codes if raw_map[c]["outstanding_share"].isna().all()]
    turn_by_code: dict[str, pd.DataFrame] = {}
    if with_flags and need_turn:
        turn = fetch_baostock_turn(
            need_turn,
            start=f"{start[:4]}-{start[4:6]}-{start[6:]}",
            end=f"{end[:4]}-{end[4:6]}-{end[6:]}",
            cache_dir=root / "_cache" / "turn" if root else None,
        )
        if turn is not None and len(turn):
            turn_by_code = {str(c): g for c, g in turn.groupby("code", sort=False)}
        del turn

    frames = []
    shares_source_by_code: dict[str, str] = {}
    for code in codes:
        m = raw_map.pop(code, None)
        if m is None or m.empty:
            continue
        m = m.copy()
        m["date"] = pd.to_datetime(m["date"])
        m["ret"] = m["adj_close"].pct_change()
        if has_flags:
            f = flags_by_code.pop(str(code), None)
            if f is not None and len(f):
                m = m.merge(f[["date", "is_st"]], on="date", how="left")
                m["flags_ok"] = m["is_st"].notna()
                m["is_st"] = m["is_st"].fillna(False).astype(bool)
            else:
                m["is_st"] = False
                m["flags_ok"] = False
        else:
            m["is_st"] = False
            m["flags_ok"] = False
        if m["outstanding_share"].notna().any():
            shares_source_by_code[code] = "sina"
        else:
            t = turn_by_code.pop(str(code), None)
            if t is not None and len(t):
                m = m.merge(t[["date", "turn"]], on="date", how="left")
                turn_v = pd.to_numeric(m["turn"], errors="coerce")
                derived = m["volume"] / (turn_v / 100.0)
                derived = derived.where((turn_v > 0) & (m["volume"] > 0) & np.isfinite(derived))
                derived = derived.ffill().bfill()
                m["outstanding_share"] = m["outstanding_share"].fillna(derived)
                m = m.drop(columns=["turn"])
            shares_source_by_code[code] = "baostock_turn" if m["outstanding_share"].notna().any() else "missing"
        m["float_shares"] = m["outstanding_share"]
        m["float_mcap"] = m["float_shares"] * m["close"]
        m["ipo_date"] = pd.to_datetime(ipo_map.get(code), errors="coerce")
        m["is_main_board"] = bool(str(code).startswith(MAIN_BOARD_PREFIXES)) if board_aware else True
        m["preclose"] = m["close"].shift(1)
        m["pct_chg"] = (m["close"] / m["preclose"] - 1.0) * 100.0
        m["tradestatus"] = 1
        m["code"] = code
        frames.append(m)

    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    del frames
    panel.sort_values(["code", "date"], inplace=True, ignore_index=True)
    panel = add_limit_flags(panel, copy=False, board_aware=board_aware)
    panel.attrs["failed_codes"] = failed
    panel.attrs["nonempty_codes"] = len(nonempty_codes)
    panel.attrs["shares_source_counts"] = {
        "sina": sum(1 for v in shares_source_by_code.values() if v == "sina"),
        "baostock_turn": sum(1 for v in shares_source_by_code.values() if v == "baostock_turn"),
        "missing": sum(1 for v in shares_source_by_code.values() if v == "missing"),
    }
    if cache_dir:
        out = Path(cache_dir)
        out.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(out / "panel.parquet", index=False)
        basic.to_csv(out / "stock_basic.csv", index=False)
    return panel


def add_limit_flags(panel: pd.DataFrame, copy: bool = True, board_aware: bool = False) -> pd.DataFrame:
    out = panel.copy() if copy else panel
    out["prev_close"] = out.groupby("code")["close"].shift(1)
    prev_adj = out.groupby("code")["adj_close"].shift(1)
    raw_ret = out["close"] / out["prev_close"] - 1.0
    adj_ret = out["adj_close"] / prev_adj - 1.0
    out["ex_div"] = (adj_ret - raw_ret).abs() > 0.01
    is_st_eff = out["is_st"] & (out["date"] < pd.Timestamp(ST_RULE_2026))
    out["limit_pct"] = np.where(is_st_eff, 0.05, 0.10)
    if board_aware:
        code_s = out["code"].astype(str)
        is_kcb = code_s.str.startswith("68")
        is_cyb = code_s.str.startswith("30")
        # STAR: 20% since inception (incl. ST); ChiNext: 20% from 2020-08-24 (incl. ST), 10% ST before
        pct20 = is_kcb | (is_cyb & (out["date"] >= CYB_REGISTRATION_20PCT))
        out["limit_pct"] = np.where(pct20, 0.20, out["limit_pct"])
    ret_for_limit = out["pct_chg"] / 100.0
    out["limit_up_close"] = (ret_for_limit >= out["limit_pct"] - 0.002) & ~out["ex_div"]
    out["limit_down_close"] = (ret_for_limit <= -out["limit_pct"] + 0.002) & ~out["ex_div"]
    out["limit_up_open"] = (out["open"] / out["prev_close"] - 1.0 >= out["limit_pct"] - 0.002) & ~out["ex_div"]
    out["one_word_board"] = out["limit_up_open"] & (out["high"] == out["low"])
    return out


def load_panel(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    if "ipo_date" in df.columns:
        df["ipo_date"] = pd.to_datetime(df["ipo_date"], errors="coerce")
    return df


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch A-share stock panel (Sina raw/qfq + baostock isST flags)")
    parser.add_argument("--limit", type=int, default=120, help="0 means all main-board stocks")
    parser.add_argument("--start", default="20100101")
    parser.add_argument("--end", default="20261225")
    parser.add_argument("--out", default="data/stocks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-flags", action="store_true")
    parser.add_argument("--prefixes", default="60,00", help="Comma-separated code prefixes, e.g. 30,68 for non-main-board HS stocks")
    args = parser.parse_args()

    prefixes = tuple(p.strip() for p in args.prefixes.split(",") if p.strip())
    board_aware = prefixes != MAIN_BOARD_PREFIXES
    out_dir = Path(args.out)
    basic = fetch_stock_basic(out_dir / "stock_basic.csv", prefixes=prefixes)
    basic["ipo_date"] = pd.to_datetime(basic["ipo_date"], errors="coerce")
    basic["out_date"] = pd.to_datetime(basic["out_date"], errors="coerce")
    start_ts = pd.Timestamp(args.start)
    end_ts = pd.Timestamp(args.end)
    universe = basic[
        (basic["ipo_date"].isna() | (basic["ipo_date"] <= end_ts))
        & (basic["out_date"].isna() | (basic["out_date"] >= start_ts))
    ].copy()
    codes = universe["code"].tolist()
    if args.limit and args.limit < len(codes):
        codes = random.Random(args.seed).sample(codes, args.limit)
    print(f"fetching {len(codes)} stocks (universe in window={len(universe)}, total={len(basic)}) ...", flush=True)
    t0 = time.time()
    panel = build_stock_panel(
        codes,
        basic,
        start=args.start,
        end=args.end,
        with_flags=not args.no_flags,
        max_workers=args.workers,
        cache_dir=args.out,
        board_aware=board_aware,
    )
    panel_path = out_dir / "panel.parquet"
    basic_path = out_dir / "stock_basic.csv"
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "spec": "SPEC-v1.4.md",
        "source": "sina_http_raw_qfq_shares + baostock_isST",
        "prefixes": list(prefixes),
        "board_aware": board_aware,
        "codes_requested": len(codes),
        "codes_with_data": int(panel["code"].nunique()) if len(panel) else 0,
        "codes_failed_fetch": sorted(panel.attrs.get("failed_codes", [])) if len(panel) else [],
        "rows": int(len(panel)),
        "start": args.start,
        "end": args.end,
        "with_flags": not args.no_flags,
        "shares_source_counts": panel.attrs.get("shares_source_counts") if len(panel) else None,
        "flags_ok_row_ratio": float(panel["flags_ok"].mean()) if len(panel) and "flags_ok" in panel.columns else None,
        "panel_sha256": _sha256_file(panel_path) if panel_path.exists() else None,
        "stock_basic_sha256": _sha256_file(basic_path) if basic_path.exists() else None,
        "seconds": round(time.time() - t0, 1),
        "notes": [
            "amount = volume * (high+low+close)/3 (ADV20 ranking only)",
            "preclose/pct_chg derived from raw close; ex-div days excluded from limit flags",
            "baostock flags fetch date,isST only; per-code cache in _cache/",
            "delisted codes missing Sina outstanding shares use baostock turn fallback: float_shares = volume/(turn/100), ffilled/bfilled within code",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
