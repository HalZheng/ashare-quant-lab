"""Build & audit daily PIT CSI300/CSI500 constituents (2010-01-04..2026-12-25) from official adjustments.

Consolidates events from:
  A) cached csindex HTML DOM tables + their OSS xls attachments (2009-12..2017-02 + extras)
  B) cached cnfin ContentText + local official PDFs via pymupdf (2005..2026)

Runs backward induction from current official constituents (000300cons.xls / 000905cons.xls, 2026-12-29)
with strict per-boundary conservation checks. Never writes final daily parquet unless full chain passes
to 2010-01-04 without any conservation failure; always writes audit report JSON with exact failing details.

Reproduce: .venv/Scripts/python.exe -u -m aql.data.build_csi_daily_cons
"""

from __future__ import annotations

import html as html_mod
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .csi_ann_parse import (
    attachment_xls_urls,
    extract_effective_info,
    load_oss_xls_bytes,
    parse_inline_tables,
    parse_xls_bytes_for_indices,
)
from .csi_backward_cons import (
    _norm_txt,
    extract_expected_counts_from_text,
    first_tday_on_or_after,
    first_tday_strictly_after,
    load_stock_maps,
    parse_content_text,
    parse_pdf_bytes_tables,
)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
OUT_DIR = DATA / "em_ref_v1" / "csi_cons_final"
CSINDEX_HTML_DIR = DATA / "em_ref_v1" / "csi_ann" / "details"
CNFIN_DETAILS_DIR = DATA / "em_ref_v1" / "cnfin" / "details"
CNFIN_PDF_MAP = DATA / "em_ref_v1" / "cnfin" / "pdf_download_map.json"
CNFIN_PDF_DIR = DATA / "em_ref_v1" / "cnfin" / "pdfs"
BAOSTOCK_CHUNKS = DATA / "em_ref_v1" / "csi800_cons" / "chunks_init"


def _empty_list_dict() -> dict[str, list[str]]:
    return {"add": [], "remove": [], "add_names": [], "remove_names": []}


def _merge_list_dicts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, list[str]] = {}
    for k in ("add", "remove", "add_names", "remove_names"):
        out[k] = sorted(set(list(a.get(k, [])) + list(b.get(k, []))))
    return out


def _clean_merged(m: dict[str, list[str]]) -> dict[str, list[str]]:
    return {k: sorted(set(v)) for k, v in m.items()}


def resolve_names_to_codes(names: list[str], name_to_codes: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    codes: list[str] = []
    unresolved: list[str] = []
    for nm in names:
        key = _norm_txt(nm)
        cands = name_to_codes.get(key, [])
        if len(cands) == 1:
            codes.append(cands[0])
        else:
            unresolved.append(f"{nm}(matches={cands})")
    return sorted(set(codes)), unresolved


def extract_info_plain_text(ct: str, publish_date: str, title: str) -> dict[str, Any]:
    safe_html = "<p>" + html_mod.escape(ct or "").replace("\n", "</p><p>") + "</p>"
    return extract_effective_info(safe_html, publish_date, title)


def resolve_effective_tday(
    ei: dict[str, Any],
    pub_date: pd.Timestamp,
    merged_lists: dict[str, list[str]],
    cal: np.ndarray,
    out_map: dict[str, pd.Timestamp],
    ipo_map: dict[str, pd.Timestamp],
    txt_clean: str,
) -> tuple[str | None, str, list[str]]:
    """Return (eff_tday_iso or None, eff_kind, special_flags)."""
    flags: list[str] = []
    t_clean = _norm_txt(txt_clean)
    rems = merged_lists.get("remove", [])
    adds = merged_lists.get("add", [])

    # Handle conditional early delist clause + joint implementation date:
    # e.g. 2009-12-22: main date 2010-01-04, removals 600001/600357 actually delisted 2009-12-29 -> early delist!
    m_joint = re.search(r"于(\d{4})年(\d{1,2})月(\d{1,2})日[^。；]{0,10}一并实施", t_clean)
    if m_joint and "退市" in t_clean:
        jdate = pd.Timestamp(year=int(m_joint.group(1)), month=int(m_joint.group(2)), day=int(m_joint.group(3)))
        out_dates = [out_map[r] for r in rems if r in out_map]
        if out_dates and max(out_dates) < jdate:
            # Early delisted before joint date -> removals take effect at delisting; adds also or main date? flag special
            od = max(out_dates)
            eff_out = first_tday_on_or_after(od, cal).strftime("%Y-%m-%d")
            eff_main = first_tday_on_or_after(jdate, cal).strftime("%Y-%m-%d")
            if eff_out != eff_main:
                flags.append(f"EARLY_DELIST_SPLIT: out_eff={eff_out} joint_eff={eff_main}")
            # default attempt: main joint date for whole bundle if adds/removes pair, flag for audit
            return eff_main, "EARLY_DELIST_REVIEW", flags

    mode = ei.get("mode")
    if mode == "AFTER_CLOSE_NEXT_TDAY":
        st = pd.Timestamp(ei["stated_date"])
        return first_tday_strictly_after(st, cal).strftime("%Y-%m-%d"), mode, flags
    if mode == "ON_DATE":
        st = pd.Timestamp(ei["stated_date"])
        return first_tday_on_or_after(st, cal).strftime("%Y-%m-%d"), mode, flags
    if mode == "FIRST_TDAY_OF_MONTH":
        y, m = int(ei["year"]), int(ei["month"])
        c = pd.DatetimeIndex(cal)
        mask = (c.year == y) & (c.month == m)
        if mask.any():
            return pd.Timestamp(c[mask][0]).strftime("%Y-%m-%d"), mode, flags
        # Outside panel calendar (e.g. 2009 regular rebalance) -> approximate first weekday so later window filter drops it cleanly
        approx = (pd.Timestamp(year=y, month=m, day=1) + pd.offsets.BDay(0)).strftime("%Y-%m-%d")
        return approx, mode + "_OUTSIDE_CAL", flags
    if mode == "DELIST_DATE":
        out_dates = [out_map[r] for r in rems if r in out_map]
        if out_dates and min(out_dates) != max(out_dates):
            flags.append(f"MULTI_OUT_DATES: {[d.strftime('%Y-%m-%d') for d in out_dates]}")
        if out_dates:
            # use min out_date when flagged multi? flag and use max for conservative review; single-code cases common
            return first_tday_on_or_after(min(out_dates), cal).strftime("%Y-%m-%d"), mode, flags
        return None, "DELIST_NO_OUTDATE", flags

    # IPO date based ("自XX公司上市之日起")
    m_ipo = re.search(r"自([^，。；]{2,15}?)(?:上市之日|上市日起)", t_clean)
    if m_ipo or "上市之日起" in t_clean or "上市日起" in t_clean:
        # find add codes that have ipo_date after publishDate
        cand_ipos = [ipo_map[a] for a in adds if a in ipo_map and ipo_map[a] >= pub_date - pd.Timedelta(days=3)]
        if cand_ipos:
            ip = min(cand_ipos)
            return first_tday_on_or_after(ip, cal).strftime("%Y-%m-%d"), "IPO_DATE", flags
        return None, "IPO_NO_DATE", flags

    return None, f"UNKNOWN_MODE_{mode}", flags


def collect_candidate_events(cal: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _, name_to_codes, ipo_map, out_map = load_stock_maps()

    raw_items: list[dict[str, Any]] = []

    # --- Source A: csindex HTML details + their xls attachments ---
    csindex_items = [json.loads(fp.read_text(encoding="utf-8"))["data"] for fp in sorted(CSINDEX_HTML_DIR.glob("*.json"), key=lambda p: int(p.stem))]
    csindex_main_by_pub: dict[str, dict[str, Any]] = {}
    for j in csindex_items:
        pub = j["publishDate"]
        if pub < "2009-11-01":
            continue
        if "指数调样" not in str(j.get("theme", "")) and "调整" not in (j.get("title") or ""):
            continue
        html_t = j.get("content") or ""
        ei_t = extract_info_plain_text(html_t, pub, j.get("title") or "")
        if ei_t.get("mode") not in ("UNKNOWN",) and ei_t.get("stated_date") or ei_t.get("mode") in ("FIRST_TDAY_OF_MONTH", "DELIST_DATE"):
            # Prefer non-news detailed announcements (those with tables or long text)
            if pub not in csindex_main_by_pub or len(html_t) > len(csindex_main_by_pub[pub]["html"]):
                csindex_main_by_pub[pub] = {"ei": ei_t, "exp": extract_expected_counts_from_text(html_t), "txt": re.sub(r"\s+", "", __import__("bs4").BeautifulSoup(html_t, "lxml").get_text("", strip=True)), "html": html_t}

    for fp in sorted(CSINDEX_HTML_DIR.glob("*.json"), key=lambda p: int(p.stem)):
        j = json.loads(fp.read_text(encoding="utf-8"))["data"]
        pub = j["publishDate"]
        if pub < "2009-11-01":
            continue
        title = j.get("title") or ""
        html_txt = j.get("content") or ""
        inl, _ = parse_inline_tables(html_txt, title)
        xls_acc: dict[str, dict[str, list[str]]] = {}
        for u in attachment_xls_urls(j):
            b = load_oss_xls_bytes(u)
            if b:
                m, _ = parse_xls_bytes_for_indices(b)
                for k, v in m.items():
                    if k in xls_acc:
                        xls_acc[k] = _clean_merged(_merge_list_dicts(xls_acc[k], v))
                    else:
                        xls_acc[k] = _clean_merged(_merge_list_dicts(_empty_list_dict(), v))
        # Merge inline & xls only if no conflict; collect both separately to avoid double counting same event
        sources_for_idx: dict[str, list[tuple[str, dict[str, list[str]]]]] = defaultdict(list)
        for k, v in inl.items():
            if v["add"] or v["remove"]:
                sources_for_idx[k].append(("inline", _clean_merged(_merge_list_dicts(_empty_list_dict(), v))))
        for k, v in xls_acc.items():
            if v["add"] or v["remove"]:
                sources_for_idx[k].append(("xls", v))

        ei = extract_info_plain_text(html_txt, pub, title)
        exp_counts = extract_expected_counts_from_text(html_txt)
        txt_clean = re.sub(r"\s+", "", __import__("bs4").BeautifulSoup(html_txt, "lxml").get_text("", strip=True))

        # Inherit ei/exp_counts from same-day main announcement when this item lacks effective date (e.g. attachment-only page)
        if (ei.get("mode") == "UNKNOWN" or ei.get("mode") is None) and pub in csindex_main_by_pub:
            ei = csindex_main_by_pub[pub]["ei"]
            exp_counts = {**csindex_main_by_pub[pub]["exp"], **exp_counts}
            txt_clean = csindex_main_by_pub[pub]["txt"]

        for idx_key, slist in sources_for_idx.items():
            uniq_sets = []
            for tag, lst in slist:
                tup = (tuple(lst["add"]), tuple(lst["remove"]))
                if tup not in [x[1] for x in uniq_sets]:
                    uniq_sets.append((tag, tup, lst))
            exp_n = exp_counts.get(idx_key)
            exact_exp = [u[2] for u in uniq_sets if exp_n is not None and len(u[2]["add"]) == exp_n and len(u[2]["remove"]) == exp_n]
            if exact_exp:
                chosen = exact_exp[0]
            else:
                # Prefer inline DOM table over xls when ambiguous, never union unrelated reps
                inl_reps = [u[2] for u in uniq_sets if u[0] == "inline"]
                chosen = inl_reps[0] if inl_reps else uniq_sets[0][2]
            raw_items.append(
                {
                    "_src": f"A:csindex_html:{fp.stem}",
                    "pub_date": pub,
                    "title": title,
                    "idx_key": idx_key,
                    "lists_raw": chosen,
                    "ei": ei,
                    "exp_count": exp_counts.get(idx_key),
                    "txt_clean": txt_clean,
                }
            )

    # --- Source B: cnfin ContentText + local official PDF ---
    pdf_map = json.loads(CNFIN_PDF_MAP.read_text(encoding="utf-8"))["url_to_pdf"] if CNFIN_PDF_MAP.exists() else {}
    import hashlib

    cnfin_items_all = [json.loads(fp.read_text(encoding="utf-8"))["data"]["data"][0] for fp in sorted(CNFIN_DETAILS_DIR.glob("*.json"))]
    cnfin_main_by_pub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in cnfin_items_all:
        pub = it["InfoPublDate"][:10]
        if pub < "2009-11-01":
            continue
        title = it.get("InfoTitle") or ""
        ct = it.get("ContentText") or ""
        ei_t = extract_info_plain_text(ct, pub, title)
        exp_t = extract_expected_counts_from_text(ct)
        has_date = ei_t.get("mode") in ("AFTER_CLOSE_NEXT_TDAY", "ON_DATE", "FIRST_TDAY_OF_MONTH") or (ei_t.get("mode") == "DELIST_DATE" and "与" not in ct[:150])
        if has_date and not title.startswith("附件"):
            cnfin_main_by_pub[pub].append({"ei": ei_t, "exp": exp_t, "txt": re.sub(r"\s+", "", ct), "title": title, "ct": ct})

    for fp in sorted(CNFIN_DETAILS_DIR.glob("*.json")):
        it = json.loads(fp.read_text(encoding="utf-8"))["data"]["data"][0]
        pub = it["InfoPublDate"][:10]
        if pub < "2009-11-01":
            continue
        title = it.get("InfoTitle") or ""
        ct = it.get("ContentText") or ""
        from .csi_backward_cons import parse_ct_exclusive

        ct_nfkc = __import__("unicodedata").normalize("NFKC", ct)
        cm, cmeta, ct_fmt = parse_ct_exclusive(ct, title)
        # PDF tables if downloaded locally
        pm = {}
        u = it.get("AnnouncementLink") or ""
        if u in pdf_map:
            pf = CNFIN_PDF_DIR / pdf_map[u]
            if pf.exists():
                pm = parse_pdf_bytes_tables(pf.read_bytes())

        ei = extract_info_plain_text(ct, pub, title)
        exp_counts = extract_expected_counts_from_text(ct)
        txt_clean = re.sub(r"\s+", "", ct)
        # Inherit effective date from sibling main announcement on same publishDate (or next/previous day within 5 days for PDF attachment links)
        if ei.get("mode") in ("UNKNOWN", None) and pub in cnfin_main_by_pub:
            # choose main candidate whose exp_counts match this item's parsed list sizes when available
            cands = cnfin_main_by_pub[pub]
            best_main = cands[0]
            for mc in cands:
                for kx in ("hs300", "zz500"):
                    mx = cm.get(kx) or pm.get(kx)
                    if mx and mc["exp"].get(kx) is not None and len(mx["add"]) == mc["exp"][kx] and len(mx["remove"]) == mc["exp"][kx]:
                        best_main = mc
            ei = best_main["ei"]
            exp_counts = {**best_main["exp"], **{k: v for k, v in exp_counts.items() if v is not None}}
            txt_clean = best_main["txt"]

        for idx_key in ("hs300", "zz500"):
            v_ct = cm.get(idx_key)
            v_pdf = pm.get(idx_key)
            chosen = None
            src_tag = ""
            if v_ct and v_pdf:
                # prefer PDF codes (exact columns) and carry name placeholders from ContentText if PDF has no names
                merged = dict(v_pdf)
                if not merged.get("add_names") and v_ct.get("add_names"):
                    merged["add_names"] = v_ct.get("add_names", [])
                if not merged.get("remove_names") and v_ct.get("remove_names"):
                    merged["remove_names"] = v_ct.get("remove_names", [])
                if set(v_ct["add"]) != set(v_pdf["add"]) or set(v_ct["remove"]) != set(v_pdf["remove"]):
                    # Check if PDF lacks name-only adds -> then PDF add count smaller, consistent; else note discrepancy
                    pass
                chosen = merged
                src_tag = "pdf+ct"
            elif v_pdf:
                chosen = v_pdf
                src_tag = "pdf"
            elif v_ct:
                chosen = v_ct
                src_tag = "ct"

            if chosen and (chosen["add"] or chosen["remove"] or chosen.get("add_names") or chosen.get("remove_names")):
                raw_items.append(
                    {
                        "_src": f"B:cnfin:{fp.stem}:{src_tag}",
                        "pub_date": pub,
                        "title": title,
                        "idx_key": idx_key,
                        "lists_raw": _clean_merged(chosen),
                        "ei": ei,
                        "exp_count": exp_counts.get(idx_key),
                        "txt_clean": txt_clean,
                        "ct_parse_meta": {**cmeta, "fmt": ct_fmt},
                    }
                )

    # --- Resolve names, effective dates, dedup/compose per (idx_key, eff_tday) ---
    resolved: list[dict[str, Any]] = []
    unresolved_records: list[dict[str, Any]] = []

    for it in raw_items:
        lr = it["lists_raw"]
        extra_a, un_a = resolve_names_to_codes(lr.get("add_names", []), name_to_codes)
        extra_r, un_r = resolve_names_to_codes(lr.get("remove_names", []), name_to_codes)
        adds = sorted(set(lr["add"] + extra_a))
        rems = sorted(set(lr["remove"] + extra_r))
        unresolved = un_a + un_r
        if unresolved:
            unresolved_records.append({"src": it["_src"], "pub": it["pub_date"], "idx": it["idx_key"], "unresolved": unresolved})

        eff_tday, eff_kind, flags = resolve_effective_tday(
            it["ei"],
            pd.Timestamp(it["pub_date"]),
            {"add": adds, "remove": rems},
            cal,
            out_map,
            ipo_map,
            it["txt_clean"],
        )
        rec = {
            "src": it["_src"],
            "pub_date": it["pub_date"],
            "title": it["title"],
            "idx_key": it["idx_key"],
            "add": adds,
            "remove": rems,
            "exp_count": it["exp_count"],
            "eff_tday": eff_tday,
            "eff_kind": eff_kind,
            "flags": flags,
            "unresolved_names": unresolved,
            "ct_meta_warn": it.get("ct_parse_meta"),
        }
        resolved.append(rec)

    # Filter to relevant window & non-empty
    eff_min = pd.Timestamp(cal[0]).strftime("%Y-%m-%d")
    relevant = [
        r for r in resolved
        if r["eff_tday"] is not None and r["eff_tday"] >= eff_min and (r["add"] or r["remove"])
    ]

    # Consolidate by (idx_key, eff_tday)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in relevant:
        grouped[(r["idx_key"], r["eff_tday"])].append(r)

    final_events: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    for (idx_key, eff_tday), grp in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
        # Deduplicate identical (add, remove) sets first
        by_pair: dict[tuple[tuple[str, ...], tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
        for g in grp:
            by_pair[(tuple(g["add"]), tuple(g["remove"]))].append(g)
        distinct_pairs = list(by_pair.items())

        if len(distinct_pairs) == 1:
            (a_t, r_t), refs = distinct_pairs[0]
            exp_n = next((g["exp_count"] for g in grp if g["exp_count"] is not None), None)
            final_events.append(
                {
                    "idx_key": idx_key, "eff_tday": eff_tday,
                    "add": sorted(set(a_t)), "remove": sorted(set(r_t)),
                    "exp_count": exp_n,
                    "sources": sorted({g["src"] for g in refs}),
                    "pub_dates": sorted({g["pub_date"] for g in grp}),
                    "flags": sorted({f for g in grp for f in g["flags"]}),
                    "ct_meta_warn": [g["ct_meta_warn"] for g in grp if g.get("ct_meta_warn")],
                }
            )
            continue

        # Multiple distinct pairs on same (idx_key, eff_tday):
        # Case A: pairs are disjoint on both add and remove (complementary sub-adjustments like regular + supplementary)
        all_a = [set(p[0][0]) for p in distinct_pairs]
        all_r = [set(p[0][1]) for p in distinct_pairs]
        disjoint_all = all(all_a[i].isdisjoint(all_a[j]) and all_r[i].isdisjoint(all_r[j]) for i in range(len(all_a)) for j in range(i + 1, len(all_a)))
        # Case B: subset chain where one is a partial parse and the largest matches expected count
        max_a = max(all_a, key=len)
        max_r = max(all_r, key=len)
        superset_pair = [(set(a), set(r)) for a, r in distinct_pairs if set(a) <= max_a and set(r) <= max_r and set(a) | set(r) and len(a) == len(max_a) and len(r) == len(max_r)]
        exp_ns = [g["exp_count"] for g in grp if g["exp_count"] is not None]

        exp_uniq = sorted(set(e["exp_count"] for e in grp if e.get("exp_count") is not None))
        exp_match_pairs = []
        if len(exp_uniq) == 1:
            exp_n0 = exp_uniq[0]
            exp_match_pairs = [(set(a), set(r)) for a, r in by_pair.keys() if len(a) == exp_n0 and len(r) == exp_n0]

        if len(exp_match_pairs) == 1:
            ma, mr = exp_match_pairs[0]
            final_events.append(
                {
                    "idx_key": idx_key, "eff_tday": eff_tday,
                    "add": sorted(ma), "remove": sorted(mr),
                    "exp_count": exp_uniq[0],
                    "selected_official_exp_count_match": True,
                    "n_candidate_variants": len(distinct_pairs),
                    "sources": sorted({g["src"] for g in grp}),
                    "pub_dates": sorted({g["pub_date"] for g in grp}),
                    "flags": ["SELECTED_OFFICIAL_EXP_COUNT_MATCH"],
                }
            )
        elif disjoint_all and all(all_r[i] or all_a[i] for i in range(len(all_a))):
            # Verify no pair is duplicate already handled; compose union
            ua = sorted(set().union(*all_a))
            ur = sorted(set().union(*all_r))
            final_events.append(
                {
                    "idx_key": idx_key, "eff_tday": eff_tday,
                    "add": ua, "remove": ur,
                    "exp_count": exp_ns[0] if exp_ns else None,
                    "composed_disjoint_parts": len(distinct_pairs),
                    "sources": sorted({g["src"] for g in grp}),
                    "pub_dates": sorted({g["pub_date"] for g in grp}),
                    "flags": ["COMPOSED_DISJOINT_PARTS"],
                }
            )
        elif len(superset_pair) >= 1 and (not exp_ns or len(max_a) == exp_ns[0] or all(exp_n is None for exp_n in exp_ns)):
            # check every other pair is subset of max
            if all(a <= max_a and r <= max_r for a, r in distinct_pairs):
                exp_n = next((n for n in exp_ns if n == len(max_a)), exp_ns[0] if exp_ns else None)
                final_events.append(
                    {
                        "idx_key": idx_key, "eff_tday": eff_tday,
                        "add": sorted(max_a), "remove": sorted(max_r),
                        "exp_count": exp_n,
                        "selected_superset_of_partials": len(distinct_pairs),
                        "sources": sorted({g["src"] for g in grp}),
                        "pub_dates": sorted({g["pub_date"] for g in grp}),
                        "flags": ["SELECTED_SUPERSET_OF_PARTIALS"],
                    }
                )
            else:
                conflicts.append({"idx_key": idx_key, "eff_tday": eff_tday, "grp": grp})
        else:
            conflicts.append({"idx_key": idx_key, "eff_tday": eff_tday, "grp": grp})

    # Sort by eff_tday ascending per index
    final_events.sort(key=lambda e: (e["eff_tday"], e["idx_key"]))

    diag = {
        "n_raw_candidate_items": len(raw_items),
        "n_resolved_records": len(resolved),
        "n_relevant_in_window": len(relevant),
        "n_consolidated_events": len(final_events),
        "n_same_day_conflicts_unresolved": len(conflicts),
        "unresolved_name_records": unresolved_records,
        "events_missing_eff_date_count": sum(1 for r in resolved if r["eff_tday"] is None and (r["add"] or r["remove"])),
    }
    return final_events, {"diag": diag, "conflicts": conflicts, "resolved_no_eff": [r for r in resolved if r["eff_tday"] is None and (r["add"] or r["remove"])]}


def run_backward_chain(
    final_events: list[dict[str, Any]],
    s300_anchor: set[str],
    s500_anchor: set[str],
    anchor_date: str,
    start_date: str,
) -> dict[str, Any]:
    """Backward unwind per index independently; also track cross-index disjointness at all boundaries."""
    results: dict[str, Any] = {}
    timelines: dict[str, list[tuple[str, set[str]]]] = {}

    for idx_key, s_anchor, target_size in (("hs300", set(s300_anchor), 300), ("zz500", set(s500_anchor), 500)):
        evs = [e for e in final_events if e["idx_key"] == idx_key and e["eff_tday"] > start_date and e["eff_tday"] <= anchor_date]
        # Events with eff_tday > anchor_date cannot exist in anchor (should be 0; handle by unwinding first if any)
        evs_after_anchor = [e for e in final_events if e["idx_key"] == idx_key and e["eff_tday"] > anchor_date]

        # Build chronological list of effective boundaries for backward traversal:
        # For day t, composition reflects all events with eff_tday <= t.
        # So between distinct eff dates e_{k} and e_{k+1}, composition is S_after_all_events_with_eff<=e_k.
        # Sort unique eff dates descending <= anchor_date; unwind events at eff date d to get composition valid for days < d.
        by_eff: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in evs + evs_after_anchor:
            by_eff[e["eff_tday"]].append(e)

        cur = set(s_anchor)
        # First unwind any events with eff_tday > anchor_date (should not happen for latest anchor but handle)
        failures: list[dict[str, Any]] = []
        steps_log: list[dict[str, Any]] = []

        all_eff_dates = sorted(by_eff.keys(), reverse=True)
        # segments of trading dates: anchor_date..first_eff-1 etc. handled by caller; record (boundary_date, S_before)
        seg_sets: list[tuple[str, set[str]]] = []

        for d in all_eff_dates:
            if d <= anchor_date:
                seg_sets.append((d, set(cur)))  # set valid from d onward until next seg

        # Unwind in descending eff date order; for eff > anchor_date use separate handling (none expected)
        for d in all_eff_dates:
            if d <= anchor_date:
                # cur currently equals S_after at day d (valid for t >= d)
                # verify anchor match check not needed here
                pass

        # Cleaner pass: process distinct eff dates descending; maintain `cur` = composition valid for t >= current boundary
        # Initialize cur = s_anchor (valid at anchor_date)
        # For d > anchor_date: unwind to get composition valid for anchor_date (rare)
        for d in sorted([x for x in all_eff_dates if x > anchor_date], reverse=True):
            grp = by_eff[d]
            add_u = set().union(*(set(e["add"]) for e in grp)) if grp else set()
            rem_u = set().union(*(set(e["remove"]) for e in grp)) if grp else set()
            if not (add_u <= cur):
                failures.append({"eff_tday": d, "reason": "add_not_in_after_beyond_anchor", "missing_add": sorted(add_u - cur)})
            cur = (cur - add_u) | rem_u

        anchor_cur = set(cur)
        # Walk boundaries d <= anchor_date in descending order; after unwinding d, `cur` is valid for t in [next_higher_boundary? no: < d]
        timeline_checkpoints: list[tuple[str, set[str]]] = []  # (eff_boundary_d, set_valid_for_t_lt_d)
        for d in sorted([x for x in all_eff_dates if start_date < x <= anchor_date], reverse=True):
            grp = by_eff[d]
            add_u = set().union(*(set(e["add"]) for e in grp))
            rem_u = set().union(*(set(e["remove"]) for e in grp))
            missing_add = sorted(add_u - cur)
            bad_overlap = sorted(add_u & (cur - add_u))  # should be empty by def
            rem_not_rem = sorted(rem_u - (cur - add_u))  # rem_u can overlap add_u? they shouldn't
            n_before = len((cur - add_u) | rem_u)
            ok = (not missing_add) and (n_before == target_size) and (len(rem_u) == len(add_u) or n_before == target_size)

            if not ok:
                failures.append(
                    {
                        "eff_tday": d,
                        "reason": "conservation_fail",
                        "missing_add_codes": missing_add,
                        "n_add": len(add_u), "n_remove": len(rem_u),
                        "size_after_cur": len(cur), "size_before_unwound": n_before,
                        "events_at_boundary": [
                            {"src": e.get("sources"), "pub_dates": e.get("pub_dates"), "n_add": len(e["add"]), "n_remove": len(e["remove"]), "add": e["add"], "remove": e["remove"], "flags": e.get("flags"), "exp_count": e.get("exp_count")}
                            for e in grp
                        ],
                    }
                )
                # STOP unwinding this index further back so we NEVER propagate corrupted basket
                break

            cur = (cur - add_u) | rem_u
            timeline_checkpoints.append((d, set(cur)))
            steps_log.append({"eff_tday": d, "size_after_unwind": len(cur), "n_changed": len(add_u)})

        # Also check composition valid for start_date (i.e. after unwinding all eff > start_date)
        reached_start = not failures
        results[idx_key] = {
            "target_size": target_size,
            "anchor_date": anchor_date,
            "start_date": start_date,
            "reached_start_cleanly": reached_start,
            "size_at_reached_boundary": len(cur),
            "size_valid_for_days_before_last_unwound_boundary": len(cur) if reached_start else None,
            "anchor_matches_given_s_anchor": anchor_cur == set(s_anchor),
            "n_boundaries_unwound": len(steps_log),
            "earliest_unwound_boundary": timeline_checkpoints[-1][0] if timeline_checkpoints else None,
            "failures": failures,
            "unwound_set_at_start_valid_for_days_lt_min_boundary": {c: True for c in sorted(cur)} if reached_start else None,
        }
        timelines[idx_key] = timeline_checkpoints + [("ANCHOR", anchor_cur)] + [("START_BOUNDARY", set(cur) if reached_start else set())]

    return results


def composition_on_date(t_iso: str, idx_key: str, s_anchor: set[str], anchor_date: str, final_events: list[dict[str, Any]]) -> set[str]:
    """Pure independent function: for a given date t_iso, apply unwind of all events with eff_tday > t_iso to anchor."""
    cur = set(s_anchor)
    evs = [e for e in final_events if e["idx_key"] == idx_key and t_iso < e["eff_tday"] <= anchor_date]
    by_eff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in evs:
        by_eff[e["eff_tday"]].append(e)
    for d in sorted(by_eff.keys(), reverse=True):
        grp = by_eff[d]
        au = set().union(*(set(e["add"]) for e in grp))
        ru = set().union(*(set(e["remove"]) for e in grp))
        cur = (cur - au) | ru
    return cur


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = np.sort(pd.read_parquet(DATA / "stocks" / "panel.parquet", columns=["date"])["date"].astype("datetime64[ns]").unique())
    start_date = pd.Timestamp(cal[0]).strftime("%Y-%m-%d")

    # Current official anchor constituents from CSI OSS (cached local parquet to avoid refetch if present)
    anchor_cache = OUT_DIR / "current_official_anchor.parquet"
    if anchor_cache.exists():
        adf = pd.read_parquet(anchor_cache)
    else:
        import warnings

        warnings.filterwarnings("ignore")
        import akshare as ak

        frames = []
        for code, idx_key in (("000300", "hs300"), ("000905", "zz500")):
            d = ak.index_stock_cons_csindex(symbol=code)
            sub = pd.DataFrame({"idx_key": idx_key, "code": d["成分券代码"].astype(str).str.zfill(6), "cons_date": d["日期"].astype(str)})
            frames.append(sub)
        adf = pd.concat(frames, ignore_index=True)
        adf.to_parquet(anchor_cache, index=False)

    anchor_date = str(adf["cons_date"].max())
    s300 = set(adf[adf["idx_key"] == "hs300"]["code"].tolist())
    s500 = set(adf[adf["idx_key"] == "zz500"]["code"].tolist())
    print(f"Anchor date={anchor_date}, |S300|={len(s300)}, |S500|={len(s500)}, overlap={len(s300 & s500)}", flush=True)
    assert len(s300) == 300 and len(s500) == 500 and not (s300 & s500)

    events, extra = collect_candidate_events(cal)
    print(json.dumps(extra["diag"], ensure_ascii=False, indent=2)[:3000], flush=True)

    (OUT_DIR / "consolidated_events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "collect_diagnostics.json").write_text(
        json.dumps(
            {
                "diag": extra["diag"],
                "conflicts_count": len(extra["conflicts"]),
                "conflicts": extra["conflicts"][:30],
                "resolved_no_eff_count": len(extra["resolved_no_eff"]),
                "resolved_no_eff": extra["resolved_no_eff"][:50],
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    bw = run_backward_chain(events, s300, s500, anchor_date, start_date)
    # Save summary without giant sets
    bw_summary = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("unwound_set_")} for k, v in bw.items()}
    print("=== BACKWARD CHAIN SUMMARY ===", flush=True)
    print(json.dumps(bw_summary, ensure_ascii=False, indent=2), flush=True)

    # Validate against cached baostock independent snapshots on exact query dates where chain passes
    baos_val = {"hs300": {"n_dates_checked": 0, "n_exact_match": 0, "mismatches": []}, "zz500": {"n_dates_checked": 0, "n_exact_match": 0, "mismatches": []}}
    if BAOSTOCK_CHUNKS.exists():
        bframes = [pd.read_parquet(p) for p in sorted(BAOSTOCK_CHUNKS.glob("*.parquet"))]
        bdf = pd.concat(bframes, ignore_index=True).drop_duplicates(["kind", "query_date", "code"])
        for kind, idx_key in (("hs300", "hs300"), ("zz500", "zz500")):
            for qd, g in bdf[bdf["kind"] == kind].groupby("query_date"):
                truth = set(g["code"].tolist())
                got = composition_on_date(qd, idx_key, s300, anchor_date, events)
                baos_val[idx_key]["n_dates_checked"] += 1
                inter = len(truth & got)
                if got == truth:
                    baos_val[idx_key]["n_exact_match"] += 1
                else:
                    if len(baos_val[idx_key]["mismatches"]) < 30:
                        baos_val[idx_key]["mismatches"].append({"date": qd, "n_truth": len(truth), "n_got": len(got), "overlap": inter, "only_in_truth": sorted(truth - got)[:15], "only_in_got": sorted(got - truth)[:15]})

    print("=== BAOSTOCK INDEPENDENT SNAPSHOT CHECK (2010-2011) ===", flush=True)
    for k, v in baos_val.items():
        print(k, "checked=", v["n_dates_checked"], "exact_match=", v["n_exact_match"], "mismatch_sample_n=", len(v["mismatches"]), flush=True)
        for mm in v["mismatches"][:8]:
            print("  mismatch:", mm, flush=True)

    (OUT_DIR / "backward_and_baostock_audit.json").write_text(
        json.dumps({"backward": bw_summary, "baostock_snapshot_validation": baos_val, "events_count": len(events)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
