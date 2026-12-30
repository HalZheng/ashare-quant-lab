"""Clean PIT CSI300/CSI500 daily constituent reconstruction engine (bijection-verified backward induction).

Reads only local cached official adjustment announcements (csindex HTML + cnfin ContentText/PDF).
Outputs daily membership parquet ONLY if all conservation boundaries and cross-index disjointness checks pass.

Reproduce: .venv/Scripts/python.exe -u -m aql.data.csi_cons_engine
"""

from __future__ import annotations

import hashlib
import html as html_mod
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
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
    first_tday_on_or_after,
    first_tday_strictly_after,
    load_stock_maps,
    parse_ct_exclusive,
    parse_pdf_bytes_tables,
)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
OUT_DIR = DATA / "em_ref_v1" / "csi_cons_final"
CSINDEX_HTML_DIR = DATA / "em_ref_v1" / "csi_ann" / "details"
CNFIN_DETAILS_DIR = DATA / "em_ref_v1" / "cnfin" / "details"
CNFIN_PDF_DIR = DATA / "em_ref_v1" / "cnfin" / "pdfs"
CSINDEX_XLS_CACHE = DATA / "em_ref_v1" / "csi_ann" / "xls_cache"
BAOSTOCK_CHUNKS = DATA / "em_ref_v1" / "csi800_cons" / "chunks_init"


def extract_expected_counts(txt: str) -> dict[str, int]:
    t = _norm_txt(unicodedata.normalize("NFKC", txt or ""))
    out: dict[str, int] = {}
    for m in re.finditer(r"沪深300(?:指数)?(?:更换|调整)(\d+)只", t):
        out["hs300"] = int(m.group(1))
    for m in re.finditer(r"中证500(?:指数)?(?:更换|调整)(\d+)只", t):
        out["zz500"] = int(m.group(1))
    return out


def _ei_from_text(txt: str, pub: str, title: str) -> dict[str, Any]:
    safe = "<p>" + html_mod.escape(txt or "").replace("\n", "</p><p>") + "</p>"
    return extract_effective_info(safe, pub, title)


def resolve_eff_date(
    ei: dict[str, Any],
    pub: pd.Timestamp,
    adds: list[str],
    rems: list[str],
    cal: np.ndarray,
    out_map: dict[str, pd.Timestamp],
    ipo_map: dict[str, pd.Timestamp],
    txt_clean: str,
) -> tuple[str | None, str, list[str]]:
    flags: list[str] = []
    t = _norm_txt(unicodedata.normalize("NFKC", txt_clean))
    mode = ei.get("mode")

    # Conditional early delist with explicit joint implementation date (e.g. 2009-12-22)
    m_joint = re.search(r"于(\d{4})年(\d{1,2})月(\d{1,2})日[^。；]{0,10}一并实施", t)
    if m_joint and "退市" in t:
        jd = pd.Timestamp(year=int(m_joint.group(1)), month=int(m_joint.group(2)), day=int(m_joint.group(3)))
        ods = [out_map[r] for r in rems if r in out_map]
        if ods and max(ods) < jd:
            flags.append(f"EARLY_DELIST_FLAG: joint={jd.strftime('%Y-%m-%d')}, actual_out={[d.strftime('%Y-%m-%d') for d in ods]}")
            # Removals happen at delisting (first tday >= out_date), adds happen at joint date?
            # Mark special and return None eff so routed to special handler below (two-part event)
            return first_tday_on_or_after(jd, cal).strftime("%Y-%m-%d"), "EARLY_DELIST_JOINT", flags

    if mode == "AFTER_CLOSE_NEXT_TDAY":
        return first_tday_strictly_after(pd.Timestamp(ei["stated_date"]), cal).strftime("%Y-%m-%d"), mode, flags
    if mode == "ON_DATE":
        return first_tday_on_or_after(pd.Timestamp(ei["stated_date"]), cal).strftime("%Y-%m-%d"), mode, flags
    if mode == "FIRST_TDAY_OF_MONTH":
        y, m = int(ei["year"]), int(ei["month"])
        c = pd.DatetimeIndex(cal)
        mask = (c.year == y) & (c.month == m)
        if mask.any():
            return pd.Timestamp(c[mask][0]).strftime("%Y-%m-%d"), mode, flags
        approx = (pd.Timestamp(year=y, month=m, day=1) + pd.offsets.BDay(0)).strftime("%Y-%m-%d")
        return approx, mode + "_PRE_CAL", flags
    if mode == "DELIST_DATE":
        ods = [out_map[r] for r in rems if r in out_map]
        if ods:
            if min(ods) != max(ods):
                flags.append("MULTI_OUT_DATES")
            return first_tday_on_or_after(min(ods), cal).strftime("%Y-%m-%d"), mode, flags
        # Fallback: if removals empty (unlabeled), cannot resolve delist date from removals -> caller tries adds/out_map
        return None, "DELIST_NO_OUTDATE", flags

    m_ipo = re.search(r"自([^，。；]{2,15}?)(?:上市之日|上市日起)", t)
    if m_ipo or "上市之日起" in t or "上市日起" in t:
        cand_ipos = [ipo_map[a] for a in adds if a in ipo_map and ipo_map[a] >= pub - pd.Timedelta(days=10)]
        if cand_ipos:
            return first_tday_on_or_after(min(cand_ipos), cal).strftime("%Y-%m-%d"), "IPO_DATE", flags
        if m_ipo:
            nm = _norm_txt(m_ipo.group(1))
            flags.append(f"IPO_NAME_UNMATCHED:{nm}")
        return None, "IPO_NO_DATE", flags

    # Fallback: if date unknown but removals have known delisting out_date near pub_date, use out_date (only when NOT IPO-listing phrasing)
    if mode in ("UNKNOWN", None) and rems and "上市日" not in t:
        ods = [out_map[r] for r in rems if r in out_map]
        if len(ods) == len(rems) and ods:
            od_min, od_max = min(ods), max(ods)
            if pd.Timestamp(pub) - pd.Timedelta(days=30) <= od_min and od_max <= pd.Timestamp(pub) + pd.Timedelta(days=250):
                if od_min != od_max:
                    flags.append("INFERRED_OUTDATE_MULTI")
                return first_tday_on_or_after(od_min, cal).strftime("%Y-%m-%d"), "DELIST_OUTDATE_FALLBACK", flags

    return None, f"UNKNOWN_{mode}", flags


def pit_option_consistent(
    A: set[str],
    R: set[str],
    eff_tday: str,
    ipo_map: dict[str, pd.Timestamp],
    out_map: dict[str, pd.Timestamp],
    max_delist_days: int = 15,
) -> tuple[bool, str]:
    """Exchange listing/delisting calendar guard (PIT by construction, never future relative to eff_tday).

    - A stock cannot be ADDED to an index on eff_tday if it had not IPO'd yet (ipo_date > eff_tday),
      or had already been delisted before eff_tday (out_date < eff_tday).
    - A stock CANNOT appear in a regular rebalance REMOVE list on eff_tday if it was already delisted
      long before eff_tday (out_date < eff_tday - max_delist_days). Delisted names are removed near delisting.
    """
    eff_ts = pd.Timestamp(eff_tday).normalize()
    for a in A:
        ip = ipo_map.get(a)
        if ip is not None and ip > eff_ts:
            return False, f"ADD_BEFORE_IPO:{a}:{ip.strftime('%Y-%m-%d')}"
        od = out_map.get(a)
        if od is not None and od < eff_ts:
            return False, f"ADD_AFTER_DELIST:{a}:{od.strftime('%Y-%m-%d')}"
    for r in R:
        ipr = ipo_map.get(r)
        if ipr is not None and ipr > eff_ts:
            return False, f"REM_BEFORE_IPO:{r}:{ipr.strftime('%Y-%m-%d')}"
        od = out_map.get(r)
        if od is not None and od < eff_ts - pd.Timedelta(days=max_delist_days):
            return False, f"REM_LONG_AFTER_DELIST:{r}:{od.strftime('%Y-%m-%d')}"
    return True, ""


def bijection_ok(cur: set[str], A: set[str], R: set[str], target_size: int) -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {}
    info["cur_size"] = len(cur)
    missing_a = sorted(A - cur)
    rem_in_cur = sorted(R & cur)
    info["n_missing_A"] = len(missing_a)
    info["n_R_in_cur"] = len(rem_in_cur)
    info["missing_A_sample"] = missing_a[:12]
    info["R_in_cur_sample"] = rem_in_cur[:12]
    info["n_A"] = len(A)
    info["n_R"] = len(R)
    ok = (len(cur) == target_size) and (not missing_a) and (not rem_in_cur) and (len(A) == len(R))
    return ok, info


def load_records(cal: np.ndarray) -> list[dict[str, Any]]:
    _, name_to_codes, ipo_map, out_map = load_stock_maps()
    out_map_ts = out_map

    raw_recs: list[dict[str, Any]] = []

    # Build main-announcement lookup by publishDate for both sources (for attachment date/count inheritance)
    main_by_pub: dict[str, list[dict[str, Any]]] = defaultdict(list)

    cs_files = sorted(CSINDEX_HTML_DIR.glob("*.json"), key=lambda p: int(p.stem))
    cs_data = [json.loads(fp.read_text(encoding="utf-8"))["data"] for fp in cs_files]
    for j in cs_data:
        pub = j["publishDate"]
        if pub < "2009-11-01":
            continue
        html_txt = j.get("content") or ""
        from bs4 import BeautifulSoup

        txt = BeautifulSoup(html_txt, "lxml").get_text("", strip=True)
        ei = _ei_from_text(txt, pub, j.get("title") or "")
        exp = extract_expected_counts(txt)
        title_j = j.get("title") or ""
        if ei.get("mode") in ("AFTER_CLOSE_NEXT_TDAY", "ON_DATE", "FIRST_TDAY_OF_MONTH", "DELIST_DATE") and ("调整" in title_j or "名单" in title_j or "定期调整" in title_j):
            main_by_pub[pub].append({"ei": ei, "exp": exp, "txt": re.sub(r"\s+", "", txt), "title": title_j})

    cn_files = sorted(CNFIN_DETAILS_DIR.glob("*.json"))
    cn_items = [json.loads(fp.read_text(encoding="utf-8"))["data"]["data"][0] for fp in cn_files]
    for it in cn_items:
        pub = it["InfoPublDate"][:10]
        if pub < "2009-11-01":
            continue
        title = it.get("InfoTitle") or ""
        ct = unicodedata.normalize("NFKC", it.get("ContentText") or "")
        ei = _ei_from_text(ct, pub, title)
        exp = extract_expected_counts(ct)
        if ("调整" in title and not title.startswith("附件") and "名单" not in title) or (ei.get("mode") in ("AFTER_CLOSE_NEXT_TDAY", "ON_DATE", "FIRST_TDAY_OF_MONTH") and not title.startswith("附件") and ("定期调整" in title or "调整" in title)):
            main_by_pub[pub].append({"ei": ei, "exp": exp, "txt": re.sub(r"\s+", "", ct), "title": title})

    # Source A records: separate inline & xls candidate pairs (never merge unrelated tables)
    for j in cs_data:
        pub = j["publishDate"]
        if pub < "2009-11-01":
            continue
        title = j.get("title") or ""
        html_txt = j.get("content") or ""
        from bs4 import BeautifulSoup

        txt = BeautifulSoup(html_txt, "lxml").get_text("", strip=True)
        txt_clean = re.sub(r"\s+", "", txt)
        inl, _ = parse_inline_tables(html_txt, title)
        xl_acc: dict[str, dict[str, list[str]]] = {}
        for u in attachment_xls_urls(j):
            b = load_oss_xls_bytes(u, allow_download=False)
            if b:
                m, _ = parse_xls_bytes_for_indices(b)
                for k, v in m.items():
                    xl_acc.setdefault(k, {"add": [], "remove": [], "add_names": [], "remove_names": []})
                    xl_acc[k]["add"] = sorted(set(xl_acc[k]["add"] + v["add"]))
                    xl_acc[k]["remove"] = sorted(set(xl_acc[k]["remove"] + v["remove"]))

        ei = _ei_from_text(txt, pub, title)
        exp = extract_expected_counts(txt)
        if (ei.get("mode") in ("UNKNOWN", None)) and pub in main_by_pub:
            ei = main_by_pub[pub][0]["ei"]
            exp = {**main_by_pub[pub][0]["exp"], **exp}
            txt_clean = main_by_pub[pub][0]["txt"]

        for idx_key in ("hs300", "zz500"):
            pairs: list[tuple[str, dict[str, list[str]]]] = []
            if inl.get(idx_key) and (inl[idx_key]["add"] or inl[idx_key]["remove"]):
                pairs.append(("inline", inl[idx_key]))
            if xl_acc.get(idx_key) and (xl_acc[idx_key]["add"] or xl_acc[idx_key]["remove"]):
                pairs.append(("xls", xl_acc[idx_key]))
            if not pairs:
                continue
            # Prefer pair matching exp_count if present; else first inline else first xls
            exp_n = exp.get(idx_key)
            match_exp = [p[1] for p in pairs if exp_n is not None and len(p[1]["add"]) == exp_n and len(p[1]["remove"]) == exp_n]
            chosen = match_exp[0] if match_exp else pairs[0][1]
            tag_used = [p[0] for p in pairs if p[1] is chosen][0]
            raw_recs.append(
                {
                    "src": f"A:{fp_stem(j)}:{tag_used}",
                    "pub": pub, "idx_key": idx_key, "title": title,
                    "add": chosen["add"], "remove": chosen["remove"],
                    "add_names": [], "remove_names": [], "unk_codes": [],
                    "ei": ei, "exp": exp.get(idx_key), "txt": txt_clean,
                }
            )

    # Source B records: PDF tables preferred when available; ContentText exclusive parse; collect fragments
    for fp, it in zip(cn_files, cn_items):
        iid = str(it["ID"])
        pub = it["InfoPublDate"][:10]
        if pub < "2009-11-01":
            continue
        title = it.get("InfoTitle") or ""
        ct_raw = it.get("ContentText") or ""
        ct = unicodedata.normalize("NFKC", ct_raw)
        cm, cmeta, ct_fmt = parse_ct_exclusive(ct, title)

        pm = {}
        pdf_used = False
        fp_pdf = CNFIN_PDF_DIR / f"remapped_{iid}.pdf"
        if fp_pdf.exists():
            pm = parse_pdf_bytes_tables(fp_pdf.read_bytes())
            pdf_used = True

        ei = _ei_from_text(ct, pub, title)
        exp = extract_expected_counts(ct)
        txt_clean = re.sub(r"\s+", "", ct)
        if (ei.get("mode") in ("UNKNOWN", None)) and pub in main_by_pub:
            # pick main candidate matching counts if possible
            cands = main_by_pub[pub]
            best = cands[0]
            for mc in cands:
                for kx in ("hs300", "zz500"):
                    mx = (pm.get(kx) or cm.get(kx))
                    if mx and mc["exp"].get(kx) is not None and len(mx.get("add", [])) == mc["exp"][kx]:
                        best = mc
            ei = best["ei"]
            exp = {**best["exp"], **exp}
            txt_clean = best["txt"]

        pair_cands_meta = cmeta.get("pair_candidates") or {}

        for idx_key in ("hs300", "zz500"):
            # For multi-sheet excel dumps, emit BOTH orientations of (seg0, seg1) as separate candidate records
            pc_list = pair_cands_meta.get(idx_key, [])
            if pc_list:
                for si_p, (s0, s1) in enumerate(pc_list):
                    if not s0 and not s1:
                        continue
                    raw_recs.append(
                        {
                            "src": f"B:{iid}:ct_dump_dir{si_p}_{len(raw_recs)%2}",
                            "pub": pub, "idx_key": idx_key, "title": title,
                            "add": s0, "remove": s1, "add_names": [], "remove_names": [], "unk_codes": [],
                            "ei": ei, "exp": exp.get(idx_key), "txt": txt_clean,
                            "_dir_variant": si_p,
                        }
                    )
                    # distinct tag for second orientation by explicit add=s1, remove=s0
                    raw_recs.append(
                        {
                            "src": f"B:{iid}:ct_dump_alt{si_p}",
                            "pub": pub, "idx_key": idx_key, "title": title,
                            "add": s1, "remove": s0, "add_names": [], "remove_names": [], "unk_codes": [],
                            "ei": ei, "exp": exp.get(idx_key), "txt": txt_clean,
                            "_dir_variant": 100 + si_p,
                        }
                    )
                # Also continue normal handling (pure add / unlabeled fallbacks) below if present

            v_ct = cm.get(idx_key)
            v_pdf = pm.get(idx_key)
            if v_pdf and (v_pdf["add"] or v_pdf["remove"]):
                chosen = {
                    "add": v_pdf["add"], "remove": v_pdf["remove"],
                    "add_names": (v_ct.get("add_names") if v_ct else []),
                    "remove_names": (v_ct.get("remove_names") if v_ct else []),
                    "unk": [],
                }
                tag_used = "pdf"
            elif v_ct and (v_ct["add"] or v_ct["remove"] or v_ct.get("unknown_role_codes")):
                unk = v_ct.get("unknown_role_codes", [])
                if unk and not v_ct["add"] and not v_ct["remove"]:
                    chosen = {"add": [], "remove": [], "add_names": [], "remove_names": [], "unk": unk}
                    tag_used = f"ct_{ct_fmt}_unkfrag"
                else:
                    chosen = {
                        "add": v_ct["add"], "remove": v_ct["remove"],
                        "add_names": v_ct.get("add_names", []),
                        "remove_names": v_ct.get("remove_names", []),
                        "unk": [],
                    }
                    tag_used = f"ct_{ct_fmt}"
            else:
                continue
            raw_recs.append(
                {
                    "src": f"B:{iid}:{tag_used}",
                    "pub": pub, "idx_key": idx_key, "title": title,
                    "add": chosen["add"], "remove": chosen["remove"],
                    "add_names": chosen["add_names"], "remove_names": chosen["remove_names"], "unk_codes": chosen["unk"],
                    "ei": ei, "exp": exp.get(idx_key), "txt": txt_clean,
                }
            )

    # Supplement events from verified compact JSON (official csindex HTML via cloud reader for cnfin-missing items)
    supp_dir = DATA / "em_ref_v1" / "supplement_events"
    if supp_dir.exists():
        for sfp in sorted(supp_dir.glob("*.json")):
            s = json.loads(sfp.read_text(encoding="utf-8"))
            pub = s["publishDate"]
            ei = {"mode": s.get("mode", "ON_DATE"), "stated_date": s.get("stated_date")}
            txt_clean = s.get("eff_phrase", "") or (f"自{s.get('stated_date')}起生效" if ei["mode"] == "ON_DATE" else f"于{s.get('stated_date')}收市后生效")
            for idx_key in ("hs300", "zz500"):
                v = s.get(idx_key)
                if v and (v["add"] or v["remove"]):
                    raw_recs.append(
                        {
                            "src": f"SUP:{sfp.stem}:{s.get('source', 'supp')}",
                            "pub": pub, "idx_key": idx_key, "title": s.get("title", "supplement"),
                            "add": v["add"], "remove": v["remove"],
                            "add_names": [], "remove_names": [], "unk_codes": [],
                            "ei": ei, "exp": s.get("exp_counts", {}).get(idx_key), "txt": txt_clean,
                        }
                    )

    # Skeleton boundary records from official main/news announcements with exact exp counts + eff mode,
    # so an announced rebalance boundary is NEVER silently skipped even when its list attachment was blocked.
    bad_h_title = ("精明", "行业", "风格", "价值", "成长", "等权", "红利指数", "低波", "质量", "ESG", "主题", "三板")
    bad_z_title = ("行业", "风格", "价值", "成长", "等权", "质量", "低波", "ESG", "策略", "主题", "三板")
    seen_skel: set[tuple[str, str, str]] = set()
    for pub, mcs in main_by_pub.items():
        if pub < "2009-11-01":
            continue
        for mc in mcs:
            title = mc.get("title", "")
            if not title or title.startswith("附件"):
                continue
            ei = mc["ei"]
            if ei.get("mode") not in ("AFTER_CLOSE_NEXT_TDAY", "ON_DATE", "FIRST_TDAY_OF_MONTH"):
                continue
            exp_d = mc.get("exp") or {}
            for idx_key, bad_words, must_word in (("hs300", bad_h_title, "沪深300"), ("zz500", bad_z_title, "中证500")):
                ex_v = exp_d.get(idx_key)
                if ex_v is None or must_word not in title or any(w in title for w in bad_words):
                    continue
                sk_key = (idx_key, ei.get("mode", ""), str(ei.get("stated_date") or f"{ei.get('year')}-{ei.get('month')}") + f"|{ex_v}|{pub}")
                if sk_key in seen_skel:
                    continue
                seen_skel.add(sk_key)
                raw_recs.append(
                    {
                        "src": f"SKELETON:{pub}:{idx_key}", "pub": pub, "idx_key": idx_key, "title": title,
                        "add": [], "remove": [], "add_names": [], "remove_names": [], "unk_codes": [],
                        "ei": ei, "exp": ex_v, "txt": mc.get("txt", ""),
                    }
                )

    # Resolve names & eff dates
    resolved: list[dict[str, Any]] = []
    for r in raw_recs:
        def map_names(nms: list[str]) -> tuple[list[str], list[str]]:
            cs, bad = [], []
            for nm in nms:
                cand = name_to_codes.get(_norm_txt(nm), [])
                if len(cand) == 1:
                    cs.append(cand[0])
                else:
                    bad.append(f"{nm}:{cand}")
            return cs, bad

        ea, ua = map_names(r["add_names"])
        er, ur = map_names(r["remove_names"])
        adds = sorted(set(r["add"] + ea))
        rems = sorted(set(r["remove"] + er))

        eff_tday, eff_kind, flags = resolve_eff_date(
            r["ei"], pd.Timestamp(r["pub"]), adds, rems, cal, out_map_ts, ipo_map, r["txt"]
        )
        resolved.append(
            {
                **r, "add": adds, "remove": rems, "unresolved_names": ua + ur,
                "eff_tday": eff_tday, "eff_kind": eff_kind, "flags": flags,
            }
        )

    return resolved


def fp_stem(j: dict[str, Any]) -> str:
    return str(j.get("id", "x"))


def compute_qa_transitions(cal: np.ndarray) -> dict[str, list[tuple[str, list[str], list[str]]]]:
    """Compute set transitions from Qlib instrument interval files (used ONLY as candidate generators, never as dates).

    QA interval dates are often month-end approximations of real changes; each transition's (A, R) sets are only
    admitted at an official boundary when exp count and exact backward bijection pass.
    """
    import bisect

    cal_s = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal]
    sources = {
        "qaQ": DATA / "em_ref_v1" / "qlib_zips" / "QuantaAlpha_inst",
        "qaJ": DATA / "em_ref_v1" / "qlib_zips" / "joshuaxql_inst",
    }
    out: dict[str, list[tuple[str, list[str], list[str]]]] = {}
    for tag, idir in sources.items():
        if not idir.exists():
            continue
        for idx_key, fn in (("hs300", "csi300.txt"), ("zz500", "csi500.txt")):
            fp = idir / fn
            if not fp.exists():
                continue
            ev: dict[int, list[tuple[str, int]]] = defaultdict(list)
            for ln in fp.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split("\t")
                if len(p) < 3:
                    continue
                raw_c = p[0]
                c6 = raw_c[2:] if raw_c[:2] in ("SH", "SZ", "BJ") else raw_c[:6]
                s_d, e_d = p[1], p[2]
                i_s = bisect.bisect_left(cal_s, s_d)
                i_e = bisect.bisect_right(cal_s, e_d)
                if i_s < len(cal_s):
                    ev[i_s].append((c6, 1))
                if i_e < len(cal_s):
                    ev[i_e].append((c6, -1))
            active: Counter = Counter()
            prev_set: set[str] = set()
            for i, ds in enumerate(cal_s):
                for c6, sign in ev.get(i, []):
                    if sign == 1:
                        active[c6] += 1
                    else:
                        active[c6] -= 1
                        if active[c6] <= 0:
                            active.pop(c6, None)
                cur_set = set(active.keys())
                if cur_set != prev_set:
                    a = sorted(cur_set - prev_set)
                    r = sorted(prev_set - cur_set)
                    if a or r:
                        out.setdefault(f"{idx_key}:{tag}", []).append((ds, a, r))
                prev_set = cur_set
    # merge source tag into list of (d_q, A, R, src_tag)
    merged: dict[str, list[tuple[str, list[str], list[str], str]]] = defaultdict(list)
    for k, v in out.items():
        idx_key, tag = k.split(":", 1)
        for ds, a, r in v:
            merged[idx_key].append((ds, a, r, tag))
    return dict(merged)


def build_boundary_options(
    resolved: list[dict[str, Any]],
    start_date: str,
    anchor_date: str,
    qa_trans: dict[str, list[tuple[str, list[str], list[str], str]]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    relevant = [
        r for r in resolved
        if r["eff_tday"] is not None and start_date <= r["eff_tday"] <= anchor_date
        and (r["add"] or r["remove"] or r["unk_codes"] or r["src"].startswith("SKELETON:"))
    ]
    by_b: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in relevant:
        by_b[(r["idx_key"], r["eff_tday"])].append(r)

    # Assign QA transitions ONLY to boundaries in the SAME calendar month that LACK any official full pair,
    # so a QA monthly-lag transition can never be mistaken for a nearby 1-swap temporary boundary's list.
    qa_by_b: dict[tuple[str, str], list[tuple[str, list[str], list[str], str]]] = defaultdict(list)
    qa_trans = qa_trans or {}
    no_full_pair_effs: dict[str, list[str]] = {}
    for (ik, eff), grp_b in by_b.items():
        has_fp = any(g["add"] and g["remove"] for g in grp_b)
        if not has_fp:
            no_full_pair_effs.setdefault(ik, []).append(eff)
    for idx_key in ("hs300", "zz500"):
        effs = no_full_pair_effs.get(idx_key, [])
        for item in qa_trans.get(idx_key, []):
            dq = item[0]
            if dq < start_date or dq > anchor_date:
                continue
            for e in effs:
                if dq[:7] == e[:7]:
                    qa_by_b[(idx_key, e)].append(item)

    boundaries: dict[str, list[dict[str, Any]]] = {"hs300": [], "zz500": []}
    diag = {
        "n_relevant_records": len(relevant),
        "n_boundaries": 0,
        "n_empty_option_boundaries": 0,
        "no_eff_records": len([r for r in resolved if r["eff_tday"] is None and (r["add"] or r["remove"] or r["unk_codes"])]),
    }
    no_eff_list = [r for r in resolved if r["eff_tday"] is None and (r["add"] or r["remove"] or r["unk_codes"])]

    for (idx_key, eff_tday), grp in sorted(by_b.items(), key=lambda x: (x[0][0], x[0][1])):
        opt_map: dict[tuple[frozenset[str], frozenset[str]], dict[str, Any]] = {}

        def add_opt(A: set[str], R: set[str], tag: str, tier: int = 1) -> None:
            if not A and not R:
                return
            k = (frozenset(A), frozenset(R))
            if k not in opt_map or tier < opt_map[k]["tier"]:
                opt_map[k] = {"add": sorted(A), "remove": sorted(R), "tag": tag, "tier": tier}

        # 1) Full pairs directly from records
        full_pairs = [(set(g["add"]), set(g["remove"])) for g in grp if g["add"] and g["remove"]]
        for A, R in full_pairs:
            add_opt(A, R, "direct_full_pair")

        # 2) Composition of pairwise disjoint full pairs (regular + supplementary same eff day)
        if len(full_pairs) > 1:
            allA = [a for a, _ in full_pairs]
            allR = [r for _, r in full_pairs]
            if all(allA[i].isdisjoint(allA[j]) and allR[i].isdisjoint(allR[j]) for i in range(len(allA)) for j in range(i + 1, len(allA))):
                add_opt(set().union(*allA), set().union(*allR), "union_disjoint_full_pairs")

        # 3) Add-only + remove-only combinations (official lists only -> tier 2)
        add_only = [set(g["add"]) for g in grp if g["add"] and not g["remove"]]
        rem_only = [set(g["remove"]) for g in grp if g["remove"] and not g["add"]]
        if add_only and rem_only:
            ua = set().union(*add_only)
            ur = set().union(*rem_only)
            if ua.isdisjoint(ur):
                add_opt(ua, ur, "compose_pure_add_pure_rem", tier=2)

        # 4) Unlabeled fragment pairing (tier 2 official-derived)
        unk_sets = [set(g["unk_codes"]) for g in grp if g["unk_codes"]]
        pool_frags = list({frozenset(s) for s in unk_sets if s})
        for i in range(len(pool_frags)):
            for j in range(i + 1, len(pool_frags)):
                f1, f2 = set(pool_frags[i]), set(pool_frags[j])
                if f1.isdisjoint(f2):
                    add_opt(f1, f2, "unkfrag_dir1", tier=2)
                    add_opt(f2, f1, "unkfrag_dir2", tier=2)
        for f in pool_frags:
            for ao in add_only:
                if f.isdisjoint(ao):
                    add_opt(ao, f, "unlabeled_as_rem_with_add_only", tier=2)
            for ro in rem_only:
                if f.isdisjoint(ro):
                    add_opt(f, ro, "unlabeled_as_add_with_rem_only", tier=2)

        exps = sorted({g["exp"] for g in grp if g.get("exp") is not None})

        # 5) QA transition-derived candidates (tier 3: only used when NO tier 1/2 official candidate works)
        qa_list = qa_by_b.get((idx_key, eff_tday), [])
        for dq, Aq, Rq, src_t in qa_list:
            add_opt(set(Aq), set(Rq), f"qa_trans_{src_t}_{dq}", tier=3)
        for i in range(len(qa_list)):
            for j in range(i + 1, len(qa_list)):
                d1, a1, r1, s1 = qa_list[i]
                d2, a2, r2, s2 = qa_list[j]
                if s1 != s2:
                    continue
                ua, ur = set(a1) | set(a2), set(r1) | set(r2)
                if ua.isdisjoint(ur) and len(ua) <= 200:
                    add_opt(ua, ur, f"qa_union2_{s1}_{d1}_{d2}", tier=3)

        # 6) Official partial lists completed with QA removal/addition candidates (tier 3)
        add_cands: list[set[str]] = []
        for g in grp:
            ga = set(g["add"])
            if ga and (not g["remove"] or (g.get("exp") is not None and len(ga) == g["exp"])):
                if ga not in add_cands:
                    add_cands.append(ga)
        rem_cands: list[set[str]] = []
        for g in grp:
            gr = set(g["remove"])
            if gr and (not g["add"] or (g.get("exp") is not None and len(gr) == g["exp"])):
                if gr not in rem_cands:
                    rem_cands.append(gr)

        qa_a_pool = [set(item[1]) for item in qa_list]
        qa_r_pool = [set(item[2]) for item in qa_list]
        for ao in add_cands:
            for rq in qa_r_pool:
                if len(rq) == len(ao) and ao.isdisjoint(rq):
                    add_opt(ao, rq, "off_add_with_qa_rem", tier=3)
                elif 0 < len(rq) - len(ao) <= 2:
                    for sub in combinations(sorted(rq), len(ao)):
                        ss = set(sub)
                        if ao.isdisjoint(ss):
                            add_opt(ao, ss, "off_add_with_qa_rem_sub", tier=3)
            for _, fr in full_pairs:
                if len(fr) == len(ao) and ao.isdisjoint(fr):
                    add_opt(ao, fr, "off_add_cross_off_rem", tier=2)
        for ro in rem_cands:
            for aq in qa_a_pool:
                if len(aq) == len(ro) and aq.isdisjoint(ro):
                    add_opt(aq, ro, "off_rem_with_qa_add", tier=3)
                elif 0 < len(aq) - len(ro) <= 2:
                    for sub in combinations(sorted(aq), len(ro)):
                        ss = set(sub)
                        if ro.isdisjoint(ss):
                            add_opt(ss, ro, "off_rem_with_qa_add_sub", tier=3)

        if not opt_map:
            diag["n_empty_option_boundaries"] += 1
        flags = sorted({f for g in grp for f in g.get("flags", [])})
        unresolved_names = sorted({u for g in grp for u in g.get("unresolved_names", [])})

        boundaries[idx_key].append(
            {
                "idx_key": idx_key,
                "eff_tday": eff_tday,
                "exp_counts": exps,
                "options": list(opt_map.values()),
                "flags": flags,
                "unresolved_names": unresolved_names,
                "sources": sorted({g["src"] for g in grp}),
                "pub_dates": sorted({g["pub"] for g in grp}),
            }
        )
        diag["n_boundaries"] += 1

    diag["no_eff_samples"] = [
        {"src": r["src"], "pub": r["pub"], "idx": r["idx_key"], "title": r["title"][:40], "eff_kind": r["eff_kind"], "n_a": len(r["add"]), "n_r": len(r["remove"]), "flags": r["flags"]}
        for r in no_eff_list[:30]
    ]
    return boundaries, diag


def unwind_all_boundaries(
    boundaries_by_idx: dict[str, list[dict[str, Any]]],
    s_anchor: set[str],
    target_size: int,
    anchor_date: str,
    start_date: str,
    ipo_map: dict[str, pd.Timestamp] | None = None,
    out_map: dict[str, pd.Timestamp] | None = None,
) -> dict[str, Any]:
    if ipo_map is None or out_map is None:
        _, _, ipo_m, out_m = load_stock_maps()
        ipo_map = ipo_map if ipo_map is not None else ipo_m
        out_map = out_map if out_map is not None else out_m
    cur = set(s_anchor)
    b_list = sorted(boundaries_by_idx, key=lambda b: b["eff_tday"], reverse=True)
    failed: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []
    # Store map boundary -> set valid for days BEFORE that boundary (after unwinding)
    after_unwind: dict[str, set[str]] = {}

    for b in b_list:
        opts_info = []
        valid_idx = []
        bio_idx = []
        for oi, o in enumerate(b["options"]):
            ok, info = bijection_ok(cur, set(o["add"]), set(o["remove"]), target_size)
            exp_ok = (not b["exp_counts"]) or (len(o["add"]) in b["exp_counts"])
            pit_ok, pit_reason = pit_option_consistent(set(o["add"]), set(o["remove"]), b["eff_tday"], ipo_map, out_map)
            opts_info.append({"oi": oi, "tag": o["tag"], "ok": ok and exp_ok and pit_ok, "bio_ok": ok, "exp_ok": exp_ok, "pit_ok": pit_ok, "pit_reason": pit_reason, **info})
            if ok:
                bio_idx.append(oi)
            if ok and exp_ok and pit_ok:
                valid_idx.append(oi)
        # Strict tier priority: tier 1 official full pairs > tier 2 official compositions > tier 3 QA-assisted candidates.
        chosen_idx: int | None = None
        chosen_tier: int | None = None
        ambiguous_in_tier: int = 0
        for t_level in (1, 2, 3):
            vt = [oi for oi in valid_idx if b["options"][oi].get("tier", 1) == t_level]
            if len(vt) == 1:
                chosen_idx = vt[0]
                chosen_tier = t_level
                break
            if len(vt) > 1:
                ambiguous_in_tier = len(vt)
                valid_idx = vt
                break

        is_pure_rename_only = b.get("flags") == ["PURE_CODE_RENAME"] or (b["exp_counts"] == [] and all(str(f).startswith(("HAS_CODE_RENAME", "PURE_CODE_RENAME")) for f in b.get("flags", [])) and b.get("flags"))
        if chosen_idx is None and len(valid_idx) == 0 and is_pure_rename_only:
            log.append({"eff_tday": b["eff_tday"], "skipped_pure_rename_not_in_this_index": True})
            continue
        if chosen_idx is None:
            # For diagnostics, also compute closest-to-passing options (fewest missing_A + R_in_cur) to see what is off
            bio_or_near = [x for x in opts_info if x["n_A"] == x["n_R"]]
            bio_or_near.sort(key=lambda x: (x["n_missing_A"] + x["n_R_in_cur"], abs(x["n_A"] - (b["exp_counts"][0] if b["exp_counts"] else 0))))
            failed.append(
                {
                    "eff_tday": b["eff_tday"],
                    "n_valid_options": len(valid_idx),
                    "ambiguous_in_tier": ambiguous_in_tier,
                    "n_bijection_only_ok": len(bio_idx),
                    "exp_counts": b["exp_counts"],
                    "flags": b["flags"],
                    "unresolved_names": b["unresolved_names"],
                    "sources": b["sources"],
                    "pub_dates": b["pub_dates"],
                    "options_eval": opts_info[:200],
                    "closest_options": bio_or_near[:5],
                    "cur_set_size": len(cur),
                    "cur_set_sample": sorted(cur)[:20],
                }
            )
            break
        o = b["options"][chosen_idx]
        cur = (cur - set(o["add"])) | set(o["remove"])
        after_unwind[b["eff_tday"]] = set(cur)
        log.append(
            {
                "eff_tday": b["eff_tday"],
                "n_swapped": len(o["add"]),
                "tag": o["tag"],
                "tier": chosen_tier,
                "n_options_considered": len(b["options"]),
                "add": o["add"],
                "remove": o["remove"],
            }
        )

    reached = (not failed) and (len(cur) == target_size)
    # Ensure final_unwound_set is defined even when partial (cur at break point)
    return {
        "reached_start_cleanly": reached,
        "start_date": start_date,
        "anchor_date": anchor_date,
        "final_unwound_set": sorted(cur),
        "n_boundaries_unwound": len([x for x in log if "n_swapped" in x]),
        "earliest_boundary_unwound": next((x["eff_tday"] for x in reversed(log) if "n_swapped" in x), None),
        "first_failure": failed[0] if failed else None,
        "unwind_log": log,
        "after_unwind_sets": after_unwind,
    }


def inject_rename_boundaries(
    boundaries: dict[str, list[dict[str, Any]]],
    start_date: str,
    anchor_date: str,
) -> None:
    rp = DATA / "em_ref_v1" / "code_renames_fast.json"
    if not rp.exists():
        return
    renames = json.loads(rp.read_text(encoding="utf-8"))
    for idx_key in ("hs300", "zz500"):
        for rn in renames:
            eff = rn["eff_tday"]
            if not (start_date < eff <= anchor_date):
                continue
            A_new, R_old = set([rn["new_code"]]), set([rn["old_code"]])
            existing = next((b for b in boundaries[idx_key] if b["eff_tday"] == eff), None)
            new_opts = [{"add": sorted(A_new), "remove": sorted(R_old), "tag": f"code_rename_{rn['old_code']}_to_{rn['new_code']}", "tier": 1}]
            if existing is not None:
                for o in existing["options"]:
                    ua = A_new | set(o["add"])
                    ur = R_old | set(o["remove"])
                    if ua.isdisjoint(ur):
                        new_opts.append({"add": sorted(ua), "remove": sorted(ur), "tag": f"union_with_rename_{o['tag']}", "tier": o.get("tier", 1)})
                existing_opts_all = existing["options"]
                # dedup by (add,remove)
                merged = existing_opts_all + new_opts
                seen = set()
                uniq = []
                for o in merged:
                    k = (tuple(o["add"]), tuple(o["remove"]))
                    if k not in seen:
                        seen.add(k)
                        uniq.append(o)
                existing["options"] = uniq
                if "code_rename" not in str(existing["flags"]):
                    existing["flags"] = list(existing.get("flags", [])) + [f"HAS_CODE_RENAME_{rn['old_code']}_{rn['new_code']}"]
            else:
                boundaries[idx_key].append(
                    {
                        "idx_key": idx_key, "eff_tday": eff, "exp_counts": [],
                        "options": new_opts, "flags": ["PURE_CODE_RENAME"],
                        "unresolved_names": [], "sources": [f"code_rename:{rn['old_code']}->{rn['new_code']}"],
                        "pub_dates": [rn["last_common_date"]],
                    }
                )
        boundaries[idx_key].sort(key=lambda b: b["eff_tday"])


def compose_daily_membership(
    boundaries_by_idx: dict[str, list[dict[str, Any]]],
    s300_anchor: set[str],
    s500_anchor: set[str],
    anchor_date: str,
    cal: np.ndarray,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    cal_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal]
    start_date = cal_strs[0]

    b300 = [b for b in boundaries_by_idx["hs300"] if start_date <= b["eff_tday"] <= anchor_date]
    b500 = [b for b in boundaries_by_idx["zz500"] if start_date <= b["eff_tday"] <= anchor_date]

    _, _, ipo_map, out_map = load_stock_maps()
    r300 = unwind_all_boundaries(b300, s300_anchor, 300, anchor_date, start_date, ipo_map=ipo_map, out_map=out_map)
    r500 = unwind_all_boundaries(b500, s500_anchor, 500, anchor_date, start_date, ipo_map=ipo_map, out_map=out_map)

    def compact_chain(r: dict[str, Any]) -> dict[str, Any]:
        ul = [
            {k: v for k, v in x.items() if k not in ("add", "remove")}
            for x in r["unwind_log"]
        ]
        return {
            "reached_start_cleanly": r["reached_start_cleanly"],
            "start_date": r["start_date"],
            "anchor_date": r["anchor_date"],
            "n_boundaries_unwound": r["n_boundaries_unwound"],
            "earliest_boundary_unwound": r["earliest_boundary_unwound"],
            "first_failure": r["first_failure"],
            "unwind_log": ul,
        }

    summary = {"hs300": compact_chain(r300), "zz500": compact_chain(r500)}

    if not (r300["reached_start_cleanly"] and r500["reached_start_cleanly"]):
        return None, {"chains": summary, "published": False, "reason": "backward chain did not pass all boundaries cleanly"}

    # Forward simulation from pre-start_date basket: apply transitions with eff_tday <= t at open of day t
    # (so set at close of signal day t is post-adjustment basket for all t >= eff_tday).
    tr3: dict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)
    tr5: dict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)
    for x in r300["unwind_log"]:
        if "add" in x:
            tr3[x["eff_tday"]].append((x["add"], x["remove"]))
    for x in r500["unwind_log"]:
        if "add" in x:
            tr5[x["eff_tday"]].append((x["add"], x["remove"]))

    s3 = set(r300["final_unwound_set"])
    s5 = set(r500["final_unwound_set"])

    out_dates: list[Any] = []
    out_codes: list[str] = []
    out_h: list[bool] = []
    out_z: list[bool] = []
    disjoint_violations: list[dict[str, Any]] = []
    size_violations: list[dict[str, Any]] = []

    for t in cal_strs:
        for A, R in tr3.get(t, []):
            s3 = (s3 - set(R)) | set(A)
        for A, R in tr5.get(t, []):
            s5 = (s5 - set(R)) | set(A)
        if len(s3) != 300 or len(s5) != 500:
            size_violations.append({"t": t, "n3": len(s3), "n5": len(s5)})
        inter = s3 & s5
        if inter:
            disjoint_violations.append({"t": t, "overlap_codes": sorted(inter)})

        both = sorted(s3 | s5)
        out_dates.extend([pd.Timestamp(t)] * len(both))
        out_codes.extend(both)
        out_h.extend([c in s3 for c in both])
        out_z.extend([c in s5 for c in both])

    pending_after_end = any(cal_strs[-1] < b["eff_tday"] <= anchor_date for b in b300 + b500)
    roundtrip_exact = (not pending_after_end) and (s3 == set(s300_anchor)) and (s5 == set(s500_anchor))

    df = pd.DataFrame({"date": out_dates, "code": out_codes, "in_hs300": out_h, "in_zz500": out_z})
    df["in_hs300"] = df["in_hs300"].astype(bool)
    df["in_zz500"] = df["in_zz500"].astype(bool)
    df["in_csi800"] = True
    published = (not size_violations) and (not disjoint_violations) and roundtrip_exact
    stats = {
        "published": published,
        "chains": summary,
        "roundtrip_anchor_exact": roundtrip_exact,
        "pending_boundaries_after_cal_end": pending_after_end,
        "size_violations_n": len(size_violations),
        "size_violations_sample": size_violations[:10],
        "disjoint_violations_n": len(disjoint_violations),
        "disjoint_violations_sample": disjoint_violations[:10],
        "n_days": int(len(cal_strs)),
        "avg_members_per_day": float(len(df) / len(cal_strs)) if len(cal_strs) else 0.0,
    }
    return (df if stats["published"] else None), stats


def cross_validate_snapshots(df: pd.DataFrame | None, s300: set[str], s500: set[str], anchor_date: str) -> dict[str, Any]:
    res: dict[str, Any] = {}

    def set_at(t_iso: str, col: str) -> set[str]:
        sub = df[df["date"] == pd.Timestamp(t_iso)]
        return set(sub[sub[col]]["code"].tolist())

    # 1) baostock cached chunk snapshots on exact query_date
    baos_res: dict[str, Any] = {"hs300": {"checked": 0, "exact": 0, "mismatches": []}, "zz500": {"checked": 0, "exact": 0, "mismatches": []}}
    if BAOSTOCK_CHUNKS.exists() and df is not None:
        bdf = pd.concat([pd.read_parquet(p) for p in sorted(BAOSTOCK_CHUNKS.glob("*.parquet"))], ignore_index=True).drop_duplicates(["kind", "query_date", "code"])
        for kind, col in (("hs300", "in_hs300"), ("zz500", "in_zz500")):
            for qd, g in bdf[bdf["kind"] == kind].groupby("query_date"):
                if pd.Timestamp(qd) < df["date"].min() or pd.Timestamp(qd) > df["date"].max():
                    continue
                truth = set(g["code"].tolist())
                got = set_at(qd, col)
                baos_res[col]["checked"] += 1
                if got == truth:
                    baos_res[col]["exact"] += 1
                else:
                    baos_res[col]["mismatches"].append({"date": qd, "overlap": len(got & truth), "only_truth": sorted(truth - got)[:10], "only_got": sorted(got - truth)[:10]})
    res["baostock_snapshots"] = baos_res

    # 2) GitHub yfiua monthly snapshots (OFFLINE cache-only so engine is deterministic and zero-network)
    ydir = OUT_DIR / "yfiua_snapshots"
    ydir.mkdir(parents=True, exist_ok=True)
    y_res: dict[str, Any] = {"csi300": {"files": 0, "exact": 0, "mismatches": []}, "csi500": {"files": 0, "exact": 0, "mismatches": []}}
    if df is not None:
        ranges = [("csi300", "in_hs300", [(y, m) for y in range(2023, 2027) for m in range(1, 13) if (y, m) >= (2023, 7) and (y, m) <= (2026, 12)]),
                  ("csi500", "in_zz500", [(y, m) for y in range(2024, 2027) for m in range(1, 13) if (y, m) >= (2024, 2) and (y, m) <= (2026, 12)])]
        for code, col, ym_list in ranges:
            for y, m in ym_list:
                fp = ydir / f"{code}_{y}_{m:02d}.csv"
                if not fp.exists():
                    continue
                try:
                    from io import StringIO

                    tdf = pd.read_csv(fp)
                    truth = set(str(s).split(".")[0].zfill(6) for s in tdf["Symbol"])
                except Exception:
                    continue
                if len(truth) < 290 or len(truth) > 510:
                    continue
                y_res[code]["files"] += 1
                # Find best matching trading day within first 7 calendar days of month (monthly snapshots taken on 1st/2nd)
                days_cand = [pd.Timestamp(y, m, 1) + pd.Timedelta(days=k) for k in range(0, 8)]
                best_overlap = -1
                best_day = None
                best_got: set[str] = set()
                for d in days_cand:
                    got = set_at(d.strftime("%Y-%m-%d"), col) if (df["date"] == d).any() else set()
                    ov = len(truth & got)
                    if ov > best_overlap:
                        best_overlap, best_day, best_got = ov, d, got
                if best_overlap == len(truth) == len(best_got):
                    y_res[code]["exact"] += 1
                else:
                    y_res[code]["mismatches"].append({"ym": f"{y}-{m:02d}", "best_day": best_day.strftime("%Y-%m-%d") if best_day is not None else None, "n_truth": len(truth), "overlap": best_overlap, "only_truth": sorted(truth - best_got)[:8], "only_got": sorted(best_got - truth)[:8]})
    res["yfiua_monthly_snapshots"] = y_res
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = np.sort(pd.read_parquet(DATA / "stocks" / "panel.parquet", columns=["date"])["date"].astype("datetime64[ns]").unique())

    adf = pd.read_parquet(OUT_DIR / "current_official_anchor.parquet")
    anchor_date = str(adf["cons_date"].max())
    s300 = set(adf[adf["idx_key"] == "hs300"]["code"].tolist())
    s500 = set(adf[adf["idx_key"] == "zz500"]["code"].tolist())

    resolved = load_records(cal)
    (OUT_DIR / "engine_resolved_records.json").write_text(json.dumps(resolved, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    qa_trans = compute_qa_transitions(cal)
    boundaries, diag = build_boundary_options(resolved, pd.Timestamp(cal[0]).strftime("%Y-%m-%d"), anchor_date, qa_trans=qa_trans)
    print("=== BOUNDARY BUILD DIAG ===", json.dumps({k: v for k, v in diag.items() if k != "no_eff_samples"}, ensure_ascii=False), flush=True)
    (OUT_DIR / "engine_boundaries_diag.json").write_text(json.dumps({"diag": diag, "boundaries_meta": [{k: v for k, v in b.items() if k != "options"} | {"n_options": len(b["options"])} for arr in boundaries.values() for b in arr]}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    inject_rename_boundaries(boundaries, pd.Timestamp(cal[0]).strftime("%Y-%m-%d"), anchor_date)
    df, stats = compose_daily_membership(boundaries, s300, s500, anchor_date, cal)
    print("=== COMPACT CHAIN SUMMARY ===", flush=True)
    for k in ("hs300", "zz500"):
        ch = stats.get("chains", {}).get(k, {})
        ff = ch.get("first_failure")
        print(f"[{k}] reached={ch.get('reached_start_cleanly')} n_unwound={ch.get('n_boundaries_unwound')} earliest={ch.get('earliest_boundary_unwound')}", flush=True)
        if ff:
            print(f"  FAIL at {ff['eff_tday']}: n_valid={ff['n_valid_options']} n_bio_only={ff.get('n_bijection_only_ok')} exp={ff['exp_counts']} flags={ff['flags']} sources={ff['sources'][:4]}", flush=True)
            for c in (ff.get("closest_options") or [])[:3]:
                print(f"    closest tag={c['tag']} A={c['n_A']} R={c['n_R']} missingA={c['n_missing_A']} RinCur={c['n_R_in_cur']} bio_ok={c.get('bio_ok')} exp_ok={c.get('exp_ok')} pit={c.get('pit_ok')}({c.get('pit_reason')})", flush=True)
    print(f"published={stats.get('published')} roundtrip={stats.get('roundtrip_anchor_exact')} size_viol={stats.get('size_violations_n')} disjoint_viol={stats.get('disjoint_violations_n')}", flush=True)
    (OUT_DIR / "last_run_full_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if df is not None:
        out_p = OUT_DIR / "csi300_500_daily_membership.parquet"
        df.to_parquet(out_p, index=False)
        print(f"WROTE daily membership parquet: {out_p} rows={len(df):,}", flush=True)
        val = cross_validate_snapshots(df, s300, s500, anchor_date)
        (OUT_DIR / "snapshot_cross_validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=2), encoding="utf-8")
        for sec in ("baostock_snapshots", "yfiua_monthly_snapshots"):
            print(f"=== {sec} ===", flush=True)
            for k, v in val[sec].items():
                if sec == "baostock_snapshots":
                    print(f"  {k}: checked={v['checked']} exact={v['exact']} mismatches={len(v['mismatches'])}", flush=True)
                    for m in v["mismatches"][:6]:
                        print("   mm:", m, flush=True)
                else:
                    print(f"  {k}: files={v['files']} exact={v['exact']} mismatches={len(v['mismatches'])}", flush=True)
                    for m in v["mismatches"][:6]:
                        print("   mm:", m, flush=True)
    else:
        (OUT_DIR / "chain_failure_report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
