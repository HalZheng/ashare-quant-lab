"""Reconstruct exact daily PIT CSI300 & CSI500 constituents from CSI official adjustment events.

Sources (all local caches in NEW dirs):
  A. csindex cached HTML details (lxml DOM tables + OSS xls attachments) -> 2009-11..2016/2017 + specific later ids.
  B. cnfin cached official announcement details (ContentText + linked official PDFs via pymupdf).

Method: backward induction from current official CSI constituents (000300cons.xls / 000905cons.xls at 2026-12-29).
Every boundary unwind enforces strict conservation:
  add_union ⊆ S_after ; |S_before| == |S_after| == target_size ; rem_union disjoint after removing add_union.
Multiple adjustments sharing an eff_first_tday compose by union of removes/adds on pre-adjustment basket;
conservation checks validate composition and halt on any conflict for explicit review.

No silent approximations: any unparsed name-only add/remove ('-') is resolved against stock_basic code_name
with unique exact match, else flagged in unresolved list.
"""

from __future__ import annotations

import html as html_mod
import unicodedata
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .csi_ann_parse import (
    CODE_RE,
    exact_index_key,
    extract_effective_info,
    load_oss_xls_bytes,
    parse_inline_tables,
    parse_xls_bytes_for_indices,
    attachment_xls_urls,
)

ROOT = Path(__file__).resolve().parents[3]
STOCK_BASIC = ROOT / "data" / "stocks" / "stock_basic.csv"
OUT_CONS_DIR = ROOT / "data" / "em_ref_v1" / "csi_cons_final"
CNFIN_DIR = ROOT / "data" / "em_ref_v1" / "cnfin"
CSINDEX_DETAILS = ROOT / "data" / "em_ref_v1" / "csi_ann" / "details"


def _norm_txt(s: str) -> str:
    return re.sub(r"[\s　]+", "", str(s or ""))


def _is6(s: str) -> bool:
    return bool(re.fullmatch(r"\d{6}", str(s).strip()))


def _is_code_dash(s: str) -> bool:
    t = str(s).strip()
    return _is6(t) or t in ("-", "—", "--")


def _tokenize_line(line: str) -> list[str]:
    raw_fields = [f.strip() for f in re.split(r"[\t]+|\s{2,}", line) if f.strip()]
    out: list[str] = []
    for f in raw_fields:
        # Split "002428 云南锗业" (code + single space + name) into two tokens
        m = re.match(r"^(\d{6}|[-—])\s+([^\d\s].*)$", f)
        if m:
            out.append(m.group(1).strip())
            out.append(m.group(2).strip())
        else:
            # If a field has no tabs but is like "股票代码 股票名称" (single space between headers) split header pairs
            if f in ("股票代码 股票名称", "证券代码 证券名称", "股票简称 股票名称"):
                parts = f.split()
                out.extend(parts)
            else:
                out.append(f)
    return out


KNOWN_OTHER_INDEX_HEADS = {
    "中证100", "中证200", "中证700", "中证800", "中证1000", "上证50", "上证180", "上证380", "中证红利",
    "中证香港100", "中证香港100指数", "中证金融", "中证材料", "中证工业", "中证能源", "中证消费", "中证医药",
    "沪深300行业", "沪深300价值", "沪深300成长", "300价值", "300成长", "300金融", "300材料", "300工业", "300能源",
    "300R成长", "300R价值", "300非周", "300分层", "300等权", "等权90", "ESG100", "基本面50", "财富大盘", "钢铁产业",
    "装备产业", "装备50", "大消费", "内地消费", "中证下游", "中证中游", "基本200", "钢铁指数",
}


def _looks_like_non_target_index_heading(t: str) -> bool:
    c = _norm_txt(t)
    if c in KNOWN_OTHER_INDEX_HEADS:
        return True
    if ("指数" in c and "名单" in c and len(c) < 40) or ("调整名单" in c and len(c) < 40):
        return True
    return False


def parse_xlsx_blocks_by_anchor(ct: str) -> dict[str, dict[str, Any]]:
    """Parse xlsx-extracted ContentText rows using nearest 调出/调入 header anchor in tab-column space."""
    lines = ct.splitlines()
    p_rem_hdr = None
    p_add_hdr = None
    n_hdr_rows = 0
    out: dict[str, dict[str, set]] = {}

    def bucket(k: str) -> dict[str, set]:
        return out.setdefault(k, {"add": set(), "remove": set(), "add_names": [], "remove_names": []})

    for i, ln in enumerate(lines):
        raw_fields = ln.split("\t")
        fields = [f.strip() for f in raw_fields]
        # Update header anchor positions whenever row contains 调出/调入 labels across full row
        joined = "".join(fields)
        if ("调出" in joined or "删除" in joined) and ("调入" in joined or "纳入" in joined):
            pr = next((j for j, f in enumerate(fields) if f in ("调出", "调出名单", "删除")), None)
            pa = next((j for j, f in enumerate(fields) if f in ("调入", "调入名单", "纳入")), None)
            if pr is not None and pa is not None:
                p_rem_hdr, p_add_hdr = pr, pa
                n_hdr_rows += 1
            continue

        # Data row starts with 6-digit index code in first non-empty field? Use strict position 0 after strip or first non-empty
        first_idx = next((j for j, f in enumerate(fields) if f), None)
        if first_idx is None or p_rem_hdr is None or p_add_hdr is None:
            continue
        if first_idx > 2:
            continue
        ic = fields[first_idx]
        if not re.fullmatch(r"\d{6}", ic):
            continue
        inm = _norm_txt(fields[first_idx + 1]) if first_idx + 1 < len(fields) else ""
        key = exact_index_key(inm, ic)
        if key is None:
            continue

        d = bucket(key)
        # Scan remaining fields from first_idx+2: pair (code_or_dash, name)
        rest = fields[first_idx + 2 :]
        k = 0
        while k < len(rest):
            tok = rest[k]
            if _is_code_dash(tok):
                col_idx = first_idx + 2 + k
                dist_rem = abs(col_idx - p_rem_hdr)
                dist_add = abs(col_idx - p_add_hdr)
                is_rem_side = dist_rem < dist_add
                nxt = rest[k + 1] if k + 1 < len(rest) else ""
                if _is6(tok):
                    if is_rem_side:
                        d["remove"].add(tok)
                    else:
                        d["add"].add(tok)
                elif tok in ("-", "—") and nxt and not _is_code_dash(nxt):
                    if is_rem_side:
                        d["remove_names"].append(nxt)
                    else:
                        d["add_names"].append(nxt)
                k += 2
            else:
                k += 1
    return {k: {kk: sorted(set(vv)) for kk, vv in v.items()} for k, v in out.items() if (v["add"] or v["remove"] or v["add_names"] or v["remove_names"])}


def parse_ct_exclusive(ct_raw: str, title: str = "") -> tuple[dict[str, dict[str, Any]], dict[str, Any], str]:
    """Exclusive-format router for cnfin ContentText so formats never cross-contaminate.

    Priority:
      1. Excel multi-sheet 4-col dump (header lines with 指数代码+指数简称+证券代码/股票代码 and 4-col code rows)
      2. 6+ field rows (指数代码, 指数简称, 调出代码, 调出名称, 调入代码, 调入名称)
      3. General vertical/horizontal ContentText parser (parse_content_text)
    """
    ct = unicodedata.normalize("NFKC", ct_raw or "")
    title_n = unicodedata.normalize("NFKC", title or "")

    # --- Format 1: Excel dump with 指数代码/指数简称 header lines ---
    lines = ct.splitlines()
    # Route to xlsx-block parser when text explicitly contains 调出/调入 labels AND rows keyed by 6-digit index codes
    has_io_label = any(re.search(r"调出|调入|纳入|删除", ln) for ln in lines[:15])
    has_idx_rows = sum(1 for ln in lines if re.match(r"^\s*\d{6}\s*\t", ln)) >= 2
    if has_io_label and has_idx_rows:
        m_x = parse_xlsx_blocks_by_anchor(ct)
        if m_x:
            return m_x, {"fmt_detail": "xlsx_blocks_anchor"}, "xlsx_blocks_anchor"

    hdr_pos: list[int] = []
    for i, ln in enumerate(lines):
        f = [x.strip() for x in ln.split("\t") if x.strip()]
        if len(f) >= 3 and f[0] == "指数代码" and f[1] in ("指数简称", "指数名称") and any("代码" in x for x in f[2:]):
            hdr_pos.append(i)
    if hdr_pos:
        out: dict[str, dict[str, Any]] = {}

        def bucket(k: str) -> dict[str, list[str]]:
            return out.setdefault(k, {"add": [], "remove": [], "add_names": [], "remove_names": []})

        # Determine role of each segment: with >=2 headers seg0=add, seg1=remove, later segments = backup (skip)
        # With 1 header: look at text before header or title for 调入 vs 调出 role
        # Parse segments first as code sets per index; emit role-labeled AND orientation-agnostic fragments
        seg_codes: list[dict[str, set[str]]] = []
        seg_roles: list[str] = []
        for si, hp in enumerate(hdr_pos):
            end = hdr_pos[si + 1] if si + 1 < len(hdr_pos) else len(lines)
            if len(hdr_pos) >= 2:
                if si == 0:
                    role = "seg0"
                elif si == 1:
                    role = "seg1"
                else:
                    role = "skip"
            else:
                before_txt = _norm_txt(" ".join(lines[max(0, hp - 5) : hp]))
                if "调入" in before_txt or "纳入" in before_txt:
                    role = "add"
                elif "调出" in before_txt or "删除" in before_txt:
                    role = "remove"
                else:
                    role = "single_unlabeled"
            sc_dict: dict[str, set[str]] = {}
            if role != "skip":
                for ln in lines[hp + 1 : end]:
                    f = [x.strip() for x in ln.split("\t") if x.strip()]
                    if len(f) < 4:
                        continue
                    ic, inm, sc = f[0], _norm_txt(f[1]), f[2]
                    if not re.fullmatch(r"\d{6}", ic) or not re.fullmatch(r"\d{6}", sc):
                        continue
                    key = exact_index_key(inm, ic)
                    if key is None:
                        continue
                    sc_dict.setdefault(key, set()).add(sc)
            seg_codes.append(sc_dict)
            seg_roles.append(role)

        # For >=2 headers: emit BOTH orientations as separate candidate records via synthetic keys? Better:
        # emit primary direct mapping (seg0->add, seg1->remove) AND also emit explicit two-direction pair hints
        # in meta so collector can add both options to boundary options!
        meta_pairs_by_idx: dict[str, list[tuple[list[str], list[str]]]] = {}
        if len(hdr_pos) >= 2 and len(seg_codes) >= 2:
            keys_all = set(seg_codes[0].keys()) | set(seg_codes[1].keys())
            for key in keys_all:
                s0 = seg_codes[0].get(key, set())
                s1 = seg_codes[1].get(key, set())
                if s0 or s1:
                    # primary orientation (seg0 add, seg1 remove) put into out; both options recorded in meta for engine
                    bucket(key)["add"].extend(sorted(s0))
                    bucket(key)["remove"].extend(sorted(s1))
                    meta_pairs_by_idx.setdefault(key, []).append((sorted(s0), sorted(s1)))
        for sc_dict, role in zip(seg_codes, seg_roles):
            if role not in ("add", "remove", "single_unlabeled"):
                continue
            for key, sset in sc_dict.items():
                if role == "add":
                    bucket(key)["add"].extend(sorted(sset))
                elif role == "remove":
                    bucket(key)["remove"].extend(sorted(sset))
                else:
                    bucket(key).setdefault("unknown_role_codes", []).extend(sorted(sset))
        clean = {k: {kk: sorted(set(vv)) for kk, vv in v.items()} for k, v in out.items()}
        return clean, {"n_header_blocks": len(hdr_pos), "pair_candidates": meta_pairs_by_idx}, "excel_multisheet_dump"

    # --- Format 2: 6+ field rows (指数代码 指数简称 调出代码 调出名称 调入代码 调入名称) ---
    out6: dict[str, dict[str, Any]] = {}
    n6 = 0
    for ln in lines:
        f = [x.strip() for x in re.split(r"[\t]+|\s{2,}", ln) if x.strip()]
        if len(f) >= 6 and re.fullmatch(r"\d{6}", f[0]):
            inm = _norm_txt(f[1])
            key = exact_index_key(inm, f[0])
            if key is not None and (_is_code_dash(f[2]) and _is_code_dash(f[4])):
                # find header orientation in first 5 lines
                hdr_t = _norm_txt(" ".join(lines[:5]))
                first_rem = hdr_t.find("调出") >= 0 and (hdr_t.find("调入") < 0 or hdr_t.find("调出") < hdr_t.find("调入"))
                if first_rem:
                    rem_c, add_c = f[2], f[4]
                    rem_n, add_n = f[3], f[5]
                else:
                    add_c, rem_c = f[2], f[4]
                    add_n, rem_n = f[3], f[5]
                d = out6.setdefault(key, {"add": [], "remove": [], "add_names": [], "remove_names": []})
                if _is6(add_c):
                    d["add"].append(add_c)
                elif add_n and add_n not in ("-", "—"):
                    d["add_names"].append(add_n)
                if _is6(rem_c):
                    d["remove"].append(rem_c)
                elif rem_n and rem_n not in ("-", "—"):
                    d["remove_names"].append(rem_n)
                n6 += 1
    if n6 > 0:
        clean6 = {k: {kk: sorted(set(vv)) for kk, vv in v.items()} for k, v in out6.items()}
        return clean6, {"n_rows_6col": n6}, "six_col_rows"

    # --- Format 3: fallback general parser (NFKC normalized) ---
    out3, meta3 = parse_content_text(ct, title_n)
    return out3, meta3, "general_ct"


def parse_content_text(ct: str, title: str = "") -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Parse ContentText into per-index {'add': [...], 'remove': [...], 'add_names': [...], 'remove_names': [...]}.

    Handles vertical 4-col tables (either tab-aligned per line or one-cell-per-line) and horizontal index-keyed rows.
    Never includes 备选名单 or other indices.
    """
    lines = [ln for ln in (ct or "").splitlines()]
    n = len(lines)
    acc: dict[str, dict[str, list[str]]] = {}

    def ensure(key: str) -> dict[str, list[str]]:
        return acc.setdefault(key, {"add": [], "remove": [], "add_names": [], "remove_names": []})

    def add_items(key: str, adds: list[str], rems: list[str], add_nm: list[str] | None = None, rem_nm: list[str] | None = None) -> None:
        d = ensure(key)
        d["add"].extend(adds)
        d["remove"].extend(rems)
        d["add_names"].extend(add_nm or [])
        d["remove_names"].extend(rem_nm or [])

    meta = {"unhandled_target_single_code_lines": [], "name_placeholders": []}
    in_backup = False
    i = 0
    while i < n:
        line = lines[i]
        cl = _norm_txt(line)
        if not cl:
            i += 1
            continue

        # Backup section start or end
        if "备选名单" in cl or (cl.startswith("排序") and "股票代码" in cl):
            in_backup = True
            i += 1
            continue
        if in_backup:
            # backup ends when a new non-backup heading or 落款 appears
            if ("中证指数有限公司" in cl and len(cl) < 20) or ("调整名单" in cl and "备选" not in cl):
                in_backup = False
            else:
                i += 1
                continue

        # Detect vertical section heading on this line (short heading or line containing heading phrase)
        sec_key = None
        is_sec_heading = False
        if len(cl) < 45 or "名单" in cl[:25]:
            if ("沪深300" in cl) and ("香港" not in cl) and not any(b in cl for b in ("行业", "风格", "价值", "成长", "精明", "主题", "原材料")) and ("样本" in cl or "名单" in cl or "调整" in cl):
                if "中证500" not in cl or "沪深300指数样本" in cl:
                    sec_key = "hs300"
                    is_sec_heading = True
            if sec_key is None and ("中证500" in cl) and ("香港" not in cl) and not any(b in cl for b in ("行业", "质量", "成长", "价值", "等权")) and ("样本" in cl or "名单" in cl or "调整" in cl):
                if "沪深300" not in cl:
                    sec_key = "zz500"
                    is_sec_heading = True
            # Horizontal header line for index-name-keyed table (指数简称 / 指数名称 + 调入/纳入 + 调出/删除)
            if sec_key is None and ("指数简称" in cl or "指数名称" in cl or "指数代码" in cl) and ("股票代码" in cl or (i + 1 < n and "股票代码" in _norm_txt(lines[i + 1])) or (i + 2 < n and "股票代码" in _norm_txt(lines[i + 2]))):
                # Parse horizontal block below header
                hdr_all = cl + _norm_txt(lines[i + 1] if i + 1 < n else "") + _norm_txt(lines[i + 2] if i + 2 < n else "")
                first_add = min([p for p in (hdr_all.find("调入"), hdr_all.find("纳入")) if p >= 0], default=10**6)
                first_rem = min([p for p in (hdr_all.find("调出"), hdr_all.find("删除")) if p >= 0], default=10**6)
                add_first = first_add < first_rem
                # Advance past header lines (skip lines containing header tokens, up to 4 lines)
                j = i
                hdr_lines_used = 0
                while j < n and hdr_lines_used < 4:
                    lj = _norm_txt(lines[j])
                    if any(k in lj for k in ("指数简称", "指数名称", "指数代码", "股票代码", "股票名称")) or lj in ("调出", "调入", "纳入", "删除"):
                        j += 1
                        hdr_lines_used += 1
                        continue
                    break
                # Collect flat tokens for horizontal block up to footer or next backup/vertical heading
                htokens: list[str] = []
                k = i
                while k < n and len(htokens) < 8000:
                    cl_k = _norm_txt(lines[k])
                    if "中证指数有限公司" in cl_k and len(cl_k) < 25:
                        break
                    if "备选" in cl_k and len(cl_k) < 30:
                        break
                    htokens.extend(_tokenize_line(lines[k]))
                    k += 1

                def _is_index_label(tok_s: str) -> tuple[bool, str | None, int]:
                    cs = _norm_txt(tok_s)
                    key_t = exact_index_key(cs)
                    if key_t is not None:
                        return True, key_t, 1
                    # combined numeric index code + name handled outside (needs 2 tokens)
                    if cs in ("000300", "000905", "399905"):
                        return True, cs, 1
                    if ("证券" in cs) or ("银行" in cs):
                        return False, None, 0
                    if cs in KNOWN_OTHER_INDEX_HEADS:
                        return True, cs, 1
                    if re.fullmatch(r"(?:中证|沪深|上证)\S{1,6}", cs):
                        return True, cs, 1
                    return False, None, 0

                p = 0
                L = len(htokens)
                consumed_until = 0
                while p < L:
                    tok_p = htokens[p]
                    is_lbl, lbl_val, _ = _is_index_label(tok_p)
                    # Handle "000300" numeric token followed by "沪深300" name token
                    if tok_p in ("000300", "000905", "399905") and p + 1 < L:
                        key_num = exact_index_key(htokens[p + 1])
                        k0 = 2
                        lbl_key = key_num if key_num else ("skip_num", htokens[p + 1])
                    elif is_lbl:
                        key_num = exact_index_key(tok_p)
                        k0 = 1
                        lbl_key = key_num if key_num else ("skip_lbl", lbl_val)
                    else:
                        p += 1
                        continue
                    if p + k0 + 3 >= L:
                        break
                    cA, nA, cB, nB = htokens[p + k0], htokens[p + k0 + 1], htokens[p + k0 + 2], htokens[p + k0 + 3]
                    if _is_code_dash(cA) and _is_code_dash(cB):
                        if isinstance(lbl_key, str) and lbl_key in ("hs300", "zz500"):
                            a_c = cA if add_first else cB
                            r_c = cB if add_first else cA
                            a_n = nA if add_first else nB
                            r_n = nB if add_first else nA
                            adds_l = [a_c] if _is6(a_c) else []
                            rems_l = [r_c] if _is6(r_c) else []
                            an_l = [a_n] if (not _is6(a_c) and a_n and a_n not in ("-", "—")) else []
                            rn_l = [r_n] if (not _is6(r_c) and r_n and r_n not in ("-", "—")) else []
                            add_items(lbl_key, adds_l, rems_l, an_l, rn_l)
                        p += k0 + 4
                        continue
                    p += 1
                i = max(k, i + 1)
                continue

        if is_sec_heading and sec_key is not None:
            # Collect tokens of following lines until next heading / footer / backup
            toks: list[str] = []
            j = i + 1
            while j < n:
                clj = _norm_txt(lines[j])
                if not clj:
                    j += 1
                    continue
                if ("名单" in clj and len(clj) < 45) or ("股票代码" in clj and "股票代码" in toks[-1:] and False):
                    # new section heading (unless still our header block before data)
                    if any(k in clj for k in ("中证", "沪深", "上证", "指数")) and "股票代码" not in clj:
                        break
                if "中证指数有限公司" in clj or clj.startswith("附") and "附件" in clj and len(clj) < 40:
                    break
                if "备选" in clj:
                    break
                toks.extend(_tokenize_line(lines[j]))
                j += 1

            # Find orientation & skip header tokens
            orient_txt = "".join(toks[:16])
            p_rem = min([p for p in (orient_txt.find("调出"), orient_txt.find("删除")) if p >= 0], default=10**6)
            p_add = min([p for p in (orient_txt.find("调入"), orient_txt.find("纳入")) if p >= 0], default=10**6)
            first_rem_col0 = p_rem <= p_add  # col0 = remove by default if 调出 before 调入
            # Skip header tokens up to last header marker among first 12 tokens
            hdr_last = -1
            for k in range(min(12, len(toks))):
                if any(h in toks[k] for h in ("代码", "名称", "名单", "简称")) or toks[k] in ("调出", "调入", "纳入", "删除"):
                    hdr_last = k
            p = hdr_last + 1

            adds: list[str] = []
            rems: list[str] = []
            add_nms: list[str] = []
            rem_nms: list[str] = []
            while p + 3 < len(toks):
                t0, t1, t2, t3 = toks[p], toks[p + 1], toks[p + 2], toks[p + 3]
                if not (_is_code_dash(t0) and _is_code_dash(t2) and (_is6(t0) or _is6(t2))):
                    break
                # Names must not be pure headers
                if any(h in t1 for h in ("名称", "名单")) or any(h in t3 for h in ("名称", "名单")):
                    break
                if first_rem_col0:
                    r, a = (t0 if _is6(t0) else None), (t2 if _is6(t2) else None)
                    rn, an = (None if _is6(t0) else t1), (None if _is6(t2) else t3)
                else:
                    a, r = (t0 if _is6(t0) else None), (t2 if _is6(t2) else None)
                    an, rn = (None if _is6(t0) else t1), (None if _is6(t2) else t3)
                if a:
                    adds.append(a)
                elif an and an not in ("-", "—"):
                    add_nms.append(an)
                if r:
                    rems.append(r)
                elif rn and rn not in ("-", "—"):
                    rem_nms.append(rn)
                p += 4
            if adds or rems or add_nms or rem_nms:
                add_items(sec_key, adds, rems, add_nms, rem_nms)
            i = j
            continue

        i += 1

    # Resolve name placeholders via stock_basic code_name unique match (caller also re-checks)
    out: dict[str, dict[str, Any]] = {}
    for k, v in acc.items():
        adds = sorted(set(v["add"]))
        rems = sorted(set(v["remove"]))
        if len(adds) != len(set(v["add"])) or len(rems) != len(set(v["remove"])):
            meta.setdefault("dup_within_source", []).append(k)
        out[k] = {
            "add": adds,
            "remove": rems,
            "add_names": sorted(set(x for x in v["add_names"] if x)),
            "remove_names": sorted(set(x for x in v["remove_names"] if x)),
        }
    return out, meta


# ---------------------------------------------------------------------------
# PDF table parser via pymupdf (for items with direct official PDF links)
# ---------------------------------------------------------------------------


def parse_pdf_bytes_tables(pdf_bytes: bytes) -> dict[str, dict[str, Any]]:
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    out: dict[str, dict[str, set]] = {}
    active_key: str | None = None
    in_backup = False
    add_c, rem_c = 2, 0  # default after seeing header

    for page in doc:
        tf = page.find_tables()
        tables = sorted(tf.tables, key=lambda t: (round(t.bbox[1], 1), round(t.bbox[0], 1)))
        for t in tables:
            arr = t.extract()
            if not arr:
                continue
            above = page.get_text("text", clip=pymupdf.Rect(0, 0, page.rect.width, t.bbox[1]))
            alines = [ln.strip() for ln in above.splitlines() if ln.strip()]
            last_line = _norm_txt(alines[-1]) if alines else ""

            # Heading detection from last non-empty line above table
            if "备选名单" in last_line or ("排序" in last_line and "代码" in last_line):
                in_backup = True
                active_key = None
                continue
            if in_backup:
                # stays in backup unless a brand-new non-backup heading appears
                if last_line and "备选" not in last_line and ("名单" in last_line or "样本" in last_line):
                    in_backup = False
                else:
                    continue

            if last_line:
                # Is it an index adjustment heading?
                if "名单" in last_line or "调整" in last_line or last_line.endswith("："):
                    # Determine if heading targets hs300, zz500, or another index
                    tmp_key = heading_key_from_pdf_line(last_line)
                    active_key = tmp_key  # may be None for non-target indices (中证1000 etc.)
                    if tmp_key is not None or ("名单" in last_line or "样本" in last_line):
                        # If last_line is a brand new index heading, read orientation from this table's header
                        pass

            if active_key is None:
                continue

            # Check header row presence
            has_hdr = any(any(cell and ("代码" in str(cell)) for cell in row) for row in arr[:3])
            if has_hdr:
                hdr_i = next((i for i in range(min(3, len(arr))) if any(c and "代码" in str(c) for c in arr[i])), 1)
                hrow = arr[hdr_i]
                code_cols = [j for j, c in enumerate(hrow) if c and ("代码" in str(c))]
                if len(code_cols) != 2:
                    active_key = None
                    continue
                c0, c1 = code_cols
                st0 = " ".join(str(arr[r][c0] or "") for r in range(hdr_i))
                st1 = " ".join(str(arr[r][c1] or "") for r in range(hdr_i))
                # merged super-header: if st1 empty (col1 merged from c0? no, here c0/c1 are distinct col indices 0 and 2)
                if ("调入" in st0 or "纳入" in st0) and ("调出" in st1 or "删除" in st1):
                    add_c, rem_c = c1, c0
                elif ("调出" in st0 or "删除" in st0) and ("调入" in st1 or "纳入" in st1):
                    add_c, rem_c = c1, c0
                else:
                    # Handle col 1 of hrow super-header offset: in ['调出名单', None, '调入名单', None], c0=0 c1=2 -> st0 has 调出, st1 has 调入
                    add_c, rem_c = c1, c0
                data_start = hdr_i + 1
            else:
                data_start = 0

            d = out.setdefault(active_key, {"add": set(), "remove": set()})
            for row in arr[data_start:]:
                if not row or len(row) <= max(add_c, rem_c):
                    continue
                acell = str(row[add_c] or "").strip()
                rcell = str(row[rem_c] or "").strip()
                ac = CODE_RE.findall(acell)
                rc = CODE_RE.findall(rcell)
                if ac or rc:
                    d["add"].update(ac)
                    d["remove"].update(rc)
    return {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"]), "add_names": [], "remove_names": []} for k, v in out.items() if (v["add"] or v["remove"])}


def heading_key_from_pdf_line(last_line: str) -> str | None:
    if "备选" in last_line or "香港" in last_line or "港股" in last_line:
        return None
    for bad in ("行业", "风格", "价值", "成长", "质量", "等权", "低波", "红利", "A50", "A100", "A500", "1000", "2000"):
        if bad in last_line:
            return None
    if "沪深300" in last_line and "中证500" not in last_line:
        return "hs300"
    if "中证500" in last_line and "沪深300" not in last_line:
        return "zz500"
    return None


# ---------------------------------------------------------------------------
# Build unified events from all cached sources
# ---------------------------------------------------------------------------


def load_stock_maps() -> tuple[dict[str, str], dict[str, list[str]], dict[str, pd.Timestamp], dict[str, pd.Timestamp]]:
    sb = pd.read_csv(STOCK_BASIC, dtype={"code": str})
    sb["code"] = sb["code"].str.zfill(6)
    frames = [sb]
    nonmain_sb = Path(STOCK_BASIC).parent.parent / "stocks_nonmain" / "stock_basic.csv"
    if nonmain_sb.exists():
        sb2 = pd.read_csv(nonmain_sb, dtype={"code": str})
        sb2["code"] = sb2["code"].str.zfill(6)
        frames.append(sb2)
    all_sb = pd.concat(frames, ignore_index=True).drop_duplicates("code", keep="first")
    code_to_name = dict(zip(all_sb["code"], all_sb["code_name"].astype(str)))
    name_to_codes: dict[str, list[str]] = defaultdict(list)
    for c, nm in code_to_name.items():
        name_to_codes[_norm_txt(nm)].append(c)
    ipo_map: dict[str, pd.Timestamp] = {}
    out_map: dict[str, pd.Timestamp] = {}
    for c, ipo, outd in zip(all_sb["code"], all_sb["ipo_date"], all_sb["out_date"]):
        if pd.notna(ipo) and str(ipo).strip():
            ipo_map[c] = pd.Timestamp(ipo).normalize()
        if pd.notna(outd) and str(outd).strip():
            out_map[c] = pd.Timestamp(outd).normalize()
    return code_to_name, dict(name_to_codes), ipo_map, out_map


def first_tday_on_or_after(ts: pd.Timestamp, cal: np.ndarray) -> pd.Timestamp:
    c = cal.astype("datetime64[ns]")
    idx = int(np.searchsorted(c, np.datetime64(ts.normalize()), side="left"))
    return pd.Timestamp(c[min(idx, len(c) - 1)])


def first_tday_strictly_after(ts: pd.Timestamp, cal: np.ndarray) -> pd.Timestamp:
    c = cal.astype("datetime64[ns]")
    idx = int(np.searchsorted(c, np.datetime64(ts.normalize()), side="right"))
    if idx >= len(c):
        raise ValueError(f"date {ts} beyond calendar end")
    return pd.Timestamp(c[idx])


def extract_expected_counts_from_text(txt_clean: str) -> dict[str, int]:
    t = re.sub(r"\s+", "", txt_clean)
    out: dict[str, int] = {}
    # patterns like 沪深300指数更换18只股票 / 沪深300指数更换30只样本 / 中证500指数更换50只
    for m in re.finditer(r"沪深300(?:指数)?(?:更换|调整)(\d+)只", t):
        out["hs300"] = int(m.group(1))
    for m in re.finditer(r"中证500(?:指数)?(?:更换|调整)(\d+)只", t):
        out["zz500"] = int(m.group(1))
    return out


def resolve_eff_date(ei: dict[str, Any], pub_date: pd.Timestamp, rems: list[str], cal: np.ndarray, out_map: dict[str, pd.Timestamp], txt_clean: str) -> tuple[str, str | None, str | None]:
    """Return (eff_mode_str, eff_tday_iso_or_None, extra_note)."""
    mode = ei["mode"]
    t_norm = _norm_txt(txt_clean)

    # M&A special: 自XX公司上市之日起 (stated_date unknown because new listing)
    m_ipo = re.search(r"自([^，。；]{2,15}?)(?:上市之日|上市日起)", t_norm)
    if m_ipo and ei["mode"] in ("UNKNOWN", "DELIST_DATE"):
        return ("IPO_DATE", None, m_ipo.group(1))

    if mode == "AFTER_CLOSE_NEXT_TDAY":
        st = pd.Timestamp(ei["stated_date"])
        return ("AFTER_CLOSE_NEXT_TDAY", first_tday_strictly_after(st, cal).strftime("%Y-%m-%d"), None)
    if mode == "ON_DATE":
        st = pd.Timestamp(ei["stated_date"])
        return ("ON_DATE", first_tday_on_or_after(st, cal).strftime("%Y-%m-%d"), None)
    if mode == "FIRST_TDAY_OF_MONTH":
        y, m = int(ei["year"]), int(ei["month"])
        c = pd.DatetimeIndex(cal)
        mask = (c.year == y) & (c.month == m)
        if not mask.any():
            return ("ERROR", None, f"no trading days in {y}-{m}")
        return ("FIRST_TDAY_OF_MONTH", pd.Timestamp(c[mask][0]).strftime("%Y-%m-%d"), None)
    if mode == "DELIST_DATE":
        # If text has specific fixed date for joint implementation (如与定期调整一并生效), caller prefers explicit ON_DATE
        out_dates = [out_map[r] for r in rems if r in out_map]
        if out_dates:
            # If all removals share same out_date (or close), use first trading day >= min? For multiple distinct delist dates handle note
            dmax = max(out_dates)
            dmin = min(out_dates)
            note = f"rem out_dates={[d.strftime('%Y-%m-%d') for d in out_dates]}" if dmin != dmax else None
            return ("DELIST_DATE", first_tday_on_or_after(dmax, cal).strftime("%Y-%m-%d"), note)
        return ("DELIST_DATE", None, "no out_date found for removals")
    return (mode, None, ei.get("raw", "")[:80])
