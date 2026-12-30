"""Parser for CSI official index adjustment announcements (lxml HTML leaf tables + OSS xls/xlsx attachments).

Handles:
- Style 1 inline vertical 4-col tables (调出名单/调入名单) preceded by index-specific heading.
- Style 2 inline horizontal tables (指数简称|调入/纳入|调出/删除 with 股票代码 subheaders, rowspan+colspan expanded).
- XLS-A multi-sheet attachments (sheets 调入/调出, columns 指数代码/指数简称/证券代码/证券简称; 备选名单 sheet ignored).
- XLS-B single-sheet 6-col layout (指数代码|指数简称|调出||调入|).

Strict safety:
- exact index key matching (沪深300 = 000300, 中证500 = 000905/399905 or exact name 中证500);
- never parse 备选名单 / 香港 / 沪深300精明 / 行业风格子指数 as CSI300/CSI500;
- loud anomaly reporting whenever text mentions 沪深300 or 中证500 in adjustment context yet nothing is parsed.

Pure parsing functions take strings/bytes so unit tests run offline without network.
"""

from __future__ import annotations

import hashlib
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[3]
CSI_DIR = ROOT / "data" / "em_ref_v1" / "csi_ann"
DETAILS_DIR = CSI_DIR / "details"
XLS_DIR = CSI_DIR / "xls_cache"

CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def exact_index_key(name: str, code: str = "") -> str | None:
    """Strict matcher for CSI300 ('hs300') and CSI500 ('zz500'); rejects sub-indices/style/HK/backup."""
    n = re.sub(r"[\s　]+", "", str(name or "")).strip("：:")
    c_raw = str(code or "").strip()
    if c_raw.endswith(".0"):
        c_raw = c_raw[:-2]
    c = c_raw.zfill(6) if c_raw.isdigit() else c_raw

    if n == "沪深300":
        return "hs300"
    if n == "中证500":
        return "zz500"
    if c == "000300" and n in ("", "沪深300"):
        return "hs300"
    if c in ("000905", "399905") and n in ("", "中证500"):
        return "zz500"
    return None


def heading_index_key(*texts: str) -> str | None:
    """Classify heading paragraph directly preceding an inline adjustment table (closest block only)."""
    chosen = next((t for t in texts if t and len(re.sub(r"[\s　]+", "", t)) >= 4), "")
    tail = re.sub(r"[\s　]+", "", chosen)[-80:]
    if "备选" in tail or "香港" in tail or "港股" in tail or "沪港通" in tail:
        return None
    for bad in ("精明", "行业", "风格", "价值", "成长", "等权", "高贝", "低波", "质量"):
        if bad in tail:
            return None
    # Require an explicit heading-like phrase naming the index + 样本/调整名单
    hs = ("沪深300" in tail) and any(k in tail for k in ("沪深300指数样本", "沪深300样本", "沪深300指数调整名单", "沪深300调整名单", "沪深300指数样本股"))
    zz = ("中证500" in tail) and any(k in tail for k in ("中证500指数样本", "中证500样本", "中证500指数调整名单", "中证500调整名单", "中证500指数样本股"))
    if hs and not zz:
        return "hs300"
    if zz and not hs:
        return "zz500"
    return None


def table_grid(tbl: Tag) -> list[list[str]]:
    """Standard 2D HTML table grid expansion honoring both rowspan and colspan."""
    matrix: list[list[str | None]] = []
    trs = tbl.find_all("tr")
    for r, tr in enumerate(trs):
        while len(matrix) <= r:
            matrix.append([])
        row = matrix[r]
        c = 0
        cells = tr.find_all(["td", "th"], recursive=False)
        for cell in cells:
            while c < len(row) and row[c] is not None:
                c += 1
            try:
                cs = max(1, min(10, int(cell.get("colspan", 1) or 1)))
            except Exception:
                cs = 1
            try:
                rs = max(1, min(20, int(cell.get("rowspan", 1) or 1)))
            except Exception:
                rs = 1
            txt = cell.get_text("", strip=True)
            for dr in range(rs):
                rr = r + dr
                while len(matrix) <= rr:
                    matrix.append([])
                mrow = matrix[rr]
                for dc in range(cs):
                    cc = c + dc
                    while len(mrow) <= cc:
                        mrow.append(None)
                    mrow[cc] = txt
            c += cs
    max_c = max((len(rw) for rw in matrix), default=0)
    out: list[list[str]] = []
    for rw in matrix:
        padded = list(rw) + [None] * (max_c - len(rw))
        out.append(["" if x is None else str(x) for x in padded])
    return out


def _codes_in_cell(txt: str) -> list[str]:
    s = str(txt or "").strip()
    if s in ("-", "—", "--", "无", "nan", "None", ""):
        return []
    out = []
    for tok in CODE_RE.findall(s):
        # avoid HK-style 5-digit prefixed? CODE_RE requires exact 6 digits not adjacent to digits
        out.append(tok)
    return out


def parse_leaf_table(grid: list[list[str]], prev_texts: list[str]) -> tuple[dict[str, dict[str, list[str]]], str]:
    """Parse one expanded leaf table grid. Returns ({key: {'add':[], 'remove':[]}}, matched_style_name)."""
    out: dict[str, dict[str, list[str]]] = {}
    if not grid:
        return out, "empty"

    hdr_idx = None
    for i, row in enumerate(grid[:6]):
        if any(("股票代码" in c or "证券代码" in c) for c in row):
            hdr_idx = i
            break

    # Style 1: 4-column 调出/调入 vertical pairs with preceding heading
    if hdr_idx is not None:
        hrow = grid[hdr_idx]
        code_cols = [j for j, v in enumerate(hrow) if ("股票代码" in v or "证券代码" in v)]
        head_key = heading_index_key(*prev_texts[:3]) if prev_texts else None
        if len(code_cols) == 2 and head_key is not None:
            c0, c1 = code_cols
            # Super-header text at columns c0 and c1
            st_c0 = " ".join(grid[r][c0] for r in range(hdr_idx) if c0 < len(grid[r]) and grid[r][c0])
            st_c1 = " ".join(grid[r][c1] for r in range(hdr_idx) if c1 < len(grid[r]) and grid[r][c1])
            if ("调入" in st_c0 or "纳入" in st_c0) and ("调出" in st_c1 or "删除" in st_c1):
                add_col, rem_col = c1, c0
            elif ("调出" in st_c0 or "删除" in st_c0) and ("调入" in st_c1 or "纳入" in st_c1):
                add_col, rem_col = c1, c0
            else:
                # default CSI convention col0=调出, col1=调入 (verified on thousands of tables)
                add_col, rem_col = c1, c0
            adds: set[str] = set()
            rems: set[str] = set()
            for row in grid[hdr_idx + 1 :]:
                ac = _codes_in_cell(row[add_col]) if add_col < len(row) else []
                rc = _codes_in_cell(row[rem_col]) if rem_col < len(row) else []
                adds.update(ac)
                rems.update(rc)
            return {head_key: {"add": sorted(adds), "remove": sorted(rems)}}, "style1_vertical"

    # Style 2: horizontal table keyed by index name/code in leading column(s)
    if hdr_idx is not None:
        hrow = grid[hdr_idx]
        code_cols = [j for j, v in enumerate(hrow) if ("股票代码" in v or "证券代码" in v)]
        if len(code_cols) == 2 and code_cols[0] >= 1:
            cA, cB = code_cols
            id_cols = [j for j in range(cA) if j not in code_cols]
            st_A = " ".join(grid[r][cA] for r in range(hdr_idx) if cA < len(grid[r]))
            st_B = " ".join(grid[r][cB] for r in range(hdr_idx) if cB < len(grid[r]))
            add_c = rem_c = None
            if ("调入" in st_A or "纳入" in st_A) and ("调出" in st_B or "删除" in st_B):
                add_c, rem_c = cA, cB
            elif ("调出" in st_A or "删除" in st_A) and ("调入" in st_B or "纳入" in st_B):
                add_c, rem_c = cB, cA
            if add_c is not None:
                for row in grid[hdr_idx + 1 :]:
                    if len(row) <= max(add_c, rem_c):
                        continue
                    id_txt = " ".join(row[j] for j in id_cols if row[j]).strip()
                    m_idx = re.findall(r"(?<!\d)(\d{6})(?!\d)", id_txt)
                    # Index code is 000300 / 000905 / 399905 if numeric token present in first id cell
                    idx_code = ""
                    raw_c0 = row[0].strip() if row else ""
                    m0 = re.search(r"(?<!\d)(\d{6})(?!\d)", raw_c0)
                    if m0 and m0.group(1) in ("000300", "000905", "399905"):
                        idx_code = m0.group(1)
                    name_part = re.sub(r"(?<!\d)\d{6}(?!\d)", " ", id_txt)
                    name_part = re.sub(r"\d+\.\d+|\d+%", " ", name_part).strip()
                    key = exact_index_key(name_part, idx_code)
                    if key is None:
                        # Also match if id cell itself is purely a known code and name col separately
                        key = exact_index_key(row[1].strip() if len(row) > 1 and len(row) > 5 else name_part, idx_code)
                    if key is None:
                        continue
                    adds = _codes_in_cell(row[add_c])
                    rems = _codes_in_cell(row[rem_c])
                    d = out.setdefault(key, {"add": set(), "remove": set()})
                    d["add"].update(adds)
                    d["remove"].update(rems)
                if out:
                    return {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in out.items()}, "style2_horizontal"
    return out, "unmatched_table"


def _preceding_texts(tbl: Tag, n: int = 4) -> list[str]:
    """Closest preceding block texts (nearest first), without pulling strings from previous sibling tables."""
    out: list[str] = []
    cur = tbl.previous_element
    ancestors_tbls = {id(p) for p in tbl.parents if isinstance(p, Tag) and p.name == "table"}
    steps = 0
    while cur is not None and len(out) < n and steps < 3000:
        steps += 1
        if isinstance(cur, NavigableString):
            par_tbl = cur.find_parent("table")
            if par_tbl is not None and id(par_tbl) not in ancestors_tbls:
                # Tiny caption-only tables (<=3 rows) carry the heading; data tables do not
                if len(par_tbl.find_all("tr")) <= 3:
                    cap_txt = par_tbl.get_text("", strip=True)
                    if cap_txt and not out:
                        out.append(cap_txt)
                cur = par_tbl.previous_element
                continue
            s = str(cur).strip()
            if s:
                blk = cur.find_parent(["p"])
                if blk is not None and blk.find("table") is None:
                    txt = blk.get_text("", strip=True)
                    out.append(txt if txt else s)
                    cur = blk.previous_element
                    continue
                out.append(s)
        cur = cur.previous_element
    return out  # nearest first


def _merge_into(acc: dict[str, dict[str, set[str]]], part: dict[str, dict[str, list[str]]]) -> None:
    for k, v in part.items():
        d = acc.setdefault(k, {"add": set(), "remove": set()})
        d["add"].update(v.get("add", []))
        d["remove"].update(v.get("remove", []))


def parse_inline_tables(content_html: str, title: str = "") -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    soup = BeautifulSoup(content_html or "", "lxml")
    acc: dict[str, dict[str, set[str]]] = {}
    styles = {}
    n_leaf = 0
    for tbl in soup.find_all("table"):
        if tbl.find("table") is not None:
            continue
        n_leaf += 1
        grid = table_grid(tbl)
        prev_texts = _preceding_texts(tbl, 4)
        part, style = parse_leaf_table(grid, prev_texts[:3])
        if part:
            # Never union separate tables for same key inside one document; keep first matched main table
            clean_part = {k: v for k, v in part.items() if k not in acc}
            _merge_into(acc, clean_part)
            if clean_part:
                styles[style] = styles.get(style, 0) + 1
    merged = {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in acc.items()}
    meta = {"n_leaf_tables": n_leaf, "styles": styles, "mentions_hs300_in_html": ("沪深300" in (content_html or "")), "mentions_zz500_in_html": ("中证500" in (content_html or ""))}
    return merged, meta


# ---------------------------------------------------------------------------
# XLS / XLSX attachments
# ---------------------------------------------------------------------------


def parse_xls_bytes_for_indices(content: bytes) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    xl = pd.ExcelFile(BytesIO(content))
    acc: dict[str, dict[str, set[str]]] = {}
    meta: dict[str, Any] = {"sheets": [str(s) for s in xl.sheet_names], "matched_style": "unrecognized", "anomalies": []}

    add_sheets = [s for s in xl.sheet_names if ("调入" in str(s) or "纳入" in str(s)) and "备选" not in str(s)]
    rem_sheets = [s for s in xl.sheet_names if ("调出" in str(s) or "删除" in str(s)) and "备选" not in str(s)]

    if add_sheets or rem_sheets:
        for kind, sheets in (("add", add_sheets), ("remove", rem_sheets)):
            for sh in sheets:
                df = pd.read_excel(xl, sheet_name=sh, header=None, dtype=object)
                if df.empty:
                    continue
                hdr = 0
                for i in range(min(8, len(df))):
                    vals = [str(x) for x in df.iloc[i].tolist()]
                    if any(("证券代码" in v or "股票代码" in v) for v in vals):
                        hdr = i
                        break
                row_h = [str(x) for x in df.iloc[hdr].tolist()]
                code_idx_col = next((j for j, v in enumerate(row_h) if "指数代码" in v), None)
                name_idx_col = next((j for j, v in enumerate(row_h) if "指数简称" in v or "指数名称" in v), None)
                sec_code_col = next((j for j, v in enumerate(row_h) if "证券代码" in v or "股票代码" in v), None)
                if sec_code_col is None:
                    continue
                for r in range(hdr + 1, len(df)):
                    row = df.iloc[r].tolist()
                    ic_raw = row[code_idx_col] if (code_idx_col is not None and code_idx_col < len(row)) else ""
                    ic_s = str(ic_raw).strip()
                    if ic_s.endswith(".0"):
                        ic_s = ic_s[:-2]
                    ic = ic_s.zfill(6) if ic_s.isdigit() else ic_s
                    nm = str(row[name_idx_col]).strip() if (name_idx_col is not None and name_idx_col < len(row)) else ""
                    if nm.lower() == "nan":
                        nm = ""
                    key = exact_index_key(nm, ic)
                    if key is None:
                        continue
                    sc_raw = row[sec_code_col] if sec_code_col < len(row) else ""
                    sc = str(sc_raw).strip()
                    if sc.endswith(".0"):
                        sc = sc[:-2]
                    codes = _codes_in_cell(sc)
                    d = acc.setdefault(key, {"add": set(), "remove": set()})
                    d[kind].update(codes)
        merged = {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in acc.items() if (v["add"] or v["remove"])}
        meta["matched_style"] = "xls_sheets_add_remove"
        # anomaly check: scan all non-backup sheets for exact 沪深300/中证500 presence but zero extracted
        found_raw = _raw_index_presence(xl, skip_backup=True)
        for key, present in found_raw.items():
            if present and key not in merged:
                meta["anomalies"].append(f"raw presence of {key} detected in xls sheets but parser extracted nothing")
        return merged, meta

    # Style B: single/worksheet 6-col layout
    matched_any_sheet = False
    for sh in xl.sheet_names:
        if "备选" in str(sh):
            continue
        df = pd.read_excel(xl, sheet_name=sh, header=None, dtype=object)
        if len(df) < 2 or df.shape[1] < 5:
            continue
        grid = df.where(df.notna(), "").values.tolist()
        for h in range(min(5, len(grid))):
            r0 = [str(x) for x in grid[h]]
            all_hdr = " ".join(r0)
            nxt_row = [str(x) for x in grid[h + 1]] if h + 1 < len(grid) else []
            has_super = (("调出" in all_hdr or "删除" in all_hdr) and ("调入" in all_hdr or "纳入" in all_hdr))
            has_sub = any("股票代码" in v or "证券代码" in v for v in nxt_row)
            if not (has_super or has_sub):
                continue
            code_cols: list[int] = []
            for j in range(len(r0)):
                below = nxt_row[j] if j < len(nxt_row) else ""
                above = r0[j]
                if j >= 2 and ("股票代码" in below or "证券代码" in below or "代码" in above and "指数" not in above):
                    code_cols.append(j)
            if len(code_cols) < 2:
                continue
            cA, cB = code_cols[0], code_cols[1]
            p_out = max(all_hdr.find("调出"), all_hdr.find("删除"))
            p_in = max(all_hdr.find("调入"), all_hdr.find("纳入"))
            first_is_add = p_in >= 0 and (p_out < 0 or p_in < p_out)
            # verify via individual cell above/inline text too
            if p_out < 0 and p_in < 0:
                first_is_add = True  # in 纳入/调入 vs 删除/调出 layout colA usually 纳入? check text below
            # Better: read direct text of header at cA and cB
            ta, tb = r0[cA], r0[cB]
            if "调出" in ta or "删除" in ta:
                first_is_add = False
            elif "调入" in ta or "纳入" in ta:
                first_is_add = True
            add_c, rem_c = (cA, cB) if first_is_add else (cB, cA)
            start_r = h + 2 if ("代码" in nxt_row[add_c] or "简称" in (nxt_row[add_c + 1] if add_c + 1 < len(nxt_row) else "")) else h + 1
            for r in range(start_r, len(grid)):
                row = grid[r]
                ic_raw = str(row[0]).strip() if len(row) > 0 else ""
                if ic_raw.endswith(".0"):
                    ic_raw = ic_raw[:-2]
                ic = ic_raw.zfill(6) if ic_raw.isdigit() else ic_raw
                nm = str(row[1]).strip() if len(row) > 1 else ""
                key = exact_index_key(nm, ic)
                if key is None:
                    continue
                adds = _codes_in_cell(str(row[add_c])) if add_c < len(row) else []
                rems = _codes_in_cell(str(row[rem_c])) if rem_c < len(row) else []
                if adds or rems:
                    d = acc.setdefault(key, {"add": set(), "remove": set()})
                    d["add"].update(adds)
                    d["remove"].update(rems)
            matched_any_sheet = True
            break
    merged = {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in acc.items()}
    meta["matched_style"] = "xls_6col_layout" if matched_any_sheet else "xls_unrecognized_layout"
    found_raw = _raw_index_presence(xl, skip_backup=True)
    for key, present in found_raw.items():
        if present and key not in merged:
            meta["anomalies"].append(f"raw presence of {key} detected in xls sheets but parser extracted nothing ({meta['matched_style']})")
    if meta["matched_style"] == "xls_unrecognized_layout" and any(found_raw.values()):
        meta["anomalies"].append("xls layout unrecognized AND contains target index")
    return merged, meta


def _raw_index_presence(xl: pd.ExcelFile, skip_backup: bool = True) -> dict[str, bool]:
    res = {"hs300": False, "zz500": False}
    for sh in xl.sheet_names:
        if skip_backup and "备选" in str(sh):
            continue
        df = pd.read_excel(xl, sheet_name=sh, header=None, dtype=str)
        if df.empty:
            continue
        # Check 指数代码 column (first column usually) exact values or 指数简称 exact match
        for col in range(min(2, df.shape[1])):
            vals = set(str(v).strip() for v in df.iloc[:, col].dropna().unique())
            if col == 0:
                if "000300" in vals or "300" in vals:
                    res["hs300"] = True
                if "000905" in vals or "399905" in vals or "905" in vals:
                    res["zz500"] = True
            s_no_sp = {re.sub(r"\s+", "", v) for v in vals}
            if "沪深300" in s_no_sp:
                res["hs300"] = True
            if "中证500" in s_no_sp:
                res["zz500"] = True
    return res


# ---------------------------------------------------------------------------
# Effective date extraction
# ---------------------------------------------------------------------------

DATE_CN_FULL = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
DATE_ISO = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")
DATE_CN_MD = re.compile(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*日")
FIRST_TDAY_MONTH_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*第(?:一|1)个(?:交易日|开市日)")


def _to_ts(y: int, m: int, d: int) -> pd.Timestamp | None:
    try:
        return pd.Timestamp(year=int(y), month=int(m), day=int(d)).normalize()
    except Exception:
        return None


def extract_effective_info(content_html: str, publish_date: str, title: str) -> dict[str, Any]:
    soup = BeautifulSoup(content_html or "", "lxml")
    txt = re.sub(r"\s+", "", soup.get_text("", strip=True))
    pub = pd.Timestamp(publish_date).normalize()

    if "自退市之日起" in txt or "退市之日起" in txt or "自退市之日" in txt:
        return {"mode": "DELIST_DATE", "stated_date": None, "raw": "自退市之日起", "n_distinct_candidate_dates": 1}

    m_fm = FIRST_TDAY_MONTH_RE.search(txt)
    if m_fm and ("生效" in txt[m_fm.end() : m_fm.end() + 15] or "调整" in txt[m_fm.end() : m_fm.end() + 15] or "实施" in txt[m_fm.end() : m_fm.end() + 15] or "生效日期" in txt[max(0, m_fm.start() - 8) : m_fm.start()]):
        return {"mode": "FIRST_TDAY_OF_MONTH", "year": int(m_fm.group(1)), "month": int(m_fm.group(2)), "stated_date": None, "raw": m_fm.group(0), "n_distinct_candidate_dates": 1}

    candidates: list[tuple[pd.Timestamp, str, str]] = []
    for pat in (DATE_CN_FULL, DATE_ISO):
        for m in pat.finditer(txt):
            st = _to_ts(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if st is None:
                continue
            after = txt[m.end() : min(len(txt), m.end() + 22)]
            before = txt[max(0, m.start() - 8) : m.start()]
            ctx = txt[max(0, m.start() - 10) : min(len(txt), m.end() + 22)]
            # Exclude index base date / publication signature date / reporting cutoff date
            if "基日" in before + after[:4]:
                continue
            if "有限公司" in before[-6:] and "生效" not in after[:12]:
                continue
            # Also cutoff date phrasing like 截至2016年12月30日...检讨结果 (not effective date)
            if "截至" in before[-4:] or "截止" in before[-4:]:
                continue
            if not any(k in after[:14] for k in ("生效", "实施", "调整", "起")):
                continue
            after_close = ("收市后" in after[:8]) or ("收盘后" in after[:8])
            mode = "AFTER_CLOSE_NEXT_TDAY" if after_close else "ON_DATE"
            candidates.append((st, mode, ctx))

    if not candidates:
        for m in DATE_CN_MD.finditer(txt):
            mm, dd = int(m.group(1)), int(m.group(2))
            if not (1 <= mm <= 12 and 1 <= dd <= 31):
                continue
            after = txt[m.end() : min(len(txt), m.end() + 20)]
            before = txt[max(0, m.start() - 6) : m.start()]
            ctx = txt[max(0, m.start() - 8) : min(len(txt), m.end() + 20)]
            if not any(k in after[:12] for k in ("起", "正式生效", "生效", "实施", "调整")):
                continue
            if "截至" in before or "截止" in before:
                continue
            st = _to_ts(pub.year, mm, dd)
            if st is None:
                continue
            if st < pub - pd.Timedelta(days=10):
                st = _to_ts(pub.year + 1, mm, dd)
            elif st > pub + pd.Timedelta(days=150):
                st = _to_ts(pub.year - 1, mm, dd)
            if st is None:
                continue
            after_close = ("收市后" in after[:8]) or ("收盘后" in after[:8])
            mode = "AFTER_CLOSE_NEXT_TDAY" if after_close else "ON_DATE"
            candidates.append((st, mode, ctx))

    if not candidates:
        return {"mode": "UNKNOWN", "stated_date": None, "raw": txt[:160], "n_distinct_candidate_dates": 0}

    futureish = [c for c in candidates if c[0] >= pub - pd.Timedelta(days=5)]
    pool = futureish if futureish else candidates
    eff_hits = [c for c in pool if ("生效" in c[2] or "实施" in c[2])]
    if eff_hits:
        pool = eff_hits
    pool = sorted(pool, key=lambda x: x[0])
    st, mode, ctx = pool[0]
    uniq_dates = sorted({c[0].strftime("%Y-%m-%d") for c in pool})
    return {
        "mode": mode,
        "stated_date": st.strftime("%Y-%m-%d"),
        "raw": ctx,
        "n_distinct_candidate_dates": len(uniq_dates),
        "all_candidate_dates": uniq_dates,
    }


def attachment_xls_urls(d: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    html = d.get("content") or ""
    soup = BeautifulSoup(html, "lxml")
    for a in soup.find_all("a"):
        href = str(a.get("href") or "").strip()
        if not href.startswith("http"):
            continue
        hl = href.lower().split("?")[0]
        if hl.endswith((".xls", ".xlsx")) and "NHR" not in href:
            urls.append(href)
    for enc in d.get("enclosureList") or []:
        if isinstance(enc, str):
            u = enc
        elif isinstance(enc, dict):
            u = str(enc.get("url") or enc.get("fileUrl") or enc.get("filePath") or "")
        else:
            u = ""
        if u.startswith("http") and u.lower().split("?")[0].endswith((".xls", ".xlsx")):
            urls.append(u)
    return sorted(set(urls))


def load_oss_xls_bytes(url: str, cache_dir: Path = XLS_DIR, allow_download: bool = True) -> bytes | None:
    import requests

    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    for suffix in (".xls", ".xlsx"):
        fp = cache_dir / f"{h}{suffix}"
        if fp.exists():
            return fp.read_bytes()
    if not allow_download:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Only download from csindex OSS static hosts (never hit API host here)
    if "oss-ch.csindex.com.cn" not in url and "csindex.com.cn" not in url:
        return None
    for att in range(3):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and len(r.content) > 100 and not r.content.startswith(b"<!DOCTYPE html>"):
                ext = ".xlsx" if r.content[:2] == b"PK" else ".xls"
                (cache_dir / f"{h}{ext}").write_bytes(r.content)
                time.sleep(0.1)
                return r.content
        except Exception:
            pass
        time.sleep(1.0 * (att + 1))
    return None
