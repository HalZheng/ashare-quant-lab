"""Download and parse official xls/xlsx attachments referenced by cached cnfin details.

Uses production OSS host remap (oss-ch.csindex.com.cn) via urlsplit path, caches locally under
data/em_ref_v1/cnfin/official_xlsx/, parses tables with openpyxl merged-cell grid expansion.

Reproduce: .venv/Scripts/python.exe -u -m aql.data.download_cnfin_xlsx
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import openpyxl
import requests

from .csi_ann_parse import exact_index_key, _codes_in_cell

ROOT = Path(__file__).resolve().parents[3]
CNFIN_DIR = ROOT / "data" / "em_ref_v1" / "cnfin"
DETAILS = CNFIN_DIR / "details"
OUT_DIR = CNFIN_DIR / "official_xlsx"


def xlsx_bytes_to_grid(wb: openpyxl.Workbook, sheet_name: str) -> list[list[str]]:
    ws = wb[sheet_name]
    max_r = ws.max_row
    max_c = ws.max_column
    grid: list[list[str]] = [["" for _ in range(max_c)] for _ in range(max_r)]
    for r in range(1, max_r + 1):
        for c in range(1, max_c + 1):
            v = ws.cell(row=r, column=c).value
            if v is None:
                grid[r - 1][c - 1] = ""
            else:
                s = str(v).strip()
                if s.endswith(".0") and s[:-2].isdigit():
                    s = s[:-2]
                grid[r - 1][c - 1] = s
    for rng in ws.merged_cells.ranges:
        v = grid[rng.min_row - 1][rng.min_col - 1]
        for rr in range(rng.min_row - 1, min(rng.max_row, max_r)):
            for cc in range(rng.min_col - 1, min(rng.max_col, max_c)):
                grid[rr][cc] = v
    return grid


def parse_xlsx_grid(grid: list[list[str]]) -> dict[str, dict[str, list[str]]]:
    """Parse a grid containing 指数代码/指数简称 header row and 调出/调入 (or 纳入/删除) column groups."""
    out: dict[str, dict[str, set[str]]] = {}
    if not grid:
        return out
    # Find header row containing index code/name headers
    hdr_i = None
    for i in range(min(10, len(grid))):
        row = grid[i]
        if any(x == "指数代码" for x in row) and any(x in ("指数简称", "指数名称") for x in row) and any("代码" in x and x != "指数代码" for x in row):
            hdr_i = i
            break
    if hdr_i is None:
        # fallback: find any row containing 股票代码 or 证券代码 twice (vertical style)
        for i in range(min(10, len(grid))):
            cnt = sum(1 for x in grid[i] if x in ("股票代码", "证券代码"))
            if cnt >= 2:
                hdr_i = i
                break
    if hdr_i is None:
        return out

    hrow = grid[hdr_i]
    # Find index code col and index name col (only if present)
    idx_code_col = next((j for j, v in enumerate(hrow) if v == "指数代码"), None)
    idx_name_col = next((j for j, v in enumerate(hrow) if v in ("指数简称", "指数名称")), None)
    sec_code_cols = [j for j, v in enumerate(hrow) if v in ("股票代码", "证券代码")]

    # Determine for each sec_code_col whether it belongs to 调出 or 调入 super-header by scanning columns above hdr_i
    add_cols: list[int] = []
    rem_cols: list[int] = []
    for sc in sec_code_cols:
        supers = [grid[r][sc] for r in range(hdr_i) if sc < len(grid[r]) and grid[r][sc]]
        st = " ".join(supers)
        # Also check adjacent column text (name col shares merged super header already filled by openpyxl merge)
        is_add = ("调入" in st or "纳入" in st) and not ("调出" in st and st.index("调出") < st.index("调入"))
        is_rem = ("调出" in st or "删除" in st)
        if is_rem and not ("调入" in st and st.index("调入") < st.index("调出")):
            rem_cols.append(sc)
        elif "调入" in st or "纳入" in st:
            add_cols.append(sc)
        else:
            # fallback positional: first sec_code col = 调出, second = 调入, extras paired
            pos = sec_code_cols.index(sc)
            if pos % 2 == 1:
                add_cols.append(sc)
            else:
                rem_cols.append(sc)

    data_start = hdr_i + 1
    # Skip secondary subheader row if it still has 股票代码 / 股票名称
    if data_start < len(grid):
        r_next = grid[data_start]
        if sum(1 for x in r_next if x in ("股票代码", "证券代码", "股票名称", "证券简称")) >= 2:
            data_start += 1

    # Case A: has explicit index code/name columns -> filter rows by exact index key
    if idx_code_col is not None or idx_name_col is not None:
        for r in range(data_start, len(grid)):
            row = grid[r]
            ic = row[idx_code_col] if (idx_code_col is not None and idx_code_col < len(row)) else ""
            nm = row[idx_name_col] if (idx_name_col is not None and idx_name_col < len(row)) else ""
            key = exact_index_key(nm, ic)
            if key is None:
                continue
            d = out.setdefault(key, {"add": set(), "remove": set()})
            for ac in add_cols:
                if ac < len(row):
                    for c in _codes_in_cell(row[ac]):
                        d["add"].add(c)
            for rc in rem_cols:
                if rc < len(row):
                    for c in _codes_in_cell(row[rc]):
                        d["remove"].add(c)
    else:
        # Vertical 4-col table: orientation given by add_cols/rem_cols
        if add_cols and rem_cols:
            ac0, rc0 = add_cols[0], rem_cols[0]
            for r in range(data_start, len(grid)):
                row = grid[r]
                if ac0 >= len(row) or rc0 >= len(row):
                    continue
                ac = _codes_in_cell(row[ac0])
                rc = _codes_in_cell(row[rc0])
                if ac or rc:
                    d = out.setdefault("__row_key_needed__", {"add": set(), "remove": set()})
    return {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in out.items() if k != "__row_key_needed__" and (v["add"] or v["remove"])}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fps = sorted(DETAILS.glob("*.json"))
    targets: list[tuple[str, str, str]] = []
    for fp in fps:
        it = json.loads(fp.read_text(encoding="utf-8"))["data"]["data"][0]
        u = str(it.get("AnnouncementLink") or "").strip()
        ul = u.lower().split("?")[0]
        if ul.endswith(".xlsx") or ul.endswith(".xls"):
            ext = ".xlsx" if ul.endswith(".xlsx") else ".xls"
            targets.append((str(it["ID"]), u, ext))

    print(f"Found xlsx/xls attachment links: {len(targets)}", flush=True)
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})

    results: dict[str, Any] = {}
    n_ok, n_dl = 0, 0
    for iid, u, ext in targets:
        local_fp = OUT_DIR / f"{iid}{ext}"
        if not local_fp.exists():
            nu = "https://oss-ch.csindex.com.cn" + quote(urlsplit(u).path, safe="/")
            got = False
            for att in range(3):
                time.sleep(0.2)
                try:
                    r = s.get(nu, timeout=30)
                    if r.status_code == 200 and len(r.content) > 100 and not r.content.startswith(b"<!DOCTYPE"):
                        local_fp.write_bytes(r.content)
                        got = True
                        n_dl += 1
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            if not got:
                results[iid] = {"ok": False, "error": "download_failed", "url": u}
                continue

        try:
            wb = openpyxl.load_workbook(local_fp, data_only=True)
            merged_parsed: dict[str, dict[str, set]] = {}
            sheet_info = []
            for sh in wb.sheetnames:
                if "备选" in str(sh):
                    continue
                grid = xlsx_bytes_to_grid(wb, sh)
                part = parse_xlsx_grid(grid)
                # For multi-sheet add/remove style (sheet names 调入 / 调出), merge by sheet role!
                if "调入" in str(sh) or "纳入" in str(sh):
                    for k, v in part.items():
                        # part may already have add or remove; treat all codes in part as adds if only one side present
                        codes = set(v["add"]) | set(v["remove"])
                        d = merged_parsed.setdefault(k, {"add": set(), "remove": set()})
                        d["add"] |= codes
                elif "调出" in str(sh) or "删除" in str(sh):
                    for k, v in part.items():
                        codes = set(v["add"]) | set(v["remove"])
                        d = merged_parsed.setdefault(k, {"add": set(), "remove": set()})
                        d["remove"] |= codes
                else:
                    for k, v in part.items():
                        d = merged_parsed.setdefault(k, {"add": set(), "remove": set()})
                        d["add"] |= set(v["add"])
                        d["remove"] |= set(v["remove"])
                sheet_info.append({"sheet": sh, "rows": len(grid), "keys_found": list(part.keys())})

            clean = {k: {"add": sorted(v["add"]), "remove": sorted(v["remove"])} for k, v in merged_parsed.items() if v["add"] or v["remove"]}
            results[iid] = {"ok": True, "parsed": clean, "sheets": sheet_info}
            if clean:
                n_ok += 1
                print(f"{iid} xlsx parsed: { {k: (len(v['add']), len(v['remove'])) for k, v in clean.items()} }", flush=True)
        except Exception as e:
            results[iid] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    (OUT_DIR / "xlsx_parsed_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SUMMARY: targets={len(targets)}, new_downloaded={n_dl}, parsed_non_empty={n_ok}, failed={sum(1 for v in results.values() if not v['ok'])}", flush=True)


if __name__ == "__main__":
    main()
