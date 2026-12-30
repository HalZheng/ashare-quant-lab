"""Unit tests for csi_ann_parse.py (pure offline fixtures, no network)."""

from __future__ import annotations

from io import BytesIO

import pandas as pd

from aql.data.csi_ann_parse import (
    extract_effective_info,
    parse_inline_tables,
    parse_xls_bytes_for_indices,
)


def test_inline_horizontal_rowspan_colspan():
    html = """
    <body><p>根据规则自2011年3月1日起调整：</p>
    <table><tr><td colspan="2"><table>
      <tr><td rowspan="2">指数简称</td><td colspan="2">调入</td><td colspan="2">调出</td></tr>
      <tr><td>股票代码</td><td>股票名称</td><td>股票代码</td><td>股票名称</td></tr>
      <tr><td>中证500</td><td>002428</td><td>云南锗业</td><td>600553</td><td>太行水泥</td></tr>
      <tr><td>中证800</td><td>002428</td><td>云南锗业</td><td>600553</td><td>太行水泥</td></tr>
      <tr><td>沪深300</td><td>601288</td><td>农业银行</td><td>600685</td><td>广船国际</td></tr>
    </table></td></tr></table>
    </body>
    """
    m, meta = parse_inline_tables(html)
    assert m["zz500"] == {"add": ["002428"], "remove": ["600553"]}
    assert m["hs300"] == {"add": ["601288"], "remove": ["600685"]}
    assert "中证800" not in m


def test_inline_vertical_and_backup_excluded():
    html = """
    <p>沪深300指数样本股调整名单</p>
    <table>
      <tr><td colspan="2">调出名单</td><td colspan="2">调入名单</td></tr>
      <tr><td>股票代码</td><td>股票名称</td><td>股票代码</td><td>股票名称</td></tr>
      <tr><td>002275</td><td>桂林三金</td><td>601688</td><td>华泰证券</td></tr>
    </table>
    <p>中证500指数样本调整名单：</p>
    <table>
      <tr><td colspan="2">调出名单</td><td colspan="2">调入名单</td></tr>
      <tr><td>股票代码</td><td>股票名称</td><td>股票代码</td><td>股票名称</td></tr>
      <tr><td>000008</td><td>神州高铁</td><td>000671</td><td>阳光城</td></tr>
    </table>
    <p>沪深300指数备选名单：</p>
    <table>
      <tr><td>排序</td><td>证券代码</td><td>证券名称</td></tr>
      <tr><td>1</td><td>600298</td><td>安琪酵母</td></tr>
    </table>
    """
    m, _ = parse_inline_tables(html)
    assert m["hs300"] == {"add": ["601688"], "remove": ["002275"]}
    assert m["zz500"] == {"add": ["000671"], "remove": ["000008"]}
    assert "600298" not in str(m)


def _df_to_xlsx_bytes(sheets: dict[str, list[list]]) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, rows in sheets.items():
            pd.DataFrame(rows).to_excel(writer, sheet_name=name, index=False, header=False)
    return buf.getvalue()


def test_xls_sheet_style():
    b = _df_to_xlsx_bytes(
        {
            "调入": [["指数代码", "指数简称", "证券代码", "证券简称"], ["000300", "沪深300", "600519", "贵州茅台"], ["000905", "中证500", "002001", "新和成"], ["000300", "沪深300", "600000", "浦发银行"]],
            "调出": [["指数代码", "指数简称", "证券代码", "证券简称"], ["000300", "沪深300", "600001", "测试股"], ["000905", "中证500", "600002", "测试股2"]],
            "备选名单": [["指数代码", "指数简称", "排序", "股票代码"], ["000300", "沪深300", 1, "600999"]],
        }
    )
    m, meta = parse_xls_bytes_for_indices(b)
    assert m["hs300"]["add"] == ["600000", "600519"]
    assert m["hs300"]["remove"] == ["600001"]
    assert m["zz500"]["add"] == ["002001"] and m["zz500"]["remove"] == ["600002"]
    assert "600999" not in str(m)
    assert meta["anomalies"] == []


def test_xls_6col_layout():
    b = _df_to_xlsx_bytes(
        {
            "Sheet1": [
                ["指数代码", "指数简称", "调出", None, "调入", None],
                [None, None, "股票代码", "股票名称", "股票代码", "股票名称"],
                ["000300", "沪深300", "000024", "招商地产", "001979", "招商蛇口"],
                ["000905", "中证500", "600100", "某股", "-", "-"],
            ]
        }
    )
    m, meta = parse_xls_bytes_for_indices(b)
    assert m["hs300"] == {"add": ["001979"], "remove": ["000024"]}
    assert m["zz500"] == {"add": [], "remove": ["600100"]}
    assert meta["anomalies"] == []


def test_effective_date_modes():
    h1 = "<p>决定于2016年6月11日收盘后生效</p>"
    e1 = extract_effective_info(h1, "2016-05-28", "公告")
    assert e1["mode"] == "AFTER_CLOSE_NEXT_TDAY" and e1["stated_date"] == "2016-06-11"

    h2 = "<p>决定于2010年7月1日调整沪深300</p><p>中证指数有限公司2010年6月17日</p>"
    e2 = extract_effective_info(h2, "2010-06-17", "公告")
    assert e2["mode"] == "ON_DATE" and e2["stated_date"] == "2010-07-01"

    h3 = "<p>自7月29日起，对沪深300进行如下调整</p><p>中证指数有限公司2010年7月16日</p>"
    e3 = extract_effective_info(h3, "2010-07-16", "公告")
    assert e3["mode"] == "ON_DATE" and e3["stated_date"] == "2010-07-29"

    h4 = "<p>决定于2013年1月第一个交易日调整沪深300</p>"
    e4 = extract_effective_info(h4, "2012-12-17", "公告")
    assert e4["mode"] == "FIRST_TDAY_OF_MONTH" and e4["year"] == 2013 and e4["month"] == 1

    h5 = "<p>自退市之日起，对中证500作如下调整</p>"
    e5 = extract_effective_info(h5, "2011-02-17", "公告")
    assert e5["mode"] == "DELIST_DATE"

    h6 = "<p>截至2016年12月30日之检讨结果</p><p>中证指数有限公司2016年12月28日</p>"
    e6 = extract_effective_info(h6, "2016-12-28", "公告")
    assert e6["mode"] == "UNKNOWN"
