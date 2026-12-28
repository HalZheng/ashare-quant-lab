# 数据一键体检 v1（SPEC-v1.5 §3.2 / §7.1 R0-3）

- 生成时间：2026-12-28T16:32:46；代码版本：`aql.data.health_check.v1.0.0`
- 复现命令：`.venv/Scripts/python.exe -m aql.data.health_check`（只读，不联网，不改任何数据/冻结文件）
- 结论：**全部通过**（50 项检查，失败 0 项）；耗时 2.02s

## 1. 分组总览

| 分组 | 检查项 | 失败 | 结果 |
|---|---:|---:|---|
| 主板面板 | 12 | 0 | PASS |
| 非主板面板 | 12 | 0 | PASS |
| 退市整理期 overlay | 4 | 0 | PASS |
| 公司行动缓存 | 5 | 0 | PASS |
| 精确成交额缓存 | 9 | 0 | PASS |
| 冻结锚点 | 6 | 0 | PASS |
| 冻结清单 | 2 | 0 | PASS |

## 2. 逐项结果

| 分组 | 检查 | 期望 | 实际 | 结果 |
|---|---|---|---|---|
| 主板面板 | 文件存在 | `True` | `True` | PASS |
| 主板面板 | SHA-256 锚点 | `5241474a42c29b03…` | `5241474a42c29b03…` | PASS |
| 主板面板 | 行数 | `10556018` | `10556018` | PASS |
| 主板面板 | 必需列齐全 | `all required` | `32 cols` | PASS |
| 主板面板 | 股票只数 | `3423` | `3423` | PASS |
| 主板面板 | 日期范围 2010-01-04–2026-12-25 | `2010-01-04..2026-12-25` | `2010-01-04..2026-12-25` | PASS |
| 主板面板 | date 为 datetime 类型（分析代码须转 datetime64[ns]） | `datetime64` | `datetime64[us]` | PASS |
| 主板面板 | flags_ok 比例 ≥ 0.999 | `>=0.999` | `1.0` | PASS |
| 主板面板 | 板块标记一致 | `all main` | `main=10556018/10556018` | PASS |
| 主板面板 | manifest.panel_sha256 一致 | `5241474a42c29b03…` | `5241474a42c29b03…` | PASS |
| 主板面板 | manifest 行数/只数一致 | `10556018/3423` | `10556018/3423` | PASS |
| 主板面板 | manifest.with_flags 与板块一致 | `true` | `True` | PASS |
| 非主板面板 | 文件存在 | `True` | `True` | PASS |
| 非主板面板 | SHA-256 锚点 | `9474246d3cac39cc…` | `9474246d3cac39cc…` | PASS |
| 非主板面板 | 行数 | `3825939` | `3825939` | PASS |
| 非主板面板 | 必需列齐全 | `all required` | `32 cols` | PASS |
| 非主板面板 | 股票只数 | `2079` | `2079` | PASS |
| 非主板面板 | 日期范围 2010-01-04–2026-12-25 | `2010-01-04..2026-12-25` | `2010-01-04..2026-12-25` | PASS |
| 非主板面板 | date 为 datetime 类型（分析代码须转 datetime64[ns]） | `datetime64` | `datetime64[us]` | PASS |
| 非主板面板 | 非主板未启用 flags 标记（预期，仅参考） | `informational` | `0.0` | PASS |
| 非主板面板 | 板块标记一致 | `all non-main` | `main=0/3825939` | PASS |
| 非主板面板 | manifest.panel_sha256 一致 | `9474246d3cac39cc…` | `9474246d3cac39cc…` | PASS |
| 非主板面板 | manifest 行数/只数一致 | `3825939/2079` | `3825939/2079` | PASS |
| 非主板面板 | manifest.with_flags 与板块一致 | `false` | `False` | PASS |
| 退市整理期 overlay | 文件存在 | `True` | `True` | PASS |
| 退市整理期 overlay | 区间数 = 114 | `114` | `114` | PASS |
| 退市整理期 overlay | 必需列齐全 | `['code', 'end_date', 'start_date']` | `['code', 'end_date', 'evidence_date', 'evid…` | PASS |
| 退市整理期 overlay | manifest 区间数/校验通过 | `intervals=114, valid=True` | `intervals=114, valid=True` | PASS |
| 公司行动缓存 | manifest 存在 | `True` | `True` | PASS |
| 公司行动缓存 | 覆盖 254/254、失败 0 | `254/254, failed=0` | `254/254, failed=0` | PASS |
| 公司行动缓存 | raw 缓存文件 = 254 | `254` | `254` | PASS |
| 公司行动缓存 | corporate_actions.parquet 存在 | `True` | `True` | PASS |
| 公司行动缓存 | action 行数与 manifest 一致 | `2136` | `2136` | PASS |
| 精确成交额缓存 | fetch_manifest 存在 | `True` | `True` | PASS |
| 精确成交额缓存 | 抓取完成 250/250 | `250/250 ok` | `250/250, ok=250` | PASS |
| 精确成交额缓存 | raw 缓存文件（csv）= 250 | `250` | `250` | PASS |
| 精确成交额缓存 | amount_exact.parquet 存在 | `True` | `True` | PASS |
| 精确成交额缓存 | 精确成交额 SHA 锚点 | `439d05db2a22c47f…` | `439d05db2a22c47f…` | PASS |
| 精确成交额缓存 | 精确成交额行数 | `870095` | `870095` | PASS |
| 精确成交额缓存 | 成交额保真报告存在 | `True` | `True` | PASS |
| 精确成交额缓存 | 保真结论：topN 100% 一致、剔除名单一致率 ≥ 99.9% | `topN=1.0, dropped>=0.999` | `topN=1.0, dropped=0.999324` | PASS |
| 精确成交额缓存 | 保真报告引用的面板 SHA 一致 | `5241474a42c29b03…` | `5241474a42c29b03…` | PASS |
| 冻结锚点 | SHA-256 data/stocks/panel.parquet | `5241474a42c29b03…` | `5241474a42c29b03…` | PASS |
| 冻结锚点 | SHA-256 data/stocks_nonmain/panel.parquet | `9474246d3cac39cc…` | `9474246d3cac39cc…` | PASS |
| 冻结锚点 | SHA-256 data/stocks/special_treatment/special_treatment_intervals.parquet | `edcaae2f59c0b48e…` | `edcaae2f59c0b48e…` | PASS |
| 冻结锚点 | SHA-256 reports/osratio_prereg/frozen_manifest.json | `1f9f5367dd179f88…` | `1f9f5367dd179f88…` | PASS |
| 冻结锚点 | SHA-256 reports/module_a_full_datacare_v1.json | `53e09984b13622ce…` | `53e09984b13622ce…` | PASS |
| 冻结锚点 | SHA-256 SPEC-prereg-osratio-rel-v1.md | `1b08d5f45e82065a…` | `1b08d5f45e82065a…` | PASS |
| 冻结清单 | 清单内文件哈希 22 项全部一致 | `22/22` | `22/22` | PASS |
| 冻结清单 | SEAL_README.md 存在 | `True` | `True` | PASS |

## 3. 说明

- 主板面板 `date` 列在 parquet 中为 `datetime64[us]`（pandas 3 默认微秒）；分析代码使用前必须统一转 `datetime64[ns]`，否则 reindex 会静默全 NaN（SPEC-v1.5 §1.3）。
- 本脚本只做读取与哈希校验，不写入 `data/`、不改任何冻结报告；产物只落在 `reports/data_health_v1/`。
