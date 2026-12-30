# 黄金样本对拍 v1（SPEC-v1.5 §7.1 R0-2）

- 生成时间：2026-12-30T14:45:40；代码版本：`aql.golden_check.v1.0.0`
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.golden_check`（默认重跑冻结基线，约 1 分钟）
- 结论：**全部通过（0 差异）**；耗时 55.3s

## 1. 关键 SHA-256 锚点

| 文件 | 期望 | 实际 | 结果 |
|---|---|---|---|
| `data/stocks/panel.parquet` | `5241474a42c29b03…` | `5241474a42c29b03…` | PASS |
| `data/stocks_nonmain/panel.parquet` | `9474246d3cac39cc…` | `9474246d3cac39cc…` | PASS |
| `data/stocks/special_treatment/special_treatment_intervals.parquet` | `edcaae2f59c0b48e…` | `edcaae2f59c0b48e…` | PASS |
| `reports/osratio_prereg/frozen_manifest.json` | `1f9f5367dd179f88…` | `1f9f5367dd179f88…` | PASS |

## 2. 冻结清单内的文件哈希

- 共 22 项，PASS 22，FAIL 0。

## 3. 冻结基线重跑对拍（Module A datacare）

- 重跑耗时：54.4s；对拍差异总数：**0**（浮点容差 1e-09）。

| 区块 | 比较项 | 差异 | 最大浮点差 |
|---|---:|---:|---:|
| data_quality | 96 | 0 | 0 |
| breadth_summary | 8 | 0 | 0 |
| variants | 24539 | 0 | 0 |
| portfolios | 478 | 0 | 0 |
| controls | 60 | 0 | 0 |
| controls_comparison | 21 | 0 | 0 |
| grid | 1303 | 0 | 0 |
| sensitivity | 320 | 0 | 0 |
| fee_sensitivity | 96 | 0 | 0 |
| style_control_dividend_lowvol | 26 | 0 | 0 |
| risk_special_review | 24 | 0 | 0 |
| frozen_config | 51 | 0 | 0 |
| gates | 907 | 0 | 0 |
| conclusions | 11 | 0 | 0 |
| variant_order | 11 | 0 | 0 |
| limitations | 9 | 0 | 0 |
| forward_2027_plan | 14 | 0 | 0 |

| 明细文件 | 行数 | 比较项 | 差异 | 最大浮点差 |
|---|---:|---:|---:|---:|
| events | 29602 | 1213682 | 0 | 0 |
| portfolio_trades | 714 | 12852 | 0 | 0 |
| breadth | 869 | 8690 | 0 | 0 |

- meta 关键字段：params_hash=PASS；panel_sha256=PASS；code_version=PASS

## 4. 说明

- 对拍只写到系统临时目录，结束后删除；**未改动**任何冻结报告、数据面板或封存清单。
- 被排除的非确定性字段：`meta.generated_at` / `meta.runtime_seconds` / `meta.reproduce` / `meta.frozen_config_path`、`forward_2027_plan.generated_at` / `forward_2027_plan.frozen_module_a_config`（临时路径）。
- 浮点比较容差 1e-9；字符串/布尔/整数要求完全一致。
