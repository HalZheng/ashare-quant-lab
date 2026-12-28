# R1 方案2：非主板（创业板/科创板）超跌反弹探索（探索性）

- 生成时间：2026-12-28T13:09:31；代码版本：`aql.r1_nonmain_explore.v1.0.0`；耗时 13.6s
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.r1_nonmain_explore`
- 数据：非主板面板 SHA `9474246d3cac39cc…`，3,825,939 行 / 2079 只股票，合格周行 683,469。
- **定位：探索性，不称 Supported。** 非主板无 PIT ST 标记、无分红缓存，数据质量明显弱于主板。

## 数据质量缺口（必须先读）

- flags_ok was all False in the non-main panel (no PIT ST flags); forced True in memory => ST/*ST stocks cannot be excluded.
- 48 codes lack float_shares; their rows are excluded fail-closed by eligibility.
- No corporate-action cache for non-main codes => only NAV_adj (qfq, total-return-like) is computed; NAV_account is NOT published.
- Benchmark B_main here is the equal-weight non-main eligible universe, not the main-board benchmark.

## 结果（NAV_adj 口径；无 NAV_account）

| 配置 | H | P | 触发周 | 成交 | 独立机会 | 胜率 | 超额胜率 | 盈亏比 | 单笔均净赚 | 年化(adj) | 差主仓 10% | 最大回撤(adj) | 利用率 | 每笔/卫星仓 过项 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H3-MR-L-topN3 | 60 | 30000 | 23 | 53 | 22 | 66.0% | 62.3% | 1.52 | 9.7% | 5.2% | -4.8% | -18.0% | 11.0% | 7/8 · 0/2 |
| H3-MR-L-topN3 | 60 | 50000 | 23 | 53 | 22 | 66.0% | 62.3% | 1.52 | 9.7% | 6.2% | -3.8% | -25.1% | 15.2% | 7/8 · 0/2 |
| H3-MR-L-topN5 | 60 | 30000 | 23 | 86 | 23 | 62.8% | 58.1% | 1.79 | 9.7% | 5.9% | -4.1% | -28.1% | 14.4% | 7/8 · 0/2 |
| H3-MR-L-topN5 | 60 | 50000 | 23 | 86 | 23 | 62.8% | 58.1% | 1.79 | 9.7% | 7.0% | -3.0% | -24.0% | 16.6% | 7/8 · 0/2 |
| H3-MR-L-topN3 | 45 | 30000 | 23 | 53 | 22 | 67.9% | 60.4% | 1.25 | 6.6% | 4.6% | -5.4% | -11.7% | 7.8% | 6/8 · 1/2 |
| H3-MR-L-topN3 | 45 | 50000 | 23 | 53 | 22 | 67.9% | 60.4% | 1.25 | 6.6% | 5.2% | -4.8% | -18.4% | 10.9% | 6/8 · 0/2 |
| H3-MR-L-topN5 | 45 | 30000 | 23 | 86 | 23 | 67.4% | 58.1% | 1.40 | 7.5% | 5.2% | -4.8% | -21.4% | 10.8% | 7/8 · 0/2 |
| H3-MR-L-topN5 | 45 | 50000 | 23 | 86 | 23 | 67.4% | 58.1% | 1.40 | 7.5% | 6.0% | -4.0% | -18.1% | 12.8% | 7/8 · 0/2 |

## 结论

- H=60 最好的一格：H3-MR-L-topN5 × P=50000：年化(adj) **7.0%**、差主仓 **-3.0%**、最大回撤 **-24.0%**、独立机会 23。
- 同时过“每笔及格线 + 卫星仓及格线”的格子：**0 个**。
- 数据质量缺口（ST 无法排除、分红账本缺失）使得该结果只能用于判断是否值得进一步补数据，不能直接当可执行候选。
