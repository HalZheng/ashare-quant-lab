# ETF 执行保真审计（P4，SPEC-v1.4）

- 生成时间：2026-12-27T10:36:44；状态：P4 not triggered: Module B/D are Tier C descriptive and Module C is exploratory; no index-level signal passes G-P. Audit prepared for future implementation validation.
- 复现：`.venv/Scripts/python.exe -m aql.analysis.etf_audit`

| ETF | 名称 | 跟踪指数 | 上市日 | 行数 | 起始 | 结束 | 零成交日 | ADV20 中位 | 年化波动 | 最大回撤 | 年化跟踪误差 | 剔除>15%跳变后 TE | 跳变日数 |
|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 510300 | 华泰柏瑞沪深300ETF | 000300 | 2012-05-28 | 3545 | 2012-05-28 | 2026-12-25 | 0 | 1697519614 | 21.65% | -46.31% | 4.54% | 4.54% | 0 |
| 510500 | 南方中证500ETF | 000905 | 2013-02-06 | 3348 | 2013-03-15 | 2026-12-25 | 0 | 1087814135 | 71.74% | -63.27% | 67.67% | 6.65% | 1 |
| 512100 | 南方中证1000ETF | 000852 | 2016-09-29 | 2464 | 2016-11-04 | 2026-12-25 | 0 | 191472841 | 60.39% | -50.97% | 55.07% | 4.27% | 1 |
| 512890 | 华泰柏瑞中证红利低波ETF | H30269 | 2019-01-18 | 1924 | 2019-01-18 | 2026-12-25 | 0 | 21095932 | 24.46% | -58.26% | 17.77% | 3.36% | 1 |

## 限制

- Free Sina ETF daily has raw price OHLCV only; NAV, premium/discount, fund dividends, fee schedules and AUM are not available -> premium/discount and true account NAV not computed.
- Tracking error compares ETF price return to index total return, so dividend gap is included; use as a conservative upper bound.
- ETF execution layer (T+1 open, premium skip, lot size, fees, dividend tax) is deferred until an index-level signal passes G-P.
