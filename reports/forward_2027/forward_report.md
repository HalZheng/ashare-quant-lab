# 2027 前瞻记录报告（SPEC-v1.4 Phase 5 / P5）

- 生成时间：2026-12-27T13:27:42
- 代码版本：`aql.forward_2027.v1.0.0`；复现命令：`.venv/Scripts/python.exe -m aql.analysis.forward_2027 --panel data\stocks\panel.parquet --config reports\module_a_frozen_config.json --out-dir reports/forward_2027 --start 2027-01-01`
- 前瞻起点：2027-01-01；评估截点 asof：2026-12-27；数据末日：2026-12-25
- 冻结配置：`reports\module_a_frozen_config.json`；params_hash：`b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1`（校验通过=True）

## 1. 状态总览（两条验证轨道严格分离）

- **Implementation Validation**：`PENDING_DATA`
- **Statistical Validation**：`NOT_STARTED`（已观察 0.0 月；独立触发周 0，已完成交易 0；阈值：≥24 月且（≥5 独立触发周 或 ≥15 交易））
- 综合状态：`NOT_STARTED`

## 2. 冻结配置校验

- spec：SPEC-v1.4.md；规则代码版本：aql.module_a_eval.v1.4.0；记录 hash：`b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1`；重算 hash：`b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1`
- 关键参数（冻结，不得因结果修改）：`{"rsi_w": 14, "rsi_w_threshold": 30.0, "rsi_d": 6, "cap_threshold": 3000000000.0, "h_main": 60, "h_confirm": 45, "h3_count": 20, "h3_ratio": 0.0075, "h3_oversold_ratio": 0.1, "h3_reversal_ratio": 0.4, "top_n": 3, "adv20_drop": 0.2, "budget": 10000.0, "initial_cash": 200000.0, "max_positions": 20}`

## 3. 数据与时间边界（fail-closed）

- 面板：data\stocks\panel.parquet（SHA-256 `5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db`）；行数 10,556,018；区间 2010-01-04 ~ 2026-12-25
- 前瞻窗口内行数：0；已完成可评估周：0（None ~ None）；未确认完整周：0
- 现金利率：Shibor 1W (EM) as 7-day MMF proxy (O-9 pending)；缓存最后利率日 2026-12-25；前瞻窗口内沿用（ffill）天数 0
- regime：000300 total-return close vs MA200; 'NA' when index cache is >7 days stale at week date；前瞻周覆盖率 NA

## 4. Implementation Validation（逐项检查）

| 检查 | 结果 | 说明 |
|---|---|---|
| frozen_config_hash | PASS | {"recorded": "b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1", "recomputed": "b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1", "spec": "SPEC-v1.4.md", "rule_code_version": "aql.modu... |
| panel_columns_complete | PASS | {"missing_columns": [], "required": ["code", "date", "open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "amount", "float_shares", "float_mcap", "ipo_date", "is_st", "flags_ok", "... |
| no_duplicate_code_date | PASS | {"duplicate_code_date": 0} |
| data_freshness | PASS | {"asof": "2026-12-27", "data_max": "2026-12-25", "staleness_days": 2, "max_allowed_days": 12} |
| flags_ok_coverage_forward | NA | {"reason": "no forward rows (data_max < start)"} |
| breadth_and_trigger_consistency | NA | {"reason": "no completed forward weeks"} |
| signal_log_status_complete | NA | {"reason": "no forward signals"} |
| executed_signals_match_event_log | NA | {"reason": "no forward signals"} |
| trade_arithmetic_identities | NA | {"reason": "no forward signals"} |
| timeliness_no_lookahead | NA | {"reason": "no forward signals"} |
| nav_ledger_reconciliation | NA | {"reason": "no forward nav rows"} |
| cash_rate_pit | PASS | {"source": "Shibor 1W (EM) as 7-day MMF proxy (O-9 pending)", "last_rate_date_in_cache": "2026-12-25", "ffill_days_on_full_calendar": 0, "note": "backward merge_asof only; ffill after cache end is disclosed and O-9 pe... |

## 5. 信号与跳过原因分布（按 variant/H）

| 变体 | H | 触发周 | 信号行 | EXECUTED | OPEN | 跳过合计 | 跳过原因分布 |
|---|---:|---:|---:|---:|---:|---:|---|
| H1 | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H1 | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H2 | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H2 | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H2-R1 | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H2-R1 | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H2-R2 | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H2-R2 | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-A | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-A | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-L | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-L | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-R | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-R | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-M | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-M | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-MR | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-MR | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-M-L | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-M-L | 45 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-MR-L | 60 | 0 | 0 | 0 | 0 | 0 | {} |
| H3-MR-L | 45 | 0 | 0 | 0 | 0 | 0 | {} |

## 6. 事件汇总（信号级、已完成事件，H=60 主口径 / H=45 确认口径）

| 变体 | H | 事件 | 簇 | mean(net) | mean(E_main) | E_main 95% CI | win_H | win_excess | PF | payoff | CVaR5 | MDE | Tier |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| H1 | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H1 | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2 | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2 | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2-R1 | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2-R1 | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2-R2 | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H2-R2 | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-A | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-A | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-L | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-L | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-R | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-R | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-M | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-M | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-MR | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-MR | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-M-L | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-M-L | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-MR-L | 60 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |
| H3-MR-L | 45 | 0 | 0 | NA | NA | [NA, NA] | NA | NA | NA | NA | NA | NA | Tier C |

## 7. 组合 NAV（NAV_adj only；C=20 万，P=1 万，并发≤20，PIT 现金利率）

| 变体 | H | 已完成交易 | 未平仓 | 期末 NAV | 累计收益 | CAGR_NAV | MDD_NAV | u | 并发峰值 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H3-A | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-A | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-L | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-L | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-R | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-R | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-M | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-M | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-MR | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-MR | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-M-L | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-M-L | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-MR-L | 60 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |
| H3-MR-L | 45 | 0 | 0 | NA | NA | NA | NA | NA | 0 | 无前瞻数据 |

## 8. Statistical Validation

- 状态：`NOT_STARTED`；已观察 0.00 月；主基线（H3-A|H60）独立触发周 0，已完成交易 0
- 阈值：{"min_months": 24, "min_independent_trigger_weeks_or_trades": ">=5 independent trigger weeks or >=15 trades"}；达标：False
- 说明：Forward record only; rules frozen 2027-01-01, no tuning. Implementation Validation and Statistical Validation are separate tracks. Descriptive forward evidence does not change the historical conclusion and may end as Implementation Validated / Statistical Evidence Insufficient.

## 9. 产物与复现

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `signal_log.parquet` | 0 | `137cc45b6040e0c879c8793ac2c2b3ff17d9751d3a990001a7c8609aff963913` |
| `event_log.parquet` | 0 | `8f779a3facd7581200946b99fd633d5a9bbba477c59b6bce74bc4ecb23a3bd28` |
| `trade_ledger.parquet` | 0 | `c55511fc545f2105991a0696bb2641988b54402c91eeacc5e7c9cadb3c222e34` |
| `nav_daily.parquet` | 0 | `a796b5942f48fa5ceef066df65dd85030746ab69d2497433429b99729de48b6d` |
| `breadth_log.parquet` | 0 | `2e3fad47b10940ff4743708ac511d60e03f75399004d09464c49b8489d6aab08` |

## 10. 限制与口径

- Corporate-action cash ledger not built (CA_coverage=0%): only NAV_adj (price-continuous qfq) is published; nav_account is intentionally null (SPEC v1.2 §2.2).
- Cash rate uses Shibor 1W as 7-day MMF proxy (O-9 pending); if the cache ends before a forward date the last rate is carried forward (no lookahead) and disclosed above.
- amount is proxied by volume*typical price; used only for ADV20 ranking (H3-L variants).
- Historical isST from baostock only; delisting-period stocks whose name dropped ST are not flagged and can pass eligibility (known G7 caveat, no post-hoc rule change).
- regime uses 000300 total return vs MA200; 'NA' when the index cache is stale at the week date; regime is a stratification variable, not a filter.
- The forward record starts flat at the forward start date: no positions or per-stock dedup state are carried over from before 2027-01-01.
- Completed-week rule is conservative: a holiday-shortened week whose last trading day equals data_max is evaluated only after next week's bars arrive.
- Delisting exit is recognised only once out_date <= data_max (same condition as frozen simulate_trade); until then the stock is carried at its last known close as OPEN_POSITION. A later run with more data may revise it to DELISTED_EXIT at the last bar; runs are deterministic given the data snapshot and the snapshot SHA-256 is recorded.
- Data refresh is a prerequisite for 2027 runs: the panel, isST flags, index cache and cash-rate cache must be extended past 2026-12-25; missing flags fail-closed (excluded from eligibility and reported by flags_ok_coverage_forward).
- No tuning: any parameter/rule change is a new strategy and restarts validation; all baseline variants (not only the best) are recorded.
- 2021-2026 remains a development sample; forward records from 2027-01-01 are a separate record track, not a historical confirmation.
