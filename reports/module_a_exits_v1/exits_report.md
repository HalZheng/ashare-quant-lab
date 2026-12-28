# Module A 退出分支研究报告（SPEC-v1.4 §4.5，探索性）

- 生成时间：2026-12-27T14:05:30；代码版本：`aql.module_a_exits.v1.0.0`
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.module_a_exits --panel data/stocks/panel.parquet --config reports\module_a_datacare_v1\module_a_frozen_config.json --delist-period data\stocks\special_treatment\special_treatment_intervals.parquet --out-dir reports/module_a_exits_v1 --reference reports/module_a_full_datacare_v1.json`
- 数据：`data/stocks/panel.parquet`（SHA-256 `5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db`）；special_treatment overlay：`data\stocks\special_treatment\special_treatment_intervals.parquet`（sha256 `edcaae2f59c0b48e2eb210b638d7eb9ea796ec2bdd0e9c791f9bb689b63ce1a7`，114 区间）
- 冻结参数：params_hash `c0ebc0e2f0595abf04e4acc2f4008b797e69e2cf4cfcc38d19470c78165e718e`（params 与数据快照来自 `reports\module_a_datacare_v1\module_a_frozen_config.json`；未调参）
- 结论定位：**探索性分支研究**；不改变冻结基线（固定 H=60/45）的 Gate 结论，不称 Supported；所有预注册分支均报告。

## 1. 研究问题与预注册口径

- 问题：固定 H 基线在 G7（CVaR5、最大单笔）与 G10（CAGR_excess、Calmar、u≈12%）上吃力；分支退出能否截断左尾或提高资金周转？
- 信号集：与冻结口径完全相同（H3-A / H3-L，H=60 主口径 / H=45 确认；冷却与去重从信号日按 H 计，不因提前退出缩短），仅退出执行不同。
- 触发均在收盘评估、同优先级 STOP > TP > MA60 > TRAIL > RESIGNAL > FIXED；条件退出次日开盘执行；停牌/涨跌停/停牌顺延；未触发则回退冻结的固定 H 退出。
- 指标基于 adj_* 价格：ATR20 为截至信号日的 20 日平均真实波幅；MA60 为 60 日 adj_close 均线；running_max 自入场开盘价起、含至评估日收盘；周线 RSI14>50 视为信号失效。
- 不改参数、不改 Gate、不选“最优”分支作为新基线；如需转为规则须另立新预注册。

## 2. 基线复现校验（FIXED 分支 = 冻结引擎）

- 结果：FIXED 分支与 reports/module_a_full_datacare_v1.json 的 H3-A/H3-L H=60/45 组合指标逐项一致（交易数、期末 NAV、CAGR、Calmar 差异均为 0）
- 明细：[{"series": "H3-A|H60", "n_trades_diff": 0, "final_nav_abs_diff": 0.0, "cagr_nav_abs_diff": 0.0, "calmar_abs_diff": 0.0, "event_count_diff": 0, "mean_E_main_abs_diff": 0.0}, {"series": "H3-A|H45", "n_trades_diff": 0, "final_nav_abs_diff": 0.0, "cagr_nav_abs_diff": 0.0, "calmar_abs_diff": 0.0, "event_count_diff": 0, "mean_E_main_abs_diff": 0.0}, {"series": "H3-L|H60", "n_trades_diff": 0, "final_nav_abs_diff": 0.0, "cagr_nav_abs_diff": 0.0, "calmar_abs_diff": 0.0, "event_count_diff": 0, "mean_E_main_abs_diff": 0.0}, {"series": "H3-L|H45", "n_trades_diff": 0, "final_nav_abs_diff": 0.0, "cagr_nav_abs_diff": 0.0, "calmar_abs_diff": 0.0, "event_count_diff": 0, "mean_E_main_abs_diff": 0.0}]

## 3. 事件级汇总（H=60 主口径）

| 变体 | 分支 | 事件 | mean(net) | mean(E_main) | 95% CI | win_H | win_excess | PF | CVaR5 | 最大单笔 | 平均持有 | 主要退出原因 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| H3-A | EXIT-FIXED(H) | 167 | 10.01% | 5.97% | [2.91%, 9.32%] | 62.87% | 56.89% | 3.51 | -26.51% | -52.20% | 60.6 | {"EXIT_FIXED": 162, "EXIT_DEFERRED": 5} |
| H3-A | EXIT-STOP(2xATR20) | 167 | 6.13% | 2.09% | [-1.81%, 6.09%] | 47.31% | 47.90% | 2.21 | -21.71% | -35.19% | 43.3 | {"EXIT_FIXED": 93, "EXIT_STOP": 70, "EXIT_DEFERRED": 4} |
| H3-A | EXIT-STOP(3xATR20) | 167 | 6.53% | 2.49% | [-1.20%, 6.31%] | 53.29% | 50.30% | 2.19 | -25.04% | -39.17% | 50.0 | {"EXIT_FIXED": 112, "EXIT_STOP": 51, "EXIT_DEFERRED": 4} |
| H3-A | EXIT-MA60 | 170 | -0.34% | -4.45% | [-7.53%, -1.45%] | 45.29% | 41.92% | 0.73 | -5.25% | -8.12% | 2.0 | {"EXIT_MA60": 170} |
| H3-A | EXIT-TRAIL(8%) | 168 | 3.24% | -0.85% | [-3.99%, 2.31%] | 45.83% | 44.91% | 1.84 | -16.83% | -32.02% | 23.0 | {"EXIT_TRAIL": 159, "EXIT_FIXED": 9} |
| H3-A | EXIT-TRAIL(10%) | 168 | 4.22% | 0.12% | [-2.95%, 3.10%] | 50.00% | 46.71% | 2.05 | -18.99% | -32.02% | 31.2 | {"EXIT_TRAIL": 147, "EXIT_FIXED": 21} |
| H3-A | EXIT-TP(+10%) | 169 | 6.68% | 2.52% | [0.04%, 4.99%] | 78.70% | 52.10% | 3.27 | -26.51% | -52.20% | 31.7 | {"EXIT_TP": 125, "EXIT_FIXED": 42, "EXIT_DEFERRED": 2} |
| H3-A | EXIT-TP(+15%) | 168 | 8.11% | 4.03% | [1.73%, 6.28%] | 72.02% | 58.08% | 3.32 | -26.51% | -52.20% | 39.8 | {"EXIT_TP": 103, "EXIT_FIXED": 63, "EXIT_DEFERRED": 2} |
| H3-A | EXIT-RESIGNAL(RSI14W>50) | 167 | 10.51% | 6.47% | [3.72%, 9.25%] | 65.27% | 58.08% | 3.71 | -26.51% | -52.20% | 53.8 | {"EXIT_FIXED": 104, "EXIT_RESIGNAL": 59, "EXIT_DEFERRED": 4} |
| H3-L | EXIT-FIXED(H) | 189 | 9.95% | 5.67% | [2.40%, 9.11%] | 62.43% | 56.08% | 3.34 | -27.26% | -41.43% | 60.9 | {"EXIT_FIXED": 183, "EXIT_DEFERRED": 6} |
| H3-L | EXIT-STOP(2xATR20) | 189 | 5.95% | 1.67% | [-2.16%, 5.49%] | 47.62% | 47.62% | 2.05 | -24.49% | -41.43% | 44.2 | {"EXIT_FIXED": 104, "EXIT_STOP": 80, "EXIT_DEFERRED": 5} |
| H3-L | EXIT-STOP(3xATR20) | 189 | 6.31% | 2.03% | [-1.67%, 5.89%] | 53.44% | 49.21% | 2.06 | -27.88% | -41.43% | 50.6 | {"EXIT_FIXED": 128, "EXIT_STOP": 56, "EXIT_DEFERRED": 5} |
| H3-L | EXIT-MA60 | 192 | -0.38% | -4.73% | [-7.80%, -1.83%] | 40.62% | 41.27% | 0.71 | -5.60% | -8.12% | 2.0 | {"EXIT_MA60": 192} |
| H3-L | EXIT-TRAIL(8%) | 191 | 1.91% | -2.39% | [-5.22%, 0.33%] | 46.07% | 38.62% | 1.51 | -14.49% | -26.75% | 22.3 | {"EXIT_TRAIL": 184, "EXIT_FIXED": 6, "EXIT_DEFERRED": 1} |
| H3-L | EXIT-TRAIL(10%) | 191 | 3.22% | -1.07% | [-3.84%, 1.58%] | 48.17% | 39.68% | 1.80 | -16.68% | -29.60% | 29.8 | {"EXIT_TRAIL": 172, "EXIT_FIXED": 18, "EXIT_DEFERRED": 1} |
| H3-L | EXIT-TP(+10%) | 191 | 7.08% | 2.69% | [0.29%, 5.05%] | 78.01% | 53.97% | 3.61 | -22.33% | -30.60% | 31.2 | {"EXIT_TP": 143, "EXIT_FIXED": 46, "EXIT_DEFERRED": 2} |
| H3-L | EXIT-TP(+15%) | 190 | 8.53% | 4.21% | [1.87%, 6.50%] | 72.11% | 58.73% | 3.67 | -22.33% | -30.60% | 40.2 | {"EXIT_TP": 118, "EXIT_FIXED": 70, "EXIT_DEFERRED": 2} |
| H3-L | EXIT-RESIGNAL(RSI14W>50) | 189 | 9.91% | 5.62% | [3.01%, 8.27%] | 63.49% | 57.67% | 3.44 | -25.47% | -41.43% | 55.4 | {"EXIT_FIXED": 124, "EXIT_RESIGNAL": 61, "EXIT_DEFERRED": 4} |

### 相对 FIXED 的配对差（同一信号在两个分支下都完成交易，cluster bootstrap 按周）

| 变体 | 分支 | 配对数 | mean(Δnet) | 95% CI | Δ>0 占比 |
|---|---|---:|---:|---|---:|
| H3-A | EXIT-STOP(2xATR20) | 167 | -3.88% | [-7.06%, -1.32%] | 15.57% |
| H3-A | EXIT-STOP(3xATR20) | 167 | -3.48% | [-6.44%, -1.17%] | 8.38% |
| H3-A | EXIT-MA60 | 167 | -10.42% | [-15.47%, -5.79%] | 38.32% |
| H3-A | EXIT-TRAIL(8%) | 167 | -6.82% | [-10.53%, -3.28%] | 35.33% |
| H3-A | EXIT-TRAIL(10%) | 167 | -5.85% | [-9.54%, -2.49%] | 35.33% |
| H3-A | EXIT-TP(+10%) | 167 | -3.46% | [-7.57%, 0.17%] | 35.33% |
| H3-A | EXIT-TP(+15%) | 167 | -1.95% | [-5.78%, 1.31%] | 31.74% |
| H3-A | EXIT-RESIGNAL(RSI14W>50) | 167 | 0.50% | [-1.85%, 2.37%] | 22.16% |
| H3-L | EXIT-STOP(2xATR20) | 189 | -4.00% | [-6.83%, -1.72%] | 14.29% |
| H3-L | EXIT-STOP(3xATR20) | 189 | -3.64% | [-6.33%, -1.54%] | 6.88% |
| H3-L | EXIT-MA60 | 189 | -10.39% | [-15.42%, -5.72%] | 37.04% |
| H3-L | EXIT-TRAIL(8%) | 189 | -8.06% | [-12.44%, -3.96%] | 36.51% |
| H3-L | EXIT-TRAIL(10%) | 189 | -6.74% | [-10.78%, -3.03%] | 36.51% |
| H3-L | EXIT-TP(+10%) | 189 | -2.98% | [-7.17%, 0.79%] | 35.98% |
| H3-L | EXIT-TP(+15%) | 189 | -1.46% | [-5.25%, 2.02%] | 33.33% |
| H3-L | EXIT-RESIGNAL(RSI14W>50) | 189 | -0.04% | [-2.12%, 1.87%] | 19.05% |

## 4. H=45 确认口径（事件级摘要）

| 变体 | 分支 | 事件 | mean(E_main) | 95% CI | CVaR5 | 最大单笔 | 平均持有 |
|---|---|---:|---:|---|---:|---:|---:|
| H3-A | EXIT-FIXED(H) | 170 | 3.90% | [1.76%, 6.12%] | -25.26% | -32.98% | 45.9 |
| H3-A | EXIT-STOP(2xATR20) | 170 | 1.11% | [-1.76%, 3.93%] | -21.90% | -32.98% | 34.5 |
| H3-A | EXIT-STOP(3xATR20) | 170 | 1.67% | [-1.07%, 4.37%] | -23.98% | -32.98% | 39.4 |
| H3-A | EXIT-MA60 | 173 | -3.38% | [-6.23%, -0.73%] | -5.25% | -8.12% | 2.0 |
| H3-A | EXIT-TRAIL(8%) | 171 | -0.68% | [-3.38%, 1.87%] | -18.08% | -32.02% | 21.9 |
| H3-A | EXIT-TRAIL(10%) | 171 | 0.30% | [-2.38%, 2.81%] | -19.95% | -32.02% | 28.6 |
| H3-A | EXIT-TP(+10%) | 172 | 2.79% | [0.54%, 4.94%] | -24.92% | -32.98% | 27.4 |
| H3-A | EXIT-TP(+15%) | 171 | 4.18% | [2.00%, 6.32%] | -25.12% | -32.98% | 33.5 |
| H3-A | EXIT-RESIGNAL(RSI14W>50) | 170 | 5.15% | [2.64%, 7.79%] | -25.26% | -32.98% | 42.9 |
| H3-L | EXIT-FIXED(H) | 191 | 3.24% | [1.18%, 5.34%] | -25.72% | -39.19% | 45.8 |
| H3-L | EXIT-STOP(2xATR20) | 191 | 0.62% | [-2.11%, 3.20%] | -22.34% | -39.19% | 35.0 |
| H3-L | EXIT-STOP(3xATR20) | 191 | 1.26% | [-1.33%, 3.78%] | -24.79% | -39.19% | 39.5 |
| H3-L | EXIT-MA60 | 194 | -3.62% | [-6.35%, -1.05%] | -5.60% | -8.12% | 2.0 |
| H3-L | EXIT-TRAIL(8%) | 193 | -1.49% | [-3.87%, 0.85%] | -15.52% | -26.75% | 21.1 |
| H3-L | EXIT-TRAIL(10%) | 193 | -0.34% | [-2.70%, 1.90%] | -17.54% | -29.60% | 27.0 |
| H3-L | EXIT-TP(+10%) | 193 | 2.79% | [0.66%, 4.89%] | -23.32% | -29.26% | 26.8 |
| H3-L | EXIT-TP(+15%) | 192 | 3.57% | [1.50%, 5.62%] | -23.67% | -29.26% | 33.7 |
| H3-L | EXIT-RESIGNAL(RSI14W>50) | 191 | 4.01% | [1.89%, 6.15%] | -23.82% | -29.26% | 43.8 |

## 5. 组合级（C=20 万，P=1 万，并发≤20，NAV_adj）

| 变体 | H | 分支 | 交易 | CAGR_NAV | CAGR_excess | Calmar | MDD_NAV | MDD_strategy | u | 平均持有 | 退出原因 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H3-A | 60 | EXIT-FIXED(H) | 166 | 5.37% | 2.78% | 0.449 | -11.95% | -15.58% | 11.82% | 60.4 | {"EXIT_FIXED": 162, "EXIT_DEFERRED": 4} |
| H3-A | 60 | EXIT-STOP(2xATR20) | 167 | 4.43% | 1.84% | 0.546 | -8.10% | -16.70% | 8.81% | 43.3 | {"EXIT_FIXED": 93, "EXIT_STOP": 70, "EXIT_DEFERRED": 4} |
| H3-A | 60 | EXIT-STOP(3xATR20) | 167 | 4.50% | 1.91% | 0.430 | -10.47% | -17.90% | 10.06% | 50.0 | {"EXIT_FIXED": 112, "EXIT_STOP": 51, "EXIT_DEFERRED": 4} |
| H3-A | 60 | EXIT-MA60 | 170 | 2.45% | -0.14% | 3.061 | -0.80% | -23.84% | 0.19% | 2.0 | {"EXIT_MA60": 170} |
| H3-A | 60 | EXIT-TRAIL(8%) | 168 | 3.60% | 1.01% | 0.591 | -6.09% | -19.08% | 4.44% | 23.0 | {"EXIT_TRAIL": 159, "EXIT_FIXED": 9} |
| H3-A | 60 | EXIT-TRAIL(10%) | 168 | 3.90% | 1.31% | 0.532 | -7.33% | -20.93% | 6.11% | 31.2 | {"EXIT_TRAIL": 147, "EXIT_FIXED": 21} |
| H3-A | 60 | EXIT-TP(+10%) | 169 | 4.69% | 2.10% | 0.612 | -7.67% | -11.27% | 5.63% | 31.7 | {"EXIT_TP": 125, "EXIT_FIXED": 42, "EXIT_DEFERRED": 2} |
| H3-A | 60 | EXIT-TP(+15%) | 168 | 5.03% | 2.43% | 0.601 | -8.36% | -11.51% | 7.24% | 39.8 | {"EXIT_TP": 103, "EXIT_FIXED": 63, "EXIT_DEFERRED": 2} |
| H3-A | 60 | EXIT-RESIGNAL(RSI14W>50) | 166 | 5.55% | 2.96% | 0.554 | -10.01% | -13.17% | 10.12% | 53.5 | {"EXIT_RESIGNAL": 59, "EXIT_FIXED": 104, "EXIT_DEFERRED": 3} |
| H3-A | 45 | EXIT-FIXED(H) | 170 | 4.76% | 2.16% | 0.473 | -10.06% | -16.49% | 9.05% | 45.9 | {"EXIT_FIXED": 163, "EXIT_DEFERRED": 7} |
| H3-A | 45 | EXIT-STOP(2xATR20) | 170 | 3.99% | 1.40% | 0.493 | -8.10% | -18.58% | 6.98% | 34.5 | {"EXIT_FIXED": 101, "EXIT_STOP": 65, "EXIT_DEFERRED": 4} |
| H3-A | 45 | EXIT-STOP(3xATR20) | 170 | 4.13% | 1.54% | 0.410 | -10.07% | -18.67% | 7.89% | 39.4 | {"EXIT_FIXED": 124, "EXIT_DEFERRED": 4, "EXIT_STOP": 42} |
| H3-A | 45 | EXIT-MA60 | 173 | 2.47% | -0.12% | 3.081 | -0.80% | -21.23% | 0.20% | 2.0 | {"EXIT_MA60": 173} |
| H3-A | 45 | EXIT-TRAIL(8%) | 171 | 3.39% | 0.80% | 0.518 | -6.54% | -18.64% | 4.29% | 21.9 | {"EXIT_TRAIL": 155, "EXIT_FIXED": 16} |
| H3-A | 45 | EXIT-TRAIL(10%) | 171 | 3.71% | 1.12% | 0.465 | -7.97% | -20.91% | 5.66% | 28.6 | {"EXIT_TRAIL": 132, "EXIT_FIXED": 39} |
| H3-A | 45 | EXIT-TP(+10%) | 172 | 4.55% | 1.96% | 0.678 | -6.72% | -11.78% | 4.96% | 27.4 | {"EXIT_TP": 117, "EXIT_FIXED": 52, "EXIT_DEFERRED": 3} |
| H3-A | 45 | EXIT-TP(+15%) | 171 | 4.90% | 2.31% | 0.681 | -7.19% | -11.75% | 6.21% | 33.5 | {"EXIT_TP": 88, "EXIT_FIXED": 79, "EXIT_DEFERRED": 4} |
| H3-A | 45 | EXIT-RESIGNAL(RSI14W>50) | 170 | 5.08% | 2.49% | 0.588 | -8.65% | -14.17% | 8.29% | 42.9 | {"EXIT_FIXED": 129, "EXIT_RESIGNAL": 35, "EXIT_DEFERRED": 6} |
| H3-L | 60 | EXIT-FIXED(H) | 187 | 5.49% | 2.90% | 0.366 | -15.00% | -21.50% | 13.48% | 60.9 | {"EXIT_FIXED": 182, "EXIT_DEFERRED": 5} |
| H3-L | 60 | EXIT-STOP(2xATR20) | 189 | 4.55% | 1.95% | 0.482 | -9.42% | -17.88% | 10.20% | 44.2 | {"EXIT_FIXED": 104, "EXIT_DEFERRED": 5, "EXIT_STOP": 80} |
| H3-L | 60 | EXIT-STOP(3xATR20) | 189 | 4.61% | 2.02% | 0.391 | -11.80% | -19.37% | 11.55% | 50.6 | {"EXIT_FIXED": 128, "EXIT_DEFERRED": 5, "EXIT_STOP": 56} |
| H3-L | 60 | EXIT-MA60 | 192 | 2.42% | -0.17% | 3.813 | -0.64% | -27.09% | 0.22% | 2.0 | {"EXIT_MA60": 192} |
| H3-L | 60 | EXIT-TRAIL(8%) | 191 | 3.28% | 0.69% | 0.469 | -6.99% | -19.51% | 4.95% | 22.3 | {"EXIT_TRAIL": 184, "EXIT_DEFERRED": 1, "EXIT_FIXED": 6} |
| H3-L | 60 | EXIT-TRAIL(10%) | 191 | 3.77% | 1.17% | 0.440 | -8.55% | -18.78% | 6.72% | 29.8 | {"EXIT_TRAIL": 172, "EXIT_DEFERRED": 1, "EXIT_FIXED": 18} |
| H3-L | 60 | EXIT-TP(+10%) | 191 | 4.99% | 2.40% | 0.624 | -7.99% | -11.02% | 6.33% | 31.2 | {"EXIT_TP": 143, "EXIT_FIXED": 46, "EXIT_DEFERRED": 2} |
| H3-L | 60 | EXIT-TP(+15%) | 190 | 5.35% | 2.76% | 0.597 | -8.96% | -11.73% | 8.33% | 40.2 | {"EXIT_TP": 118, "EXIT_FIXED": 70, "EXIT_DEFERRED": 2} |
| H3-L | 60 | EXIT-RESIGNAL(RSI14W>50) | 187 | 5.59% | 3.00% | 0.410 | -13.63% | -19.90% | 11.89% | 55.4 | {"EXIT_RESIGNAL": 59, "EXIT_FIXED": 124, "EXIT_DEFERRED": 4} |
| H3-L | 45 | EXIT-FIXED(H) | 191 | 4.83% | 2.24% | 0.408 | -11.86% | -18.43% | 10.18% | 45.8 | {"EXIT_FIXED": 184, "EXIT_DEFERRED": 7} |
| H3-L | 45 | EXIT-STOP(2xATR20) | 191 | 4.03% | 1.44% | 0.424 | -9.50% | -18.82% | 7.97% | 35.0 | {"EXIT_FIXED": 114, "EXIT_DEFERRED": 5, "EXIT_STOP": 72} |
| H3-L | 45 | EXIT-STOP(3xATR20) | 191 | 4.21% | 1.62% | 0.363 | -11.59% | -21.75% | 8.91% | 39.5 | {"EXIT_FIXED": 140, "EXIT_DEFERRED": 5, "EXIT_STOP": 46} |
| H3-L | 45 | EXIT-MA60 | 194 | 2.43% | -0.16% | 3.820 | -0.64% | -26.72% | 0.22% | 2.0 | {"EXIT_MA60": 194} |
| H3-L | 45 | EXIT-TRAIL(8%) | 193 | 3.24% | 0.65% | 0.464 | -6.98% | -19.52% | 4.67% | 21.1 | {"EXIT_TRAIL": 178, "EXIT_FIXED": 15} |
| H3-L | 45 | EXIT-TRAIL(10%) | 193 | 3.69% | 1.10% | 0.432 | -8.53% | -18.75% | 6.07% | 27.0 | {"EXIT_TRAIL": 156, "EXIT_FIXED": 37} |
| H3-L | 45 | EXIT-TP(+10%) | 193 | 4.75% | 2.16% | 0.650 | -7.32% | -12.70% | 5.52% | 26.8 | {"EXIT_TP": 133, "EXIT_FIXED": 57, "EXIT_DEFERRED": 3} |
| H3-L | 45 | EXIT-TP(+15%) | 192 | 4.96% | 2.37% | 0.595 | -8.35% | -13.57% | 7.08% | 33.7 | {"EXIT_TP": 97, "EXIT_FIXED": 91, "EXIT_DEFERRED": 4} |
| H3-L | 45 | EXIT-RESIGNAL(RSI14W>50) | 191 | 5.09% | 2.50% | 0.447 | -11.39% | -17.63% | 9.57% | 43.8 | {"EXIT_RESIGNAL": 30, "EXIT_FIXED": 154, "EXIT_DEFERRED": 7} |

## 6. 主要发现

- H3-A H=60 事件级：FIXED mean(E_main)=5.97%（CI [2.91%, 9.32%]）。条件退出未带来显著的配对收益提升（显著为正的分支 0/8；显著为负 5/8）。相对最接近中性的是 EXIT-RESIGNAL(RSI14W>50)（Δnet=0.50%，CI [-1.85%, 2.37%]），最差的是 EXIT-MA60（Δnet=-10.42%）。
- H3-A H=60 组合级：FIXED CAGR_NAV=5.37% / CAGR_excess=2.78% / Calmar=0.449 / MDD_NAV=-11.95% / u=11.82%。有 6 个分支 Calmar 高于 FIXED 且 u>2%（EXIT-STOP(2xATR20), EXIT-TRAIL(8%), EXIT-TRAIL(10%), EXIT-TP(+10%), EXIT-TP(+15%), EXIT-RESIGNAL(RSI14W>50)）；但所有分支 CAGR_excess 最高仅 2.96%（EXIT-RESIGNAL(RSI14W>50)），仍低于 G10 的 3.5% 门槛。MA60 分支 u=0.19% 接近空仓（年化≈现金），其高 Calmar 为极低暴露的机械结果，不可视为可执行策略。
- H3-L H=60 事件级：FIXED mean(E_main)=5.67%（CI [2.40%, 9.11%]）。条件退出未带来显著的配对收益提升（显著为正的分支 0/8；显著为负 5/8）。相对最接近中性的是 EXIT-RESIGNAL(RSI14W>50)（Δnet=-0.04%，CI [-2.12%, 1.87%]），最差的是 EXIT-MA60（Δnet=-10.39%）。
- H3-L H=60 组合级：FIXED CAGR_NAV=5.49% / CAGR_excess=2.90% / Calmar=0.366 / MDD_NAV=-15.00% / u=13.48%。有 7 个分支 Calmar 高于 FIXED 且 u>2%（EXIT-STOP(2xATR20), EXIT-STOP(3xATR20), EXIT-TRAIL(8%), EXIT-TRAIL(10%), EXIT-TP(+10%), EXIT-TP(+15%), EXIT-RESIGNAL(RSI14W>50)）；但所有分支 CAGR_excess 最高仅 3.00%（EXIT-RESIGNAL(RSI14W>50)），仍低于 G10 的 3.5% 门槛。MA60 分支 u=0.22% 接近空仓（年化≈现金），其高 Calmar 为极低暴露的机械结果，不可视为可执行策略。
- 尾部/胜率取舍：TP 分支显著提高事件胜率（如 H3-A TP(+10%) win_H=78.70%，FIXED=62.87%），但以 mean(E_main) 下降为代价；STOP/TRAIL 可以压缩 CVaR5 与最大单笔（如 H3-A STOP_2ATR CVaR5=-21.71%、最大单笔=-35.19%），但同样牺牲平均收益。H=45 确认口径方向一致（见 §4）。
- 结论：在本冻结信号集上，单条件退出无法同时修复 G7 尾部风险与 G10 经济性——降尾部必降均值，提胜率/提 Calmar 的分支均未达 CAGR_excess≥3.5%。若要把任何组合规则（如 TP+TRAIL 或 RESIGNAL+STOP）作为新策略，必须另立并预注册新 SPEC，不得从本次 9×4 个结果中挑选后宣称支持。

## 7. 说明与限制

- Exploratory branch study; fixed-H baseline conclusion (all variants Inconclusive) unchanged; no branch is promoted to strategy without a new pre-registered SPEC.
- 9 pre-registered branches x 2 variants x 2 H reported in full; no multiplicity adjustment and no cherry-picking of the best branch.
- Conditional exits execute at next open (not close); open execution uses raw open with fees/slippage as frozen; deferred on suspension/limit-down open.
- Indicators (ATR20, MA60, trailing, RSI14W) computed on qfq adjusted prices; entry/exit PnL uses raw prices/shares/fees exactly like the frozen engine.
- No corporate-action cash ledger (CA_coverage=0%): NAV_adj only.
- Conditional trigger at T+H close takes priority over fixed H sell-at-close per SPEC §4.5 ordering, so a few trades can extend one day or more beyond H.
- If a conditional trigger fires but no executable bar exists by data end (and no delisting), the trade is OPEN_POSITION and excluded from completed events, same convention as the frozen baseline.
