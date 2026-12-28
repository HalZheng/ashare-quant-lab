# Module A 数据保真收尾：H3-L 的 ADV20 近似值 vs 精确成交额

## 一句话结论

**结论不变**：把近似成交额换成 baostock 精确成交额后，H3-L 的触发周、信号与交易笔数、全部 Gate 状态与冻结版完全一致；原 `Inconclusive` / G10 FAIL 结论不受成交额近似影响。

## 1. 为什么要抓数、又为什么只抓一部分

- 冻结主板面板的 `amount` 是近似值：`成交量 × (最高价+最低价+收盘价)/3`，只用于 H3-L 的 ADV20（20 日平均成交额）排名。
- H3-A / H3-L 触发周共有 **85** 周、**7550** 个 H2 候选股票-周，涉及 **1907** 只不同股票。
- 用完全严格的数学上下界剪枝：真实日成交额一定落在 `成交量×最低价 ≤ 真实成交额 ≤ 成交量×最高价` 之间；按同样的 `rolling(20, min_periods=15)` 得到每只股票每个候选周的真实 ADV20 区间。只有区间可能横跨“剔除最低 20%”门槛的股票才需要用真实成交额判定，其余股票的名次无论如何不可能翻转。
- 因此只需顺序抓 **250** 只（285 个候选股票-周），而非全部 1907 只；覆盖率 837318/837323 行。

## 2. 数据保真与近似误差

| 项 | 值 |
|---|---|
| 抓取方式 | baostock 单线程顺序（`query_history_k_data_plus`, `date,code,amount`, `adjustflag=3`），失败清单见 `fetch_manifest.json` |
| 成功股票 / 总股票 | 250 / 250（缺失 0 只） |
| 精确成交额行数 | 870,095（2010-01-04 ~ 2026-12-25） |
| 精确 / 近似 ADV20 比值中位数 | 1.0000（5%–95% 分位 0.9988 ~ 1.0009） |
| 原面板 SHA-256（抓数前后） | `5241474a42c29b03...`（未变） |

## 3. 选股名单是否被近似值影响

| 项 | 值 |
|---|---|
| 每个触发周被剔除的最低 20% 名单一致率 | 99.93%（1 / 85 周发生变化） |
| 过滤后按流通市值取 topN=3 的名单一致率 | 100.00% |

## 4. 冻结版 vs 精确成交额版（H3-L，H=60 主口径）

> 术语：**CAGR_NAV**=账户一年复合涨幅（含现金利息、扣交易费）；**CAGR_excess**=扣掉现金利息后的超额；**MDD_NAV**=账户从最高点摔到最低点最多亏掉多少；**u**=资金利用率（钱有多少比例时间在干活）；**ROIC_ann**=投进去的钱每年赚多少。

| 指标 | 冻结近似版 | 精确成交额版 |
|---|---:|---:|
| 触发周数 | 85 | 85 |
| 信号数 / 事件数 | 193 / 189 | 193 / 189 |
| 平均超额收益 mean(E_main) | 5.67% | 5.67% |
| 绝对胜率 win_H | 62.43% | 62.43% |
| 跑赢基准胜率 win_excess | 56.08% | 56.08% |
| 交易笔数 | 187 | 187 |
| CAGR_NAV | 5.49% | 5.49% |
| CAGR_excess | 2.90% | 2.90% |
| MDD_NAV | -15.00% | -15.00% |
| 资金利用率 u | 13.48% | 13.48% |
| ROIC_ann | 38.67% | 38.67% |
| Calmar | 0.37 | 0.37 |

### H=45 确认口径（H3-L）

| 指标 | 冻结近似版 | 精确成交额版 |
|---|---:|---:|
| 信号数 / 事件数 | 195 / 191 | 195 / 191 |
| 平均超额收益 mean(E_main) | 3.24% | 3.24% |
| 绝对胜率 win_H | 62.83% | 62.83% |
| CAGR_NAV | 4.83% | 4.83% |
| Gate 状态 | G0=PASS, G-P=PASS, G1=PASS, G2=FAIL, G3=PASS, G4=PASS, G5=PASS, G6=MERGED, G7=FAIL, G8=FAIL, G9=FAIL, G10=FAIL | G0=PASS, G-P=PASS, G1=PASS, G2=FAIL, G3=PASS, G4=PASS, G5=PASS, G6=MERGED, G7=FAIL, G8=FAIL, G9=FAIL, G10=FAIL |

### Gate 对照（H3-L，H=60）

| Gate | 冻结近似版 | 精确成交额版 |
|---|---|---|
| G0 | PASS | PASS |
| G-P | PASS | PASS |
| G1 | PASS | PASS |
| G2 | FAIL | FAIL |
| G3 | PASS | PASS |
| G4 | PASS | PASS |
| G5 | PASS | PASS |
| G6 | MERGED | MERGED |
| G7 | FAIL | FAIL |
| G8 | FAIL | FAIL |
| G9 | FAIL | FAIL |
| G10 | FAIL | FAIL |

### H3-A 对拍锚（不应受 ADV20 影响）

- H3-A H=60：信号数 171 → 171，交易笔数 166 → 166，CAGR_NAV 5.37% → 5.37%。

### 跳过原因分布（H3-L H=60，信号筛选 + 执行合计）

| 原因 | 冻结近似版 | 精确成交额版 |
|---|---:|---:|
| HOLDING_WINDOW | 62 | 62 |
| LIMIT_UP_OPEN | 1 | 1 |
| OPEN_POSITION | 3 | 3 |

### 组合层跳过原因（资金/并发约束）

| 原因 | 冻结近似版 | 精确成交额版 |
|---|---:|---:|
| HOLDING_WINDOW | 62 | 62 |
| LIMIT_UP_OPEN | 1 | 1 |
| MAX_POSITIONS | 2 | 2 |
| OPEN_POSITION | 3 | 3 |

## 5. 复现命令

```bash
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity extract
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity prune
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity fetch
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity patch
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity compare
.venv/Scripts/python.exe -m pytest -q
```

- 完整机器结果：`amount_fidelity_report.json`；精确成交额缓存：`data/stocks_baostock_amount/`；冻结基线：`reports/module_a_full_datacare_v1.json`（未改动）。
