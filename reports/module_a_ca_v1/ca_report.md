# Module A NAV_account 回放报告（CA 账本 v1）

- 生成时间：2026-12-27T14:10:48；代码版本：`aql.module_a_nav_account.v1.0.0`
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.module_a_nav_account --panel data/stocks/panel.parquet --config reports\module_a_datacare_v1\module_a_frozen_config.json --delist-period data\stocks\special_treatment\special_treatment_intervals.parquet --actions data\stocks\corporate_actions\corporate_actions.parquet --out-dir reports/module_a_ca_v1 --reference reports/module_a_full_datacare_v1.json`
- 数据：`data/stocks/panel.parquet`（SHA-256 `5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db`）；special_treatment overlay `edcaae2f59c0b48e2eb210b638d7eb9ea796ec2bdd0e9c791f9bb689b63ce1a7`
- CA 数据：`data\stocks\corporate_actions\corporate_actions.parquet`（sha256 `7067977e6f47d3bca085d36f9412e411f48242df8262e7184aab50f9c16c0076`；来源：Sina 分红配股详情 (akshare stock_history_dividend_detail, indicator='分红')）
- 冻结参数：params_hash `c0ebc0e2f0595abf04e4acc2f4008b797e69e2cf4cfcc38d19470c78165e718e`（数据快照配置来自 `reports\module_a_datacare_v1\module_a_frozen_config.json`，未调参）

## 1. 方法与口径

- 沿用冻结 H3-A / H3-L（H=60 主、H=45 确认）信号与固定 H 交易结果；仅把持仓记账从 NAV_adj 改为 NAV_account。
- NAV_account：持仓市值 = shares_t × raw_close_t；除权除息日按 送股+转增 调整份额（向下取整）；股权登记日在 [entry_date, exit_date) 内的现金分红按税后计入现金；费用/滑点/现金 PIT 计息同冻结引擎。
- 红利税（SPEC §3.5）：持有期 ≤30 天 20%、31–365 天 10%、>365 天 0%（2015-09-08 起）；2013–2015-09-07 >1 年 5%；2013 前 10%。H=45/60 的实际税率为 10%。
- CA_coverage = 有完整 CA 数据（抓取成功；无分红也算完整）的交易数 / 组合交易数；因此本次样本交易仅涉及 215 只 H3 股票。

## 2. 数据覆盖与校验

- CA 抓取：请求 215 只，成功 215 只，失败 0 只；解析实施除权除息事件 1734 条。
- CA_coverage（交易级）：100.00%（714 / 714）；门槛 ≥95% → 可发布 NAV_account。
- 冻结组合复现校验：{"checks": [{"series": "H3-A_H60", "n_trades_diff": 0, "skip_reasons_equal": true, "trades_identical_to_reference": true}, {"series": "H3-A_H45", "n_trades_diff": 0, "skip_reasons_equal": true, "trades_identical_to_reference": true}, {"series": "H3-L_H60", "n_trades_diff": 0, "skip_reasons_equal": true, "trades_identical_to_reference": true}, {"series": "H3-L_H45", "n_trades_diff": 0, "skip_reasons_equal": true, "trades_identical_to_reference": true}], "ok": true}

## 3. NAV_adj vs NAV_account（同一组合与交易）

| 变体 | H | 交易 | NAV_adj 期末 | NAV_acct 期末 | 差额 | CAGR_adj | CAGR_acct | CAGR_excess(acct) | Calmar(acct) | MDD_acct | u | 分红(税后)/千元 | 税/千元 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-A | 60 | 166 | 487528 | 502242 | 14714 | 5.37% | 5.55% | 2.96% | 0.517 | -10.73% | 11.81% | 2.6 | 0.3 |
| H3-A | 45 | 170 | 441371 | 452692 | 11321 | 4.76% | 4.91% | 2.32% | 0.556 | -8.84% | 9.05% | 2.7 | 0.3 |
| H3-L | 60 | 187 | 496946 | 519314 | 22369 | 5.49% | 5.76% | 3.17% | 0.458 | -12.57% | 13.47% | 2.0 | 0.2 |
| H3-L | 45 | 191 | 446962 | 463882 | 16920 | 4.83% | 5.06% | 2.47% | 0.465 | -10.89% | 10.18% | 2.2 | 0.2 |

## 4. G10 条件（NAV_account 主口径）

| 变体 | H | G10 条件 | 通过 |
|---|---:|---|---|
| H3-A | 60 | {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": true, "mdd_nav<=20%": true, "roic_if_u<25%": true} | False |
| H3-L | 60 | {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": false, "mdd_nav<=20%": true, "roic_if_u<25%": true} | False |

## 5. 结论

- H3-A H=60：NAV_account 期末 502242（NAV_adj 487528，差 +14714）；CAGR_NAV 5.55%、CAGR_excess 2.96%、Calmar 0.517；G10 pass=False（未过项：['cagr_excess>=3.5%']）。
- H3-L H=60：NAV_account 期末 519314（NAV_adj 496946，差 +22369）；CAGR_NAV 5.76%、CAGR_excess 3.17%、Calmar 0.458；G10 pass=False（未过项：['cagr_excess>=3.5%', 'calmar>=0.5']）。
- H3-A H=60 差额构成：税后分红 2,642 元（含税 2,936 / 税 294，34 笔含分红、5 笔含送转）；其余差额主要来自送转新增股份按 raw close 卖出所得（NAV_adj 退出时按原始股数×raw close 入账，未计入送转新增份额与现金分红；NAV_account 按调整后份额与税后分红记账，为 SPEC G10 主口径）。
- H3-L H=60 差额构成：税后分红 2,047 元（含税 2,275 / 税 227，30 笔含分红、5 笔含送转）；其余差额主要来自送转新增股份按 raw close 卖出所得（NAV_adj 退出时按原始股数×raw close 入账，未计入送转新增份额与现金分红；NAV_account 按调整后份额与税后分红记账，为 SPEC G10 主口径）。

## 6. 限制与口径

- CA data from Sina 历史分红明细 (per-10-share units converted to per-share); splits/transfers applied at ex-date with floor shares; bonus-share listing date not separately modeled (credited at ex-date).
- Dividend tax computed from eventual holding calendar days at exit (SPEC §3.5); H=45/60 trades never fall in <=30 days, so effective rate is 10%.
- CA coverage is measured on the frozen H3-A/H3-L H=60/45 portfolio trades only (215 unique codes); non-H3 modules are out of scope.
- NAV_account uses raw prices and is not adjusted for rights issues / placements / cash mergers; such events are not in the Sina dividend table.
- Frozen baseline conclusion (all variants Inconclusive) unchanged; this report only re-evaluates G10 accounting basis (NAV_account vs NAV_adj).
- NAV_adj vs NAV_account difference: the frozen NAV_adj portfolio engine realizes exits at raw proceeds (original shares × raw close), which omits bonus/transfer share additions and cash dividends accumulated in the qfq-adjusted mark; NAV_account credits them (net dividends at ex-date, adjusted shares), hence NAV_adj is conservative relative to NAV_account.
- Corporate-action cash interest is accrued on end-of-day cash only, matching the frozen engine.
