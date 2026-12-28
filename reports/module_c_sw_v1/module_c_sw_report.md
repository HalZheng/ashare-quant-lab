# Module C-SW 探索性 pooled panel 报告（申万一级行业，2021-12-13 ~ 2026-12-25）

- 生成时间：2026-12-27T15:18:52；代码版本：`aql.module_c_sw.v1.0.0`
- 复现：`.venv/Scripts/python.exe -m aql.analysis.module_c_sw --panel data/stocks/panel.parquet --sw-dir data/sw_industry --delist-period data/stocks/special_treatment/special_treatment_intervals.parquet --out-dir reports/module_c_sw_v1`
- 定位：**新探索口径**（申万一级行业，非冻结中证口径）；冻结 Module C 结论不变（IDX-1/2/2R 仍 Untestable）。

## 1. 数据与口径

- 行业指数：31 个申万一级价格指数（价格指数，非全收益 → `RETURN_TYPE_PROXY`）；相对收益基准 000300 全收益 H00300。
- 样本期：2021-12-13 ~ 2026-12-25；HS=[45, 60]；周数（基准 complete）：242，行业-周观测：7424。
- PIT 分类：申万 2021 新分类（start_date ≥ 2021-07-30），clean 映射 2416 只（fallback 当前成分 900 只，未映射面板股票 107 只）。
- 广度：**仅主板股票子集**（面板 3,423 只；申万 L1 含 ~1,800 只创业板/科创板/北交所未纳入）；OSRatio 需 N_valid≥30，RevRatio 需 N_valid≥30 且 N_oversold≥20，否则 unstable/NaN。
- 广度覆盖：行业-周 7967 行；OSRatio 有效 7453 行 / 257 周；RevRatio 有效 224 行 / 53 周（unstable 97.19%）；n_valid 中位 85，n_oversold 中位 1。
- 方法：two-way FE（industry+year）、按周聚类稳健 SE、块 bootstrap（block=ceil(H/5) 周）、BH-FDR 跨 6 个假设。

## 2.45 H=45 回归结果

| 假设 | 关键系数 | 系数 | 聚类 SE | t | p | BH q | 块 bootstrap 95% CI | n_obs | 周数 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| IDX-0 | D | 5.40% | 0.76% | 7.12 | 0.000 | 0.000 | [0.027931829076436213, 0.08323538089156995] | 7548 | 246 |
| IDX-V | D×high / joint | -4.87% | 1.28% | -3.79 | 0.000 | 0.000 | [-0.0859686374075543, 0.0060975227140412985] | 7548 | 246 |
| IDX-3 | D_resid | 4.13% | 1.06% | 3.88 | 0.000 | 0.000 | [-0.000282374187215208, 0.07050086890132101] | 7548 | 246 |
| IDX-1 | D×OSRatio | -0.09% | 5.10% | -0.02 | 0.987 | 0.987 | [-0.1208486759023031, 0.1641975157590273] | 7082 | 246 |
| IDX-2 | D×RevRatio | -0.53% | 2.40% | -0.22 | 0.825 | 0.987 | [-0.0545547241550613, 0.03999894142242889] | 210 | 48 |
| IDX-2R | D×OS / D×Rev (joint p) | -15.83% / 0.01% | 8.55% / 2.63% | -1.85 / 0.00 | 0.180 | 0.270 | [-0.46900066287031356, 0.2382261438027933] / [-0.06097158191995695, 0.05247099135345206] | 210 | 48 |

- 样本：{"base_complete": 7548, "os_valid": 7082, "rev_valid": 210, "both_valid": 210, "n_weeks_base": 246, "n_industries_base": 31}；有效独立检验数 2

## 2.60 H=60 回归结果

| 假设 | 关键系数 | 系数 | 聚类 SE | t | p | BH q | 块 bootstrap 95% CI | n_obs | 周数 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| IDX-0 | D | 7.62% | 0.94% | 8.13 | 0.000 | 0.000 | [0.04340761754020332, 0.10729123381752509] | 7424 | 242 |
| IDX-V | D×high / joint | -5.16% | 1.50% | -3.43 | 0.001 | 0.001 | [-0.0904022208577393, 0.017574940482796966] | 7424 | 242 |
| IDX-3 | D_resid | 5.49% | 1.19% | 4.63 | 0.000 | 0.000 | [0.0006228789473497842, 0.0913068326502348] | 7424 | 242 |
| IDX-1 | D×OSRatio | -1.65% | 6.01% | -0.28 | 0.783 | 0.783 | [-0.1685642007207229, 0.18990279078242622] | 6966 | 242 |
| IDX-2 | D×RevRatio | -1.17% | 2.91% | -0.40 | 0.689 | 0.783 | [-0.08505508812639362, 0.04863307147940199] | 210 | 48 |
| IDX-2R | D×OS / D×Rev (joint p) | -11.93% / -0.43% | 10.19% / 2.83% | -1.17 / -0.15 | 0.476 | 0.714 | [-0.5233717507795969, 0.15643692007310592] / [-0.08285256320540128, 0.03948062433861468] | 210 | 48 |

- 样本：{"base_complete": 7424, "os_valid": 6966, "rev_valid": 210, "both_valid": 210, "n_weeks_base": 242, "n_industries_base": 31}；有效独立检验数 2

## 3. 结论与限制

- H=45：IDX-0 D=5.40% (p=0.000, q=0.000)；IDX-1 D×OSRatio=-0.09% (p=0.987)，OSRatio 主效应=9.02% (p=0.029)；IDX-2 D×RevRatio=-0.53% (p=0.825)；IDX-2R joint p=0.180；IDX-3 D_resid=4.13% (p=0.000)；IDX-V D×high=-4.87% (joint p=0.000)。
- H=60：IDX-0 D=7.62% (p=0.000, q=0.000)；IDX-1 D×OSRatio=-1.65% (p=0.783)，OSRatio 主效应=19.46% (p=0.000)；IDX-2 D×RevRatio=-1.17% (p=0.689)；IDX-2R joint p=0.476；IDX-3 D_resid=5.49% (p=0.000)；IDX-V D×high=-5.16% (joint p=0.001)。
- 内部共振判据（预注册）：IDX-1 的 D×OSRatio 交互项在 H=45/60 均为接近 0 且不显著（p=0.987 / 0.783）→ 按“交互项是否在 D 之上提供增量”的判据，OSRatio 未显示对 D 的共振放大；但 IDX-1 中 OSRatio 水平主效应为正且显著（H=45 +9.0% p=0.029；H=60 +19.5% p<0.001），这是本探索样本中的额外线索（非原假设交互形式），需新预注册后复验，不能直接当作确认。
- 功效提示：IDX-1 样本充足（H=60 n=6966，242 周）；IDX-2/IDX-2R 因主板子集 N_oversold>=20 仅 53 周 / 210 观测有效，严重欠功效，只能视为 inconclusive，不能据此宣称 RevRatio 无效。归属映射：申万 clean 分类覆盖 2416 只，当前成分 fallback 900 只，未映射面板股 107 只。
- 解释边界：本报告是**申万 2021 新分类、2021-12-13 起、主板子集广度、价格指数收益**的新探索口径，不能替代/改写冻结中证 Module C 的历史结论（后者 IDX-1/2/2R 仍 Untestable）；所有 p 值为探索性、跨 6 假设 BH-FDR，样本仅约 5 年 31 行业，且行业收益为价格指数（RETURN_TYPE_PROXY）。

- NEW exploratory universe (SW L1 2021 taxonomy, 2021-12-13 onwards); NOT the frozen CSI Module C universe; frozen Module C IDX-1/2/2R remain Untestable.
- Breadth OSRatio/RevRatio computed on main-board member subset only (~1,800 SW members are 300/688/BJ and not in the main-board stock panel); industry index return includes all members -> breadth/return universe mismatch, a proxy.
- SW L1 index daily is a price index (no free total-return series) -> RETURN_TYPE_PROXY; relative return uses 000300 total return H00300 as broad benchmark.
- SW taxonomy mapping is clean only for 2021-07-30+; only current components are available for fallback (symbols with no post-2021 classification row); current component snapshot used for fallback only, PIT membership built from classification start_date rows.
- Some 2021-2022 weekly breadth rows fail N_valid>=30 / N_oversold>=20 thresholds -> OSRatio/RevRatio NaN (fail-closed); IDX-1/2/2R samples are restricted to valid rows, reducing power.
- Main-board subset makes RevRatio valid in only 224 industry-weeks (53 weeks); IDX-2/IDX-2R H=60 regression uses 210 observations -> severely underpowered (inconclusive, not a refutation).
- SW clean taxonomy covers 2416 panel symbols; 900 current-component symbols have no post-2021 classification row and use a current-component fallback; 107 panel symbols are unmapped and excluded from breadth.
- Industry return/Rsi uses all available history for warm-up (older 28 industries from 2014/1999; 3 new industries start 2021-12-13) while evaluation rows start 2021-12-13; no earlier-period claims.
- p-values are exploratory with BH-FDR over 6 hypotheses; sample ~5 years x 31 industries; not a confirmation and does not alter frozen Module C conclusions.
