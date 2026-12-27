# Module A 个股截面反转 — 全市场正式报告（SPEC-v1.4）

- 生成时间：2026-12-27T11:45:56
- 数据：`data/stocks/panel.parquet`（SHA-256 `5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db`）
- 代码版本：`aql.module_a_eval.v1.4.0`；种子：42
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.module_a_eval --panel data/stocks/panel.parquet --out reports/module_a_full.json --out-dir reports`

## 1. 数据质量（G0）

- 股票数：3423；行数：10,556,018；区间：2010-01-04 ~ 2026-12-25；交易日 4124；周 869
- isST flags 覆盖率：100.00%；ST 行占比：3.86%；退市/停牌末 bar 提前股票：230；含退市股：230
- 重复 code-date：0；G0：PASS；检查项：{"codes_with_data_ge_3000": true, "flags_ok_ratio_ge_0_99": true, "no_duplicate_code_date": true, "start_2010": true, "end_2026": true, "delisted_included": true}
- G0 caveats：["historical name series (ST/*ST/退 cross-check per SPEC v1.1 §3.2.4) is not available; baostock isST is the only ST flag", "delisting-period (退市整理期) stocks whose name no longer carries ST are not flagged by baostock isST and can pass eligibility", "230 delisted codes use baostock turn-derived float shares (verified vs Sina shares on active codes, median ratio 1.0)"]

## 2. 基线变体总览（H=60 主口径 / H=45 确认）

| 变体 | H | 触发周 | 信号 | 事件 | 簇 | mean(R_H) | mean(E_main) | CI 95% | win_H | win_excess | PF | payoff | E_size | MDE | Tier | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| H1 | 60 | 376 | 5891 | 5657 | 365 | 9.34% | 3.58% | [2.15%, 4.92%] | 68.18% | 56.43% | 3.32 | 1.55 | 1.68% | 3.63% | Tier A | Inconclusive |
| H1 | 45 | 386 | 6203 | 5965 | 377 | 7.49% | 2.66% | [1.22%, 3.89%] | 66.91% | 55.07% | 3.10 | 1.53 | 1.34% | 2.48% | Tier A | Inconclusive |
| H2 | 60 | 300 | 4441 | 4310 | 294 | 12.80% | 5.65% | [3.64%, 7.28%] | 73.53% | 61.51% | 5.16 | 1.86 | 2.45% | 3.57% | Tier A | Inconclusive |
| H2 | 45 | 304 | 4585 | 4455 | 299 | 9.84% | 4.43% | [3.29%, 5.27%] | 72.26% | 58.79% | 4.78 | 1.83 | 2.23% | 3.07% | Tier A | Inconclusive |
| H2-R1 | 60 | 200 | 1659 | 1620 | 192 | 8.02% | 4.27% | [2.54%, 6.03%] | 64.07% | 56.60% | 2.83 | 1.59 | 2.08% | 4.01% | Tier A | Inconclusive |
| H2-R1 | 45 | 203 | 1704 | 1666 | 196 | 7.20% | 3.69% | [2.14%, 5.01%] | 62.48% | 55.34% | 2.85 | 1.71 | 1.96% | 3.14% | Tier A | Inconclusive |
| H2-R2 | 60 | 214 | 2298 | 2202 | 208 | 12.89% | 5.84% | [3.86%, 7.50%] | 74.07% | 60.17% | 5.19 | 1.82 | 2.63% | 4.96% | Tier A | Inconclusive |
| H2-R2 | 45 | 218 | 2343 | 2249 | 214 | 10.77% | 5.02% | [3.87%, 6.06%] | 71.81% | 59.36% | 5.03 | 1.97 | 2.79% | 4.24% | Tier A | Inconclusive |
| H3-A | 60 | 85 | 175 | 171 | 81 | 8.19% | 4.20% | [1.67%, 6.90%] | 61.40% | 55.56% | 2.93 | 1.84 | 1.76% | 5.29% | Tier A | Inconclusive |
| H3-A | 45 | 85 | 178 | 174 | 81 | 6.08% | 3.18% | [0.99%, 5.35%] | 65.52% | 54.60% | 2.71 | 1.43 | 1.37% | 3.91% | Tier A | Inconclusive |
| H3-L | 60 | 85 | 193 | 189 | 81 | 10.07% | 5.79% | [2.73%, 9.14%] | 62.96% | 56.08% | 3.35 | 1.97 | 3.37% | 6.47% | Tier A | Inconclusive |
| H3-L | 45 | 85 | 195 | 191 | 81 | 6.49% | 3.30% | [1.41%, 5.34%] | 63.35% | 52.88% | 2.70 | 1.56 | 1.57% | 4.22% | Tier A | Inconclusive |
| H3-R | 60 | 93 | 191 | 187 | 87 | 6.75% | 3.86% | [1.46%, 6.37%] | 59.89% | 55.61% | 2.43 | 1.62 | 1.49% | 4.99% | Tier A | Inconclusive |
| H3-R | 45 | 93 | 193 | 189 | 87 | 4.61% | 2.93% | [0.94%, 5.02%] | 60.32% | 55.03% | 2.12 | 1.40 | 1.18% | 3.71% | Tier A | Inconclusive |
| H3-M | 60 | 68 | 147 | 146 | 66 | 7.95% | 4.07% | [0.91%, 7.28%] | 60.96% | 54.79% | 2.75 | 1.76 | 1.23% | 6.32% | Tier A | Inconclusive |
| H3-M | 45 | 68 | 150 | 149 | 66 | 7.15% | 4.25% | [1.64%, 6.83%] | 65.10% | 59.73% | 3.07 | 1.64 | 2.17% | 5.09% | Tier A | Inconclusive |
| H3-MR | 60 | 35 | 79 | 78 | 35 | 9.82% | 4.31% | [-0.13%, 8.99%] | 66.67% | 57.69% | 3.22 | 1.61 | 1.01% | 8.30% | Tier A | Directionally Consistent |
| H3-MR | 45 | 35 | 81 | 80 | 35 | 9.42% | 5.03% | [1.58%, 8.59%] | 73.75% | 60.00% | 5.11 | 1.82 | 2.79% | 6.39% | Tier A | Directionally Consistent |
| H3-M-L | 60 | 68 | 161 | 160 | 67 | 8.91% | 5.06% | [1.68%, 8.65%] | 60.62% | 55.00% | 2.89 | 1.88 | 2.24% | 7.14% | Tier A | Inconclusive |
| H3-M-L | 45 | 68 | 162 | 161 | 67 | 7.40% | 4.32% | [2.13%, 6.61%] | 62.11% | 58.39% | 3.11 | 1.90 | 2.30% | 4.99% | Tier A | Inconclusive |
| H3-MR-L | 60 | 35 | 85 | 85 | 35 | 13.37% | 7.85% | [3.19%, 13.04%] | 65.88% | 62.35% | 4.31 | 2.23 | 4.60% | 10.49% | Tier A | Inconclusive |
| H3-MR-L | 45 | 35 | 85 | 85 | 35 | 10.55% | 5.60% | [2.75%, 8.66%] | 68.24% | 61.18% | 5.37 | 2.50 | 3.36% | 6.67% | Tier A | Inconclusive |

## 3. Gate 核验（SPEC-v1.4 §6.4）

| Gate | H2 | H3-A | H3-L | H3-R | H3-M | H3-MR |
|---|---|---|---|---|---|---|
| G0 | PASS | PASS | PASS | PASS | PASS | PASS |
| G-P | PASS | PASS | PASS | PASS | PASS | PASS |
| G1 | PASS | PASS | PASS | PASS | PASS | FAIL |
| G2 | PASS | FAIL | FAIL | FAIL | FAIL | FAIL |
| G3 | PASS | PASS | PASS | PASS | PASS | PASS |
| G4 | N/A | PASS | PASS | PASS | PASS | PASS |
| G5 | PASS | PASS | PASS | PASS | PASS | PASS |
| G6 | MERGED | MERGED | MERGED | MERGED | MERGED | MERGED |
| G7 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| G8 | N/A | FAIL | FAIL | FAIL | FAIL | PASS |
| G9 | N/A | FAIL | FAIL | N/A | N/A | N/A |
| G10 | N/A | FAIL | FAIL | N/A | N/A | N/A |

### H2：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 294, "mde": 0.035677818491380436}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.05648792260401264, "ci60": [0.03641803084133773, 0.0728418223846798], "mean_E_main_45": 0.04425059629268771, "profit_factor": 5.1601751995425404, "payoff": 1.8579236045055343, "E_size": 0.024466595214662348}
- G2: **PASS** — H2/H1 signal study: win_excess>=55% (H60/H45); 70% absolute win threshold not applied (v1.4 footnote)；值={"win_H_60": 0.7352668213457076, "win_excess_60": 0.6150812064965198, "win_excess_45": 0.5878787878787879, "win_excess_ci60": [0.5495883042440631, 0.6637869894670418]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04562266094085345, "hist_2010_2020": 0.037653963368737144, "positive_year_ratio": 0.7333333333333333, "single_year_contribution": 0.35987380394635693}
- G4: **N/A** — not applicable / Tier C；值=null
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.2969559176168242, "max_loss": -0.8131640862722083, "portfolio": "N/A (not simulated)"}
- G8: **N/A** — H1/H2 full signals have no frequency cap；值=null
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-A：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 81, "mde": 0.05293111542479872}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0420128544425678, "ci60": [0.016725497257775727, 0.0689613569566396], "mean_E_main_45": 0.03175754731805868, "profit_factor": 2.9329833677261736, "payoff": 1.8435895454278806, "E_size": 0.017640071255335656}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6140350877192983, "win_H_45": 0.6551724137931034, "win_excess_60": 0.5555555555555556, "win_excess_45": 0.5459770114942529, "week_excess_mean": 0.0363147762135175, "win_excess_ci60": [0.48, 0.6296296296296297]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.03562659682442713, "hist_2010_2020": 0.03935260899236444, "positive_year_ratio": 0.75, "single_year_contribution": 0.3027274738431471}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — ST+deferred+delisted ratio reported; if >5% explain；值={"u": 0.10949265700016829, "mdd_nav": -0.11223044754737777, "mdd_strategy": -0.14684268176006088, "binding_mdd": "MDD_strategy<=40% (u<25%)", "cvar5": -0.2766228796395125, "max_loss": -0.522026193909969, "max_concurrent": 20, "st_limit_down_delisted_union_rate": 0.1111111111111111, "st_deferred_delisted_union_rate": 0.1286549707602339, "st_during_hold_rate": 0.005847953216374269, "limit_down_defer_rate": 0.011695906432748537, "delisted_rate": 0.10526315789473684}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.0, "max_year_trades": 43, "n_years_total": 17}
- G9: **FAIL** — not above median；值={"h3_mean": 0.0420128544425678, "n_draws": 1000, "p50": 0.04692579416162721, "p95": 0.07823245164232444, "percentile_rank": 0.34, "above_p95": false, "above_p50": false}
- G10: **FAIL** — 5% target; B_ivw not a gate；值={"cagr_nav": 0.05024031936827189, "cagr_excess": 0.02433637738208172, "cagr_excess_bcm": 0.019857545661297698, "calmar": 0.4476532034416336, "mdd_nav": -0.11223044754737777, "u": 0.10949265700016829, "roic_ann": 0.37380705439349754, "capital_idle": true, "conds": {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": false, "mdd_nav<=20%": true, "roic_if_u<25%": true}, "b_ivw": "not available; B_ivw reference only, not a gate"}

### H3-L：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 81, "mde": 0.06467198190433229}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0578979945642474, "ci60": [0.027315989844070913, 0.09140576364934064], "mean_E_main_45": 0.032993649506509355, "profit_factor": 3.345002980958988, "payoff": 1.9676488123288165, "E_size": 0.03370438983207033}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6296296296296297, "win_H_45": 0.6335078534031413, "win_excess_60": 0.5608465608465608, "win_excess_45": 0.5287958115183246, "week_excess_mean": 0.05745954077000153, "win_excess_ci60": [0.4891304347826087, 0.6335117412264786]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04781005983506435, "hist_2010_2020": 0.030608983521591856, "positive_year_ratio": 0.9166666666666666, "single_year_contribution": 0.2881884925377197}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — ST+deferred+delisted ratio reported; if >5% explain；值={"u": 0.13321601584545226, "mdd_nav": -0.14106503343190635, "mdd_strategy": -0.20431122349234132, "binding_mdd": "MDD_strategy<=40% (u<25%)", "cvar5": -0.2726074109568789, "max_loss": -0.41429963481026144, "max_concurrent": 20, "st_limit_down_delisted_union_rate": 0.031746031746031744, "st_deferred_delisted_union_rate": 0.0582010582010582, "st_during_hold_rate": 0.010582010582010581, "limit_down_defer_rate": 0.010582010582010581, "delisted_rate": 0.015873015873015872}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.0, "max_year_trades": 47, "n_years_total": 17}
- G9: **FAIL** — only above median -> weak evidence；值={"h3_mean": 0.0578979945642474, "n_draws": 1000, "p50": 0.04827080015319894, "p95": 0.08323107456629032, "percentile_rank": 0.716, "above_p95": false, "above_p50": true}
- G10: **FAIL** — 5% target; B_ivw not a gate；值={"cagr_nav": 0.055277063591480324, "cagr_excess": 0.029373121605290153, "cagr_excess_bcm": 0.023923878397280676, "calmar": 0.3918551766279003, "mdd_nav": -0.14106503343190635, "u": 0.13321601584545226, "roic_ann": 0.39729975335697293, "capital_idle": true, "conds": {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": false, "mdd_nav<=20%": true, "roic_if_u<25%": true}, "b_ivw": "not available; B_ivw reference only, not a gate"}

### H3-R：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 87, "mde": 0.04990284108326036}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0385544817764794, "ci60": [0.01458417876426178, 0.0637308704583342], "mean_E_main_45": 0.029299936105952083, "profit_factor": 2.425105079733131, "payoff": 1.6239542944641505, "E_size": 0.014858363074991639}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.5989304812834224, "win_H_45": 0.6031746031746031, "win_excess_60": 0.5561497326203209, "win_excess_45": 0.5502645502645502, "week_excess_mean": 0.031808430579750885, "win_excess_ci60": [0.4810810810810811, 0.6318681318681318]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.03235262667378336, "hist_2010_2020": 0.035361416083291033, "positive_year_ratio": 0.75, "single_year_contribution": 0.3507875501449527}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.28448354083889277, "max_loss": -0.522026193909969, "portfolio": "N/A (not simulated)"}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.470588235294118, "max_year_trades": 48, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-M：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 66, "mde": 0.06317860449217322}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.04070954404388741, "ci60": [0.009149689417984988, 0.0728001366373486], "mean_E_main_45": 0.04245611163777818, "profit_factor": 2.7492776334311553, "payoff": 1.760773315792987, "E_size": 0.012294124680850609}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6095890410958904, "win_H_45": 0.6510067114093959, "win_excess_60": 0.547945205479452, "win_excess_45": 0.5973154362416108, "week_excess_mean": 0.027055229791151374, "win_excess_ci60": [0.4585920912951168, 0.6329113924050633]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.032556143081220304, "hist_2010_2020": 0.02744601745630888, "positive_year_ratio": 0.7, "single_year_contribution": 0.45753296420042544}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.2608617664649856, "max_loss": -0.30860202247880025, "portfolio": "N/A (not simulated)"}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 4.0, "max_year_trades": 48, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-MR：Directionally Consistent
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 35, "mde": 0.08303528346368785}
- G1: **FAIL** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.04311780020955083, "ci60": [-0.0012562729753798723, 0.0898870897490316], "mean_E_main_45": 0.05033784563301089, "profit_factor": 3.2247596833564818, "payoff": 1.6123798416782409, "E_size": 0.010133191505633311}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6666666666666666, "win_H_45": 0.7375, "win_excess_60": 0.5769230769230769, "win_excess_45": 0.6, "week_excess_mean": 0.029725269837004464, "win_excess_ci60": [0.45121951219512196, 0.6933333333333334]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.01981945084555474, "hist_2010_2020": 0.012654540910428934, "positive_year_ratio": 0.8, "single_year_contribution": 0.5874862221675393}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.3092455329402769, "max_loss": -0.41429963481026144, "portfolio": "N/A (not simulated)"}
- G8: **PASS** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 2.0588235294117645, "max_year_trades": 24, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

## 4. 随机对照（G9）

| 对照 | n_draws | p50 | p95 | 策略 mean(E_main) | 百分位 | >p95 | >p50 |
|---|---:|---:|---:|---:|---:|---|---|
| C1-A | 1000 | 4.69% | 7.82% | 4.20% | 0.340 | False | False |
| C1-L | 1000 | 4.83% | 8.32% | 5.79% | 0.716 | False | True |
| C2 | 1000 | -0.03% | 2.01% | 4.20% | 1.000 | True | True |

## 5. 组合级（C=20 万，P=1 万，并发≤20，PIT 现金利率）

| 变体 | H | 交易 | 期末 NAV | CAGR_NAV | CAGR_cash | CAGR_excess | B_main CAGR | B_cash_matched | CAGR_excess_bcm | u | ROIC_ann | MDD_NAV | MDD_strategy | Calmar | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-A | 60 | 170 | 461,057 | 5.02% | 2.59% | 2.43% | 6.68% | 3.04% | 1.99% | 10.95% | 37.38% | -11.22% | -14.68% | 0.45 | 0.56 |
| H3-A | 45 | 174 | 429,839 | 4.59% | 2.59% | 2.00% | 6.50% | 2.92% | 1.67% | 8.46% | 36.45% | -9.42% | -15.46% | 0.49 | 0.55 |
| H3-L | 60 | 187 | 500,213 | 5.53% | 2.59% | 2.94% | 6.68% | 3.14% | 2.39% | 13.32% | 39.73% | -14.11% | -20.43% | 0.39 | 0.57 |
| H3-L | 45 | 191 | 448,551 | 4.85% | 2.59% | 2.26% | 6.50% | 2.98% | 1.87% | 10.07% | 35.98% | -11.37% | -18.11% | 0.43 | 0.53 |

## 6. 参数邻域（G4）与敏感性

- 108 邻域组合：mean(E_main_60)>0 比例 108/108 = 100.00%（有事件组合 108/108 = 100.00%）
- 1D 敏感性 / 持有期 / 确认分支共 40 行，详见 JSON `sensitivity`。

## 7. 持有期表（H=20/45/60/90/120）

| 变体 | H | 事件 | mean(R_H) | mean(E_main) | win_H | win_excess | PF | CVaR5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-A | 20 | 189 | 4.08% | 2.35% | 59.26% | 56.08% | 2.14 | -23.86% |
| H3-A | 45 | 174 | 6.08% | 3.18% | 65.52% | 54.60% | 2.71 | -26.36% |
| H3-A | 60 | 171 | 8.19% | 4.20% | 61.40% | 55.56% | 2.93 | -27.66% |
| H3-A | 90 | 168 | 6.74% | 2.47% | 62.50% | 50.60% | 2.25 | -38.33% |
| H3-A | 120 | 164 | 8.16% | 3.71% | 57.93% | 53.66% | 2.42 | -40.66% |
| H3-L | 20 | 206 | 3.21% | 1.70% | 57.77% | 53.88% | 1.88 | -22.41% |
| H3-L | 45 | 191 | 6.49% | 3.30% | 63.35% | 52.88% | 2.70 | -25.81% |
| H3-L | 60 | 189 | 10.07% | 5.79% | 62.96% | 56.08% | 3.35 | -27.26% |
| H3-L | 90 | 188 | 10.82% | 6.23% | 62.23% | 54.79% | 3.09 | -37.71% |
| H3-L | 120 | 184 | 10.98% | 6.21% | 58.70% | 55.98% | 2.80 | -39.72% |
| H2 | 20 | 5121 | 8.76% | 3.91% | 69.50% | 60.77% | 4.65 | -20.61% |
| H2 | 45 | 4455 | 9.84% | 4.43% | 72.26% | 58.79% | 4.78 | -24.69% |
| H2 | 60 | 4310 | 12.80% | 5.65% | 73.53% | 61.51% | 5.16 | -29.70% |
| H2 | 90 | 3970 | 11.43% | 5.82% | 64.79% | 56.65% | 3.36 | -37.47% |
| H2 | 120 | 3777 | 10.88% | 6.03% | 60.02% | 56.26% | 2.85 | -41.63% |
| H1 | 20 | 7379 | 5.39% | 1.88% | 65.51% | 54.19% | 2.76 | -25.71% |
| H1 | 45 | 5965 | 7.49% | 2.66% | 66.91% | 55.07% | 3.10 | -30.79% |
| H1 | 60 | 5657 | 9.34% | 3.58% | 68.18% | 56.43% | 3.32 | -34.88% |
| H1 | 90 | 5169 | 7.98% | 3.84% | 58.81% | 52.85% | 2.30 | -42.51% |
| H1 | 120 | 4884 | 8.49% | 4.10% | 55.45% | 51.95% | 2.22 | -45.34% |

## 8. 分年表（H3-A H=60）

| 年份 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |
|---:|---:|---:|---:|---:|---:|
| 2010 | 6 | 22.38% | 1.82% | 100.00% | 50.00% |
| 2011 | 12 | 4.76% | 4.73% | 66.67% | 75.00% |
| 2012 | 21 | 14.19% | 7.20% | 76.19% | 61.90% |
| 2013 | 4 | 19.83% | -0.77% | 100.00% | 25.00% |
| 2017 | 20 | -5.85% | -1.57% | 25.00% | 30.00% |
| 2018 | 43 | 0.97% | 5.06% | 44.19% | 60.47% |
| 2019 | 6 | 33.41% | 7.35% | 83.33% | 33.33% |
| 2020 | 7 | 4.34% | 3.19% | 57.14% | 42.86% |
| 2021 | 13 | 13.40% | 6.91% | 69.23% | 53.85% |
| 2022 | 7 | 11.03% | -4.83% | 85.71% | 28.57% |
| 2024 | 21 | 20.44% | 8.76% | 80.95% | 71.43% |
| 2026 | 11 | -0.48% | 0.91% | 54.55% | 72.73% |

## 9. 跳过原因 / 费用敏感性

- H3-A H=60 跳过原因：{"HOLDING_WINDOW": 80, "LIMIT_UP_OPEN": 1, "OPEN_POSITION": 3}
- H3-L H=60 跳过原因：{"HOLDING_WINDOW": 62, "LIMIT_UP_OPEN": 1, "OPEN_POSITION": 3}

| 变体 | 费用情景 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |
|---|---|---:|---:|---:|---:|---:|
| H3-A_H60 | base_comm0.025_slip0.05 | 171 | 8.19% | 4.20% | 61.40% | 55.56% |
| H3-A_H60 | slip0.10 | 171 | 8.08% | 4.09% | 60.23% | 55.56% |
| H3-A_H60 | slip0.20 | 171 | 7.86% | 3.88% | 60.23% | 54.97% |
| H3-A_H60 | comm0.05_slip0.05 | 171 | 8.18% | 4.20% | 61.40% | 55.56% |
| H3-A_H60 | comm0.10_slip0.05 | 171 | 8.08% | 4.10% | 60.23% | 55.56% |
| H3-A_H60 | comm0.05_slip0.20 | 171 | 7.86% | 3.87% | 60.23% | 54.97% |
| H3-L_H60 | base_comm0.025_slip0.05 | 189 | 10.07% | 5.79% | 62.96% | 56.08% |
| H3-L_H60 | slip0.10 | 189 | 9.96% | 5.68% | 62.43% | 56.08% |
| H3-L_H60 | slip0.20 | 189 | 9.74% | 5.46% | 62.43% | 55.56% |
| H3-L_H60 | comm0.05_slip0.05 | 189 | 10.07% | 5.78% | 62.96% | 56.08% |
| H3-L_H60 | comm0.10_slip0.05 | 189 | 9.97% | 5.68% | 62.43% | 56.08% |
| H3-L_H60 | comm0.05_slip0.20 | 189 | 9.74% | 5.45% | 62.43% | 55.56% |

- 红利低波风格控制：{"H3-A_H60": {"status": "ok", "n_overlap": 128, "mean_net": 0.06492641903401163, "mean_lowvol_ret": 0.01733639869771203, "alpha": 0.03955190893809216, "beta_lowvol": 1.463655199581228, "se_alpha": 0.02119184508950394, "se_beta": 0.31644422609737044, "t_alpha": 1.8663740118448553, "p_alpha": 0.061989056458264136, "alpha_disappears": false, "flag": null, "note": "OLS net ~ alpha + beta*H30269 same-window return, cluster-robust by week; events before 2013-12-19 excluded"}, "H3-L_H60": {"status": "ok", "n_overlap": 140, "mean_net": 0.0915405313881727, "mean_lowvol_ret": 0.02008035814659433, "alpha": 0.06716205629305473, "beta_lowvol": 1.214045831112459, "se_alpha": 0.028342631115445712, "se_beta": 0.36895035309032964, "t_alpha": 2.369647899642381, "p_alpha": 0.017805032282864897, "alpha_disappears": false, "flag": null, "note": "OLS net ~ alpha + beta*H30269 same-window return, cluster-robust by week; events before 2013-12-19 excluded"}}

### 风险专项说明（ST+跌停+退市 >5%）

- H3-A H=60：事件 171；ST_DURING_HOLD 1；跌停顺延 2；退出顺延 4；退市退出 18；ST/跌停/退市并集 19 (11.11%)；ST/顺延/退市并集 12.87%。SPEC v1.4 G7 requires special explanation when ST+limit-down+delisted >5%. baostock isST does not flag delisting-period (退市整理期) stocks whose name dropped ST, and historical daily names are unavailable; these stocks were not excluded ex ante (no post-hoc rule change to rescue results). Manual review recommended before any execution.
- H3-L H=60：事件 189；ST_DURING_HOLD 2；跌停顺延 2；退出顺延 7；退市退出 3；ST/跌停/退市并集 6 (3.17%)；ST/顺延/退市并集 5.82%。below 5% threshold

## 10. 冻结配置与 2027 前瞻

- 参数哈希：`b0a29c68e0a580eb7d1d7f5ecfc43b29988e3cecc9d437043f5656c2cfe0d5b1`；冻结配置：`reports\module_a_frozen_config.json`
- 前瞻计划：Freeze rules/params; 2027-01-01 onward forward record, >=24 months and >=5 independent trigger weeks or >=15 trades; no tuning; Implementation Validation vs Statistical Validation kept separate.

## 11. 限制与口径说明

- Full-market panel uses Sina raw OHLC + qfq adj + daily outstanding shares; amount is proxied by volume*typical price (ADV20 ranking only).
- Historical isST from baostock (date,isST); rows without flags fail-closed (excluded from eligible pool).
- Corporate-action cash ledger not built: CA_coverage=0%, NAV_account not published; NAV_adj is price-continuous qfq total-return-like, not real account cash dividends.
- Cash rate uses Shibor 1W as 7-day MMF proxy (O-9 pending); cash interest accrues daily on end-of-day cash.
- B_main benchmark uses overlapping weekly equal-weight all-main-board H-day buy-and-hold cohorts (1/K NAV per cohort) with fees; it is an approximation of same-day-entry same-H all-main-board equal-weight.
- C1-A/C1-L/C2 use 1000 independent draws; details persisted in reports/module_a_c1_draws.parquet.
- 2021-2026 is a known development sample, not out-of-sample; 2027 forward record is separate.
- No parameter tuning after seeing results; all tested configurations are persisted in JSON.
- Fee sensitivity re-prices strategy costs only; benchmark B_main held at baseline cost.
