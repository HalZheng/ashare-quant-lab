# Module A 个股截面反转 — 全市场正式报告（SPEC-v1.4）

- 生成时间：2026-12-28T00:07:14
- 数据：`data/stocks_baostock_amount/panel_exact_amount.parquet`（SHA-256 `a5133a4c75ebdadddd38c2b3056d31fa1b6575e965001cb92873f588a942eab1`）
- 代码版本：`aql.module_a_eval.v1.4.0`；种子：42
- 复现命令：`.venv/Scripts/python.exe -m aql.analysis.module_a_eval --panel data/stocks_baostock_amount/panel_exact_amount.parquet --out D:/Code/WorkSpace/ashare-quant-lab/reports/module_a_amount_fidelity_v1/exact_amount_full.json --out-dir D:/Code/WorkSpace/ashare-quant-lab/reports/module_a_amount_fidelity_v1/exact_amount --delist-period data/stocks/special_treatment/special_treatment_intervals.parquet`

## 1. 数据质量（G0）

- 股票数：3423；行数：10,556,018；区间：2010-01-04 ~ 2026-12-25；交易日 4124；周 869
- isST flags 覆盖率：100.00%；ST 行占比：3.86%；退市/停牌末 bar 提前股票：230；含退市股：230
- 数据修复 overlay（special_treatment_v1）：退市整理期剔除 2295 行 / 114 只（start_date~last_bar 区间，15/30 交易日校验通过）
- 重复 code-date：0；G0：PASS；检查项：{"codes_with_data_ge_3000": true, "flags_ok_ratio_ge_0_99": true, "no_duplicate_code_date": true, "start_2010": true, "end_2026": true, "delisted_included": true}
- G0 caveats：["special-treatment overlay applied: delist_period rows=2295 (114 codes) from special_treatment_v1; excluded from eligibility and entry", "SZ name-derived ST flag vs baostock isST: 0 mismatches on 5.2M matched rows; SH ST/*ST still relies on baostock isST (SH historical name-change table not available at row level); SH delisting-period start verified by CNINFO announcements + 15/30 trading-day count", "230 delisted codes use baostock turn-derived float shares (verified vs Sina shares on active codes, median ratio 1.0)"]

## 2. 基线变体总览（H=60 主口径 / H=45 确认）

| 变体 | H | 触发周 | 信号 | 事件 | 簇 | mean(R_H) | mean(E_main) | CI 95% | win_H | win_excess | PF | payoff | E_size | MDE | Tier | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| H1 | 60 | 354 | 5782 | 5548 | 342 | 9.74% | 3.93% | [2.51%, 5.34%] | 68.84% | 56.81% | 3.60 | 1.63 | 2.05% | 3.71% | Tier A | Inconclusive |
| H1 | 45 | 365 | 6093 | 5855 | 356 | 7.84% | 2.98% | [1.50%, 4.19%] | 67.51% | 55.42% | 3.39 | 1.63 | 1.67% | 2.48% | Tier A | Inconclusive |
| H2 | 60 | 275 | 4360 | 4232 | 269 | 12.96% | 5.71% | [3.66%, 7.35%] | 73.87% | 61.58% | 5.24 | 1.85 | 2.50% | 3.74% | Tier A | Inconclusive |
| H2 | 45 | 279 | 4504 | 4377 | 274 | 9.95% | 4.47% | [3.34%, 5.32%] | 72.56% | 58.88% | 4.86 | 1.84 | 2.27% | 3.22% | Tier A | Inconclusive |
| H2-R1 | 60 | 177 | 1623 | 1588 | 172 | 8.13% | 4.27% | [2.54%, 6.06%] | 64.29% | 56.36% | 2.85 | 1.59 | 2.09% | 4.25% | Tier A | Inconclusive |
| H2-R1 | 45 | 180 | 1668 | 1634 | 176 | 7.29% | 3.72% | [2.18%, 5.11%] | 62.67% | 55.26% | 2.88 | 1.72 | 1.99% | 3.32% | Tier A | Inconclusive |
| H2-R2 | 60 | 192 | 2251 | 2159 | 187 | 13.11% | 5.91% | [3.83%, 7.63%] | 74.62% | 60.26% | 5.29 | 1.80 | 2.70% | 5.26% | Tier A | Inconclusive |
| H2-R2 | 45 | 196 | 2296 | 2206 | 193 | 10.94% | 5.10% | [3.96%, 6.18%] | 72.30% | 59.47% | 5.14 | 1.97 | 2.88% | 4.48% | Tier A | Inconclusive |
| H3-A | 60 | 85 | 171 | 167 | 79 | 10.01% | 5.97% | [2.87%, 9.43%] | 62.87% | 56.89% | 3.51 | 2.07 | 3.66% | 6.15% | Tier A | Inconclusive |
| H3-A | 45 | 85 | 174 | 170 | 79 | 6.91% | 3.90% | [1.76%, 6.19%] | 65.29% | 53.53% | 2.99 | 1.59 | 2.19% | 4.09% | Tier A | Inconclusive |
| H3-L | 60 | 85 | 193 | 189 | 81 | 9.95% | 5.67% | [2.55%, 9.07%] | 62.43% | 56.08% | 3.34 | 2.01 | 3.23% | 6.44% | Tier A | Inconclusive |
| H3-L | 45 | 85 | 195 | 191 | 81 | 6.43% | 3.24% | [1.18%, 5.37%] | 62.83% | 51.83% | 2.68 | 1.59 | 1.50% | 4.34% | Tier A | Inconclusive |
| H3-R | 60 | 92 | 184 | 180 | 84 | 8.40% | 5.36% | [2.40%, 8.62%] | 60.56% | 56.11% | 2.83 | 1.84 | 3.17% | 5.84% | Tier A | Inconclusive |
| H3-R | 45 | 92 | 186 | 182 | 84 | 5.36% | 3.49% | [1.37%, 5.69%] | 59.89% | 54.40% | 2.32 | 1.56 | 1.88% | 3.90% | Tier A | Inconclusive |
| H3-M | 60 | 67 | 142 | 141 | 65 | 8.79% | 4.42% | [1.04%, 8.05%] | 61.70% | 56.03% | 2.95 | 1.83 | 1.56% | 6.85% | Tier A | Inconclusive |
| H3-M | 45 | 67 | 145 | 144 | 65 | 7.14% | 3.76% | [1.13%, 6.39%] | 64.58% | 59.03% | 3.01 | 1.65 | 1.67% | 4.91% | Tier A | Inconclusive |
| H3-MR | 60 | 35 | 77 | 77 | 35 | 12.22% | 6.67% | [1.19%, 12.98%] | 64.94% | 59.74% | 3.66 | 1.97 | 3.45% | 10.36% | Tier A | Inconclusive |
| H3-MR | 45 | 35 | 79 | 79 | 35 | 9.87% | 5.47% | [2.10%, 9.01%] | 70.89% | 59.49% | 4.98 | 2.05 | 3.28% | 6.43% | Tier A | Inconclusive |
| H3-M-L | 60 | 67 | 157 | 156 | 66 | 8.66% | 4.42% | [1.01%, 8.05%] | 60.90% | 55.13% | 2.85 | 1.83 | 1.54% | 7.01% | Tier A | Inconclusive |
| H3-M-L | 45 | 67 | 158 | 157 | 66 | 7.12% | 3.64% | [1.41%, 5.91%] | 61.78% | 58.60% | 3.06 | 1.89 | 1.59% | 4.75% | Tier A | Inconclusive |
| H3-MR-L | 60 | 35 | 85 | 85 | 35 | 13.03% | 7.52% | [2.81%, 12.75%] | 64.71% | 61.18% | 4.15 | 2.26 | 4.26% | 10.44% | Tier A | Inconclusive |
| H3-MR-L | 45 | 35 | 85 | 85 | 35 | 10.21% | 5.27% | [2.40%, 8.35%] | 65.88% | 60.00% | 5.08 | 2.63 | 3.02% | 6.60% | Tier A | Inconclusive |

## 3. Gate 核验（SPEC-v1.4 §6.4）

| Gate | H2 | H3-A | H3-L | H3-R | H3-M | H3-MR |
|---|---|---|---|---|---|---|
| G0 | PASS | PASS | PASS | PASS | PASS | PASS |
| G-P | PASS | PASS | PASS | PASS | PASS | PASS |
| G1 | PASS | PASS | PASS | PASS | PASS | PASS |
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
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 269, "mde": 0.03741051666022516}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.05710807545538059, "ci60": [0.03656906925339891, 0.07351558028319245], "mean_E_main_45": 0.04473247105018754, "profit_factor": 5.238258329266694, "payoff": 1.8533313218710699, "E_size": 0.025049181710612333}
- G2: **PASS** — H2/H1 signal study: win_excess>=55% (H60/H45); 70% absolute win threshold not applied (v1.4 footnote)；值={"win_H_60": 0.7386578449905482, "win_excess_60": 0.6157844990548205, "win_excess_45": 0.5887594242631939, "win_excess_ci60": [0.5485689497224767, 0.6635909766782209]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04609099868263893, "hist_2010_2020": 0.03766037299024889, "positive_year_ratio": 0.7333333333333333, "single_year_contribution": 0.3620758306894059}
- G4: **N/A** — not applicable / Tier C；值=null
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.2973596262671108, "max_loss": -0.8131640862722083, "portfolio": "N/A (not simulated)"}
- G8: **N/A** — H1/H2 full signals have no frequency cap；值=null
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-A：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 79, "mde": 0.06146668240536288}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0597181633297719, "ci60": [0.028673618521855182, 0.09433157872710399], "mean_E_main_45": 0.038992843541402304, "profit_factor": 3.5079643548470596, "payoff": 2.0713694285763586, "E_size": 0.036559489176821384}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6287425149700598, "win_H_45": 0.6529411764705882, "win_excess_60": 0.5688622754491018, "win_excess_45": 0.5352941176470588, "week_excess_mean": 0.05167428804150043, "win_excess_ci60": [0.4911242603550296, 0.6445783132530121]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.05592462735426432, "hist_2010_2020": 0.0369480586305022, "positive_year_ratio": 0.8333333333333334, "single_year_contribution": 0.2485046627428522}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — ST+deferred+delisted ratio reported; if >5% explain；值={"u": 0.11822393925055472, "mdd_nav": -0.11946458730968734, "mdd_strategy": -0.15575347784431504, "binding_mdd": "MDD_strategy<=40% (u<25%)", "cvar5": -0.265050460658606, "max_loss": -0.522026193909969, "max_concurrent": 20, "st_limit_down_delisted_union_rate": 0.011976047904191617, "st_deferred_delisted_union_rate": 0.029940119760479042, "st_during_hold_rate": 0.005988023952095809, "delist_period_during_hold_rate": 0.0, "st_limit_down_delisted_delistperiod_union_rate": 0.011976047904191617, "limit_down_defer_rate": 0.011976047904191617, "delisted_rate": 0.0}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.0, "max_year_trades": 43, "n_years_total": 17}
- G9: **FAIL** — only above median -> weak evidence；值={"h3_mean": 0.0597181633297719, "n_draws": 1000, "p50": 0.04719648017360521, "p95": 0.07816127289748045, "percentile_rank": 0.783, "above_p95": false, "above_p50": true}
- G10: **FAIL** — 5% target; B_ivw not a gate；值={"cagr_nav": 0.05368723866860847, "cagr_excess": 0.0277832966824183, "cagr_excess_bcm": 0.022939828068386736, "calmar": 0.4493987706117074, "mdd_nav": -0.11946458730968734, "u": 0.11822393925055472, "roic_ann": 0.41371764485642043, "capital_idle": true, "conds": {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": false, "mdd_nav<=20%": true, "roic_if_u<25%": true}, "b_ivw": "not available; B_ivw reference only, not a gate"}

### H3-L：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 81, "mde": 0.06440447817282313}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0566559885281508, "ci60": [0.025534087045378146, 0.09074665312820437], "mean_E_main_45": 0.032421885252690054, "profit_factor": 3.336704439716462, "payoff": 2.0076780950836337, "E_size": 0.032300529567265895}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6243386243386243, "win_H_45": 0.6282722513089005, "win_excess_60": 0.5608465608465608, "win_excess_45": 0.518324607329843, "week_excess_mean": 0.055231468079520174, "win_excess_ci60": [0.4884821581746441, 0.6344086021505376]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04396129607817099, "hist_2010_2020": 0.028453459936889837, "positive_year_ratio": 0.9166666666666666, "single_year_contribution": 0.31438654264074384}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — ST+deferred+delisted ratio reported; if >5% explain；值={"u": 0.13482886654002232, "mdd_nav": -0.14998732399665815, "mdd_strategy": -0.2150154482155784, "binding_mdd": "MDD_strategy<=40% (u<25%)", "cvar5": -0.2726074109568789, "max_loss": -0.41429963481026144, "max_concurrent": 20, "st_limit_down_delisted_union_rate": 0.010582010582010581, "st_deferred_delisted_union_rate": 0.037037037037037035, "st_during_hold_rate": 0.010582010582010581, "delist_period_during_hold_rate": 0.0, "st_limit_down_delisted_delistperiod_union_rate": 0.010582010582010581, "limit_down_defer_rate": 0.005291005291005291, "delisted_rate": 0.0}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.0, "max_year_trades": 47, "n_years_total": 17}
- G9: **FAIL** — only above median -> weak evidence；值={"h3_mean": 0.0566559885281508, "n_draws": 1000, "p50": 0.04806654534002734, "p95": 0.08355601876958714, "percentile_rank": 0.705, "above_p95": false, "above_p50": true}
- G10: **FAIL** — 5% target; B_ivw not a gate；值={"cagr_nav": 0.054871235628804804, "cagr_excess": 0.028967293642614633, "cagr_excess_bcm": 0.02344354449762931, "calmar": 0.3658391533809043, "mdd_nav": -0.14998732399665815, "u": 0.13482886654002232, "roic_ann": 0.3866773732160755, "capital_idle": true, "conds": {"cagr_nav>=5%": true, "cagr_excess>=3.5%": false, "cagr_excess_bcm>0": true, "calmar>=0.5": false, "mdd_nav<=20%": true, "roic_if_u<25%": true}, "b_ivw": "not available; B_ivw reference only, not a gate"}

### H3-R：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 84, "mde": 0.058399083614020894}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.0535703677433595, "ci60": [0.02402003246158593, 0.08619027927738443], "mean_E_main_45": 0.03488770567505816, "profit_factor": 2.8323368721428834, "payoff": 1.844916678184814, "E_size": 0.03174124924155319}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6055555555555555, "win_H_45": 0.5989010989010989, "win_excess_60": 0.5611111111111111, "win_excess_45": 0.5439560439560439, "week_excess_mean": 0.04558445177506668, "win_excess_ci60": [0.48502994011976047, 0.6353605547882136]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04951072342858632, "hist_2010_2020": 0.03328582453162758, "positive_year_ratio": 0.8333333333333334, "single_year_contribution": 0.25701609601704417}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.2831992757301926, "max_loss": -0.522026193909969, "portfolio": "N/A (not simulated)"}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 5.411764705882353, "max_year_trades": 48, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-M：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 65, "mde": 0.0684821522673476}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.04423715844428442, "ci60": [0.010379289908079516, 0.08051030449011304], "mean_E_main_45": 0.03760384354943518, "profit_factor": 2.9492340584786363, "payoff": 1.8305590707798434, "E_size": 0.015627008479511748}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6170212765957447, "win_H_45": 0.6458333333333334, "win_excess_60": 0.5602836879432624, "win_excess_45": 0.5902777777777778, "week_excess_mean": 0.03162553130526287, "win_excess_ci60": [0.47101449275362317, 0.6466764705882351]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.036180163919653986, "hist_2010_2020": 0.024019378696337575, "positive_year_ratio": 0.8, "single_year_contribution": 0.36800362672690423}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.2608617664649856, "max_loss": -0.30860202247880025, "portfolio": "N/A (not simulated)"}
- G8: **FAIL** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 3.9411764705882355, "max_year_trades": 45, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

### H3-MR：Inconclusive
- G-P: **PASS** — Tier C = descriptive only；值={"tier": "Tier A", "n_clusters": 35, "mde": 0.10358576460456904}
- G1: **PASS** — Tier A: CI lower>0, PF>=1.3, payoff>=1.0, E_size>0, H60/H45 same positive sign；值={"mean_E_main_60": 0.06667896215377603, "ci60": [0.01186174810577188, 0.12980230975210363], "mean_E_main_45": 0.05466898235036514, "profit_factor": 3.655013777623398, "payoff": 1.9737074399166348, "E_size": 0.03447111680216504}
- G2: **FAIL** — H3: win_H>=70% & win_excess>=55% (H60/H45) + week_excess mean>0; Tier A win_excess CI lower>50%；值={"win_H_60": 0.6493506493506493, "win_H_45": 0.7088607594936709, "win_excess_60": 0.5974025974025974, "win_excess_45": 0.5949367088607594, "week_excess_mean": 0.04784283052768302, "win_excess_ci60": [0.47435897435897434, 0.7105263157894737]}
- G3: **PASS** — 0-signal years excluded from denominator；值={"ex_2024": 0.04577468447369015, "hist_2010_2020": 0.007828849411383388, "positive_year_ratio": 0.9, "single_year_contribution": 0.3848303606585548}
- G4: **PASS** — neighborhood: wrsi 25/30/35 x cap 20/30/50亿 x count 15/20/30 x topN 3/5 x liquidity none/exclude_bottom_20pct；值={"positive_ratio": 1.0, "n_configs": 108, "n_positive": 108}
- G7: **FAIL** — signal-level risk only；值={"cvar5": -0.3092455329402769, "max_loss": -0.41429963481026144, "portfolio": "N/A (not simulated)"}
- G8: **PASS** — Module A H3 frequency cap；值={"trigger_weeks_per_year": 2.0588235294117645, "max_year_trades": 24, "n_years_total": 17}
- G9: **N/A** — not applicable；值=null
- G10: **N/A** — not simulated；值=null

## 4. 随机对照（G9）

| 对照 | n_draws | p50 | p95 | 策略 mean(E_main) | 百分位 | >p95 | >p50 |
|---|---:|---:|---:|---:|---:|---|---|
| C1-A | 1000 | 4.72% | 7.82% | 5.97% | 0.783 | False | True |
| C1-L | 1000 | 4.81% | 8.36% | 5.67% | 0.705 | False | True |
| C2 | 1000 | 0.03% | 1.94% | 5.97% | 1.000 | True | True |

## 5. 组合级（C=20 万，P=1 万，并发≤20，PIT 现金利率）

| 变体 | H | 交易 | 期末 NAV | CAGR_NAV | CAGR_cash | CAGR_excess | B_main CAGR | B_cash_matched | CAGR_excess_bcm | u | ROIC_ann | MDD_NAV | MDD_strategy | Calmar | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-A | 60 | 166 | 487,528 | 5.37% | 2.59% | 2.78% | 6.69% | 3.07% | 2.29% | 11.82% | 41.37% | -11.95% | -15.58% | 0.45 | 0.62 |
| H3-A | 45 | 170 | 441,371 | 4.76% | 2.59% | 2.16% | 6.51% | 2.95% | 1.81% | 9.05% | 37.99% | -10.06% | -16.49% | 0.47 | 0.58 |
| H3-L | 60 | 187 | 496,946 | 5.49% | 2.59% | 2.90% | 6.69% | 3.14% | 2.34% | 13.48% | 38.67% | -15.00% | -21.50% | 0.37 | 0.56 |
| H3-L | 45 | 191 | 446,962 | 4.83% | 2.59% | 2.24% | 6.51% | 2.99% | 1.84% | 10.18% | 35.29% | -11.86% | -18.43% | 0.41 | 0.52 |

## 6. 参数邻域（G4）与敏感性

- 108 邻域组合：mean(E_main_60)>0 比例 108/108 = 100.00%（有事件组合 108/108 = 100.00%）
- 1D 敏感性 / 持有期 / 确认分支共 40 行，详见 JSON `sensitivity`。

## 7. 持有期表（H=20/45/60/90/120）

| 变体 | H | 事件 | mean(R_H) | mean(E_main) | win_H | win_excess | PF | CVaR5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-A | 20 | 189 | 4.55% | 2.70% | 60.85% | 55.56% | 2.35 | -22.76% |
| H3-A | 45 | 170 | 6.91% | 3.90% | 65.29% | 53.53% | 2.99 | -25.26% |
| H3-A | 60 | 167 | 10.01% | 5.97% | 62.87% | 56.89% | 3.51 | -26.51% |
| H3-A | 90 | 164 | 8.96% | 4.42% | 64.02% | 52.44% | 2.72 | -37.51% |
| H3-A | 120 | 160 | 10.85% | 6.23% | 58.13% | 56.25% | 2.87 | -41.89% |
| H3-L | 20 | 206 | 3.32% | 1.80% | 58.25% | 54.37% | 1.95 | -21.23% |
| H3-L | 45 | 191 | 6.43% | 3.24% | 62.83% | 51.83% | 2.68 | -25.72% |
| H3-L | 60 | 189 | 9.95% | 5.67% | 62.43% | 56.08% | 3.34 | -27.26% |
| H3-L | 90 | 188 | 10.87% | 6.27% | 61.70% | 54.26% | 3.09 | -37.16% |
| H3-L | 120 | 184 | 10.95% | 6.18% | 57.61% | 55.43% | 2.79 | -39.47% |
| H2 | 20 | 5043 | 8.83% | 3.92% | 69.72% | 60.78% | 4.73 | -20.44% |
| H2 | 45 | 4377 | 9.95% | 4.47% | 72.56% | 58.88% | 4.86 | -24.61% |
| H2 | 60 | 4232 | 12.96% | 5.71% | 73.87% | 61.58% | 5.24 | -29.74% |
| H2 | 90 | 3893 | 11.57% | 5.88% | 64.96% | 56.72% | 3.38 | -37.69% |
| H2 | 120 | 3700 | 11.01% | 6.14% | 60.11% | 56.38% | 2.86 | -41.92% |
| H1 | 20 | 7245 | 5.66% | 2.11% | 65.99% | 54.38% | 3.01 | -22.31% |
| H1 | 45 | 5855 | 7.84% | 2.98% | 67.51% | 55.42% | 3.39 | -27.48% |
| H1 | 60 | 5548 | 9.74% | 3.93% | 68.84% | 56.81% | 3.60 | -31.92% |
| H1 | 90 | 5059 | 8.40% | 4.22% | 59.34% | 53.27% | 2.43 | -40.08% |
| H1 | 120 | 4775 | 8.94% | 4.56% | 55.92% | 52.36% | 2.33 | -43.11% |

## 8. 分年表（H3-A H=60）

| 年份 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |
|---:|---:|---:|---:|---:|---:|
| 2010 | 6 | 22.38% | 1.82% | 100.00% | 50.00% |
| 2011 | 12 | 4.76% | 4.73% | 66.67% | 75.00% |
| 2012 | 21 | 14.19% | 7.20% | 76.19% | 61.90% |
| 2013 | 4 | 19.83% | -0.77% | 100.00% | 25.00% |
| 2017 | 20 | -5.85% | -1.57% | 25.00% | 30.00% |
| 2018 | 43 | 0.31% | 4.39% | 41.86% | 58.14% |
| 2019 | 6 | 33.41% | 7.35% | 83.33% | 33.33% |
| 2020 | 7 | 4.34% | 3.19% | 57.14% | 42.86% |
| 2021 | 13 | 13.40% | 6.91% | 69.23% | 53.85% |
| 2022 | 8 | 47.30% | 30.98% | 87.50% | 75.00% |
| 2024 | 20 | 19.71% | 8.76% | 90.00% | 75.00% |
| 2026 | 7 | 4.13% | 6.40% | 71.43% | 71.43% |

## 9. 跳过原因 / 费用敏感性

- H3-A H=60 跳过原因：{"HOLDING_WINDOW": 84, "LIMIT_UP_OPEN": 1, "OPEN_POSITION": 3}
- H3-L H=60 跳过原因：{"HOLDING_WINDOW": 62, "LIMIT_UP_OPEN": 1, "OPEN_POSITION": 3}

| 变体 | 费用情景 | 事件 | mean(R) | mean(E_main) | win_H | win_excess |
|---|---|---:|---:|---:|---:|---:|
| H3-A_H60 | base_comm0.025_slip0.05 | 167 | 10.01% | 5.97% | 62.87% | 56.89% |
| H3-A_H60 | slip0.10 | 167 | 9.90% | 5.86% | 61.68% | 56.89% |
| H3-A_H60 | slip0.20 | 167 | 9.68% | 5.64% | 61.68% | 56.29% |
| H3-A_H60 | comm0.05_slip0.05 | 167 | 10.00% | 5.97% | 62.87% | 56.89% |
| H3-A_H60 | comm0.10_slip0.05 | 167 | 9.90% | 5.86% | 61.68% | 56.89% |
| H3-A_H60 | comm0.05_slip0.20 | 167 | 9.67% | 5.64% | 61.68% | 56.29% |
| H3-L_H60 | base_comm0.025_slip0.05 | 189 | 9.95% | 5.67% | 62.43% | 56.08% |
| H3-L_H60 | slip0.10 | 189 | 9.84% | 5.56% | 61.90% | 56.08% |
| H3-L_H60 | slip0.20 | 189 | 9.62% | 5.34% | 61.90% | 55.56% |
| H3-L_H60 | comm0.05_slip0.05 | 189 | 9.95% | 5.66% | 62.43% | 56.08% |
| H3-L_H60 | comm0.10_slip0.05 | 189 | 9.85% | 5.56% | 61.90% | 56.08% |
| H3-L_H60 | comm0.05_slip0.20 | 189 | 9.62% | 5.33% | 61.90% | 55.56% |

- 红利低波风格控制：{"H3-A_H60": {"status": "ok", "n_overlap": 124, "mean_net": 0.08894064428462764, "mean_lowvol_ret": 0.018398100137963218, "alpha": 0.06541881223106424, "beta_lowvol": 1.2784924463492693, "se_alpha": 0.030257333775116572, "se_beta": 0.33396816479596664, "t_alpha": 2.1620811905398036, "p_alpha": 0.030611918586751052, "alpha_disappears": false, "flag": null, "note": "OLS net ~ alpha + beta*H30269 same-window return, cluster-robust by week; events before 2013-12-19 excluded"}, "H3-L_H60": {"status": "ok", "n_overlap": 140, "mean_net": 0.0899022561151765, "mean_lowvol_ret": 0.02014286123881332, "alpha": 0.06568135886484637, "beta_lowvol": 1.2024556473466057, "se_alpha": 0.028639325384731528, "se_beta": 0.37582365281528446, "t_alpha": 2.293397556768675, "p_alpha": 0.021825127173750847, "alpha_disappears": false, "flag": null, "note": "OLS net ~ alpha + beta*H30269 same-window return, cluster-robust by week; events before 2013-12-19 excluded"}}

### 风险专项说明（ST+跌停+退市 >5%）

- H3-A H=60：事件 167；ST_DURING_HOLD 1；跌停顺延 2；退出顺延 5；退市退出 0；ST/跌停/退市并集 2 (1.20%)；ST/顺延/退市并集 2.99%。special_treatment overlay applied ex ante: delist_period rows excluded from eligibility/entry and the 退市整理期 window of 114 delisted codes (2295 stock-days) is removed. Remaining ST/deferred/delisted risk belongs to stocks that entered before the delisting-period window; no post-hoc rule change.
- H3-L H=60：事件 189；ST_DURING_HOLD 2；跌停顺延 1；退出顺延 6；退市退出 0；ST/跌停/退市并集 2 (1.06%)；ST/顺延/退市并集 3.70%。special_treatment overlay applied ex ante: delist_period rows excluded from eligibility/entry and the 退市整理期 window of 114 delisted codes (2295 stock-days) is removed. Remaining ST/deferred/delisted risk belongs to stocks that entered before the delisting-period window; no post-hoc rule change.

## 10. 冻结配置与 2027 前瞻

- 参数哈希：`8409d5366478349d869ded65ba7da18345f093224a2db344dbc3169f060a5895`；冻结配置：`D:\Code\WorkSpace\ashare-quant-lab\reports\module_a_amount_fidelity_v1\exact_amount\module_a_frozen_config.json`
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
