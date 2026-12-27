# Module D 红利独立对照报告（P3，SPEC-v1.4）

- 生成时间：2026-12-27T10:33:04；代码版本：`aql.module_d.v1.4.0`
- 复现：`.venv/Scripts/python.exe -m aql.analysis.module_d`
- 定位：红利风格独立对照，描述性统计，不混入行业面板。

| 指数 | H | 事件 | 簇 | ABOVE | BELOW | 平均收益 | 中位 | 胜率 | CVaR5 | MDE | Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 000922 | 20 | 6 | 6 | 0 | 3 | -0.97% | 0.44% | 50.00% | -11.96% | 7.73% | Tier C |
| 000922 | 45 | 5 | 5 | 0 | 3 | -0.82% | -3.99% | 40.00% | -13.71% | 12.25% | Tier C |
| 000922 | 60 | 5 | 5 | 0 | 3 | 0.30% | -2.22% | 40.00% | -17.04% | 19.85% | Tier C |
| 000922 | 90 | 3 | 3 | 0 | 2 | -4.02% | -3.25% | 33.33% | -9.36% | 8.08% | Tier C |
| 000922 | 120 | 3 | 3 | 0 | 2 | -1.75% | -3.47% | 33.33% | -6.98% | 10.15% | Tier C |
| H30269 | 20 | 2 | 2 | 1 | 1 | 1.48% | 1.48% | 50.00% | -4.38% | 16.40% | Tier C |
| H30269 | 45 | 2 | 2 | 1 | 1 | 2.37% | 2.37% | 50.00% | -5.19% | 21.18% | Tier C |
| H30269 | 60 | 2 | 2 | 1 | 1 | 3.09% | 3.09% | 50.00% | -2.83% | 16.60% | Tier C |
| H30269 | 90 | 2 | 2 | 1 | 1 | 4.59% | 4.59% | 50.00% | -4.49% | 25.44% | Tier C |
| H30269 | 120 | 2 | 2 | 1 | 1 | 3.62% | 3.62% | 50.00% | -6.67% | 28.81% | Tier C |

## 基准

| 指数 | H | u | B_main | B_hold CAGR | 现金 CAGR | B_cash_matched |
|---|---:|---:|---:|---:|---:|---:|
| 000922 | 20 | 2.91% | 0.80% | 6.79% | 2.59% | 2.54% |
| 000922 | 45 | 5.45% | 1.73% | 6.79% | 2.59% | 2.54% |
| 000922 | 60 | 7.27% | 2.30% | 6.79% | 2.59% | 2.57% |
| 000922 | 90 | 6.55% | 3.48% | 6.79% | 2.59% | 2.65% |
| 000922 | 120 | 8.73% | 4.78% | 6.79% | 2.59% | 2.78% |
| H30269 | 20 | 1.26% | 1.16% | 12.02% | 2.33% | 2.31% |
| H30269 | 45 | 2.84% | 2.58% | 12.02% | 2.33% | 2.34% |
| H30269 | 60 | 3.79% | 3.43% | 12.02% | 2.33% | 2.37% |
| H30269 | 90 | 5.69% | 5.04% | 12.02% | 2.33% | 2.48% |
| H30269 | 120 | 7.58% | 6.79% | 12.02% | 2.33% | 2.67% |

## 结论与限制

- 结论：{"000922": {"45": "Underpowered (Descriptive Only)", "60": "Underpowered (Descriptive Only)"}, "H30269": {"45": "Underpowered (Descriptive Only)", "60": "Underpowered (Descriptive Only)"}}
- 512890 ETF：{"etf_code": "512890", "name": "华泰柏瑞中证红利低波ETF", "listing_date_spec": "2019-01-18", "sina_rows": 1924, "sina_start": "2019-01-18", "sina_end": "2026-12-25", "note": "ETF execution layer deferred to Phase 4; listing date 2019-01-18 per SPEC"}
- 000922 launch 2008-05-26; our total-return data starts 2010-01-01 (no backfill before 2010 in this fetch window).
- H30269 launch 2013-12-19; data starts 2013-12-19.
- Total-return index close only; returns are close-to-close H-day proxies (T+1 close to T+1+H close).
- Module D is independent descriptive style control; n_clusters < 10 likely -> Tier C; no timing claim.
- 512890 ETF listed 2019-01-18; ETF execution fidelity deferred to Phase 4.
