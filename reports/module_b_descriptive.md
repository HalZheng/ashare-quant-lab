# Module B 宽基描述性报告（P1-S，SPEC-v1.4）

- 生成时间：2026-12-27T10:29:16；代码版本：`aql.module_b.v1.4.0`
- 复现：`.venv/Scripts/python.exe -m aql.analysis.module_b`
- 定位：regime / 基准服务，**描述性报告，不宣称指数择时有效或无效**。

## 1. Regime 序列（000300 全收益 close > MA200）

- 区间 2010-01-01 ~ 2026-12-25，4126 日；ABOVE 2089 日（50.63%），BELOW 1838 日，NA 199 日
- MA 网格：{"ma120": {"above_days": 2121, "valid_days": 4007, "above_ratio_valid": 0.5293236835537809}, "ma200": {"above_days": 2089, "valid_days": 3927, "above_ratio_valid": 0.5319582378405908}, "ma250": {"above_days": 2057, "valid_days": 3877, "above_ratio_valid": 0.5305648697446479}}
- 序列落盘：`reports/module_b_regime.csv`

## 2. 描述性事件表（周线 RSI14 < 30，cooling=H）

| 指数 | H | 事件 | 簇 | ABOVE | BELOW | 平均收益(phase0) | 中位 | 胜率 | CVaR5 | MDE | Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 000300 | 20 | 13 | 13 | 0 | 10 | 0.70% | -0.76% | 46.15% | -12.64% | 5.43% | Tier B |
| 000300 | 45 | 9 | 9 | 0 | 7 | 0.74% | -2.77% | 44.44% | -13.42% | 8.19% | Tier C |
| 000300 | 60 | 8 | 8 | 0 | 6 | 3.96% | 4.72% | 62.50% | -16.95% | 14.22% | Tier C |
| 000300 | 90 | 6 | 6 | 0 | 5 | 2.16% | 2.52% | 66.67% | -9.16% | 10.00% | Tier C |
| 000300 | 120 | 6 | 6 | 0 | 5 | 1.78% | 2.65% | 50.00% | -13.38% | 10.76% | Tier C |
| 000905 | 20 | 8 | 8 | 0 | 8 | 3.06% | 3.32% | 75.00% | -5.74% | 5.56% | Tier C |
| 000905 | 45 | 7 | 7 | 0 | 7 | 7.98% | 5.92% | 71.43% | -5.64% | 14.21% | Tier C |
| 000905 | 60 | 7 | 7 | 0 | 7 | 3.90% | 3.51% | 71.43% | -16.70% | 15.41% | Tier C |
| 000905 | 90 | 5 | 5 | 0 | 5 | 3.91% | 5.45% | 60.00% | -12.96% | 16.08% | Tier C |
| 000905 | 120 | 5 | 5 | 0 | 5 | 1.10% | -0.72% | 40.00% | -15.52% | 21.39% | Tier C |
| 000852 | 20 | 9 | 9 | 2 | 7 | 1.94% | -0.19% | 44.44% | -4.63% | 4.89% | Tier C |
| 000852 | 45 | 6 | 6 | 2 | 4 | 1.51% | 2.41% | 50.00% | -11.94% | 10.56% | Tier C |
| 000852 | 60 | 6 | 6 | 2 | 4 | 1.24% | 4.08% | 66.67% | -12.09% | 9.39% | Tier C |
| 000852 | 90 | 5 | 5 | 2 | 3 | 0.51% | 4.99% | 60.00% | -13.27% | 13.75% | Tier C |
| 000852 | 120 | 5 | 5 | 2 | 3 | -3.09% | -3.00% | 40.00% | -13.15% | 8.78% | Tier C |

## 3. 基准（B_hold / B_main / B_cash_matched）

| 指数 | H | 事件 | u | B_main 无条件均值 | B_hold CAGR | 现金 CAGR | B_cash_matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| 000300 | 20 | 13 | 6.30% | 0.52% | 2.77% | 2.59% | 2.46% |
| 000300 | 45 | 9 | 9.82% | 1.13% | 2.77% | 2.59% | 2.45% |
| 000300 | 60 | 8 | 11.64% | 1.53% | 2.77% | 2.59% | 2.47% |
| 000300 | 90 | 6 | 13.09% | 2.33% | 2.77% | 2.59% | 2.56% |
| 000300 | 120 | 6 | 17.45% | 3.31% | 2.77% | 2.59% | 2.72% |
| 000905 | 20 | 8 | 3.88% | 0.65% | 3.16% | 2.59% | 2.52% |
| 000905 | 45 | 7 | 7.64% | 1.33% | 3.16% | 2.59% | 2.49% |
| 000905 | 60 | 7 | 10.18% | 1.77% | 3.16% | 2.59% | 2.51% |
| 000905 | 90 | 5 | 10.91% | 2.60% | 3.16% | 2.59% | 2.59% |
| 000905 | 120 | 5 | 14.55% | 3.56% | 3.16% | 2.59% | 2.73% |
| 000852 | 20 | 9 | 6.07% | 0.60% | 0.71% | 2.23% | 2.13% |
| 000852 | 45 | 6 | 9.10% | 1.23% | 0.71% | 2.23% | 2.14% |
| 000852 | 60 | 6 | 12.14% | 1.74% | 0.71% | 2.23% | 2.17% |
| 000852 | 90 | 5 | 15.17% | 2.23% | 0.71% | 2.23% | 2.23% |
| 000852 | 120 | 5 | 20.23% | 2.45% | 0.71% | 2.23% | 2.28% |

## 4. 与 Phase 0-C 对账

```json
{
  "000300_H20": {
    "ours_n_events": 13,
    "phase0_n_events": 13,
    "ours_n_clusters": 13,
    "phase0_n_clusters": 13,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000300_H45": {
    "ours_n_events": 9,
    "phase0_n_events": 9,
    "ours_n_clusters": 9,
    "phase0_n_clusters": 9,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000300_H60": {
    "ours_n_events": 8,
    "phase0_n_events": 8,
    "ours_n_clusters": 8,
    "phase0_n_clusters": 8,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000905_H20": {
    "ours_n_events": 8,
    "phase0_n_events": 8,
    "ours_n_clusters": 8,
    "phase0_n_clusters": 8,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000905_H45": {
    "ours_n_events": 7,
    "phase0_n_events": 7,
    "ours_n_clusters": 7,
    "phase0_n_clusters": 7,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000905_H60": {
    "ours_n_events": 7,
    "phase0_n_events": 7,
    "ours_n_clusters": 7,
    "phase0_n_clusters": 7,
    "ours_above": 0,
    "phase0_above": 0
  },
  "000852_H20": {
    "ours_n_events": 9,
    "phase0_n_events": 9,
    "ours_n_clusters": 9,
    "phase0_n_clusters": 9,
    "ours_above": 2,
    "phase0_above": 2
  },
  "000852_H45": {
    "ours_n_events": 6,
    "phase0_n_events": 6,
    "ours_n_clusters": 6,
    "phase0_n_clusters": 6,
    "ours_above": 2,
    "phase0_above": 2
  },
  "000852_H60": {
    "ours_n_events": 6,
    "phase0_n_events": 6,
    "ours_n_clusters": 6,
    "phase0_n_clusters": 6,
    "ours_above": 2,
    "phase0_above": 2
  }
}
```

## 5. 结论与限制

- 结论：{"000300": {"45": "Underpowered (Descriptive Only)", "60": "Underpowered (Descriptive Only)"}, "000905": {"45": "Underpowered (Descriptive Only)", "60": "Underpowered (Descriptive Only)"}, "000852": {"45": "Underpowered (Descriptive Only)", "60": "Underpowered (Descriptive Only)"}}；宽基 H=45/60 均属 Tier C，仅作描述性统计。
- IDX-2R：Untestable — historical PIT constituents unavailable; index_stock_cons_csindex returns current snapshot only
- Historical PIT index constituents unavailable (index_stock_cons_csindex returns current snapshot only) -> IDX-2R is Untestable.
- Total-return index has close only; entry/exit returns use close-to-close proxies (phase0: T+1 close to T+1+H close; spec proxy: T+1 close to T+H close); price-index open-to-close reported separately.
- Module B is descriptive only; n_clusters < 10 for broad indices at H=45/60 -> Tier C, do not claim timing is effective or ineffective.
- 000852 starts 2014-10-17 (launch date), no backfill before launch.
- Regime overlap: ABOVE intersection with RSI14W<30 is very small; regime is a stratification variable, not a filter.
