# SPEC：A 股低频规则研究（v1.4）

| 项 | 内容 |
|---|---|
| 项目名 | **ashare-quant-lab**（A 股量化规则实验室） |
| 仓库 | `D:\Code\WorkSpace\ashare-quant-lab` |
| Python 包 | `aql` |
| 版本 | **v1.4（2026-12-27 第四轮修订：不设主线 / 优先级排序 / 年化与买卖规则细化）** |
| 关系 | `SPEC.md` v1.1（Module A 规则冻结）；`SPEC-v1.2.md` §2（P0 修正继续有效）；`SPEC-v1.3.md`（修正全部继承）；**v1.4 为当前活跃框架** |
| 状态 | 研究口径冻结；Phase 0 先完成数据/账务底座、指数审计、功效预检 |
| 范围 | Module A 个股截面（第一优先）+ Module B 宽基（regime/基准服务）+ Module C 行业（pooled panel 探索）+ Module D 红利（独立对照）+ ETF 执行保真 + 前瞻 |
| 不含 | 推送/通知、自动下单、LLM 决策、付费数据依赖、手工挑选行业、**任何形式的杠杆与卖空** |

---

## 0. 一句话

**本版不设单一主线。** 按“最可能产出可解释统计结论”排序：先做事件数最多的**个股截面反转（Module A）**；宽基（Module B）作为 **regime 与基准服务**并行建设；行业（Module C）用 **pooled panel** 探索；红利（Module D）独立对照；ETF 执行层最后。所有模块共用一套数据、账务、年化与评价引擎。**年化统一用账户 NAV 的 CAGR，不用单笔年化；最低年化目标 5%。**

---

## 1. 版本关系与当前有效规则

### 1.1 版本链

| 文件 | 角色 | 本版处理 |
|---|---|---|
| `SPEC.md` v1.1 | Module A 的规则源（H1/H2/H2-R/H3、数据、费用、成交、G1–G9） | 保留；与 v1.2 §2 冲突处按 v1.2 §2 |
| `SPEC-v1.2.md` §2 | P0 修正（Breadth 拆分、NAV 双口径、C1-A/C1-L、前瞻拆分、周收益、风险预算/现金匹配） | 继续有效 |
| `SPEC-v1.3.md` | 两套指数体系、H=90/120 降级、全收益、ETF 样本、PIT 利率、G10、功效分析 | 修正全部继承；主线设定作废 |
| **`SPEC-v1.4.md`（本文件）** | 当前活跃框架：无主线、优先级、年化/买卖规则、Gate 重写、指数分段修正、Module C pooled panel | **最高优先级** |

**优先级链**：`v1.4 > v1.3 > v1.2 §2 > v1.1（Module A 规则）`。冲突时按此顺序。

### 1.2 本版相对 v1.3 的核心变化

1. **取消“宽基主线”**：v1.3 的 `IDX-B` 不再是主线；改为优先级排序（§2.2）。宽基保留为 regime/基准服务与描述性研究。
2. **年化定义细化**：新增 `CAGR_NAV` / `CAGR_excess` / `ROIC_ann` / `MDD_strategy` / `u` 的严格定义；最低年化目标 **5%**；给出“5% 需要多少单笔收益”的可行边界（§5.5）。
3. **买卖规则细化**：固定 H 基线、基线 + 5 种替代退出分支、rolling re-evaluation 的定义、冷却期=H、事件结束、并发/资金/跳过规则（§4.5、§5.2、§5.3）。
4. **Gate 重写**：G-P 三档（确认/弱/功效不足）；G1 条件化；G6 并入 G-P；G7 按利用率缩放；G8 按模块区分；G10 用 5% + Calmar + MDD；`B_ivw` 只作参考不作硬门槛（§6.4）。
5. **指数分段修正**：S1 2011-08-02–2021-12-10；S2 2021-12-13–2023-03-10；S3 2023-03-13–；旧系列延续到 2026（§3.2）。
6. **Module C 改 pooled panel**：不再做 11 条独立时序；用行业-周面板 + 周聚类，解决事件数不足与多重检验（§4.3）。
7. **Module A 的 regime 改为分层变量**，不做过滤器；Module B 的 ABOVE 交集先算清再谈（§4.1、§4.2）。
8. **全收益 fallback ladder**：不因全收益不可得暂停项目（§3.3）；**G-P 不过的处理**：只作描述性，不宣称“无效应”，转入下一工作流（§6.5）。

---

## 2. 研究问题与优先级（不设主线）

### 2.1 “出成绩”的定义

本 spec 把“出成绩”定义为：**在预注册口径下得到一个可解释的统计结论**（支持、不支持、功效不足），而不是跑出高收益曲线。负结论同样是成绩。优先级按“**事件数 × 数据可得性 × 对原假设的直接性**”排序，不按“最可能赚钱”排序。

### 2.2 优先级矩阵

| 优先级 | 工作流 | 核心问题 | 事件数（预期） | 数据/实现成本 | 结论强度 | 依赖 |
|---|---|---|---|---|---|---|
| **P0** | 数据/账务底座 | 口径是否可信 | — | 高 | — | — |
| **P1** | **Module A 个股截面** | 小市值超卖反转是否有独立边际 | H2 千级交易；H3 40–60 触发周 | 高（全市场个股） | **高** | P0 |
| **P1-S** | **Module B 宽基** | regime/基准；指数择时是否可测 | 10–15 事件 | 低（3 条指数） | 低（描述性） | P0 |
| **P2** | **Module C 行业** | 行业超卖/内部共振是否有增量 | pooled 100–200 周聚类 | 中 | 中 | P0, P1-S |
| **P3** | **Module D 红利** | 红利低波是否独立 alpha | <10 事件 | 中 | 低 | P0 |
| **P4** | ETF 执行 | 指数信号能否落地 | 取决于 P1–P3 | 中 | 实现保真 | P1–P3 |
| **P5** | 前瞻 | 冻结后真实表现 | 时间 | 低 | 长期 | P1–P4 |

- **P1 与 P1-S 并行**；P1-S 先交付 `regime` 序列和基准，供 P1 使用。
- P1 之所以第一：它是唯一同时具备“事件数足够 + 直接检验原假设 + 学术依据（截面反转）”的模块。P1-S 数据最轻，但事件数不足以单独下结论，所以定位为服务，不是主线。
- P2 用 pooled panel 而不是 11 条独立时序；否则每个行业只有个位数事件（见 §4.3）。
- P3/P4/P5 不抢跑；P4 只有在 P1–P3 出现指数层信号后才启动。

### 2.3 模块间协调（互相参考，不混池）

```text
                 ┌──────────────────────┐
                 │ P0 数据 / 账务 / 引擎 │
                 └──────────┬───────────┘
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
   Module A 个股截面   Module B 宽基       Module D 红利
   H2/H3/regime 分层   regime + 基准服务   独立风格对照
          │                 │                 │
          │ 股票广度        │ MA200 regime    │ 风格控制
          └────────┬────────┴────────┬────────┘
                   ▼                 ▼
            Module C 行业 pooled panel
                   │
                   ▼
            ETF 执行保真 / 前瞻
```

- **B → A/C/D**：`000300 > MA200` 的 regime 序列、`B_cash_matched`、`B_hold`、`B_main`。
- **A → B/C**：`OversoldRatio` / `ReversalRatio` 可作为市场/行业确认变量。
- **C → A/B**：行业广度（某行业 `OSRatio`）可作为个股信号的行业背景；不混池统计。
- **D → 全部**：把策略收益对红利低波收益回归；若 alpha 消失，标记“红利低波 beta”。
- **共享**：数据表、账务、年化、事件聚类、配置 SHA-256、报告模板。

### 2.4 结论分类（决策树）

按以下顺序判定，命中即停：

1. **G0 失败** → `Untestable (Data)`：数据不可得/不可信。
2. **G-P Tier C** → `Underpowered (Descriptive Only)`：样本不足，只报告描述性统计，不宣称“无效应”。
3. **主口径点估计 ≤ 0 且 CI 上界 < MDE** → `Not Supported / Refuted`。
4. **Tier A + G1–G8 全过 + G10 过** → `Supported`。
5. **Tier A + G1–G8 全过 + G10 不过** → `Not Worth Executing`（合法结论）。
6. **Tier A/B + 点估计 > 0 + CI 跨 0** → `Directionally Consistent`。
7. **Tier B + 点估计 > 0** → `Weak Evidence`。
8. 其他 → `Inconclusive`。

> `Supported` 只表示“历史样本支持”，不等于未来有效；前瞻仍按 §7 Phase 5。

---

## 3. 数据层

### 3.1 数据表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `stock_daily` | `code, date, open, high, low, close, pre_close, volume, amount, adj_factor, raw_close, float_shares, is_st, limit_up, limit_down, suspended, source` | Module A；PIT |
| `stock_metadata` | `code, name, board, list_date, delist_date, st_history, source` | 板块/ST/退市 |
| `index_daily` | `index_code, trade_date, open, high, low, close, volume, amount, return_type, series_id, source` | `return_type ∈ {price, total, net}`；信号一律 `total` |
| `index_metadata` | `index_code, name, module, level, base_date, launch_date, history_start_date, live_start, classification_version, methodology_version, return_type, series_id, source` | 基日/发布日/可观察起点分列 |
| `index_constituents` | `index_code, stock_code, valid_from, valid_to, weight, industry_level, classification_version, source` | PIT；无回填 |
| `etf_daily` | `etf_code, trade_date, open, high, low, close, volume, amount, adj_price, raw_price, nav, premium_rate, adv20, aum, tracking_error_60d, source` | 只上市后 |
| `etf_metadata` | `etf_code, name, tracked_index, inception_date, listing_date, fee, dividend_policy, source` | 映射规则 |
| `cash_rate_daily` | `trade_date, rate_7d_mmf, rate_1y_deposit, rate_1y_gov, source` | PIT 现金利率 |
| `trade_calendar` | `date, is_trading_day, week_id` | 交易所日历 |
| `rebalance_calendar` | `index_code, rebal_date, effective_date` | 调样窗口 |
| `corporate_actions` | `code, ex_date, type, cash_dividend, split_ratio, source` | 分红/送转 |
| `signal_log` | `signal_id, module, underlying, signal_date, rule_id, params_hash, trigger, entry_date, entry_price, exit_date, exit_price, exit_reason, H, status, cluster_week` | 所有信号（含跳过） |
| `trade_ledger` | `trade_id, signal_id, code, side, date, price, shares, amount, commission, stamp, transfer, slippage, cash_flow` | 每笔成交 |
| `nav_daily` | `date, nav_adj, nav_account, cash, invested, exposure, cum_return` | 日频盯市 |
| `event_log` | `event_id, module, underlying, signal_date, entry_date, exit_date, H, exit_reason, return_net, return_bench, cluster_week` | 统计单位 |
| `config` | `version, params, sha256` | 冻结配置 |
| `manifest` | `dataset, snapshot_date, sha256, series_id, return_type, classification_version` | 快照 |

### 3.2 指数体系分段（修正 v1.3）

v1.3 的“A 段 2010–2023 / B 段 2023–2026”不准确。核过的实际结构是**三段**：

| 段 | 区间 | 体系 | 一级数 | 说明 |
|---|---|---|---|---|
| **S1** | **2011-08-02 – 2021-12-10** | 旧分类 + 旧代码 `000986`–`000995` | 10 | 000986 发布日 **2011-08-02**（不是 2010-01）；基日 2004-12-31；每行业 50 只、累计总市值占行业内 70% 以前 |
| **S2** | **2021-12-13 – 2023-03-10** | 新分类 + 旧代码 | 11 | 2021-12-13 分类修订落地（10→11，代码段 00-09→10-60）；`000992` 改为“金融+房地产”，`000994` 改为通信服务 |
| **S3** | **2023-03-13 – 2026-12** | 新分类 + 新代码 `932077`–`932086` + `931775` | 11 | 新系列；至 2026-12 仅约 3.8 年，**探索性** |

**硬规则**

- **旧系列 `000986`–`000995` 在 S3 仍发布**（2024–2026 仍有行情）。所以不是“2023-03-10 结束换 B 段”，而是旧系列可一直用到 2026；只是 S1→S2 分类口径变了、S3 多了一套新代码。
- **禁止把 S1/S2/S3 拼成一条“2010–2026 行业序列”**；每段单独报告。
- `931775` 原名 `H30165`，2021-09-07 改名；S1 期它是旧分类下的房地产（二级），不是新系列 L1；**“跨段锚点”降级为“参考”**。
- `000922` 是 2008-05-26 发布的红利风格指数，放 Module D，不放行业表。
- `000852` 发布 2014-10-17；`H30269` 发布 2013-12-19；从 2010 起算必须标注 backfill 或从发布日起。
- 旧系列 factsheet 的选样原文是“累计总市值占**行业内** 70% 以前的 50 只”（另有成交金额前 90% 的流动性过滤）；新系列 98% 口径以编制方案 PDF 为准，Phase 0 复核。

### 3.3 全收益与执行价格（fallback ladder）

- **信号/收益**：一律用全收益指数收盘（`return_type=total`）。价格指数只用于展示。
- **执行价格**：ETF 用 `raw open/close`；无 ETF 的指数层用价格指数 `open/close`；若全收益指数有 OHLC 则优先用全收益 OHLC。
- **全收益不可得时的 fallback（不暂停项目）**：
  1. 官方全收益指数（如 `H00300` 沪深300全收益，2005-04-08 发布）；
  2. 价格指数 + PIT 分红/除息调整（文档化公式）；
  3. 价格指数 + **信号翻转率敏感性**：在两者都可得的重叠区间比较信号日；若翻转率 > 5%，标记 `SIGNAL_PROXY_ONLY`，该指数不进入确认性结论；≤5% 可带 `RETURN_TYPE_PROXY` 使用。
- 全收益指数若只有收盘、无 OHLC：信号/收益用 total return close；次日开盘入场、MAE、ATR、止损用价格指数或 ETF 的 OHLC，并在报告中说明映射。

### 3.4 PIT 与硬约束

- 禁止用当前成分股/权重回填历史；禁止用价格指数计算信号；禁止跨 S1/S2/S3 拼接；关键字段缺失 fail-closed，不静默跳过。
- `manifest.json` 必须记录 `series_id`、`classification_version`、`return_type`、`rule_version`、`fee_version`、`params_hash`。
- 调样窗口：每年 6/12 月第二个周五后一交易日前后各 5 个交易日标记 `REBAL_WINDOW`；主结论做“剔除调样窗口”敏感性。

### 3.5 费用

| 项目 | A 股个股 | 场内 ETF |
|---|---|---|
| 佣金 | ≤3‰，**起点 5 元**（不可假设免五） | 同左 |
| 印花税 | 卖出 0.1%（2023-08-28 前）/ 0.05%（起） | **免征** |
| 过户费 | 0.002%（2022-04-29 前）/ 0.001%（起），双向 | 沪市按实际规则（Phase 0 核实；表内 0.002% 为占位）/ 深市无 |
| 滑点 | 0.05%/边 + 敏感性 0.1/0.2 | 0.02%/边 + 敏感性 0.05/0.1 |
| 红利税 | 持有期 ≤1 月 20% / 1 月–1 年 10% / >1 年 0%（2015-09-08 起） | 个人从基金分配暂免个税；基金层面已差别化征税（Phase 0 核实） |

**成本公式**

```text
cost_buy  = max(5, commission_rate × amount) + transfer_fee + slippage × amount
cost_sell = max(5, commission_rate × amount) + stamp_duty × amount + transfer_fee + slippage × amount
```

**单笔规模与成本（2026 年，往返，不含红利税）**

| 单笔 P | 个股合计 | ETF 合计 | 说明 |
|---:|---:|---:|---|
| 1 万 | ≈0.25% | ≈0.14% | 佣金 5 元/边 = 0.05%/边；成本效率拐点 |
| 2 万 | ≈0.20% | ≈0.09% | 佣金率减半 |
| 3 万 | ≈0.18% | ≈0.07% | 继续下降但边际递减 |

> **P 是参数，不是硬约束。** 默认 1 万是因为 5 元最低佣金下 1 万/笔的佣金率 0.05%/边，是成本效率拐点；但 5% 年化目标下 1 万/笔需要很高的单笔收益（§5.5），Phase 0 必须同时报告 P=1/2/3/5 万的 required edge 和成本。

---

## 4. 信号与策略分支

### 4.1 Module A 个股截面反转（P1）

**股票池**：沪深主板 60/00；排除 30/688/689/8/4/92、ST/退、上市 <365 天、当日无 bar、无有效流通股本、周线 <20 根、日线 <7 根。

**H1 / H2 / H2-R**（继承 v1.1）

- **H1**：周线 RSI14 < 30；流通市值 < 30 亿；同股去重 `j_next >= j + H + 1`。
- **H2**：H1 + 日线 `RSI6[j] > RSI6[j-1]`。
- **H2-R**：H2-R1 `RSI6[j] > RSI6[j-1] > RSI6[j-2]`；H2-R2 `close[j] > high[j-1]`；独立分支，不替换 H2。

**Breadth 拆分**（继承 v1.2 §2.1）

```text
N_eligible  = PIT 合格股票池
N_oversold  = N_eligible 中周线 RSI14 < 30 的数量
N_reversal  = N_oversold 中日线 RSI6 拐头向上的数量
N_H2        = N_reversal 中流通市值 < 阈值且满足 H2 其余条件的数量

OversoldRatio  = N_oversold / N_eligible
ReversalRatio  = N_reversal / N_oversold      # N_oversold=0 时无定义
CandidateRatio = N_H2 / N_eligible
```

**H3 变体**

| 变体 | 触发 | 选股 |
|---|---|---|
| **H3-A** | `N_H2 >= 20` | H2 候选按流通市值升序 topN 3/5 |
| **H3-R** | `CandidateRatio >= 0.75%` | 同上 |
| **H3-M** | `OversoldRatio >= 10%` | 当周 H2 候选 topN |
| **H3-MR** | `OversoldRatio >= 10%` 且 `ReversalRatio >= 40%` | 当周 H2 候选 topN |
| **H3-L** | H3-A + 流动性过滤（剔除 ADV20 最低 20%） | 过滤后 topN |
| H3-M-L / H3-MR-L | 上述 + 流动性过滤 | 敏感性，非默认 |

- 触发周无 H2 候选 → `NO_CANDIDATE`，不交易。
- 同股去重：`j_next >= j + H + 1`；持仓窗口内跳过且不补位，记 `HOLDING_WINDOW`。
- 预注册网格：`N_H2` 10/15/20/30；`CandidateRatio` 0.5/0.75/1.0/1.5%；`OversoldRatio` 5/10/15/20%；`ReversalRatio` 30/40/50/60%；流通市值 15/20/30/50 亿；RSI 20/25/30/35；topN 3/5/10；H 45/60 主口径、20 并列报告、90/120 诊断。

**Regime（分层，不做过滤器）**

- `regime = ABOVE` if `000300 close > MA200`，否则 `BELOW`；只用宽基，不用行业；网格 MA120/200/250。
- **主口径是不做 regime 过滤（NR）**；`ABOVE`/`BELOW` 作为**分层变量**报告，并检验 `regime × 信号` 交互。
- 先验声明：按文献，`BELOW` 态的反转预期弱于 `ABOVE`；若相反，视为异常，需独立复现。
- 若某层事件数 <10，只报告描述性统计。

**随机对照**

- `C1-A`：H2 候选池（PIT 过滤后、不去重）随机 3 只，对 H3-A；`C1-L`：H3-L 过滤后池随机 3 只，对 H3-L；`C2`：全主板随机 3 只。
- 每个触发周不放回抽 3 只（池不足取全部）；重复 1000 次；种子/代码版本/每次抽样落盘。

**目标**：`win_H >= 70%`、`win_excess >= 55%`、`profit_factor >= 1.3`、`payoff_ratio >= 1.0`；`E_size > 0`（不是纯小市值 beta）；周级 `week_excess` 均值 > 0（H3）。

### 4.2 Module B 宽基（P1-S，regime/基准服务）

- 标的：`000300`、`000905`、`000852`；全收益序列；周线 RSI14 < 30；H=45/60；H=20 并列报告。
- **定位**：不是主线，不单独下确认性结论；输出：
  1. `regime` 序列（`000300 > MA200`，日/周，PIT）；
  2. 基准序列：`B_cash_matched`、`B_hold`、`B_main`；
  3. 描述性事件表：`n_events`、`n_clusters`、`ABOVE` 交集、MDE、分年分布。
- **先算清再谈**：`RSI14W < 30` 与 `000300 > MA200` 的交集可能只有 0–3 次；Phase 0-C 必须给出实际数。若 `<5`，regime 只作分层变量，不作过滤器。
- 若 `n_clusters < 10` → `Underpowered`，只报告描述性；不得称“指数择时有效/无效”。

### 4.3 Module C 行业（P2，pooled panel）

**分段**：S1/S2 为主样本；S3 仅探索（3.8 年）。不得跨段拼接。

**面板单位**：`(industry i, week t)`；所有有数据的周进入面板（不只看触发周）。

```text
Y_{i,t+H} = α_i + λ_t + β1·D(RSI14W<30) + β2·OSRatio + β3·RevRatio
            + β4·D·OSRatio + β5·D·RevRatio + γ·Vol120 + δ·regime + ε
```

- 因变量：行业全收益 H 日收益 − 宽基全收益 H 日收益（相对收益）；同时报告绝对收益。
- 固定效应：行业 `α_i`、年 `λ_t`；**按周聚类**（同周多行业高度相关）；重叠 H 期用 Newey-West(H) 或块 bootstrap。
- `OSRatio = N(成分股 RSI14W<30) / N(valid)`；`RevRatio = N(超卖且 RSI6D 向上) / N(超卖)`；要求 `N_oversold >= 20`、`N_valid >= 30`，否则 `REV_RATIO_UNSTABLE`。
- 假设：
  - `IDX-0`：`D(RSI14W<30)` 系数；
  - `IDX-1`：`+ OSRatio`；
  - `IDX-2`：`+ RevRatio`；
  - `IDX-2R`：`+ 两者`；**先验：不优于 IDX-0**；
  - `IDX-3`：残差化——行业收益对宽基滚动 120 日回归取残差，累加成残差指数，算 RSI14W；**先验：残差动量正 → 残差反转负**；双向检验；
  - `IDX-V`：`Vol120` 三分位交互（不是五分位）。
- **多重检验**：每个假设一个面板回归；BH-FDR 跨 5–6 个假设；报告有效独立检验数（PCA eigenvalue>1）；不做 46 条独立时序、不做 8,832 配置的确认性结论。
- 结论必须回答：`OSRatio`/`RevRatio` 的交互项是否在 `D` 之上提供增量；若否，“内部共振”不成立。

### 4.4 Module D 红利（P3）

- 标的：`000922` 中证红利（2008-05-26 发布）、`H30269` 中证红利低波（2013-12-19 发布；`512890` 2019-01-18 上市）。
- 信号：全收益周线 RSI14 < 30；H=45/60。
- 独立统计，不混入行业；`H30269` 从 2013-12-19 起算，`000922` 从 2008-05-26 起算；更早为 backfill，须标注。
- 风格控制：把 Module A/C 的收益对红利低波回归；若 alpha 消失，标记“红利低波 beta”。

### 4.5 退出分支与“固定 H / rolling”定义

**基线：固定 H。** H 是参数，不是固定 60 天。主口径 **H=45 / H=60**；H=20 并列报告（不进 Gate）；H=90/120 诊断（失败不算 Gate 失败）。

| 分支 | 触发（收盘评估） | 执行 | 事件结束 | 备注 |
|---|---|---|---|---|
| **EXIT-FIXED(H)** | `T+H` 收盘 | `T+H` 收盘 | 是 | 基线 |
| **EXIT-STOP(k×ATR20)** | 收盘 ≤ `entry - k×ATR20_entry` | 次日开盘 | 是 | k=2/3；ATR20 用信号日及以前 |
| **EXIT-MA60** | 收盘 < MA60 | 次日开盘 | 是 | MA60 用全收益序列 |
| **EXIT-TRAIL(x%)** | 收盘 ≤ `running_max × (1-x)` | 次日开盘 | 是 | x=8/10% |
| **EXIT-RESIGNAL** | 周收盘信号失效（如 RSI > 50） | 次日开盘 | 是 | rolling re-evaluation |
| **EXIT-TP(+y%)** | 收盘 ≥ `entry × (1+y)` | 次日开盘 | 是 | y=10/15% |

**规则**

- 所有退出都是**收盘触发、次日开盘执行**；不做盘中触发。
- 同一天多个退出条件触发：止损 > 止盈 > MA60 > 移动止损 > 信号失效 > 固定 H。
- 跌停/停牌无法卖出 → 顺延，记 `EXIT_DEFERRED`；事件在**实际退出日**结束。
- 冷却期 `cooling = H`（默认；敏感性 20/60/120）：**同一标的相邻信号间隔 ≥ H 个交易日**（Module A 沿用 v1.1 的 `j_next >= j + H + 1`）；若退出顺延，下一信号必须在实际退出日之后。冷却从**信号日**计，不是从退出日再等 H 天（否则等于 2H）。
- 持仓期内同一标的新信号 → `SUPPRESSED_IN_POSITION`，不加仓、不补位（基线）。
- **“rolling 60 天”的三种含义要分开**：
  1. 持有期规则：基线是固定 H；`EXIT-RESIGNAL` 是“每周重新评估是否继续持有”，属于探索分支；
  2. 评估窗口：重叠 H 日窗口只用于描述性图；推断用事件级/周聚类；
  3. 组合持仓：不同标的可有不同入场日，各自固定 H；这不是“同一仓位滚动”。

---

## 5. 收益、年化与买卖规则

### 5.1 账户与资金

- 初始资金 `C = 200,000`（默认；可配置）。
- 单笔 `P = 10,000`（默认；网格 20,000 / 30,000 / 50,000）。
- 最大并发：`floor(C / P)`（默认 20）；Module B 每个宽基最多 1 仓（总 3）；Module C 最多 3 个行业同时持仓；Module D 最多 2 仓。
- 现金按 PIT 现金利率日计息；不融资、不加杠杆、不卖空；现金 < P 时跳过，记 `CASH_INSUFFICIENT`。
- 同日多信号按预注册顺序买入：Module A 按流通市值升序；Module B/C 按信号强度（RSI 升序）；其余记 `MAX_POSITIONS` / `CASH_INSUFFICIENT`。

### 5.2 信号→入场→持有→退出（时间线）

| 步骤 | 时点 | 动作 | 价格 | 备注 |
|---|---|---|---|---|
| 信号 | `T`（ISO 周最后交易日）收盘后 | 计算 RSI/广度/regime | total return close | PIT；不用未完成周线 |
| 入场 | `T+1` 开盘 | 买入 | `open × (1+slip)` | 停牌/ST/开盘涨停/一字板 → 跳过；ETF 溢价超阈值 → 跳过 |
| 持有 | `T+1` 至 `T+H` | 每日盯市 | close | 现金计息；公司行动按 §3.1 |
| 退出（基线） | `T+H` 收盘 | 卖出 | `close × (1-slip)` | 跌停/停牌 → 顺延 |
| 冷却 | 信号日 `T` 后 H 个交易日（至 `T+H`） | 不接同一标的新信号 | — | 与持有期等长；退出顺延则顺延到实际退出后 |
| 事件结束 | 实际退出日 | 写 `event_log` | — | 统计单位 |

- 持有期 H 按**交易所日历**计，不按个股 bar 数；`T+H` 是信号日之后第 H 个交易日。
- 整手：`shares = floor(P / (entry_raw_price × 100)) × 100`；`shares=0` → `LOT_TOO_EXPENSIVE`。
- 实际成交金额 = `shares × entry_raw_price`；不足 P 的部分留现金（NAV_adj 用实际成交金额，见 §5.4）。
- 卖出：`T+H` 收盘；停牌 → 顺延；收盘跌停/一字跌停 → 顺延；退市 → 最后可得收盘价（`DELISTED_EXIT`）；数据结束未退出 → `OPEN_POSITION`，不计入已完成交易。
- 公司行动：现金分红/送转按 v1.2 §2.2 口径 B；红利税按 §3.5。

### 5.3 并发、资金约束与跳过

- 状态码：`EXECUTED` / `SUSPENDED_ENTRY` / `ST_ENTRY` / `LIMIT_UP_OPEN` / `ONE_WORD_BOARD` / `LOT_TOO_EXPENSIVE` / `PREMIUM_HIGH` / `HOLDING_WINDOW` / `SUPPRESSED_IN_POSITION` / `NO_CANDIDATE` / `CASH_INSUFFICIENT` / `MAX_POSITIONS` / `EXIT_DEFERRED` / `OPEN_POSITION`。
- 所有跳过原因必须落盘；报告给出分布。
- 信号级统计（不设资金上限）与组合级统计（受 C/P/并发/现金约束）**分开报告**；两者差异必须解释（H2 全信号并发曾达 579 只，散户不可执行）。

### 5.4 NAV 与收益指标（年化的严格定义）

**两套净值**（继承 v1.2 §2.2）

| 净值 | 计算 | 用途 |
|---|---|---|
| `NAV_adj` | 持仓市值 = `实际成交金额 × adj_close_t / adj_entry`；现金不变；扣费用 | 价格连续口径；全样本比较 |
| `NAV_account` | 持仓市值 = `shares_t × raw_close_t`；送转调整份额；现金分红（税后）进现金；扣费用 | 真实账户口径；**G10 主口径**（CA 覆盖 ≥95% 时） |

`CA_coverage` = 有完整公司行动数据的交易数 / 总交易数；≥95% 才发布 `NAV_account` 结论；90–95% 有限披露；<90% 只报 `NAV_adj` 并标注。

**收益指标**

```text
N           = 评估窗口内交易日数
A           = 242（年化交易日约定）

CAGR_NAV    = (NAV_end / NAV_start)^(A/N) - 1
CAGR_cash   = (Π_t (1 + r_cash_t / A))^(A/N) - 1
CAGR_excess = CAGR_NAV - CAGR_cash
CAGR_Bcm    = 基准 B_cash_matched 的 CAGR；CAGR_excess_bcm = CAGR_NAV - CAGR_Bcm

u           = (1/N) Σ_t invested_t / C              # 平均资金利用率
u_peak      = max_t invested_t / C
ROIC_ann    = (Σ trade PnL / Σ invested capital-days) × A   # 单位投入资本的年化边际（简单、资本加权）
Calmar      = CAGR_NAV / |MDD_NAV|
Sharpe      = (mean(daily_ret) × A - CAGR_cash) / (std(daily_ret) × sqrt(A))
MDD_NAV     = max peak-to-trough of NAV
MDD_strategy= max peak-to-trough of (C_strategy + cumulative trading PnL)
              # C_strategy = max_concurrent × P，剔除闲置现金
```

- **`CAGR_NAV` 是唯一的“年化”门槛指标**：总账户、扣费后、含现金利息。
- `CAGR_excess` 是“技能”指标；`ROIC_ann` 是“单位投入资本边际”指标；`MDD_strategy` 是“策略自身回撤”。
- 分解：`CAGR_NAV ≈ u × ROIC_ann + (1-u) × CAGR_cash`（一阶近似）；报告交易 P&L / C、现金利息 / C 两项贡献。
- 若 `N < 242`，标注“不足 1 年，年化仅参考”；≥3 年才报 CAGR 结论（v1.1 规则）。

### 5.5 年化 5% 的可行边界

**目标**：`CAGR_NAV >= 5.0%`（扣费后、含现金利息），且 `CAGR_excess >= 3.5%`（防止现金利率上行造成的“假达标”）。

**单笔所需净收益**（H=60，现金利率 1.5%，C=20 万）：

```text
u = n × P × H / (A × C)
n × P × e + (C - n × P × H/A) × r_cash = 0.05 × C
→ e = (0.05 - (1-u) × 0.015) / (u × A/H)
```

| 单笔 P | 事件数 n/年 | 平均利用率 u | 5% 所需单笔净收益 e |
|---:|---:|---:|---:|
| 1 万 | 8 | 9.9% | **9.1%** |
| 1 万 | 10 | 12.4% | **7.4%** |
| 2 万 | 10 | 24.8% | **3.9%** |
| 3 万 | 7 | 26.0% | **3.7%** |
| 3 万 | 10 | 37.2% | **2.7%** |
| 5 万 | 6 | 37.2% | **2.7%** |

> 表中 P 为**单仓位**（1 只股票或 1 只 ETF）；Module A 一个事件 3 只 = 3 个仓位，见下方例子。u 为无并发约束的理论值。

**Module A 的例子**（3 只/事件，1 万/只，8 事件/年）：

```text
u = 8 × 3 × 1万 × 60 / (242 × 20万) = 29.8%
现金利息 ≈ (20万 - 5.95万) × 1.5% ≈ 2,107 元
所需交易 P&L ≈ 10,000 - 2,107 = 7,893 元
每只所需 e ≈ 7,893 / (8 × 3 × 1万) = 3.29%
```

**结论**：

1. **单仓位（1 只/事件）、1 万/笔、20 万、8–10 事件/年** 的 5% 目标需要单笔 **7.4–9.1%** 净收益，对宽基择时几乎不可能；Module A 因为一个事件有 3 只（3 万/事件），只需 **3.3%/只**，见下条。
2. **3 万/笔** 把所需 e 降到 **2.7–3.7%**，是可执行性明显更好的区间；5 万/笔（6 事件/年）与 3 万/笔（10 事件/年）的利用率同为 37.2%（`n×P` 相同），并不额外改善；且表中 u 为无并发约束的理论值，实际受 `floor(C/P)` 约束可能更低。
3. **Module A 优先的量化理由**：同样 1 万/笔，Module A 3 只/事件只需 **3.3%/只**，而 Module B 单 ETF 需要 **9.1%**；Module A 的 5% 目标更可达。
4. 5% 是**必要条件，不是充分条件**：还要过 G1–G4 的超额/稳健性门槛；靠 beta 或现金利率达标不算。
5. **事件数 n 是最大不确定性**：Module A H3 历史约 3–6 次/年（v1.1 S3-A 15 周/5.4 年≈2.8 次/年）。n=4 时 3 只/事件、1 万/只需 e≈6.2%/只；n=3 时 e≈8.2%/只。Phase 0-C 必须用实际触发频率重算，不能直接用 n=8 的 3.3%。
6. **P 的选择比佣金差异重要得多**：若 H3 只有 3–4 次/年，1 万/只需 6–8%/只，3 万/只降到约 2.3–3.0%；5% 目标下，优先把 P 提到 3 万，而不是纠结 1 万/2 万的佣金 bp。

### 5.6 统计单位与聚类

- **事件（event）**：一个标的的一次 entry→exit 往返。
- **独立事件**：同一标的相邻事件间隔 ≥ H（冷却保证）；不同标的同一周算**一个日历簇**。
- **`n_events`**：独立事件数（按标的）；**`n_clusters`**：不同日历周数（跨标的/跨行业）。
- **Module A H3**：统计单位是触发周；同周 topN 股票是同一簇。
- **Module C**：单位是 industry-week；按周聚类。
- **Bootstrap**：按周/簇重采样 10,000 次；NAV 序列用块长 ≥ H 的块 bootstrap（60/90/120 敏感性）。
- **显著性**：聚类稳健 t + CI；不以 p 值单独定论。

### 5.7 禁止的年化算法

1. **禁止** `平均单笔收益 × 年交易次数` 当年化：忽略复利、现金拖累、资金重叠。
2. **禁止** `(1 + 单笔收益)^(242/H) - 1` 作为 Gate：假设全额再投资、忽略闲置现金。
3. **禁止** 用不足 1 年的样本外推年化；不足 1 年只报累计。
4. **禁止** 用 `NAV_adj` 当年化主口径而不标注“价格连续口径”。
5. **禁止** 在未做现金匹配的情况下，把低利用率策略的 CAGR 与全仓指数直接比较。
6. **禁止** 把 `CAGR_NAV` 达标当作“策略有效”：必须同时看 `CAGR_excess`、`ROIC_ann`、G1–G4。
7. **禁止** 只报最好配置的年化；必须报基线 + 邻域 + 全部试验次数。

---

## 6. 评价体系与 Gate

### 6.1 指标分层

**主指标（按优先级）**

1. `mean(E_main_H)` 按事件/周聚类的 95% CI（H=45/60）—— 信号边际；
2. `CAGR_NAV`、`CAGR_excess`、`ROIC_ann`、`u` —— 经济性；
3. `win_excess`、`profit_factor`、`payoff_ratio` —— 胜率与盈亏比；
4. `CVaR5`、最大单笔亏损、`MAE95` —— 尾部；
5. `MDD_NAV`、`MDD_strategy`、`Calmar` —— 组合风险；
6. `week_excess`（仅 Module A H3）—— 触发周组合。

**必须分层报告**：按 regime（ABOVE/BELOW/NR）、按标的/行业、按年份、按 `ex-2024`、按 `ex-best-year`、按剔除调样窗口、按 S1/S2/S3。

### 6.2 统计框架

| 项 | 口径 |
|---|---|
| 聚类单位 | 日历周/事件簇（同周多标的视为一簇） |
| 置信区间 | 簇 bootstrap，10,000 次 |
| 重叠处理 | 同标的冷却=H；跨标的按周聚类；NAV 块 bootstrap 块长 ≥H |
| 多重检验 | 确认性只用基线参数；探索性 BH-FDR + 有效独立检验数（PCA eigenvalue>1）；跨配置 DSR 或 max-t 分布 |
| 最小样本 | 见 G-P 三档 |
| 显著性 | 聚类稳健 t + CI；不以 p 值单独定论 |

### 6.3 基准

| 基准 | 定义 | 用途 |
|---|---|---|
| `B_main` | Module A：同日入场、同 H、全主板等权（截面基准）；Module B/D：同一指数**无条件** H 日均值（随机时点基准）；Module C：宽基同日同 H（相对基准）+ 同行业无条件 H 日均值（择时基准） | 传统超额 |
| `B_cash_matched` | `u × B_main + (1-u) × cash_rate_PIT` | **主基准**（低频策略必须） |
| `B_hold` | 同一标的买入持有同 H | 回应“为什么不全仓持有” |
| `B_size` | 同市值分位等权 | Module A 的“不是纯小市值 beta” |
| `B_simple` | 宽基 ETF 定投（月度，IRR 比较） | 回应“为什么不傻瓜定投” |
| `B_ivw` | ivw-portfolio 同期净值（只读/重建近似） | **参考，不作硬门槛** |
| `C1-A/C1-L/C2` | 同候选池/全主板随机 | Module A 选股边际 |

> `B_cash_matched` 是 **scalar 的 exposure-matched（随机时点、同平均暴露）** 基准，不是“同一天现金匹配”；后者对单指数择时超额恒为 0。报告必须写明这一点。
>
> 对单指数择时，`B_hold`（同窗口买入持有）的超额恒为 0；`B_hold` 只用于累计 NAV 对比（“为什么不一直持有”），`E_main` 必须用无条件均值或宽基相对，否则测不出 timing。

### 6.4 Gate 表（v1.4 重写）

| Gate | 条件 | 说明 |
|---|---|---|
| **G0 数据** | S1/S2/S3 分段完成；全收益可得或 fallback 已标记；PIT 成分股判定；ETF 审计；无隐式拼接 | 不暂停项目；不可得 → 限制范围/标 `Untestable` |
| **G-P 功效** | 见下三档 | 先算 `n_clusters`、`MDE`，不看收益 |
| **G1 信号边际** | H=60 为主口径、H=45 为确认口径，两者同号；Tier A：`mean(E_main)` CI 下界 > 0；`profit_factor >= 1.3`；`payoff >= 1.0`；`E_size > 0`。Tier B：点估计 > 0，报 CI，不称确认 | 条件化，避免 n=10–30 必败 |
| **G2 胜率** | H=60 为主、H=45 确认；Module A：`win_H >= 70%` 且 `win_excess >= 55%`；Module B/C/D：`win_excess >= 55%`（绝对胜率报告）。Tier A 要求 `win_excess` CI 下界 > 50% | 指数不再用 70% 绝对胜率 |
| **G3 跨期** | `ex-2024` `mean(E_main) > 0`；2010–2020 `mean > 0`；正超额活跃年份 ≥ 60%；单年贡献 ≤ 70%；0 信号年份不算失败 | 分母用“有信号年份” |
| **G4 参数平台** | 基线邻域 ≥70% 组合 `mean(E_main) > 0`；邻域按模块定义（§4.1/§4.3） | 仅 Tier A/B |
| **G5 历史/前瞻诚实** | 2010–2020 检验；2021–2026 开发样本（不称 OOS）；2027 起前瞻 | 不变 |
| **G6** | 并入 G-P | 删除重复的“≥30”独立门槛 |
| **G7 风险** | `MDD_NAV <= 20%`；若 `u < 25%`，绑定门槛改为 `MDD_strategy <= 40%`；`CVaR5 >= -25%`；最大单笔亏损：Module A >= -50%（v1.1）、Module B/C/D >= -40%；报告 ST/跌停/退市比例 | 按利用率/模块缩放，避免空门槛 |
| **G8 频率** | Module A H3：≤10 触发周/年，单年股票交易 ≤25 笔（与 topN 联动：topN=3 约 8 周、topN=5 约 5 周）；H2 全信号不设频率上限；Module B/C：≤10 事件/年；Module D：≤5 事件/年；0 信号年份允许 | 按模块区分 |
| **G9 选股边际** | Module A：H3-A vs C1-A、H3-L vs C1-L 的 95% 分位；仅高于中位数 → 弱证据 | 仅 Module A |
| **G10 经济性** | `CAGR_NAV >= 5.0%`；`CAGR_excess >= 3.5%`；`CAGR_excess_bcm > 0`；`Calmar >= 0.5`；`MDD_NAV <= 20%`；若 `u < 25%` 需 `ROIC_ann >= 5%` 并标 `CAPITAL_IDLE`；`B_ivw` 报告不作门槛 | **5% 目标** |

> G3 的“2010–2020”按模块可得区间执行：Module A 2010–2020；Module C S1 2011-08–2020；`000852` 2014-10–2020；不足 5 年只作描述性。G1/G2 的 H=45 确认口径与 H=60 主口径必须同号。G2 的 70% 绝对胜率只适用于 Module A H3（可执行组合）；H2 全信号是信号研究，报告胜率但不设 70% 门槛。

**G-P 三档**

| 档 | 条件 | 处理 |
|---|---|---|
| **Tier A（可确认）** | `n_clusters >= 30` 且 `MDE <= 15%` | 可做确认性结论；G1–G10 全过才 `Supported` |
| **Tier B（弱证据）** | 不满足 Tier A，且 `n_clusters >= 10` 且 `MDE <= 25%` | 只报告点估计/CI；结论 `Weak Evidence` / `Directionally Consistent` |
| **Tier C（功效不足）** | `n_clusters < 10` 或 `MDE > 25%` | 只做描述性；不得称“无效应”；转下一工作流 |

```text
MDE ≈ (z_{1-α/2} + z_{1-β}) × σ_excess / sqrt(n_clusters) = 2.80 × σ_excess / sqrt(n_clusters)
```

### 6.5 结论决策树

见 §2.4。补充：

- **G-P Tier C**：不写“策略无效”，写“样本不足以判断”；若点估计大且稳定，可进入 2027 前瞻记录，但不称验证。
- **G-P 不过**：不强制“工程化+前瞻”；转入下一优先级工作流，保留报告。
- **G10 不过**：`Not Worth Executing` 是合法结论；不调参救。
- **全收益 fallback**：带 `RETURN_TYPE_PROXY` 标记；翻转率 >5% 不进确认性结论。

---

## 7. 阶段计划

| 阶段 | 任务 | 交付 | Gate |
|---|---|---|---|
| **Phase 0-A** | 数据/账务底座：个股数据层（v1.1）、指数/ETF 表、现金利率、日历、`signal_log/trade_ledger/nav_daily/event_log`、统一评价引擎 | 数据契约 + 引擎单测 + 快照 | — |
| **Phase 0-B** | 指数体系审计：S1/S2/S3 分段、全收益可得性、PIT 成分股、ETF 映射、费用/红利税核实 | 《指数体系与 ETF 可执行性审计报告》 | G0 |
| **Phase 0-C** | 功效预检：各分支 `n_clusters`、`MDE`、ABOVE 交集、分年分布；**不看收益** | 《功效预检报告》 | G-P |
| **Phase 0-D** | 冻结参数（C、P、H、阈值、regime 规则）；`config` + SHA-256 | 冻结清单 | — |
| **Phase 1** | **Module A**：H1/H2/H2-R/H3-A/R/M/MR/L；regime 分层；C1-A/C1-L；周级收益；NAV 双口径 | 个股反转报告 | G1–G9, G10 |
| **Phase 1-S** | **Module B**：regime 序列、基准、描述性事件表；与 Phase 1 并行 | regime/基准数据包 + 描述性报告 | G-P（描述性） |
| **Phase 2** | **Module C**：pooled panel；IDX-0/1/2/2R/3/V；S1/S2 主样本，S3 探索 | 行业面板报告 | G-P, BH-FDR |
| **Phase 3** | **Module D**：红利独立对照；风格控制 | 红利报告 | G-P（描述性） |
| **Phase 4** | **ETF 执行层**：对 P1–P3 出现指数层信号的标的做实现保真（折溢价/跟踪误差/分红/费用） | 实现保真报告 | G0/ETF 审计 |
| **Phase 5** | **前瞻**：Implementation Validation（≥24 月）与 Statistical Validation 分开；期间禁调参 | 前瞻记录 | 允许 `Implementation Validated / Statistical Evidence Insufficient` |

- **并行**：Phase 1 与 Phase 1-S 同时启动；Phase 1-S 的 regime/基准先交付给 Phase 1。
- **不抢跑**：Phase 2 等 Phase 1-S 的宽基收益；Phase 4 等指数层信号。
- **不调参救**：任何 Gate 失败 → 保留报告，转下一工作流；修改规则视为新策略，重新预注册。

---

## 8. 待确认参数

| 编号 | 问题 | 本版决定 | 状态 |
|---|---|---|---|
| O-0 | 最低年化 | **5.0%**（`CAGR_NAV`；另要求 `CAGR_excess >= 3.5%`） | 已定 |
| O-1 | 初始资金 C | 20 万元 | 已定（可配置） |
| O-2 | 单笔 P | 默认 1 万；网格 2/3/5 万；Phase 0 选最终值 | 默认已定，最终值待定 |
| O-3 | 是否接受“历史无法给出统计背书” | 接受；前瞻是独立轨道 | 已定 |
| O-4 | 主线 | **不设主线**；按 §2.2 优先级 | 已定 |
| O-5 | ivw 净值 | `B_ivw` 只作参考；不可得时用“000300+国债 60/40”作核心替代 | 已定 |
| O-6 | 最大回撤 | 20%（`MDD_NAV`）；低利用率时用 `MDD_strategy <= 40%` | 已定 |
| O-7 | 0 信号年份 | 接受 | 已定 |
| O-8 | 前瞻期 | ≥24 个月 | 已定 |
| O-9 | 现金利率源 | 7 日货基 > 1 年定存 > 1 年国债；Phase 0 审计 | 待定 |
| O-10 | 全收益 fallback | 按 §3.3 ladder；翻转率 >5% 标 `SIGNAL_PROXY_ONLY` | 已定 |
| O-11 | Module A 市值下限/流动性 | 15/20/30 亿；ADV20 过滤；Phase 0 网格 | 待定 |
| O-12 | Module C 分段主样本 | S1+S2；S3 探索；Phase 0 复核 | 待定 |

---

## 9. 附录

### 附录 A：指数分段与元数据（Phase 0 复核）

| 段 | 指数 | 代码 | 发布日 | 基日 | 备注 |
|---|---|---|---|---|---|
| S1 | 中证全指能源…公用 | `000986`–`000995` | 2011-08-02 | 2004-12-31 | 10 个一级；每行业 50 只；70% 行业内口径 |
| S2 | 同上（新分类） | `000986`–`000995` | — | — | 2021-12-13 起 `000992`=金融+房地产；`000994`=通信服务 |
| S3 | 全指能源行业…公用行业 | `932077`–`932086` + `931775` | 2023-03-13（待复核） | 2004-12-31 | 新系列；3.8 年；探索性 |
| 宽基 | 沪深300 / 中证500 / 中证1000 | `000300` / `000905` / `000852` | 2005-04-08 / 2007-01-15 / 2014-10-17 | 2004-12-31 | 全收益 `H00300` 等 |
| 红利 | 中证红利 / 红利低波 | `000922` / `H30269` | 2008-05-26 / 2013-12-19 | 2004-12-31 / 2005-12-30 | Module D；`512890` 2019-01-18 |
| 参考 | 中证全指房地产 | `931775` | 原名 `H30165`，2021-09-07 改名 | 2004-12-31 | 旧分类下为二级；跨段锚点降级 |

### 附录 B：年化 5% 计算示例

```text
C = 200,000；r_cash = 1.5%；A = 242；H = 60

Module B（1 只 ETF，P=1 万，n=8）：
  u = 8 × 10,000 × 60 / (242 × 200,000) = 9.9%
  现金利息 = (200,000 - 19,835) × 1.5% ≈ 2,702
  所需交易 P&L = 10,000 - 2,702 = 7,298
  e = 7,298 / (8 × 10,000) = 9.1%

Module A（3 只/事件，P=1 万/只，n=8）：
  u = 8 × 3 × 10,000 × 60 / (242 × 200,000) = 29.8%
  现金利息 = (200,000 - 59,504) × 1.5% ≈ 2,107
  所需交易 P&L = 10,000 - 2,107 = 7,893
  e = 7,893 / (8 × 3 × 10,000) = 3.3%
```

> 结论：同样 1 万/笔，Module A 的 5% 目标所需单笔边际（3.3%/只）远低于 Module B（9.1%/只）。这是 P1 排序的量化依据，不是拍脑袋。

### 附录 C：退出规则时序

```text
T        : 周最后交易日收盘后 → 信号
T+1 open : 入场（涨停/停牌/溢价高 → 跳过）
T+1..T+H : 每日收盘盯市；止损/止盈/MA/移动止损/信号失效在收盘评估
T+H close: 基线退出；跌停/停牌 → 顺延
T+H+1    : 下一信号最早时点（同标的冷却=H，从信号日 T 计）
exit     : 事件结束，写 event_log
```

### 附录 D：v1.4 修订对照

| v1.3 的问题 | v1.4 处理 | 位置 |
|---|---|---|
| 宽基主线与自身预注册矛盾（预期 MDE>15%、G-P 不过） | 取消主线；改优先级；G-P 三档；G-P 不过转下一工作流 | §2.2、§6.4、§6.5 |
| 先验引用截面反转文献解释时序择时 | 明确区分截面/时序；IDX-3 残差先验改为负；Module B 只做描述性 | §4.1、§4.2、§4.3 |
| regime ABOVE 可能是空集 | regime 改分层变量；Phase 0-C 先算交集；主口径 NR | §4.1、§4.2 |
| G1–G6 的 CI 下界在 n=10–30 不可达 | G-P 三档；G1 条件化；G6 并入 G-P | §6.4 |
| 经济性算术错（40% 利用率、+12% 单笔） | 重算：1 万/笔 9.9%；5% 需 7.4–9.1%；给出 required-edge 表 | §5.5、附录 B |
| G8/G10/1 万笔不自洽 | G10 改 5% + Calmar + MDD；G8 按模块；P 可配置 | §5.5、§6.4 |
| week_excess 套用单资产 | 仅 Module A H3 用；B/C/D 用 trade-level/ROIC | §5.4、§6.1 |
| E_main/B_cash_matched 定义不清 | 明确 per-trade vs portfolio；B_cash_matched 为 scalar exposure-matched | §5.4、§6.3 |
| 三宽基未跨指数聚类 | 按日历周聚类；指定 000300 为主指数 | §5.6、§4.2 |
| 冷却 60 与 H 不匹配 | cooling=H；敏感性 20/60/120 | §4.5 |
| 全收益不可得暂停项目 | fallback ladder；翻转率 >5% 标 `SIGNAL_PROXY_ONLY` | §3.3 |
| 指数两段式事实错误 | 改三段 S1/S2/S3；旧系列延续；000986 2011-08-02；2021-12-13 断点；931775 旧代码 | §3.2、附录 A |
| Module C 11 条独立时序功效低 | 改 pooled panel + 周聚类 + BH-FDR | §4.3 |
| H=20 并列主口径但不在 Gate | 统一：H=45/60 主口径；H=20 并列报告；H=90/120 诊断 | §4.5、§6.4 |
| 结论分类重叠 | 决策树，命中即停 | §2.4 |
| v1.3 不自包含 | 本版给出优先级链 + 当前有效规则摘要 | §1 |

---

> **本版冻结后**：参数、阈值、退出分支、regime 规则、费用假设不得因结果修改；修改视为新策略，重新预注册。前瞻从 2027-01 开始，只记录、不调参。
