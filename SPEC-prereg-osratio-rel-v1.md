# 预注册（正式冻结版 v1）：行业相对超卖广度（OS_rel）水平项对未来行业超额收益的边际效应

| 项 | 内容 |
|---|---|
| 预注册编号 | `SPEC-prereg-osratio-rel-v1` |
| 状态 | **正式冻结（FROZEN）**；冻结日期 **2026-12-27**（在任何 2027 年前瞻信号产生与观察之前） |
| 版本链 | 由 `SPEC-prereg-osratio-level-draft.md`（DRAFT v0.9）经用户指令批准转正 |
| 优先级关系 | 从属于 `SPEC-v1.4.md`（`v1.4 > v1.3 > v1.2 §2 > v1.1`）；本文件**不修改** SPEC-v1.4 的任何条款，只预注册一个独立探索假设族 `OSR-REL` |
| 冻结方式 | 不依赖 git commit：采用**机器可读参数 `reports/osratio_prereg/prereg_config_v1.json` + 冻结历史分类快照 + 评估源码快照**的 SHA-256 清单（`reports/osratio_prereg/frozen_manifest.json`）存证。人类可读口径以本文件为准；若文字与 JSON 出现非故意歧义，以 §0 定稿消歧清单与 JSON 精确数值字段为准，且任何歧义修订均须在数据到期前公开记录 |
| 纪律 | 到期前禁止查看本模型在前瞻窗口的 p 值/收益结果；不做定时任务、不做实时信号推送；到期由用户手动发起一次离线命令运行 |

---

## 0. 从 DRAFT 定稿为 v1 的编辑性消歧记录（全部为消除歧义，无效果调参）

用户指令“两个都做”批准草案按建议值落地执行。定稿相对 DRAFT 做了以下 **8 处精确化/消歧**（全部在 2027 数据产生前公开写死）：

1. **PR-1（窗口）**：主确认窗口 36 个月（信号日 `T ∈ [2027-01-01, 2029-12-31]`）。唯一一次延期仅允许在主窗口最终裁决为 **`Directionally Consistent`**（即点估计 H60/H45 双正但未过统计门槛）时启动，延长至 `2031-12-31`（延期的 `T` 上界即 `2031-12-31`，数据读取至 `2032-03-31`）。若主窗口为 `Inconclusive` 且点估计非双正，或 `Refuted` 或 `Supported` / `Not Worth Executing`，**均不允许延期**（DRAFT §3.1 曾写“落入 Inconclusive 允许延期”，DRAFT §5 第 3 条只给 Directionally Consistent，此处统一以更严的第 5 节规则为准并写死）。
2. **PR-2（主基准）**：主超额基准为中证1000全收益 **`H00852`**；`H00300` 作族内第 3 检验 `T3`。
3. **PR-3（MSE 量纲统一）**：`MSE = 0.004`（H60 每 +1SD `OS_rel` 的超额收益 0.40%）。§5 中“95% HH CI 上界与 MSE 比较”统一指**按各自检验样本中 `OS_rel` 的样本标准差 `SD` 标准化后的每 +1SD 超额收益 CI 上界**（即 `ci_hh_upper × SD`）与 `MSE` 比较。
4. **PR-4（ETF 映射层）**：采用 DRAFT §10 PR-4 的备选方案——**不纳入 ETF 映射层**（理由：本地无 31 个申万 L1 对应 ETF 的净值/分红/折溢价数据，免费源 ETF raw 价无法算真实 NAV；避免未来 ETF 清盘与跟踪指数变更造成映射漂移；保持离线到期一次性评估零外部维护）。统计检验与组合层 G10 全部在**自构 clean-PIT 流通市值加权复权组合序列**上完成。
5. **G10 组合层资金参数（服从更高优先级 SPEC-v1.4 §5.1）**：DRAFT §7 括号中“1/3 初始资金”与“P=10,000 元”并存。按 SPEC-v1.4 §5.1（`P=10,000`、Module C 最多 **3** 个行业同时持仓）统一为：**C=200,000 元、单笔 P=10,000 元、最多同时持有 3 个行业**（其余现金按 PIT 利率计息）。自构组合净值单位价格以 1.0 起算（份额最小单位 1 份，`shares = floor(P / entry_price)`，不按 100 手放大以消除点位单位伪约束）。
6. **组合层时间线与价格序列（与回归窗口区分）**：回归主因变量窗口保持 DRAFT §3.4 的 **`T+1` 收盘 → `T+1+H` 收盘**；G10 组合层按 SPEC-v1.4 §5.2 用 **`T+1` 开盘买入 → `T+H` 收盘卖出**，其中开盘价序列由同一成分权重用**成分股复权开盘价合成开盘跳空收益**构造（`open_index`），收盘序列由成分股复权收盘收益构造（`close_index`），费用按 DRAFT §7 写死的 ETF 费率参数（佣金万 2.5、最低 5 元、免印花税、滑点 0.02%/边）计。
7. **2027 年后分类码映射字典冻结**：`industry_code → l1_code` 映射**只使用冻结字典**（`code2l1_frozen.json`，共 329 个在 2021-07-30 后无歧义映射到 31 个 L1 的分类码）。2027 年后若出现冻结字典之外的新分类码，一律 **fail-closed 不映射**（记录未识别码数量并报告，绝不在到期时临时用未来成分众数生成新映射）。
8. **MDE 记号统一**：DRAFT §5 的 `SE_MC` 统一明确为主推断方法的标准误 **`SE_HH`**（Hansen-Hodrick），即回归层面报告 `MDE80 = 2.80 × SE_HH`（按 `OS_rel` 的 SD 折算为每 +1SD 单位）。

---

## 1. 假设来源与“非干净样本外”诚实声明

1. 本线索源于对已观察样本 **2021-12-13 ~ 2026-12-25**（申万 2021 版 31 个 L1）的多轮探索（完整披露见 DRAFT §1 及 `reports/module_c_sw_full_v1/`、`reports/osratio_prereg/power_precheck.md`）。**该窗口已全部参与线索发现，任何段内切分均不是真正 OOS。**
2. 截至冻结日，我们在 HH 重叠修正下观察到的 `OS_rel` 效应为**弱提示线索**：在 Clean-only 零回填、含动量控制、对中证1000全收益 H00852 超额的发现模型中，每 +1SD `OS_rel` 对应 H45 **+0.58%**（HH p=0.058）、H60 **+0.83%**（HH p=0.024）。本预注册不在发现样本上再寻求更高显著性，直接用未参与发现的未来数据检验。

## 2. 假说与互斥竞争假说

- **主假说 `OSR-H1`**：控制行业自身超卖 `D`、市场共同超卖 `OS_mkt`、波动率、regime 与行业过去动量后，行业相对超卖偏离 `OS_rel` 越高，未来 H 日该行业组合相对中证1000全收益的超额收益越高（正向边际）。
- **竞争假说（证伪条件在 §5 与 §7 写死）**：
  - `OSR-H2a` 大小盘/风格 beta 暴露（对 `H00300` 与 `H00852` 基准方向冲突）；
  - `OSR-H2b` 行业过去价格跌幅的非线性代理（加入动量后系数衰减 ≥60%）；
  - `OSR-H2c` 仅全市场共同超卖有效、行业间无增量（`OS_rel` 点估计非正或 CI 上界低于 MSE）；
  - `OSR-H2d` 幅度过小无法通过 G10 经济性门限。

## 3. 数据、PIT 与变量定义（精确公式）

### 3.1 窗口与时间锁

- 主窗口信号日：`2027-01-01 <= T <= 2029-12-31`（`T` 为 ISO 周最后交易日）。回归收益窗口为 `T+1` 收盘至 `T+1+H` 收盘，允许 `exit` 延伸至 `2029-12-31` 之后满足 `T+1+H` 的首个交易日（数据最大日期至少需达到 **`2030-03-25`**，脚本硬校验；超出数据可得日的记 `OPEN_POSITION` 并跳过计数）。
- **评估时间锁**：正式模式只有在系统时间 ≥ **`2030-04-01T00:00:00`**（延期评估 ≥ **`2032-04-01T00:00:00`**）时才允许运行（另硬校验基准数据最大日期 ≥ `2030-03-25` / 延期 `2032-03-25`）。提前运行会被脚本拒绝，除非显式传入 `--selftest` 且输入为合成测试数据（自检输出强制写入非正式临时目录并打 `SELFTEST_NOT_FOR_INFERENCE` 标记，不生成正式结论）。
- **预热**：个股 RSI 用该股自 2010 年起全部历史复权收盘预热；行业组合净值从 `2021-07-30` 起连续累乘预热（到 2027-01 已超过 5 年预热）。

### 3.2 股票池与 PIT 归属

- 股票代码前缀：`60, 00, 30, 68`；排除 `689` CDR 与全部北交所代码（`4, 8, 92`）。
- 归属表：冻结历史快照 `clean_pit_membership_pre2027.parquet`（`start_date < 2027-01-01` 且 `taxonomy_clean` 且 `l1_code` 属 31 个 L1 的记录，5,034 行 / 4,538 只）加上可选的离线到期重拉分类表经 `code2l1_frozen.json` 映射且 **`start_date >= 2027-01-01`** 的新增 clean 记录（剔除未在冻结字典中的新分类码）。同一股票按 `start_date` 最近一条 `<= date` 记录生效（`merge_asof` backward）。
- 不剔除 ST、不剔除退市整理期；只要求个股 bar 日期等于基准交易日历该 ISO 周最后交易日 `week_last_t`，且周线 Wilder RSI14 非 NaN。

### 3.3 广度指标

- `RSI14W`：该股每 ISO 周最后一根日线 bar 的 `adj_close` 序列上的 Wilder RSI（`alpha=1/14, adjust=False, min_periods=14`）。
- `N_valid` / `N_oversold`：按上述有效行分行业计数，`RSI14W < 30` 计入 `N_oversold`。
- `OSRatio = N_oversold / N_valid` 仅当 `N_valid >= 30` 有效，否则 NaN（fail-closed）。不设置 `N_oversold` 下限。
- `OS_mkt_t`：当周所有 `OSRatio` 有效行业的简单均值，仅当当周有效行业数 `>= 25` 时有效，否则 NaN。
- `OS_rel_{i,t} = OSRatio_{i,t} - OS_mkt_t`（主解释变量）。

### 3.4 自构流通市值加权复权组合与协变量

- 交易日历：基准指数 `H00852` 与 `H00300` 的共同交易日序列 `cal`（inner join 排序）。
- 持仓权重（严格 T-1 无前瞻）：交易日 `d` 的组合持仓由 `d-1` 日收盘的 PIT 归属与流通市值 `mcap_{j,d-1} = float_shares_{j,d-1} × raw_close_{j,d-1}` 决定（`float_shares` 为 PIT 股本历史；`float_shares` 缺失或 ≤0 的成分当日从有效成分集中剔除）；有效成分权重 `w_{j,d-1} = mcap_j / Σ_{k∈valid} mcap_k`。
- 个股收益与停牌处理：个股有交易 bar 的交易日 `d`，`r_close = adj_close_{j,d} / adj_close_{j,prev_bar} - 1`，`r_open = adj_open_{j,d} / adj_close_{j,prev_bar} - 1`（`prev_bar` 为该股前一根 bar，复牌跳空在复牌当日一次计入）；**停牌无 bar 的交易日 `r_close = 0, r_open = 0`（权重保留在分母内，不放大其他股票权重）**。新股上市前权重为 0（未上市市值为 NaN 自动排除）。
- 行业组合日收益：`R_close_{i,d} = Σ_j w_{j,d-1} r_{close,j,d}`，开盘跳空 `R_open_gap_{i,d} = Σ_j w_{j,d-1} r_{open,j,d}`。要求当日有效成分数 `>= 20`，否则当日 `R` 记为 NaN（净值累乘时该缺失日记 0 收益但计入 `low_cov_days`；同时记录市值覆盖率 `Σ w_raw,valid / Σ mcap_all_with_bar`，用于 §5 G0 检查）。
- 净值序列：`close_index_{i,d} = (1 + R_close_{i,d}).cumprod()`（从 2021-07-30 起，缺失日收益按 0）；开盘合成指数 `open_index_{i,d} = close_index_{i,d-1} × (1 + R_open_gap_{i,d})`（即 `close_{i,d-1}` 到 `open_{i,d}` 的隔夜跳空桥接，保证 `open_index` 与 `close_index` 同一量纲可比）。
- 信号与收益计算：
  - `D`：行业 `close_index` 周线 Wilder RSI14 < 30 记 1，否则 0（RSI 非 NaN 才有效）。
  - 回归因变量：`Y_{i,t,H} = close_index(T+1+H)/close_index(T+1) - 1 - [Bench_TR(T+1+H)/Bench_TR(T+1) - 1]`（按 `cal` 共同交易日序列位置 `pos` 取 `pos+1` 与 `pos+1+H`）。主检验用 `Bench_TR = H00852`，`T3` 用 `H00300`。
  - `Vol120`：`R_close` 过去 120 个交易日 std × `sqrt(242)`。
  - `rel_lag20 = close_index(T)/close_index(T-20) - 1 - [H00852(T)/H00852(T-20) - 1]`（按 `cal` 位置回退 20 个交易日；T3 换基准时 `rel_lag20/60` **保持用主基准 H00852 计算**以固定协变量不变——写死：`rel_lag20/60` 一律相对 `H00852` 计算，所有模型共用同一组动量协变量值，仅 `Y` 的基准切换）。
  - `regime`：`H00300` 全历史序列收盘价 > MA200（窗口 200 交易日，含信号日前完整预热）记 1，否则 0。

## 4. 统计模型、推断与多重检验

主模型（行业 FE `α_i` + 信号自然年 FE `λ_{year(T)}`）：

```text
Y_{i,t,H} = α_i + λ_year + β_D·D + β_mkt·OS_mkt + β_rel·OS_rel + β_v·Vol120 + β_r·regime + β_20·rel_lag20 + β_60·rel_lag60 + ε
```

固定 4 检验族（complete-case 拟合，BH-FDR `m=4`，计算 `q`）：

| ID | H | Y 基准 | 模型协变量 | 检验系数 |
|---|---:|---|---|---|
| `T1_main_H60` | 60 | H00852 | 全量 7 变量（上式） | `os_rel` |
| `T2_confirm_H45` | 45 | H00852 | 全量 7 变量 | `os_rel` |
| `T3_broad_H00300` | 60 | H00300 | 全量 7 变量（动量仍相对 H00852） | `os_rel` |
| `T4_no_mom` | 60 | H00852 | 去掉 `rel_lag20, rel_lag60`（5 变量） | `os_rel` |

- **唯一主推断**：`aql.analysis.panel_hac.ols_overlap_hh`（Hansen-Hodrick 固定重叠核，`W = ceil(H/5)` 周：H60→W=12，H45→W=9；双侧正态 p 用 `erfc(|t|/√2)` 防下溢）。严禁用 naive 一维周聚类 p 作裁决（naive 值仅作展示对照）。
- **报告量**：原始 `coef`、按各自 complete-case 样本 `SD(OS_rel)` 折算的 `coef_per_1sd` 与 `se_hh_per_1sd`、95% HH CI（原始与每 SD 单位）、MDE80（`2.80 × se_hh_per_1sd`）、`r2`、`n_obs`、周簇数 `n_clusters`（`T` 实际不同的周数与连续网格周数均报告）。

## 5. 判定决策树（命中即停）

前置门：
- **G0**：若主回归面板中位行业覆盖 `< 25`，或组合有效成分市值覆盖率 `< 60%` 的周数占比 `> 10%`，或历史分类快照哈希校验失败 → **`Untestable (Data)`**（哈希不匹配直接终止不产出结果）。
- **G-P**：若 `T1` 的 `n_clusters < 120` → **`Underpowered (Descriptive Only)`**（不做确认或证伪结论）。

通过前置门后：
1. **`Refuted / Not Supported`**（满足任一）：
   - `T1.coef <= 0` 且 `T2.coef <= 0`；或
   - `T1` 的每 SD CI 上界 `< 0.004` **且** `T2` 的每 SD CI 上界 `< 0.004`；或
   - 动量衰减检验：`T1.coef > 0` 且 `(T1.coef - T4.coef) / T1.coef >= 0.60` 且 `T1.q_family >= 0.10`。
2. **`Statistical Support`**（须全部满足，随后进入 §7 G10 终审）：
   - `T1.q_family < 0.10` 且 `T1.p_hh < 0.05`；
   - `T1.coef > 0` 且 `T2.coef > 0`，且 `T1.coef_per_1sd >= 0.004`；
   - `T4.coef > 0`（未加动量模型方向一致）；
   - `T3.coef > 0`（H00300 基准下亦为正；若 `T3.coef < 0` 且 `abs(T3.coef) > 0.5 * abs(T1.coef)`，直接判 **`Inconclusive - Style Sensitive`**，不进入下一步）。
3. **`Directionally Consistent`**：`T1.coef > 0` 且 `T2.coef > 0`（未满足第 2 条统计条件）。这是**唯一允许触发一次延期至 2031-12-31 复评的裁决**。
4. **`Inconclusive`**：其余所有情形。不延期、不改参数。

## 6. G10 组合层经济性终审（当且仅当统计达 `Statistical Support` 时执行主判；其他情形作描述性并列报告）

- 组合规则：每个信号周 `T` 从 `T1` 完整变量非 NaN 且 `OS_rel` 非空的行业中按 `OS_rel` **降序**取 top **3**；同一行业信号冷却满足 `sig_cal_next >= last_signal_cal + H + 1`（冷却内信号记 `HOLDING_WINDOW` 跳过）；持仓期内同标的新信号记 `SUPPRESSED_IN_POSITION`；最多同时持有 **3** 个行业（满记 `MAX_POSITIONS`）；单笔固定 **P=10,000** 元、初始资金 **C=200,000** 元、现金不足记 `CASH_INSUFFICIENT`；份额 `shares = floor(P / entry_price)`（`shares=0` 记 `LOT_TOO_EXPENSIVE`）。
- 执行与记账：`T+1` 按 `open_index` 买入（含买入滑点 0.02%），`T+H` 按 `close_index` 收盘卖出（含卖出滑点 0.02%）；每笔佣金 `max(5.0, 0.00025 × 成交额)`，印花税 0；持仓市值按每日收盘 `close_index` 盯市（持仓期间行业组合分红收益已含在 `close_index` 内，无额外现金分红入账）；现金按 PIT Shibor 1W（`data/cash_rate_shibor_1w.parquet`，年化/242）逐日计息，现金不足/数据缺失 fail-closed。主口径 H=60，H=45 并列报告（不进 Gate）。
- 基准：`B_cash_matched` 采用 scalar exposure-matched 定义（`u × CAGR(H00852) + (1-u) × CAGR_cash`）及买入持有 `H00852` CAGR。
- G10 通过条件（同时满足）：`CAGR_NAV >= 5.0%`、`CAGR_excess（对现金利率）>= 3.5%`、`Calmar >= 0.5`、`MDD_NAV <= 20%`（`MDD >= -0.20`）、`CAGR_excess_bcm = CAGR_NAV - B_cash_matched > 0`、`CAGR_NAV > CAGR(H00852)`。
- **最终总评级映射**：
  - 统计 `Statistical Support` + G10 全过 → **`Supported (Historical OOS 2027–2029 only)`**（若延期复评则为对应延期区间；仍只代表历史样本外支持）；
  - 统计 `Statistical Support` + G10 未过 → **`Not Worth Executing`**；
  - 其余统计裁决 → 保持 §5 对应标签。

## 7. 到期一次性离线运行协议

- **冻结产物**：`SPEC-prereg-osratio-rel-v1.md`、`reports/osratio_prereg/prereg_config_v1.json`、`reports/osratio_prereg/frozen_bundle_v1/`（含 2027 前 clean PIT 快照、冻结 `code2l1` 字典、评估脚本源码快照、`panel_hac.py` 快照、数据哈希清单）与 `frozen_manifest.json`。
- **运行期间（2027–2030-03）**：不建自动化、不跑定时任务、不读主模型结果。可选按季度离线归档原始增量日线（非必须）。
- **到期运行方式**（用户手动发起）：
  - 准备离线输入：① 覆盖至 ≥2030-03-25 的个股日线 parquet（可传本地历史主板+非主板基准加到期重拉/增量合并文件，脚本按 `(code, date)` 去重并审计重叠价格修订比例）；② 到期重拉的全量 `stock_industry_clf_hist_sw()` parquet（脚本只取 `start_date >= 2027-01-01` 部分并走冻结 `code2l1` 映射）；③ 更新至 ≥2030-03-25 的 `H00852`、`H00300` 全收益 parquet 与 PIT 现金利率文件。
  - 执行单条命令（写入正式目录 `reports/osratio_prereg_eval_v1/`），脚本自动核验代码 SHA 与冻结清单一致、时间锁与数据截止日达标、生成全量结果与跳过原因分布（禁止只报最好配置）。
