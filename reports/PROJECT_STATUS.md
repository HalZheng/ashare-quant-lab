# ashare-quant-lab 项目总账（一页纸决策版）

- 更新日期：2026-12-30（v1.6.2 持仓期质量尺子增量）
- 最高规则：**`SPEC-v1.6.2.md`**（双尺子评价口径：新增持仓期净年化四件套与新研究晋级 B 组门槛）> **`SPEC-v1.6.1.md`**（默认单笔 P=2 万正式落位，最多 10 仓）> **`SPEC-v1.6.md`**（冻结原文不改）> `SPEC-v1.5.md` > `SPEC-v1.4.md`（机制、数据、统计、预注册，冻结不改）> `SPEC-v1.3.md` > `SPEC-v1.2.md` §2 > `SPEC.md`
- 一句话现状：**10% 是钱离开主仓期间的机会成本（60 天 ≈ 1.67%/笔），按此正确口径 H3-MR-L 已达标；当前是调研阶段 Phase R2，研究方向转为可回测的动态卖出（H_min/H_max 与裁决节奏由接手 Agent 逐步确定，无 LLM）。**
- 给下一位接手 Agent 的完整提示词：`HANDOFF_PROMPT.md`（直接复制代码块即可交接）。

---

## 0. 2026-12-30 v1.6.2 增量（新增「持仓期净年化」质量尺子 + 双尺子标准）

- **新增最高规则 `SPEC-v1.6.2.md`**（不改 v1.6.1 / v1.6 原文、不改基线买卖规则、不追溯改判旧结论）：保留账户八项底线（闲置主仓 10%）管「账户值不值」，新增「持仓期质量四件套」（持仓期净年化复利 242、同期基准年化〔沪深300全收益必给，中证1000全收益按同交集口径〕、持仓期最大回撤、在场时间占比与 u）管「信号本身好不好」。**新信号/新规则晋级预注册须同时过 A 组（原八项底线）+ B 组（B1 持仓净年化 >10% 且跑赢基准、B2 独立周 ≥30 且在场交易日 ≥300、B3 持仓回撤知情披露）**。凡报持仓期净年化必须同表给在场天数/占比、持仓回撤与同期基准。
- 报告落盘 `reports/holding_period_metrics_v1/`（`holding_period_report.md/.json`，对拍 v16 基线误差 <1e-15）：基线 P=2 万 H60 持仓期净年化 **69.06%**、同期沪深300全收益 9.01%（中证1000全收益同交集超额 +80.18pp）、持仓期最大回撤 **-34.19%**、在场时间占比 **26.53%（1,094 天）**；账户年化在闲置按主仓 10% 时 13.02%，按 Shibor 现金利率时 **6.39%**。PEAD（`reports/pead_backtest_v1/`，原结论 Fail 不改判）同口径持仓期净年化仅 **4.47%**，标签 `Interest-Carried`（闲钱利息托底）。

---

## 0. 2026-12-28 v1.6.1 收口（P=2 万正式入规则链 + PE 探索收口）

- **默认单笔 P=2 万正式生效并写入最高规则 `SPEC-v1.6.1.md`**（SPEC-v1.6 原文不改）：H3-MR-L × H60、P=2 万/10 仓，年化 **13.02%**、回撤 **-8.01%**、平均 E_hurdle **13.34%**、赢过门槛 **67.53%**、一年 **4.53 笔**（成交 77、8 笔因 10 仓满跳过）、独立机会 35、底线 8/8；旧 P=1 万（11.87%/-3.91%）保留对照。报告与依据 `reports/p2_switch_v1/`、`SPEC-baseline-p2-v1-draft.md`。
- **A2「触及前高」旧预注册草稿暂不封存**（`SPEC-prereg-h3mrl-dynexit-v1-draft.md` 保留原样未生效）：下一轮卖出/机制研究统一在 P=2 万基线上做，预注册名额留给更强线索；封存必须由用户明确同意后另行对齐重写。
- **PE 探索性调研已完成并收口（`reports/pe_explore_v1/`，缓存 `data/pe_em/`）**：东财在市主板 3,193 只 PE(TTM) 全抓（6,426,276 行，起点 2018-01-02、退市股全空、负 PE 单列）。结论**不支持补 2010–2017 历史 PE、不开基本面预注册**：H3-MR-L 全部 HH 检验不显著且欠功效（19 触发周）；H2 超额口径反向显著（低 PE 更弱）但绝对净收益口径不显著（p=0.30/0.46）。PIT 新事实（落款日当天收盘生效、业绩快报提前切换、东财总股本错记段、`stock_yjkb_em` 日期列错配坑）详见报告 §1。
- **代码库已提交推送 GitHub**：`commit 351f024`（含修复 `.gitignore` 未锚定 `data/` 导致 `src/aql/data/` 源码长期未跟踪的隐患，改为 `/data/`）。当前测试基线 **135 passed**（注意 pyproject 已带 `-q`，跑 `pytest` 勿再加 `-q`）；本机 venv **无 scipy**。

---

## 0. 2026-12-28 v1.6 更新（修正目标函数 + 动态卖出方向）

- **目标函数修正（最重要）**：v1.5 把 10% 当成"20 万整账户闲置按 2.6% 计息的硬年化"，导致 R1"201 格 0 达标"的负结论**作废（尺子架错）**。正确口径：闲着的钱留在主仓按 10%/年复利；每笔时间门槛 = `10% × 持有天数 / 360`（60 天 ≈ 1.67%）。
- **按正确口径 H3-MR-L × H60 全 P 档达标**（`NAV_account`，CA=100%）：P=1万 11.95%/-3.8%、P=2万 13.08%/-7.9%、P=3万 14.05%/-6.9%、P=5万 14.75%/-11.5%；平均一笔净赚 14.0%–18.6%，赢过门槛 63.5%–74.0%。**选股信号本身有效。**
- **研究方向（Phase R2）**：不写死 60 天，改为持有期有上下限 `[H_min, H_max]` + 固定节奏检查 + 四类信息（压力位/阻力位、技术量价、大盘与行业指数、个股特点）综合裁决卖出；`H_min/H_max` 与节奏**不由 v1.6 预设**，由接手 Agent 在研究过程中通过配对回测逐步确定，写进新预注册；全程**无 LLM**。方法纪律借鉴 tradepilot 复盘（先声明目标函数、单因子逐个检验、影子记录、跨 regime 复核）。

---

## 0. 2026-12-28 v1.5 更新（卫星仓定位 + 三项基础设施 + R1 探索）

- **用户理念（已写进 `SPEC-v1.5.md` §2）**：大头在主仓资产配置（年化约 10%）；这 20 万是**卫星仓**——低频、少量交易、持有期可调、用输得起的钱博超额；**钱大部分时间闲着是常态，不是缺点**（`u` 只报告、不扣分）。
- **用户已拍板（2026-12-28，`SPEC-v1.5.md` §6.1/§8）**：**O-0 基准 = 主仓 10%/年**（及格 = 卫星仓年化 ≥10%，满意 ≥15%）；**O-1 回撤底线 = 15%**（满意 ≤10%）；**O-2 一年 ≤10 次信号**（满意 ≤6 次）；持有期可调（20–120 交易日）。
- **新主判据（`SPEC-v1.5.md` §6.1）**：卫星仓成绩单（主视图每笔交易 + 副视图卫星仓资金曲线）；每笔及格/满意线：胜率 ≥55%/60%、超额胜率 ≥55%/60%、盈亏比 ≥1.3/1.5、利润因子 ≥1.3/1.5、单笔均净赚 ≥5%/8%、独立机会 ≥30/50。旧 v1.4 的 70% 胜率线、5% 账户年化线不再作主判据；**不追溯改判**旧结论。
- **当前阶段 = 调研阶段（Phase R）**：不做 2027 实时前瞻、推送、定时任务、自动抓数。
- **三项基础设施（本次交付）**：

| 项 | 代码 | 产物 | 结果 |
|---|---|---|---|
| 卫星仓成绩单 | `src/aql/analysis/satellite_scorecard.py` | `reports/satellite_scorecard_v1/scorecard.{json,md}` | 按新底线（≥10%、≤15%）：冻结 140 格里 **0 格全过**；离主仓最近 = `H3-MR-L × P=5万 × H60`：8.79% / -13.2%（差 1.21pp）；NAV 重算与冻结 JSON 0 差异 |
| 黄金样本对拍 | `src/aql/analysis/golden_check.py` | `reports/golden_check_v1/golden_check.{json,md}` | 重跑冻结基线 ~1 分钟：全部区块 + 29,602 事件行 + 714 组合交易行 + 869 breadth 行 **0 差异**；4 SHA 锚点 + 22 清单哈希全 PASS |
| 数据一键体检 | `src/aql/data/health_check.py` | `reports/data_health_v1/health_report.{json,md}` | 只读 ~2 秒，50 项全 PASS（面板 SHA/行数/列/dtype、非主板、CA 254/254、退市整理期 114、精确成交额 250、封存清单） |

- **R1 探索性算法调研（2026-12-28，`reports/r1_research_plan_v1.md` + `reports/r1_explore_v1/explore_report.md`）**：计划 37 格 + 事后补充 6 格 = 43 格，**0 格同时过每笔及格线 + 卫星仓及格线（≥10% 且 ≤15%）**。
  - 右侧确认 S2（5 种定义）：独立机会掉到 3–32 个（多数 <30），年化 2.7–8.8%，不过。
  - 预注册参数网格：**`G1-topN5`（H3-MR-L 选 5 只）× P=5万 × H60** 是最接近的一格：年化 **9.58%**、差主仓 **-0.42pp**、回撤 **-14.5%**、胜率 66.9%、超额胜率 65.4%、盈亏比 2.50、PF 5.06、独立机会 33；**但 CA 覆盖只有 87.5%（缺 7 只股票分红缓存）**，`NAV_adj` 口径 9.35% / 回撤 -19.2% → 仍不过，且回撤在价格连续口径下破 15%。
  - 更严阈值（Oversold 15/20%、Reversal 50/60%）样本掉到 14–30 个独立机会；更松阈值（G6）年化 9.4% 但回撤 -23%；P=4万 8.50%/-10.3%；P 继续加大破 15% 回撤。
  - 结论：**现有信号族 + 简单改动到不了“10% 且 ≤15% 回撤”**；`topN=5` 是“最接近的线索”（差 0.42pp，且需补 CA 数据），但仍不达标。下一步见 §3。
- **测试**：109 passed（原 90 + 新增 19）。

---

## 0b. R1 方案 1–3 已跑完（2026-12-28，汇总 `reports/r1_three_options_v1.md`）

- **方案 1 补分红复核**：补 14 只到新缓存 `data/stocks/corporate_actions_g1_extra/`（原 `corporate_actions_all/` 未动），CA 覆盖 100%；`G1-topN5 × P=5万 × H60` 年化 9.58%、回撤 -14.5%（账户）/ 9.35% / -19.2%（复权价），差主仓 0.42pp。补分红只增 0.002pp，**分红不是瓶颈** → `reports/r1_g1_ca_recheck_v1/`
- **方案 2 非主板探索**（创业板/科创板 2,079 只）：无 PIT ST 标记、48 只缺流通股本、无分红缓存；8 格 0 过线，最好 7.0% / -24.0% / 23 簇 → `reports/r1_nonmain_v1/`
- **方案 3 放宽底线敏感性**（201 格）：当前硬线 0 过；只放宽回撤到 20% 仍 0 过；只把基准换成现金（超额 ≥5%）则 14 格全过；同时放宽 23 格全过。**瓶颈在年化（最高 9.7%）不在回撤** → `reports/r1_relaxation_v1/`
- 结论：三条路都走完后，小盘超跌反弹这一族在 A 股长仓低频下做不到“年化 10% + 回撤 ≤15%”。继续翻参数 = 事后挑嫌疑，按规矩不做。下一步只有：换完全不同信号族（先预注册），或由用户重新确认底线。

---

## 1. 五个模块的成绩单

| 模块 | 状态 | 核心结论（大白话） | 挂账报告 |
|---|---|---|---|
| **数据底座** | ✅ 完成 | 主板 3,423 只 + 非主板 2,079 只（都含退市股，不偷看未来）；分红送转账本 100% 覆盖；原主板面板 SHA `5241474a...` 未动 | `data/stocks/manifest.json`、`data/stocks_nonmain/` |
| **Module A** 个股超卖反弹 | ✅ **彻底封箱** | 11 个变体全是"暂不能确认"。单笔其实能赚约 11%、投进去的钱年化回报 45%，但**20 万里只有约 12% 在干活**；把每笔钱放大又撞上"最多同时持几只"的限制、回撤变狠。8 种退出法、4 档单笔都救不活；精确成交额复验 0 差异；`P=3万 × H3-MR-L` 已正式归档为未获独立验证的线索（见 `module_a_mrml_decision_v1.md`） | `module_a_full_datacare_v1.json`、`module_a_econ_pgrid_v1/`、`module_a_exits_v1/`、`module_a_ca_v1/`、`module_a_amount_fidelity_v1/` |
| **Module B** 宽基择时 | ✅ 描述性 | 沪深300/中证500/中证1000 超卖信号样本太少，全部"功效不足，只作描述"；定位为"大盘天气表"和对比尺子 | `module_b_descriptive.md`、`module_b_regime.csv` |
| **Module C** 行业 | ✅ 阶段性收口 | 中证行业缺历史成分股 → 3 条假设"不可测"；经重叠窗口校正后，价格超卖不稳健、波动交互是伪影；唯一三段都显著的"残差超卖"拆开看是**小盘股风格**，不是独立本事。申万全成分也不支持"行业内部共振" | `module_c_csi_hh_review_v1/`、`module_c_sw_full_v1/`、`module_c_pit_feasibility.md` |
| **Module D** 红利 | ✅ 参考 | 中证红利/红利低波只出现 2–5 次机会，样本太少，只报描述统计 | `module_d_dividend.md` |
| **ETF 执行层** | ⏸ 待命 | 已做标的可执行性审计；按规矩，除非指数层出现真信号，不启动 | `etf_execution_audit.md` |

> 术语一句话：**功效不足**=机会出现太少，没法判断有效还是无效，不是"证明无效"；**重叠窗口校正**=相邻 60 天的收益彼此重叠，得用专门算法才不会把巧合当成显著。

---

## 2. 已封存上锁（绝对禁区）

| 封存件 | 状态 | 解锁条件 |
|---|---|---|
| `SPEC-prereg-osratio-rel-v1.md` + `reports/osratio_prereg/frozen_manifest.json`（SHA `1f9f5367...`） | 军令状已立，硬时间锁 | **2030-04-01 之后**由用户手动一次性运行 `osratio_prereg_eval.py`；主窗口 2027-01-01~2029-12-31；若"方向一致但证据不够"可延期一次至 2031-12-31（2032-04-01 跑）。详见 `SEAL_README.md` |
| `src/aql/analysis/forward_2027.py` + `reports/forward_2027/` | PENDING_DATA 冻结 | 非用户明确要求不碰 |
| `SPEC-v1.4.md`、冻结基线报告 | 冻结 | 改参数/改规则 = 新策略，必须重新预注册，绝不调参救 |

---

## 3. 接下来怎么走

**当前阶段：调研阶段（Phase R，SPEC-v1.5 §7）**
- ✅ R0-1 卫星仓成绩单 → `reports/satellite_scorecard_v1/`
- ✅ R0-2 黄金样本对拍 → `reports/golden_check_v1/`
- ✅ R0-3 数据一键体检 → `reports/data_health_v1/`
- ✅ R1-E 探索性算法调研第一轮（43 格，0 格达标）+ 方案 1–3 补数/非主板/放宽底线（见 §0b）→ `reports/r1_explore_v1/`、`reports/r1_three_options_v1.md`
- ⏭ 下一步（待用户选方向）：① 换完全不同的信号族（先写预注册再跑）；② 重新确认底线（基准改现金 / 回撤按复权价口径 20%）；③ 停在负结论，不动冻结件。
- ✅ O-0/O-1/O-2 已拍板：基准主仓 10%、回撤底线 15%、一年 ≤10 次信号（见 SPEC-v1.5 §8）。

**上一轮（已收口）**
- ✅ S1：`P=3万 × H3-MR-L` 正式归档，不开新预注册 → `reports/module_a_mrml_decision_v1.md`
- ✅ S3：本页项目总账
- ⏸ S2（"等跌稳再买"新规则设计稿）：用户明确暂不开

**长期**
- 2027–2029：只让 OS_rel 预注册安静跑时间，**不偷看、不调参、不建定时任务、不自动抓数**
- 2030-04-01 后：手动一次性拆封评估，按结果结案或按军令状延期一次

**明确不做**：2027 实时前瞻、定时推送、自动抓数、云端部署、杠杆/做空、当前成分回填历史、重启已证伪的行业内部共振。

---

## 4. 核心复现命令（在项目根目录）

```bash
.venv/Scripts/python.exe -m pytest            # 103 个测试

# SPEC-v1.5 三项基础设施
.venv/Scripts/python.exe -m aql.analysis.satellite_scorecard   # 卫星仓成绩单
.venv/Scripts/python.exe -m aql.analysis.golden_check          # 黄金样本对拍（约 1 分钟，0 差异）
.venv/Scripts/python.exe -m aql.data.health_check              # 数据一键体检（只读，约 2 秒）

# Module A 冻结主线 + 数据保真 + 经济性网格
.venv/Scripts/python.exe -m aql.analysis.module_a_eval --panel data/stocks/panel.parquet --out reports/module_a_full_datacare_v1.json --out-dir reports/module_a_datacare_v1 --delist-period data/stocks/special_treatment/special_treatment_intervals.parquet
.venv/Scripts/python.exe -m aql.analysis.module_a_econ_pgrid --run --out-dir reports/module_a_econ_pgrid_v1 --ca-dir data/stocks/corporate_actions_all
.venv/Scripts/python.exe -m aql.analysis.module_a_amount_fidelity compare

# Module C 正式 HH 复核 / 申万全成分
.venv/Scripts/python.exe -m aql.analysis.module_c_csi_hh_review
.venv/Scripts/python.exe -m aql.analysis.module_c_sw_full

```

> 封存的 OS_rel 评估脚本**不在本页列复现命令**：2030 年前严禁运行正式模式，到期命令与输入清单以 `reports/osratio_prereg/SEAL_README.md` 为准。

## 5. 交接安全核验

- 跟踪文件仅 `src/aql/analysis/module_a_eval.py` 有上个会话既存未提交改动；**2026-12-28 v1.5 这一轮未改动任何跟踪文件**，只新增：`SPEC-v1.5.md`、`src/aql/analysis/satellite_scorecard.py`、`src/aql/analysis/golden_check.py`、`src/aql/data/health_check.py`、3 个测试文件、3 个报告目录；并按用户要求更新了本总账与 `HANDOFF_PROMPT.md` 的指针。
- 冻结件未动：`SPEC-v1.4.md`、`data/stocks/panel.parquet`（SHA 核验一致）、`reports/osratio_prereg/`（SHA 核验一致）、`reports/module_a_full_datacare_v1.json`（SHA 核验一致）。
- 未 git commit / push，未 force push；工作区所有未提交文件保持原样。
