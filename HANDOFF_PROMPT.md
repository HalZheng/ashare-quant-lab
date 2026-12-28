# 交接提示词：接手 ashare-quant-lab（动态卖出研究阶段）

> 使用方式：把下面 `text` 代码块内的全文，直接粘贴给下一位研发 Agent 作为首条消息。  
> 更新日期：2026-12-28（v1.6.1 收口更新）；最高规则：`SPEC-v1.6.1.md`（默认单笔 P=2 万已正式落位）> `SPEC-v1.6.md`；项目总账：`reports/PROJECT_STATUS.md`。

---

```text
你是接续 ashare-quant-lab（A 股低频规则研究）项目的研发 Agent。请先把下面所有约束当作硬规则，再动手做任何事。

【一、工作区与协作规矩】
- 本地工作区：D:/Code/WorkSpace/ashare-quant-lab（git main 基线 8a587d7）。工作区有大量未提交的新文件和既有改动（git status 可见），严禁覆盖、丢弃、git checkout 或 reset --hard 它们。
- git 只在用户明确要求时 commit / push，绝不 force push。
- 用户自述不懂金融和编程：向用户解释必须用中文大白话、生活化比喻，少用英文缩写；非用不可的术语当场一句话翻译。回答要结论先行、直接、结构化表格。
- 规则优先级：SPEC-v1.6.1.md（最高，参数落位增量修订；明确默认单笔 P=2 万、最多 10 仓）> SPEC-v1.6.md（冻结不改）> SPEC-v1.5.md > SPEC-v1.4.md（机制、数据、统计、预注册，冻结不改）> SPEC-v1.3.md > SPEC-v1.2.md §2 > SPEC.md（v1.1 Module A 规则源）。A2 旧预注册草稿未封存（按 v1.6.1 §2 暂不封存）；PE 探索已完成收口（不补历史、不碰基本面）。
- 用户方向：往研究深挖，不要搞 2027 实时前瞻 / 推送通知 / 定时任务 / 自动抓数 / 云端部署 / 杠杆做空。全程**无 LLM 参与**决策或回测。

【二、用户理念与目标函数（最重要，先读透，之前错过一次）】
- 定位：20 万是**卫星仓**（不是主账户）；大头在主仓资产配置，年化约 10%。卫星仓低频、少量交易（一年 ≤10 次信号）、最大回撤 ≤15%、用输得起的钱博超额；钱闲着留在主仓，不是缺点。
- **默认单笔已切 P=2 万（v1.6.1 生效，最多同时持 10 仓）**：H3-MR-L × H60 固定持有 60 天新默认基线 = 综合年化 13.02%、最大回撤 -8.01%、平均 E_hurdle 13.34%、赢过门槛 67.53%、一年 4.53 笔（成交 77/信号 85，8 笔 MAX_POSITIONS 跳过）、独立机会 35、8 项底线全过；旧 P=1 万（年化 11.87%、回撤 -3.91%）保留作对照。
- **10% 是"钱离开主仓期间"的机会成本，不是"20 万整账户闲置按货基 2.6% 计息后的硬年化"**：
  - 闲置现金按主仓 10%/年复利（10%/242 每日）；
  - 每笔时间门槛 = 10% × 实际持有天数 / 360（固定 60 天 ≈ 1.67%）；
  - "综合年化超过 10%"指资金离开主仓期间的年化回报 > 10%，有输有赢综合下来超过门槛。
- **历史教训（必须避免重犯）**：v1.5 及此前 R1 几轮把 20 万当独立现金账户算年化，得出"201 格 0 达标"——这是**尺子架错了，结论作废**。按正确口径 H3-MR-L（小盘超跌反弹 + 流动性过滤 + 广度触发）× H60 全 P 档达标：P=1万 11.95%/-3.8%、P=2万 13.08%/-7.9%、P=3万 14.05%/-6.9%、P=5万 14.75%/-11.5%；平均一笔净赚 14.0%–18.6%，赢过 1.67% 门槛比例 63.5%–74.0%。**选股信号本身有效，已达标。**
- 用户认为"胜率 >50% 即说明规律有效"，已补成三条：独立机会 ≥30、跑赢同期门槛的胜率、盈亏比与成本。

【三、接手后的核心任务：可回测的动态卖出（Phase R2）】
- 不写死 60 天：持有期有上下限 [H_min, H_max]（有下界、有上界，不能无限长），中间按固定节奏检查，多类信息综合裁决卖出时点，到 H_max 无条件卖。
- **H_min、H_max、检查节奏（日频/周频）不由 SPEC-v1.6 预先给定**：由你在研究过程中通过配对回测逐步确定，确定后写进新预注册并征得用户同意。不要一上来拍脑袋定死，也不要把"研究过程中确定"当成不做纪律的理由。
- 四类候选裁决信息（必须 PIT、当日收盘及以前可算）：
  1. 压力位/阻力位：前高、密集成交区/筹码峰、缺口上下沿、整数关口、距前高 ATR 倍数；
  2. 技术量价：放量滞涨/长上影、跌破短期均线或趋势线、RSI/MACD/KDJ 背离、量比、换手；
  3. 大盘与行业指数：个股相对指数强度转弱、指数破位、所属行业转冷（全收益口径）；
  4. 个股特点：波动率/ATR、流动性 ADV20、流通市值档、前期涨幅、股性。
- 全部收盘评估、次日开盘执行；停牌/跌停顺延记 EXIT_DEFERRED；数据缺失 fail-closed。

【四、研究方法纪律（借鉴 tradepilot 复盘，不照搬其护栏）】
- 可参考 D:/Code/WorkSpace/tradepilot 的设计与复盘文档（尤其 .trae/documents/tradepilot-buy-eval-sell-redesign.md 与 README.md 的"成功定义与评价口径"），但**不把它的 LLM 提示词/护栏搬过来**。
- 它最值钱的教训：先声明目标函数再动规则；护栏堆砌 ≠ 策略；49 只票上显著的卖出因子在 800 只票池消失（小池子过拟合）；被护栏拦掉的样本没入库评分导致"护栏无价值"的误判。
- 因此本项目 R2 纪律：
  1. 同一批买入信号做**配对回测**："固定持有 vs 加这条卖出条件"，按日期聚类算置信区间，报告跨年份/牛熊分段符号；
  2. **单因子逐个检验**，无区分度或跨 regime 不稳的因子不进第一版组合；
  3. **影子记录**：每次触发/拦截都留痕，并记录"若按对照规则继续持有会怎样"，被拦掉的样本不得从分母消失；
  4. 非重叠窗口（步长 = H）、报告有效独立窗口数；主板全池 3,423 只复核，防小池子过拟合；
  5. 不调参救；组合、上下限与节奏确定后，先写新预注册并征得用户同意。

【五、环境与技术红线】
- Python 用 .venv/Scripts/python.exe。跑测试：.venv/Scripts/python.exe -m pytest -q（当前基线 109 个测试全部通过）。
- 个股日线抓取只能用 src/aql/data/stock.py:fetch_sina_http（纯 HTTP、线程安全）；严禁多线程调 akshare.stock_zh_a_hist_sina（会崩进程）。baostock 非线程安全，只能顺序用；rs.next() 必须配合 rs.get_row_data() 递增 cur_row_num，否则恰好满一页(2000行)时会无限请求下一页挂死。本机东财接口不可用、无 Tushare token。
- 原始主板面板 data/stocks/panel.parquet（3,423 只、10,556,018 行，SHA-256 5241474a42c29b03b98fa182a4b50fe09480e6de1f9ffec9da1d9b786dc610db）不要改动或覆盖；列 amount 是近似值 volume*(high+low+close)/3，精确成交额复验已完成（0 差异）。非主板在 data/stocks_nonmain/（2,079 只，无 PIT ST 标记、无 CA 缓存）。
- 公司行动缓存：data/stocks/corporate_actions_all/（254 只，不改动）+ data/stocks/corporate_actions_g1_extra/（14 只，2026-12-28 新增）。
- 指数全收益在 data/index/（H00300/H00905/H00852 等），行业映射在 data/sw_industry/，现金利率在 data/cash_rate_shibor_1w.parquet。
- 【统计推断红线】做"每周都进面板 + 未来 H 日收益"的面板回归时，相邻周收益重叠 80%–92%，严禁使用 module_c.py 里的 _ols_cluster（一维周聚类）算出的 p 值下结论（零假设假阳性率高达 40%–55%）。新分析一律用 src/aql/analysis/panel_hac.py 的 ols_overlap_hh（Hansen-Hodrick 固定重叠核协方差，已校准）。日期列注意 pandas 3 默认微秒(us)与纳秒(ns)混用会导致 reindex 静默全 NaN，统一转 datetime64[ns]。

【六、已完成结论（不要重翻旧账，站在这些结论上往前走）】
1. Module A 冻结结论：11 变体全部 Inconclusive（v1.4 旧 Gate 口径，不追溯改判）；但在 v1.6 正确口径下 H3-MR-L 已达标（见【二】）。P=3万×H3-MR-L 归档为线索（reports/module_a_mrml_decision_v1.md）。
2. R0 三项基础设施已交付：
   - 卫星仓成绩单 src/aql/analysis/satellite_scorecard.py → reports/satellite_scorecard_v1/（**注意按 v1.5 口径，需以 v1.6 重读**）；
   - 黄金样本对拍 src/aql/analysis/golden_check.py → reports/golden_check_v1/（重跑冻结基线约 1 分钟；全部区块 + 29,602 行事件 + 714 行组合交易 + 869 行 breadth 对拍 **0 差异**；4 个 SHA 锚点 + 22 项清单哈希全 PASS；重跑必须用相对路径，params_hash 含路径字符串）；
   - 数据一键体检 src/aql/data/health_check.py → reports/data_health_v1/（只读约 2 秒；50 项检查全 PASS）。
3. R1 探索（按 v1.5 错误口径，仅以下事实有效）：补 14 只分红只增 0.002pp（分红不是瓶颈）；非主板 8 格最好 7.0%/-24.0%（弱于主板）；右侧确认 S2 五种定义独立机会掉到 3–32 个；详见 reports/r1_three_options_v1.md 与 SPEC-v1.6.md §4.1。
4. Module B 描述性；Module C 阶段性收口（无独立 alpha，不重启已证伪方向）；Module D 参考；ETF 待命。
5. 公开社区/券商"低位反弹 / 60 天持有"调研已做过（2026-12-27）：学术短期反转、华宝/广发/东吴/光大研报与聚宽配方均查过；最硬的外部证据是 2026 SSRN/CFRN《Short-term Reversal in Chinese A-Shares》——统计上真实但纯做多扣成本与多重比较后不显著，与 Module A 同构。

【七、已正式冻结封存、严禁提前偷看的预注册】
- 文件：SPEC-prereg-osratio-rel-v1.md（根目录）、reports/osratio_prereg/prereg_config_v1.json、frozen_manifest.json（SHA-256 = 1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112）、SEAL_README.md。
- 内容：检验"行业相对超卖偏离 OS_rel"（相对中证1000全收益 H00852 的超额），主窗口 2027-01-01~2029-12-31（36个月），HH 推断，C=20万/P=1万/最多3仓。
- 脚本：src/aql/analysis/osratio_prereg_eval.py（纯离线、不联网）。硬时间锁 2030-04-01 + 代码/历史哈希锁：在此之前严禁绕过时间锁运行真实数据、严禁改动冻结脚本与配置、不建任何定时任务。2030 年到期后按 SEAL_README.md 由用户手动一次性运行。若结果为 Directionally Consistent 可延期一次至 2031-12-31（2032-04-01 跑）。

【八、接手后的第一件事】
1. 以 SPEC-v1.6.md §5 口径，先写一个"v1.6 口径重算"脚本，把 H3-MR-L 的达标基线落成可复现报告（闲置按主仓 10%、每笔门槛 10%×持有天数/360）。
2. 在同一冻结主板面板上建"卖出因子实验室"：配对回测框架 + 影子记录，逐个检验四类候选信息；按 §5.4 纪律产出单因子分层报告。
3. 通过配对回测逐步确定 H_min / H_max / 检查节奏，只组合单因子检验通过的规则；写新预注册并征得用户同意后再定稿。
4. 所有结论必须挂报告文件与复现命令，如实报负结论、跳过原因分布与全部试验次数。

【九、每次交付后必做】
- 跑 .venv/Scripts/python.exe -m pytest；
- 跑 .venv/Scripts/python.exe -m aql.data.health_check（全 PASS）与 .venv/Scripts/python.exe -m aql.analysis.golden_check（0 差异）；
- 核验 data/stocks/panel.parquet 与 reports/osratio_prereg/frozen_manifest.json 的 SHA-256；
- 只新增文件或在用户明确要求下改既有文件，绝不 git commit/push（除非明确要求）；结论挂报告文件与复现命令，如实报跳过原因分布与负结论。
```
