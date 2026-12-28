# OSR-REL 预注册封存说明（供 2030-04-01 后到期一次性离线执行）

- 冻结编号：`SPEC-prereg-osratio-rel-v1`（冻结日期 2026-12-27）
- 正式预注册文档：`SPEC-prereg-osratio-rel-v1.md`（仓库根目录）
- 机器参数：`reports/osratio_prereg/prereg_config_v1.json`
- 冻结清单：`reports/osratio_prereg/frozen_manifest.json`（SHA-256 = `1f9f5367dd179f887dba176bd07c483fc7fd31e092b07db7dbfd2f422ca92112`）
- **纪律**：在 2030-04-01 之前，脚本会自动拒绝正式模式运行（时间锁）。期间不做定时任务、不自动抓数、不查看前瞻结果。唯一允许的延期是主窗口判为 `Directionally Consistent` 时延期一次至 `2031-12-31`（锁至 `2032-04-01`）。

## 到期时需要离线准备的 5 个输入文件

1. **个股日线 parquet**（可传 1 个或多个文件，逗号分隔）：
   - 方案 A：把历史基准 `data/stocks/panel.parquet`、`data/stocks_nonmain/panel.parquet` 与 2027–2030 年补抓的新浪 HTTP 日线（用 `src/aql/data/stock.py:fetch_sina_http`，`start="20100101"` 全量或从 2026-12-25 起增量，列结构保持一致，含 `code, date, open, close, adj_open, adj_close, float_shares`）合并后传入；脚本会自动按 `(code, date)` 去重并报告重叠价格差异审计。
   - 要求最大日期覆盖到 **≥ 2030-03-25**（延期复评则 ≥ 2032-03-25）。
2. **`--updates-clf`**：到期时用 `ak.stock_industry_clf_hist_sw()` 拉取的分类表保存为 parquet（字段 `symbol, start_date, industry_code`）。脚本**只取 `start_date >= 2027-01-01` 的记录**，2027 年前的归属强制使用冻结包里的快照（绝不改历史）；2027 年后的新分类码用冻结 `code2l1` 字典映射，字典外的新码 fail-closed 剔除并计数报告。
3. **`--benchmark-852`**：更新到 ≥ 2030-03-25 的中证1000全收益 `H00852` parquet（`date, close` 列）。
4. **`--benchmark-300`**：更新到 ≥ 2030-03-25 的沪深300全收益 `H00300` parquet（`date, close` 列）。
5. **`--cash-rate`**：PIT Shibor 1W 利率 parquet（与本地 `data/cash_rate_shibor_1w.parquet` 同结构：`date, rate_1w` 小数年化利率）。

## 到期后执行命令（Windows，仓库根目录）

```bash
.venv/Scripts/python.exe -m aql.analysis.osratio_prereg_eval \
  --bars data/stocks/panel.parquet,data/stocks_nonmain/panel.parquet,path/to/bars_2027_2030.parquet \
  --updates-clf path/to/clf_updates.parquet \
  --benchmark-852 data/index/H00852.parquet \
  --benchmark-300 data/index/H00300.parquet \
  --cash-rate data/cash_rate_shibor_1w.parquet \
  --out-dir reports/osratio_prereg_eval_v1
```

若到期前源码文件被后续开发改动，正式模式会报 `CODE TAMPER / MISMATCH`（这是设计好的防篡改保护）：把 `frozen_bundle_v1/` 中保存的 `osratio_prereg_eval.py` 与 `panel_hac.py` 恢复到对应 `src/aql/analysis/` 路径（或恢复 `prereg_config_v1.json`），即可通过哈希校验并严格按冻结代码执行。

## 输出文件（在 `--out-dir` 下）

- `osratio_prereg_eval_report.md` / `.json`：最终裁决（`Supported (Historical OOS 2027–2029 only)` / `Not Worth Executing` / `Prior Refuted` 类 / `Directionally Consistent` 等）、4 个预注册检验（HH 重叠修正 + BH-FDR m=4）、G10 组合层（C=20万、P=1万、最多3仓）与跳过原因分布。
- `prereg_panel.csv`、`prereg_g10_trades.csv`：全部面板与成交明细，可独立复核。
