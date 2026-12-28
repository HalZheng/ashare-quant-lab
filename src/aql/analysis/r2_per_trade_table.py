"""R2 逐笔买入明细表：把 H3-MR-L × H60 的 85 笔买入逐笔摊开（给非技术读者看的原始数据）。

只读冻结/既有产物（不改任何文件）：
  * reports/module_a_datacare_v1/module_a_events.parquet       （信号、价格、MAE）
  * reports/v16_baseline_recalc_v1/v16_trades_hurdle.parquet   （NAV_account 口径 net_return / hurdle / E_hurdle）
  * data/stocks/stock_basic.csv                                 （股票名称）
  * data/stocks/panel.parquet                                   （「触及前高」触发日）

产出（新增）：
  reports/r2_per_trade_table_v1/per_trade_85.md
  reports/r2_per_trade_table_v1/per_trade_85.csv  （UTF-8 BOM，可直接用 Excel 打开）
  reports/r2_per_trade_table_v1/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..fees import FeeModel
from . import r2_sell_lab as LAB

CODE_VERSION = "aql.r2_per_trade_table.v1.0.0"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(
    out_dir: str | Path = "reports/r2_per_trade_table_v1",
    events_path: str | Path = "reports/module_a_datacare_v1/module_a_events.parquet",
    hurdle_path: str | Path = "reports/v16_baseline_recalc_v1/v16_trades_hurdle.parquet",
    panel_path: str | Path = "data/stocks/panel.parquet",
    basic_path: str | Path = "data/stocks/stock_basic.csv",
) -> dict[str, Any]:
    t0 = pd.Timestamp.now()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ev = pd.read_parquet(events_path)
    main = ev[(ev["variant"] == "H3-MR-L") & (ev["h"] == 60)].reset_index(drop=True)
    tr = pd.read_parquet(hurdle_path)
    tr = tr[(tr["P"] == 10_000.0) & (tr["h"] == 60)].reset_index(drop=True)
    tr["signal_date"] = pd.to_datetime(tr["signal_date"]).dt.strftime("%Y-%m-%d")
    main["signal_date"] = pd.to_datetime(main["signal_date"]).dt.strftime("%Y-%m-%d")
    main["code"] = main["code"].astype(str)
    tr["code"] = tr["code"].astype(str)

    # 名称
    basic = pd.read_csv(basic_path, dtype={"code": str})
    name_map = dict(zip(basic["code"].str.zfill(6), basic["code_name"].astype(str)))

    # 用实验室同一套引擎算「触及前高」在 10~60 天窗口内是否触发、触发日与当日浮盈
    codes = sorted(main["code"].unique())
    panel = LAB.load_panel_for_lab(panel_path, codes=codes)
    cal, d2i = LAB.build_calendar(pd.read_parquet(panel_path, columns=["date"])["date"])
    csi = LAB.compute_csi_series(cal)
    wl = LAB.week_last_flags(cal)
    ca = LAB.build_code_arrays(panel, cal, d2i, csi["csi_close"])
    mats, meta = LAB.build_event_mats(main, ca, cal, wl, csi)
    trigs = LAB.build_triggers(mats)
    fee = FeeModel()
    sim60 = LAB.simulate(mats, meta, None, 10, 60, "daily", False, cal, fee, {})
    sim_a2 = LAB.simulate(mats, meta, trigs["A2_touch_prev_high"], 10, 60, "daily", False, cal, fee, {})
    # 浮盈（触发日收盘相对买入开盘，复权口径）
    entry_cal = meta["entry_cal"]
    a2_fired = sim_a2["fired"]
    a2_h = np.where(a2_fired, sim_a2["trigger_h"], 0)
    trig_k = np.clip(a2_h - 1, 0, LAB.PATH_LEN - 1)
    adj_close_at_trig = mats["adj_close"][np.arange(len(main)), trig_k]
    entry_adj = mats["entry_open_adj"][np.arange(len(main)), 0]
    a2_gain_at_trig = np.where(a2_fired, adj_close_at_trig / entry_adj - 1.0, np.nan)
    trig_cal = np.clip(entry_cal + trig_k, 0, len(cal) - 1)
    a2_trig_date = np.where(a2_fired, pd.Series(cal[trig_cal]).dt.strftime("%Y-%m-%d").to_numpy(), "")
    # 与 60 天基线逐笔差（净赚口径）
    a2_delta_pp = (sim_a2["net"] - sim60["net"]) * 100.0
    assert np.allclose(sim60["net"], main["net"].to_numpy(float), atol=1e-12), "固定 60 天重跑与冻结事件表不一致"

    # NAV_account 账本口径（含分红）与主表一致
    tr_map = tr.set_index(["code", "signal_date"])
    idx = pd.MultiIndex.from_arrays([main["code"], main["signal_date"]])
    aligned = tr_map.reindex(idx)
    assert aligned["net_return"].notna().all(), "逐笔交易未与 v1.6 重算表完全对齐"
    df = pd.DataFrame({
        "序号": np.arange(1, len(main) + 1),
        "信号日": main["signal_date"],
        "信号周": main["week_id"].astype(str),
        "代码": main["code"],
        "名称": main["code"].map(name_map).fillna(""),
        "买入日": main["entry_date"].astype(str).str.slice(0, 10),
        "买入价(元)": main["entry_open_raw"].astype(float),
        "卖出日": main["exit_date"].astype(str).str.slice(0, 10),
        "卖出价(元)": main["exit_close_raw"].astype(float),
        "持有交易日": main["holding_days"].astype(int),
        "买入金额(元)": main["notional"].astype(float),
        "净赚%": aligned["net_return"].to_numpy(float) * 100.0,
        "其中分红(元)": aligned["dividends_net"].to_numpy(float),
        "门槛%": aligned["hurdle"].to_numpy(float) * 100.0,
        "超出门槛(百分点)": aligned["E_hurdle"].to_numpy(float) * 100.0,
        "赢过门槛": np.where(aligned["E_hurdle"].to_numpy(float) > 0, "是", "否"),
        "期间最大浮亏%": main["mae"].astype(float) * 100.0,
        "触及前高(10~60天窗口)": np.where(a2_fired, "是", "否"),
        "触及日": a2_trig_date,
        "触及日浮盈%": np.where(a2_fired, a2_gain_at_trig * 100.0, np.nan),
        "若按触及前高次日卖_净赚%": np.where(a2_fired, sim_a2["net"] * 100.0, np.nan),
        "较持有60天差(百分点)": np.where(a2_fired, a2_delta_pp, np.nan),
        "退出原因": main["exit_reason"].astype(str),
    })

    # 校验门槛列与 v1.6 报告口径一致
    hurdle_chk = (df["门槛%"] - np.round(0.10 * df["持有交易日"] / 360.0 * 100.0, 6)).abs().max()
    assert hurdle_chk < 1e-6, f"门槛列异常: {hurdle_chk}"

    n_win = int((df["超出门槛(百分点)"] > 0).sum())
    summary = {
        "n_trades": int(len(df)),
        "n_weeks": int(df["信号周"].nunique()),
        "n_win_hurdle": n_win,
        "win_hurdle_pct": round(n_win / len(df) * 100.0, 1),
        "mean_net_pct": round(float(df["净赚%"].mean()), 2),
        "median_net_pct": round(float(df["净赚%"].median()), 2),
        "mean_E_hurdle_pp": round(float(df["超出门槛(百分点)"].mean()), 2),
        "mean_hurdle_pct": round(float(df["门槛%"].mean()), 2),
        "min_net_pct": round(float(df["净赚%"].min()), 2),
        "max_net_pct": round(float(df["净赚%"].max()), 2),
        "n_a2_fired": int(df["触及前高(10~60天窗口)"].eq("是").sum()),
    }

    # CSV（utf-8-sig，Excel 直接打开）
    df.to_csv(out / "per_trade_85.csv", index=False, encoding="utf-8-sig")

    # ---- Markdown ----
    lines: list[str] = [
        "# H3-MR-L × H60 逐笔买入明细表（85 笔，单笔 1 万元）",
        "",
        f"- 生成时间：{t0.isoformat(timespec='seconds')}；复现：`.venv/Scripts/python.exe -m aql.analysis.r2_per_trade_table`",
        "- 口径：买入价 = 信号日次日开盘价；卖出价 = 第 60 个持有日收盘价；净赚% 用含分红的账户口径（NAV_account）；门槛% = 10% × 持有天数 / 360（拿 60 天就是 1.67%）；**超出门槛 = 净赚 − 门槛，正数才算跑赢主仓（10%/年）**。",
        "",
        "## 一句话总结",
        "",
        f"- 85 笔里 **{n_win} 笔（{summary['win_hurdle_pct']}%）赚过了门槛**（门槛约 1.67%）；平均一笔净赚 {summary['mean_net_pct']}%、平均超出门槛 {summary['mean_E_hurdle_pp']} 个百分点；最差 {summary['min_net_pct']}%、最好 +{summary['max_net_pct']}%。",
        f"- 「触及前高」这条候选规则在 10~60 天窗口里一共触发 {summary['n_a2_fired']} 笔（表最后 5 列给出对照：如果当时就卖 vs 硬拿到 60 天）。",
        "- 30 个独立周的信号：同一周可能有多只票（每周最多 3 只），这些票不算独立机会。",
        "",
        "## 1. 每笔明细（全部 85 笔）",
        "",
        "| 序号 | 信号日 | 代码 | 名称 | 买入日 | 买入价 | 卖出日 | 卖出价 | 天数 | 净赚% | 门槛% | 超门槛pp | 赢? | 最大浮亏% |",
        "|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in df.to_dict(orient="records"):
        lines.append(
            f"| {r['序号']} | {r['信号日']} | {r['代码']} | {r['名称']} | {r['买入日']} | {r['买入价(元)']:.2f} | {r['卖出日']} | {r['卖出价(元)']:.2f} | "
            f"{r['持有交易日']} | {r['净赚%']:.2f} | {r['门槛%']:.2f} | {r['超出门槛(百分点)']:+.2f} | {r['赢过门槛']} | {r['期间最大浮亏%']:.1f} |"
        )
    lines += [
        "",
        "> 表头解释：**买入价/卖出价** 是真实成交价（未复权）；**净赚%** 已扣佣金/印花税/过户费/滑点并含税后分红；**门槛%** = 这笔钱拿出去 X 天、留在主仓本来能赚的（10%×X/360）；**超门槛pp** > 0 即及格；**最大浮亏%** 是持有期间最深亏到多少（相对买入价）。",
        "",
        "> 说明：第 2 节「若按触及前高次日卖」对照列与实验室同口径（价格口径、不含分红），只用于看方向；第 1 节「净赚%」是含分红账户口径。",
        "",
        "## 2. 其中「触及前高」触发的笔（候选规则 A2 的逐笔对照）",
        "",
        "| 序号 | 信号日 | 代码 | 名称 | 持有60天净赚% | 触及日 | 触及日浮盈% | 若次日卖净赚% | 较持有60天差(pp) |",
        "|---:|---|---|---|---:|---|---:|---:|---:|",
    ]
    a2rows = df[df["触及前高(10~60天窗口)"] == "是"]
    for r in a2rows.to_dict(orient="records"):
        lines.append(
            f"| {r['序号']} | {r['信号日']} | {r['代码']} | {r['名称']} | {r['净赚%']:.2f} | {r['触及日']} | {r['触及日浮盈%']:.1f} | {r['若按触及前高次日卖_净赚%']:.2f} | {r['较持有60天差(百分点)']:+.2f} |"
        )
    lines += [
        "",
        f"> 这 {len(a2rows)} 笔里，按触及前高次日卖相对「硬拿 60 天」的平均差 = {a2rows['较持有60天差(百分点)'].mean():+.2f}pp（有赚有亏，整体只是小幅改善，统计上尚不能确认，故只列为候选）。",
        "",
        "## 3. 原始文件",
        "",
        "- `per_trade_85.csv`（UTF-8 BOM，Excel 可直接打开，含全部列：信号周、买入金额、其中分红、退出原因、触及前高相关列）。",
        "- 关键输入：`reports/module_a_datacare_v1/module_a_events.parquet`、`reports/v16_baseline_recalc_v1/v16_trades_hurdle.parquet`、`data/stocks/stock_basic.csv`。",
        "",
    ]
    (out / "per_trade_85.md").write_text("\n".join(lines), encoding="utf-8")
    result = {
        "meta": {
            "generated_at": t0.isoformat(timespec="seconds"),
            "code_version": CODE_VERSION,
            "reproduce": ".venv/Scripts/python.exe -m aql.analysis.r2_per_trade_table",
            "inputs": {
                "events": {"path": str(events_path), "sha256": _sha256(Path(events_path))},
                "hurdle": {"path": str(hurdle_path), "sha256": _sha256(Path(hurdle_path))},
                "basic": {"path": str(basic_path), "sha256": _sha256(Path(basic_path))},
                "panel": {"path": str(panel_path), "sha256": _sha256(Path(panel_path))},
            },
        },
        "summary": summary,
        "trades": df.to_dict(orient="records"),
    }
    (out / "per_trade_85.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    manifest = {
        "generated_at": t0.isoformat(timespec="seconds"),
        "code_version": CODE_VERSION,
        "files": {f.name: _sha256(f) for f in [out / "per_trade_85.md", out / "per_trade_85.csv", out / "per_trade_85.json"]},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="R2 逐笔买入明细表（85 笔）")
    ap.add_argument("--out-dir", default="reports/r2_per_trade_table_v1")
    args = ap.parse_args(argv)
    res = build(out_dir=args.out_dir)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {Path(args.out_dir) / 'per_trade_85.md'} and .csv")


if __name__ == "__main__":
    main()
