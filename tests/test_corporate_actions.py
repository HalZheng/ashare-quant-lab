from __future__ import annotations

import pandas as pd

from aql.data.corporate_actions import (
    apply_corporate_actions_to_trade,
    dividend_tax_rate,
    parse_actions,
)


def test_parse_actions_units_and_filter():
    raw = pd.DataFrame(
        {
            "code": ["600001", "600001", "600002"],
            "公告日期": ["2024-05-01", "2024-09-01", "2024-05-01"],
            "送股": [1, 0, 0],
            "转增": [2, 0, 0],
            "派息": [3.0, 0, 0],
            "进度": ["实施", "不分配", "实施"],
            "除权除息日": ["2024-06-01", pd.NaT, "2024-06-15"],
            "股权登记日": ["2024-05-31", pd.NaT, "2024-06-14"],
            "红股上市日": ["2024-06-03", pd.NaT, pd.NaT],
        }
    )
    a = parse_actions(raw)
    assert len(a) == 2  # 不分配 / NaT ex_date filtered
    r = a[a["code"] == "600001"].iloc[0]
    assert abs(r["cash_per_share"] - 0.3) < 1e-12
    assert abs(r["bonus_shares_per_share"] - 0.3) < 1e-12
    assert abs(r["share_factor"] - 1.3) < 1e-12
    assert r["ex_date"] == pd.Timestamp("2024-06-01")


def test_dividend_tax_rate_rules():
    assert dividend_tax_rate("2024-06-01", 20) == 0.20
    assert dividend_tax_rate("2024-06-01", 60) == 0.10
    assert dividend_tax_rate("2024-06-01", 400) == 0.0
    assert dividend_tax_rate("2014-06-01", 60) == 0.10
    assert dividend_tax_rate("2014-06-01", 400) == 0.05
    assert dividend_tax_rate("2011-06-01", 400) == 0.10


def test_apply_corporate_actions_entitlement_and_math():
    actions = parse_actions(
        pd.DataFrame(
            {
                "code": ["600001", "600001", "600001"],
                "公告日期": ["2024-01-15", "2024-04-01", "2024-07-01"],
                "送股": [0, 1, 0],
                "转增": [0, 2, 0],
                "派息": [3.0, 5.0, 2.0],
                "进度": ["实施", "实施", "实施"],
                "除权除息日": ["2024-02-02", "2024-04-02", "2024-07-02"],
                "股权登记日": ["2024-02-01", "2024-04-01", "2024-07-01"],
                "红股上市日": [pd.NaT, pd.NaT, pd.NaT],
            }
        )
    )
    a = actions[actions["code"] == "600001"]
    # holding 2024-01-02 -> 2024-04-10 (99 calendar days, 10% tax)
    # entitled to action 1 (record 02-01) and action 2 (record 04-01); action 3 record 07-01 > exit
    r = apply_corporate_actions_to_trade(a, "2024-01-02", "2024-04-10", 1000)
    assert r["n_actions"] == 2
    # action1: gross=1000*0.3=300, shares=1000*1.0 (no split in action1? factor 1) -> 1000
    # action2: factor 1.3 -> 1300 shares; gross=1000*0.5=500
    assert r["shares_final"] == 1300
    assert abs(r["cash_dividends_gross"] - 800.0) < 1e-9
    assert abs(r["dividend_tax"] - 80.0) < 1e-9
    assert abs(r["cash_dividends_net"] - 720.0) < 1e-9
    assert r["split_events"] == 1 and r["dividend_events"] == 2
    # record_date == exit_date is NOT entitled (record_date < exit_date strict)
    r2 = apply_corporate_actions_to_trade(a, "2024-01-02", "2024-04-01", 1000)
    assert r2["n_actions"] == 1 and abs(r2["cash_dividends_gross"] - 300.0) < 1e-9
    # record_date == entry_date IS entitled
    r3 = apply_corporate_actions_to_trade(a, "2024-04-01", "2024-06-01", 1000)
    assert r3["n_actions"] == 1 and abs(r3["cash_dividends_gross"] - 500.0) < 1e-9
    # no actions -> identity
    r4 = apply_corporate_actions_to_trade(a, "2023-01-01", "2023-06-01", 700)
    assert r4["shares_final"] == 700 and r4["n_actions"] == 0 and r4["cash_dividends_gross"] == 0.0
