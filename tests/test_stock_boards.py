from __future__ import annotations

import pandas as pd

from aql.data.stock import add_limit_flags, board_of_code


def test_board_of_code():
    assert board_of_code("600000") == "SH_MAIN"
    assert board_of_code("000001") == "SZ_MAIN"
    assert board_of_code("300750") == "CYB"
    assert board_of_code("301001") == "CYB"
    assert board_of_code("302132") == "CYB"
    assert board_of_code("688981") == "KCB"
    assert board_of_code("920001") == "OTHER"


def test_add_limit_flags_default_mainboard_unchanged():
    df = pd.DataFrame(
        {
            "code": ["600001"] * 3,
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "open": [10.0, 11.0, 10.0],
            "high": [11.0, 11.0, 10.0],
            "low": [10.0, 11.0, 10.0],
            "close": [10.0, 11.0, 10.0],
            "adj_close": [10.0, 11.0, 10.0],
            "pct_chg": [0.0, 10.0, -9.09],
            "is_st": [False, False, False],
        }
    )
    out_default = add_limit_flags(df)
    out_explicit = add_limit_flags(df, board_aware=False)
    pd.testing.assert_frame_equal(out_default, out_explicit)
    assert bool(out_default.loc[1, "limit_up_close"]) is True
    assert bool(out_default.loc[1, "one_word_board"]) is True


def test_add_limit_flags_board_aware_20pct():
    rows = []
    for code, pct in [("688001", 15.0), ("688002", 19.99), ("300001", 19.99), ("300002", 12.0)]:
        for i, (d, r) in enumerate([("2024-01-02", 0.0), ("2024-01-03", pct)]):
            base = 100.0 if i == 0 else 100.0 * (1 + pct / 100.0)
            rows.append(
                {
                    "code": code,
                    "date": pd.Timestamp(d),
                    "open": 100.0 if i == 0 else 100.0 * (1 + r / 100.0),
                    "high": base,
                    "low": base,
                    "close": base,
                    "adj_close": base,
                    "pct_chg": r,
                    "is_st": False,
                }
            )
    out = add_limit_flags(pd.DataFrame(rows), board_aware=True)
    up = dict(zip(out["code"], out["limit_up_close"]))
    assert up["688001"] is False  # 15% is not limit-up on STAR
    assert up["688002"] is True
    assert up["300001"] is True
    assert up["300002"] is False


def test_chinext_st_limit_transition():
    rows = []
    for d in ["2020-08-21", "2020-08-24"]:
        rows.append(
            {
                "code": "300001",
                "date": pd.Timestamp(d),
                "open": 10.0,
                "high": 10.5,
                "low": 10.0,
                "close": 10.5 if d == "2020-08-21" else 12.0,
                "adj_close": 10.5 if d == "2020-08-21" else 12.0,
                "pct_chg": 0.0 if d == "2020-08-21" else (5.0 if d == "2020-08-21" else 14.29),
                "is_st": True,
            }
        )
    df = pd.DataFrame(rows)
    # fix second day pct_chg relative to first close 10.5 -> 12.0 = +14.29% (not limit), and 5% on day0 not computable w/o prev
    out = add_limit_flags(df, board_aware=True)
    assert float(out.loc[0, "limit_pct"]) == 0.05
    assert float(out.loc[1, "limit_pct"]) == 0.20
