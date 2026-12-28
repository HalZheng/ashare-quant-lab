from __future__ import annotations

import pandas as pd

from aql.data.sw_industry import attach_l1, derive_code2l1


def _clf():
    return pd.DataFrame(
        {
            "symbol": ["000001", "000002", "000003", "600000"],
            "start_date": ["2014-02-21", "2021-07-30", "2021-07-30", "2021-07-30"],
            "industry_code": ["480101", "430101", "430101", "430101"],
            "update_time": ["2025-01-01"] * 4,
        }
    )


def _comp():
    return pd.DataFrame(
        {
            "symbol": ["000001", "000002", "000003"],
            "l1_code": ["801780", "801780", "801780"],
        }
    )


def test_derive_code2l1_and_attach_clean_flag():
    code2l1, stats = derive_code2l1(_clf(), _comp())
    assert code2l1["430101"] == "801780"
    assert code2l1["480101"] == "801780"  # 000001 latest row is still pre-2021 taxonomy but is a current member
    assert stats["mapped_codes"] == 2
    assert stats["ambiguous_codes"] == 0
    out = attach_l1(_clf(), code2l1)
    assert out.loc[out["symbol"] == "000001", "l1_code"].iloc[0] == "801780"
    assert out.loc[out["symbol"] == "000002", "l1_code"].iloc[0] == "801780"
    assert bool(out.loc[out["symbol"] == "000002", "taxonomy_clean"].iloc[0])
    assert not bool(out.loc[out["symbol"] == "000001", "taxonomy_clean"].iloc[0])


import numpy as np  # noqa: E402
