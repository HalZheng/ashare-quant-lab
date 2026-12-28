from __future__ import annotations

from aql.analysis import r1_g1_ca_recheck as G


def test_load_combined_actions_includes_extra_codes():
    actions_by_code, cached, meta = G.load_combined_actions()
    assert meta["combined_codes_cached"] >= 261
    for c in ["002441", "600599", "600719", "603040", "603798", "603955", "605069"]:
        assert c in cached
        assert c in actions_by_code
    assert meta["combined_action_rows"] > 2000
