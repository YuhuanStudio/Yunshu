from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "warm_turn_long", Path(__file__).parents[2] / "scripts/research/warm_turn_long.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

GIB = 1 << 30


def entry(key, tier="ram", gib=1.0):
    return {"key": key, "tier": tier, "bytes": int(gib * GIB), "tokens": 1000}


def test_diff_entries_reports_added_and_removed_by_key_and_tier():
    before = [entry("a"), entry("b")]
    after = [entry("b"), entry("c"), entry("b", "ssd")]
    d = m.diff_entries(before, after)
    assert [e["key"] for e in d["removed"]] == ["a"]
    assert sorted((e["key"], e["tier"]) for e in d["added"]) == [
        ("b", "ssd"),
        ("c", "ram"),
    ]


def test_total_gib_per_tier():
    assert m.total_gib(
        [entry("a", "ram", 2.0), entry("b", "ram", 1.5), entry("c", "ssd", 4.0)]
    ) == {"ram": 3.5, "ssd": 4.0}
