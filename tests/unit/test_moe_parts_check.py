"""scripts/research/moe_parts_check.py: the row diff and the report lines (no MLX)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import moe_parts_check as m  # noqa: E402


def test_rows_that_differ_are_counted_per_row():
    a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    b = [[1.0, 2.0], [3.0, 4.5], [5.5, 6.0]]
    assert m.differing_rows(a, b) == 2 and m.differing_rows(a, a) == 0


def test_the_report_names_each_part():
    lines = m.summarize({"gate": 0, "routed": 7})
    assert lines[0].startswith("gate") and "bit-equal" in lines[0]
    assert "DIFFERS in 7 rows" in lines[1]
