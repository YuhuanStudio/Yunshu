"""MS-147: every REAL_DIFFERENCES entry of the path census has an audited row (owner, pin kind, whether the pin names it)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import real_differences as rd  # noqa: E402


def test_the_table_has_one_row_per_entry_and_matches_the_tests():
    table, now = rd.load(), rd.computed()
    assert set(table) == set(now), (
        f"rows to add: {sorted(set(now) - set(table))}; rows to delete: {sorted(set(table) - set(now))}"
    )
    for key, row in table.items():
        assert row["owner"].strip(), key
        assert row["verdict"] in rd.VERDICTS, key
        for f in ("mechanism", "pin", "pin_kind", "names_entry"):
            assert row[f] == now[key][f], (
                f"{key}: {f} is {now[key][f]!r} now, table says {row[f]!r}"
            )
        assert (row["verdict"] == "real") == row["names_entry"], key


def test_pin_kind_classes():
    assert rd.pin_kind("import mlx.core as mx\n") == "behaviour"
    assert rd.pin_kind("src = inspect.getsource(f)\n") == "source-text"
    assert rd.pin_kind("assert a is not b\n") == "structure"
