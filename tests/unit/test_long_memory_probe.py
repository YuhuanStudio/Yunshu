"""scripts/research/long_memory_probe.py: the pure parts (numeric flattening of the ledger, the per-field comparison of two arms)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "long_memory_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/long_memory_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_flatten_reads_every_numeric_leaf_and_skips_the_rest():
    assert probe.flatten({"a": {"b": 1, "c": [1]}, "d": 2.5, "e": "x", "f": True}) == {
        "a.b": 1.0,
        "d": 2.5,
    }


def test_compare_lists_the_differing_fields_largest_first_and_keeps_the_stage():
    a = {"stages": {"idle": {"owners": {"apc": 8.6, "kv": 0}, "footprint": 100}}}
    b = {
        "stages": {
            "idle": {"owners": {"apc": 8.6, "kv": 0}, "footprint": 101.5, "cache": 0.5}
        }
    }
    rows = probe.compare(a, b)
    assert [r[1] for r in rows] == ["footprint", "cache"] or [r[1] for r in rows][
        0
    ] == "footprint"
    assert rows[0][:2] == ("idle", "footprint") and rows[0][4] == 1.5
    assert all(r[1] != "owners.apc" for r in rows)
