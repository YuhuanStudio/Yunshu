import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compressed_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/compressed_probe.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_extracts_integer_field():
    resp = {"process": {"compressed_bytes": 4096, "footprint_bytes": 1 << 30}}
    assert m.extract_process_bytes(resp, "compressed_bytes") == 4096
    assert m.extract_process_bytes(resp, "footprint_bytes") == 1 << 30


def test_zero_is_a_valid_reading():
    assert (
        m.extract_process_bytes(
            {"process": {"compressed_bytes": 0}}, "compressed_bytes"
        )
        == 0
    )


@pytest.mark.parametrize(
    "resp",
    [
        {},
        {"process": {}},
        {"process": {"compressed_bytes": None}},
        {"process": {"compressed_bytes": "4096"}},
        {"process": {"compressed_bytes": 1.5}},
        {"process": {"compressed_bytes": True}},
        {"process": None},
        ["not", "a", "dict"],
    ],
)
def test_missing_or_non_integer_fails_closed(resp):
    with pytest.raises(m.ProbeError):
        m.extract_process_bytes(resp, "compressed_bytes")
