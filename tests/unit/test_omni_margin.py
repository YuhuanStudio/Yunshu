import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "omni_margin",
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "omni_margin.py",
)
omni_margin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(omni_margin)


def test_top2_reports_ids_values_and_gap():
    got = omni_margin.top2([0.5, 3.0, 2.5, -1.0])
    assert got == {"ids": [1, 2], "values": [3.0, 2.5], "margin": 0.5}


def test_top2_exact_tie_has_zero_margin():
    assert omni_margin.top2([1.0, 7.0, 7.0])["margin"] == 0.0
