"""CPU test of the timing helpers of scripts/research/select_variants.py."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "select_variants",
    Path(__file__).resolve().parents[2] / "scripts/research/select_variants.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_per_layer_us_is_the_median_over_layers():
    assert mod.per_layer_us([0.010, 0.030, 0.020], 10) == 2000.0
