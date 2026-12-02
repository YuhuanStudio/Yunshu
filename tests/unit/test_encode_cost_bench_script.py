"""scripts/research/encode_cost_bench.py: the split-timing helper needs MLX arrays; check the module parses and exposes main."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "encode_cost_bench",
    Path(__file__).resolve().parents[2] / "scripts/research/encode_cost_bench.py",
)
ecb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ecb)


def test_exposes_entry_points():
    assert callable(ecb.main) and callable(ecb.split_times)
