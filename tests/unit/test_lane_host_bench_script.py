"""scripts/research/lane_host_bench.py: the timing helper (CPU only)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "lane_host_bench",
    Path(__file__).resolve().parents[2] / "scripts/research/lane_host_bench.py",
)
lhb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lhb)


def test_per_call_us_counts_calls():
    n = [0]

    def f():
        n[0] += 1

    us = lhb.per_call_us(f, 10, 3)
    assert n[0] == 30 and us >= 0
