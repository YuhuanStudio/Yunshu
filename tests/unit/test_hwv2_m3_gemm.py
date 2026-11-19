"""The HWV-2 M3 measurement script's pure parts: the ratio and the acceptance rule written before the run (CPU)."""

import importlib.util
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "hwv2_m3_gemm.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("hwv2_m3_gemm", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules["hwv2_m3_gemm"] = m
    spec.loader.exec_module(m)
    return m


def test_ratio_is_stock_over_lane_throughput():
    m = _load()
    assert (
        m.ratio(1.0, 1.0) == 1.0
        and m.ratio(1.0, 2.0) == 0.5
        and m.ratio(1.0, 0.0) == 0.0
    )


def test_the_acceptance_rule():
    m = _load()
    ops = [
        {"rows": 512, "ratio": 0.9},
        {"rows": 2048, "ratio": 0.7},
        {"rows": 64, "ratio": 0.1},
    ]  # the 64-row op is not judged
    assert m.accept(ops, [{"rows": 2048, "ratio": 0.85}, {"rows": 4096, "ratio": 0.9}])[
        "adopt_invariant_simd_variant"
    ]
    assert not m.accept(ops, [{"rows": 2048, "ratio": 0.79}])[
        "adopt_invariant_simd_variant"
    ]
    assert not m.accept(
        [{"rows": 2048, "ratio": 0.64}], [{"rows": 2048, "ratio": 0.9}]
    )["adopt_invariant_simd_variant"]
    assert not m.accept(ops, [])["adopt_invariant_simd_variant"]
