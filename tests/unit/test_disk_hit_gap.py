"""Gap analysis of the SPEC-32 redirect C served cell (CPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "disk_hit_gap",
    Path(__file__).resolve().parents[2] / "scripts/research/disk_hit_gap.py",
)
assert _spec and _spec.loader
gap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gap)


def test_gap_during_admission_is_the_stall():
    times = [0.0, 0.02, 0.04, 0.06, 2.46, 2.48, 2.50]  # a 2.4 s freeze after 0.06
    s = gap.gap_stats(times, b_send=0.05, b_first=2.6)
    assert s["gap_max_during_ms"] == 2400.0
    assert s["gap_median_before_ms"] == 20.0
    assert s["gap_max_all_ms"] == 2400.0


def test_gap_before_b_is_not_counted_as_admission():
    times = [0.0, 1.0, 1.02, 1.04]  # a slow start, then smooth
    s = gap.gap_stats(times, b_send=1.01, b_first=1.04)
    assert s["gap_max_during_ms"] == 20.0 and s["gap_max_before_ms"] == 1000.0


def test_no_chunks_is_none_not_a_crash():
    s = gap.gap_stats([0.0], b_send=0.0, b_first=None)
    assert s["gap_max_during_ms"] is None and s["gap_max_all_ms"] is None
