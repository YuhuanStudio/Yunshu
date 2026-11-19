"""CPU checks of the prefill timing script's helpers (the GPU run is a separate job)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "prefill_module_timing.py"
)
_spec = importlib.util.spec_from_file_location("prefill_module_timing", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_median_ms_warms_up_once_then_takes_the_median() -> None:
    calls = []
    mod.median_ms(lambda: calls.append(1), 5)
    assert len(calls) == 6  # one warm-up + five timed


def test_ratio_is_fused_over_upstream() -> None:
    assert mod.ratio(30.0, 10.0) == pytest.approx(3.0)
    assert mod.ratio(1.0, 0.0) == float("inf")
