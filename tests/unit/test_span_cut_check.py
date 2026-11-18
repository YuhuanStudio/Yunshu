"""CPU checks of the span-cut script's helpers (the GPU run is a separate job)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "span_cut_check.py"
)
_spec = importlib.util.spec_from_file_location("span_cut_check", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_spans_cover_the_prompt_in_chunks() -> None:
    assert mod.spans_for(20, None, 8) == [8, 16, 20]
    assert mod.spans_for(16, None, 8) == [8, 16]


def test_an_extra_cut_adds_one_end() -> None:
    assert mod.spans_for(24, 11, 8) == [8, 11, 16, 24]
    assert mod.spans_for(24, 16, 8) == [8, 16, 24]  # already an end
    assert mod.spans_for(24, 30, 8) == [8, 16, 24]  # outside the prompt


def test_max_abs_is_the_largest_difference() -> None:
    assert mod.max_abs([0.0, 1.0], [0.0, 3.5]) == pytest.approx(2.5)
