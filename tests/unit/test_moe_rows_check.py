"""CPU checks of the MoE row-invariance script's helpers (the GPU run is a separate job)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "moe_rows_check.py"
)
_spec = importlib.util.spec_from_file_location("moe_rows_check", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_inputs_are_the_same_prefix_at_any_pack_size() -> None:
    big = mod.make_inputs(64, 16)
    assert big.shape == (64, 16)
    assert np.array_equal(mod.make_inputs(8, 16), big[:8])
    assert np.array_equal(mod.make_inputs(1, 16), big[:1])


def test_make_inputs_is_deterministic_and_seeded() -> None:
    assert np.array_equal(mod.make_inputs(4, 8, seed=1), mod.make_inputs(4, 8, seed=1))
    assert not np.array_equal(
        mod.make_inputs(4, 8, seed=1), mod.make_inputs(4, 8, seed=2)
    )


def test_diff_rows_counts_rows_not_elements() -> None:
    a = np.zeros((4, 3), dtype="float32")
    b = a.copy()
    b[1, 0] = 1.0
    b[1, 2] = 2.0
    b[3, 1] = 0.5
    assert mod.diff_rows(a, b) == (2, 2.0)
    assert mod.diff_rows(a, a) == (0, 0.0)


def test_diff_rows_rejects_a_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        mod.diff_rows(np.zeros((2, 3)), np.zeros((3, 3)))
