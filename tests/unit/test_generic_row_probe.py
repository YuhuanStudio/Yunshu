"""The R-1.0 row probe's comparison: a row-independent op reports no difference, a row-count dependent one reports it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

spec = importlib.util.spec_from_file_location(
    "generic_row_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/generic_row_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_row_independent_op_has_no_difference():
    w = mx.random.normal((8, 8))
    assert probe.row_diffs(lambda x: x * 2 + 1, mx.random.normal((1, 8)), 4) == 0
    del w


def test_a_row_count_dependent_op_is_reported():
    # x - mean over the batch axis: the answer of a row depends on how many rows share the call
    x = mx.array([[1.0, 2.0]])

    def call(t):
        return t + mx.sum(t, axis=0, keepdims=True)

    assert probe.row_diffs(call, x, 4) == 4
