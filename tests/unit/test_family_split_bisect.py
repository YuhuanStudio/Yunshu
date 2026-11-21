"""P-2.0 bisect helpers: a cut-independent op compares equal, a position-count dependent one is reported, calls without a sequence axis are skipped."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

spec = importlib.util.spec_from_file_location(
    "family_split_bisect",
    Path(__file__).resolve().parents[2] / "scripts/research/family_split_bisect.py",
)
bis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bis)


def _spans(fn, x, cuts):
    """Run fn over x [1, T, D] whole and in pieces; the recorded (name, cls, out, T) per span."""
    whole = [[("m", "Op", fn(x), x.shape[1])]]
    pieces, at = [], 0
    for end in cuts + [x.shape[1]]:
        pieces.append([("m", "Op", fn(x[:, at:end]), end - at)])
        at = end
    return whole, pieces


def test_a_rowwise_op_is_cut_independent():
    x = mx.random.normal((1, 12, 8))
    cold, cut = _spans(lambda t: t * 2 + 1, x, [5])
    assert bis.compare(cold, cut) == [("m", "Op", True)]


def test_an_op_that_depends_on_the_piece_length_is_reported():
    x = mx.random.normal((1, 12, 8))
    cold, cut = _spans(lambda t: t - t.mean(axis=1, keepdims=True), x, [5])
    assert bis.compare(cold, cut) == [("m", "Op", False)]


def test_an_output_without_a_sequence_axis_is_not_compared():
    cold = [[("m", "Op", mx.ones((3, 7)), 12)]]
    cut = [[("m", "Op", mx.ones((3, 7)), 5)], [("m", "Op", mx.ones((3, 7)), 7)]]
    assert bis.compare(cold, cut) == [("m", "Op", None)]


def test_a_call_one_span_never_made_is_not_compared_not_failed():
    cold = [[("m", "Op", mx.ones((1, 4, 2)), 4)]]
    assert bis.compare(cold, [[], [("m", "Op", mx.ones((1, 4, 2)), 4)]]) == [
        ("m", "Op", None)
    ]
