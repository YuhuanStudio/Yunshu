"""The projection bench's comparison logic (CPU, float32 matmul stand-ins)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import dense_linear_bench as bench  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_compare_reports_row_invariance_and_stock_bits():
    mx.random.seed(0)
    w = mx.random.normal((16, 32))
    x = mx.random.normal((8, 32))

    def per_row(v):  # row-invariant by construction
        return mx.concatenate([v[i : i + 1] @ w.T for i in range(v.shape[0])])

    def leaky(v):  # a result that depends on how many rows share the call
        return v @ w.T + 1e-3 * float(v.shape[0])

    rows = bench.compare(
        {"stock": per_row, "rowexact": per_row, "leaky": leaky},
        x,
        timer=lambda fn, xx: 1.0,
    )
    by = {(r["kernel"], r["rows"]): r for r in rows}
    assert all(
        by[("rowexact", m)]["invariant"] and by[("rowexact", m)]["stock_bits"]
        for m in bench.ROWS
    )
    assert by[("leaky", 1)]["invariant"] and not by[("leaky", 8)]["invariant"]
    assert not by[("leaky", 4)]["stock_bits"]


def test_time_calls_returns_positive_microseconds():
    x = mx.ones((4, 8))
    assert bench.time_calls(lambda v: v * 2, x, calls=5) > 0
