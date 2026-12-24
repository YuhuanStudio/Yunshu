"""Keys past a row's length hold whatever the buffer last held: nothing there may reach that row's output (B-334).

A slot buffer is as long as its longest row, so a shorter row's tail is stale data, possibly NaN or Inf."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.kernels import ragged_attention as ra

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="needs a Metal GPU for the ragged kernels"
)

LENGTHS = (5, 40, 97, 130)
CAP, HKV = 192, 2


def _case(t: int, heads: int, d: int, dtype):
    mx.random.seed(t * d)
    q = mx.random.normal((len(LENGTHS), heads, t, d)).astype(dtype)
    k = mx.random.normal((len(LENGTHS), HKV, CAP, d)).astype(dtype)
    v = mx.random.normal((len(LENGTHS), HKV, CAP, d)).astype(dtype)
    return q, k, v


def _poisoned(a, bad: float):
    keep = mx.arange(CAP)[None, None, :, None] < mx.array(LENGTHS)[:, None, None, None]
    return mx.where(keep, a, mx.array(bad, a.dtype)).astype(a.dtype)


def _cases():
    """(impl, query tokens, heads, head_dim): the shapes each kernel is built for."""
    yield "per_head", 1, 4, 128
    yield "key_parallel", 1, 8, 256
    yield "key_parallel", 4, 8, 256
    if ra.tile_for(256, 4):
        yield "tile", 4, 8, 256


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_tail_of_bad_values_changes_no_bit(bad):
    for impl, t, heads, d in _cases():
        q, k, v = _case(t, heads, d, mx.bfloat16)
        args = (mx.array(LENGTHS, dtype=mx.int32), d**-0.5)
        kw = {"max_length": max(LENGTHS), "impl": impl, "row_lengths": LENGTHS}
        zero = ra.ragged_decode_attention(
            q, _poisoned(k, 0), _poisoned(v, 0), *args, **kw
        )
        got = ra.ragged_decode_attention(
            q, _poisoned(k, bad), _poisoned(v, bad), *args, **kw
        )
        mx.eval(zero, got)
        assert mx.all(mx.isfinite(got)).item(), (impl, t)
        assert mx.array_equal(zero, got).item(), (impl, t)
