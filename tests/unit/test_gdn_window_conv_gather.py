"""A one-row window's conv window is the cached three conv inputs: the concat + take it replaces gives the same values."""

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen35 import tree_verify as tv


@pytest.mark.parametrize("shape_kind", ["tree", "dynamic"])
def test_one_row_conv_window_equals_conv_prev(shape_kind):
    mx.random.seed(5)
    c = 96
    conv_prev = mx.random.normal((1, 3, c)).astype(mx.bfloat16)
    mixed = mx.random.normal((1, 1, c)).astype(mx.bfloat16)
    if shape_kind == "tree":
        shape = tv.TreeShape([-1])
    else:
        shape = tv.DynamicShape(mx.array([-1], dtype=mx.int32), 0)
    seq = mx.concatenate([conv_prev, mixed], axis=1)[0]
    want = mx.take(seq, shape.conv_index(), axis=0).reshape(1, 3, c)
    got = conv_prev.reshape(1, 3, c)
    assert mx.array_equal(got, want).item()
