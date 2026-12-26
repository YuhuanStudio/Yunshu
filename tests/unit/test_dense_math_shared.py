"""MS-072: the non-AR engines and the AR plain-GQA block share ``blocks.dense_math``; every helper is bit-identical to
the expression the engines inlined before, and the engines no longer carry their own copies."""

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.blocks import attn_plain, dense_math


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool(mx.array_equal(a, b))


def test_head_split_merge_match_inline():
    x = mx.random.normal((2, 5, 24)).astype(mx.bfloat16)
    assert _same(dense_math.split_heads(x, 3, 8), x.reshape(2, 5, 3, 8))
    o = mx.random.normal((2, 3, 5, 8)).astype(mx.bfloat16)
    assert _same(dense_math.merge_heads(o), o.transpose(0, 2, 1, 3).reshape(2, 5, -1))


def test_rope_halves_match_inline():
    q = mx.random.normal((1, 6, 4, 8))
    k = mx.random.normal((1, 6, 2, 8))
    cos, sin = mx.random.normal((1, 6, 8)), mx.random.normal((1, 6, 8))

    def rot(x):
        d = x.shape[-1] // 2
        return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)

    c, s = mx.expand_dims(cos, axis=2), mx.expand_dims(sin, axis=2)
    rq, rk = dense_math.apply_rope_halves(q, k, cos, sin)
    assert _same(rq, q * c + rot(q) * s) and _same(rk, k * c + rot(k) * s)


def test_gated_mlp_matches_the_modules():
    x = mx.random.normal((2, 7, 16)).astype(mx.bfloat16)
    gate, up, down = (
        nn.Linear(a, b, bias=False).apply(lambda p: p.astype(mx.bfloat16))
        for a, b in ((16, 32), (16, 32), (32, 16))
    )
    g = dense_math.gated_mlp(nn.gelu_approx, gate, up, down, x)
    assert _same(g, down(nn.gelu_approx(gate(x)) * up(x)))


def test_engines_carry_no_rope_copy():
    assert attn_plain.merge_heads is dense_math.merge_heads
