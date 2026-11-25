"""PU-4 I-4: the unfused tree attention (every non-fast shape) and the fused one (fast_glue shapes up to FUSED_ROWS) on the same window.

Both are live in serving (MTP chains and trees take the unfused path, the DFlash fast tree the fused one), so neither is dead and neither is
only an oracle. This is the shape grid where both apply: the fused output must equal the unfused one bit for bit, so a fast-tree window
and the same window on the plain path produce the same attention."""

import pytest

pytestmark = pytest.mark.m5_gpu

mx = pytest.importorskip("mlx.core")


def _run(parents, n0, fast, seed):
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.arch.qwen35 import tree_verify as tv

    class Fast(tv.TreeShape):
        fast_glue = True

    width = len(parents)
    mx.random.seed(seed)
    k = mx.random.normal((1, 2, n0 + width, 256)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, n0 + width, 256)).astype(mx.bfloat16)
    c = KVCache()
    c.update_and_fetch(k, v)
    q = mx.random.normal((1, 8, width, 256)).astype(mx.bfloat16)
    shape = (Fast if fast else tv.TreeShape)(parents)
    out = tv.tree_attention(q, c, 256**-0.5, shape, n0)
    mx.eval(out)
    return out


SHAPES = {
    "root": [-1],
    "chain4": [-1, 0, 1, 2],
    "fork": [-1, 0, 0, 1, 1, 2],
    "wide": [-1] + [0] * 7,
    "deep_and_wide": [-1, 0, 0, 1, 2, 3, 4, 4, 5, 5, 6, 7],
}


@pytest.mark.parametrize("name", sorted(SHAPES))
@pytest.mark.parametrize("n0", [65, 520, 1300])
def test_fused_equals_unfused(name, n0):
    parents = SHAPES[name]
    a = _run(parents, n0, fast=False, seed=11)
    b = _run(parents, n0, fast=True, seed=11)
    assert a.shape == b.shape
    assert bool(mx.array_equal(a, b))


@pytest.mark.parametrize("fast", [False, True])
def test_tree_attention_fused_is_taken_by_fast_glue_shapes_only(monkeypatch, fast):
    """MS-147 (REAL_DIFFERENCES _tree_attention_fused): the fused launcher is what a fast_glue window runs, and what a plain window never
    runs, so the parity grid above compares two paths that really are distinct."""
    from yunshu_engine.arch.qwen35 import tree_verify as tv

    calls = []
    real = tv._tree_attention_fused

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(tv, "_tree_attention_fused", spy)
    _run([-1, 0, 0, 1], 65, fast=fast, seed=3)
    assert bool(calls) == fast
