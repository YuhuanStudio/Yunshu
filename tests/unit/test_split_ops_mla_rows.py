"""split_ops.install_mla_rows: MLA embed_q / unembed_out take >= TILE rows in a split prefill body (CPU, float32)."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.blocks import span
from yunshu_engine.kernels import split_ops


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _attention():
    from mlx_vlm.models.mla import MultiLinear

    mx.random.seed(0)
    return SimpleNamespace(
        embed_q=MultiLinear(8, 6, 2), unembed_out=MultiLinear(6, 8, 2)
    )


def test_a_short_span_is_padded_to_the_tile_and_cut_back_in_a_split_body():
    attn = _attention()
    x = mx.random.normal((1, 2, 5, 8))
    plain = attn.embed_q(x)
    assert split_ops.install_mla_rows([("a", attn), ("none", SimpleNamespace())]) == 2
    assert split_ops.install_mla_rows([("a", attn)]) == 0  # idempotent
    calls = []
    base_call = type(attn.embed_q).__mro__[1].__call__

    def spy(self, x, transpose=True):
        calls.append(int(x.shape[-2]))
        return base_call(self, x, transpose)

    type(attn.embed_q).__mro__[1].__call__ = spy
    try:
        with span.split_scope(True):
            out = attn.embed_q(x)
        assert calls == [split_ops.TILE]
        assert out.shape == plain.shape and mx.allclose(out, plain, atol=1e-5)
        calls.clear()
        attn.embed_q(x)  # outside a split body: untouched
        assert calls == [5]
        calls.clear()
        with span.split_scope(True):
            attn.embed_q(mx.random.normal((1, 2, split_ops.TILE + 3, 8)))
        assert calls == [split_ops.TILE + 3]  # long spans go straight through
    finally:
        type(attn.embed_q).__mro__[1].__call__ = base_call
