"""``kernels.router_fp32``: every kind of MoE router computes its logits in fp32. Needs a Metal GPU."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine import engagement
from yunshu_engine.kernels import router_fp32

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")


class Block(nn.Module):
    """A sparse-MoE block as upstream writes it: softmax over the router, top-k, weighted experts."""

    def __init__(self, gate):
        super().__init__()
        self.gate = gate
        self.switch_mlp = nn.Identity()
        self.top_k = 2

    def __call__(self, x):
        probs = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(probs, kth=-2, axis=-1)[..., -2:]
        return x * mx.take_along_axis(probs, inds, axis=-1).sum(-1, keepdims=True)


def _bf16(shape, seed):
    rng = np.random.default_rng(seed)
    return mx.array(rng.normal(size=shape).astype(np.float32)).astype(mx.bfloat16)


def _wide(x, w):
    return np.array(x.astype(mx.float32)) @ np.array(w.astype(mx.float32)).T


@pytest.fixture(autouse=True)
def _restore():
    yield
    router_fp32.uninstall()


def test_linear_router_is_fp32_and_the_block_keeps_the_hidden_dtype():
    gate = nn.Linear(64, 8, bias=False)
    gate.weight = _bf16((8, 64), 0)
    b = Block(gate)
    x = _bf16((3, 64), 1)
    assert router_fp32.install(b) == 1
    assert router_fp32.install(b) == 1  # idempotent
    logits = b.gate(x)
    assert logits.dtype == mx.float32
    np.testing.assert_allclose(
        np.array(logits), _wide(x, gate.weight), rtol=1e-6, atol=1e-5
    )
    assert b(x).dtype == mx.bfloat16


def test_the_weight_reading_kernels_still_see_a_plain_linear_router():
    gate = nn.Linear(64, 8, bias=False)
    b = Block(gate)
    router_fp32.install(b)
    assert type(gate) is not nn.Linear
    assert router_fp32.stock_class(gate) is nn.Linear
    assert router_fp32.stock_class(nn.Identity()) is nn.Identity


def test_quantized_router_is_dequantized_with_fp32_scales():
    gate = nn.Linear(64, 8, bias=True)
    gate.weight, gate.bias = _bf16((8, 64), 2), _bf16((8,), 3)
    q = gate.to_quantized(group_size=32, bits=8)
    b = Block(q)
    x = _bf16((2, 64), 4)
    router_fp32.install(b)
    w = mx.dequantize(
        q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), 32, 8
    )
    want = _wide(x, w) + np.array(q.bias.astype(mx.float32))
    np.testing.assert_allclose(np.array(b.gate(x)), want, rtol=1e-6, atol=1e-5)


def test_a_caller_that_widens_x_itself_keeps_its_own_output_dtype():
    class Widening(Block):
        def __call__(self, x):
            probs = mx.softmax(self.gate(x.astype(mx.float32)), axis=-1)
            return x * probs.max(-1, keepdims=True)

    gate = nn.Linear(64, 8, bias=False)
    gate.weight = _bf16((8, 64), 5)
    b = Widening(gate)
    x = _bf16((2, 64), 6)
    want = b(x)
    router_fp32.install(b)
    got = b(x)
    assert got.dtype == want.dtype == mx.float32
    assert mx.array_equal(got, want)


def test_a_router_module_of_its_own_is_handed_fp32():
    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = _bf16((8, 64), 7)
            self.top_k = 2

        def __call__(self, x):
            return x @ self.weight.T

    b = Block(Gate())
    x = _bf16((2, 64), 8)
    router_fp32.install(b)
    before = engagement.value("router_fp32_module")
    y = b.gate(x)
    assert y.dtype == mx.float32
    np.testing.assert_allclose(
        np.array(y), _wide(x, b.gate.weight), rtol=1e-6, atol=1e-5
    )
    assert engagement.value("router_fp32_module") == before + 1


def test_uninstall_restores_the_classes():
    gate = nn.Linear(16, 4, bias=False)
    b = Block(gate)
    router_fp32.install(b)
    router_fp32.uninstall()
    assert type(gate) is nn.Linear and type(b) is Block
