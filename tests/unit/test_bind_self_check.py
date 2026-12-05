"""Bind-time self-check (gemma-3 swiglu mis-probe): a dense MLP block whose ``native`` forward is not bit-equal to the module it
binds to is refused, whatever caused the mismatch. Tiny random modules on the CPU."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import fallbacks
from yunshu_engine.blocks import registry


class _Gated(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.gate_proj = nn.Linear(32, 64, bias=False)
        self.up_proj = nn.Linear(32, 64, bias=False)
        self.down_proj = nn.Linear(64, 32, bias=False)
        self._act = activation

    def __call__(self, x):
        return self.down_proj(self._act(self.gate_proj(x)) * self.up_proj(x))


@pytest.fixture(autouse=True)
def _cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def test_a_silu_block_on_a_gelu_module_is_refused_and_counted():
    fallbacks.reset()
    module = _Gated(nn.gelu_approx)
    with pytest.raises(registry.BindRefusedError):
        registry.bind("mlp", "swiglu_dense", module, {}, 0)
    assert fallbacks.counts()["plan_bind_refused"]["count"] == 1


def test_the_matching_block_binds():
    assert registry.bind("mlp", "swiglu_dense", _Gated(nn.silu), {}, 0) is not None
    assert (
        registry.bind("mlp", "geglu_dense", _Gated(nn.gelu_approx), {}, 0) is not None
    )


def test_an_exact_gelu_module_is_not_run_as_the_approximate_geglu():
    # Gemma-1's MLP uses nn.gelu (exact); the block's fallback activation is gelu_approx: different bits, refused
    with pytest.raises(registry.BindRefusedError):
        registry.bind("mlp", "geglu_dense", _Gated(nn.gelu), {}, 0)
