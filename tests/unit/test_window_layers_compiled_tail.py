"""``window_layers.decoder_loop`` compiles a dense layer's residual add + feed-forward when no ``after`` hook is given; the
output equals the eager walk bit for bit and the compiled function is reused (one per block and verifier)."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.arch.qwen35 import window_layers as wl


class _Mlp(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _lm(n_layers: int = 3, d: int = 32):
    mx.random.seed(7)
    layers = [
        SimpleNamespace(
            input_layernorm=nn.RMSNorm(d),
            post_attention_layernorm=nn.RMSNorm(d),
            mlp=_Mlp(d, 64),
        )
        for _ in range(n_layers)
    ]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


class _Verifier:
    def _feed_forward(self, mlp, x):
        return mlp(x)


def _mix(i, layer, normed):
    return normed * 0.5 + i


def test_compiled_tail_equals_the_eager_walk_and_is_reused():
    lm, verifier = _lm(), _Verifier()
    for n in (1, 5):
        h = mx.random.normal((1, n, 32))
        # an `after` hook walks eagerly
        eager = wl.decoder_loop(lm, h, verifier, _mix, after=lambda i, x: None)
        compiled = wl.decoder_loop(lm, h, verifier, _mix)
        assert mx.array_equal(eager, compiled).item()
    tails = [
        b.__dict__["_compiled_tails"][id(verifier)]
        for b in wl.layer_mlps(lm).current(lm.model.layers)
    ]
    again = wl.decoder_loop(lm, h, verifier, _mix)
    assert mx.array_equal(again, compiled).item()
    assert [
        b.__dict__["_compiled_tails"][id(verifier)]
        for b in wl.layer_mlps(lm).current(lm.model.layers)
    ] == tails
