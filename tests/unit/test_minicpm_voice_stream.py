"""Small CPU primitives of the causal vocoder and cached flow."""

import mlx.core as mx
import numpy as np

from yunshu_engine.arch.minicpm_o.causal_hift import CausalConv, CausalHiFT
from yunshu_engine.arch.minicpm_o.voice_stream import HISTORY, _trim


def test_causal_convolution_does_not_read_a_future_sample():
    conv = CausalConv(1, 1, 3)
    conv.weight = mx.ones((1, 3, 1))
    conv.bias = mx.zeros((1,))
    x = mx.arange(7, dtype=mx.float32).reshape(1, 7, 1)
    whole = conv(x)
    assert mx.array_equal(whole[:, :4], conv(x[:, :4])).item()
    assert whole[0, :, 0].tolist() == [0, 1, 3, 6, 9, 12, 15]


def test_causal_weight_norm_and_layout_match_the_source_formula():
    v = mx.arange(1, 7, dtype=mx.float32).reshape(1, 2, 3)
    weights = {
        "conv.parametrizations.weight.original0": mx.array([[[2.0]]]),
        "conv.parametrizations.weight.original1": v,
    }
    out = CausalHiFT.sanitize(weights)
    expected = np.array(v) * 2 / np.linalg.norm(np.array(v))
    assert np.allclose(np.array(out["conv.weight"]), expected.transpose(0, 2, 1))
    assert list(out) == ["conv.weight"]


def test_flow_cache_keeps_the_voice_prompt_and_bounded_recent_frames():
    x = mx.arange(170).reshape(1, 1, 170, 1)
    kept = _trim([(x, x + 1)], 10, HISTORY)[0]
    assert kept[0].shape[2] == 110
    assert kept[0][0, 0, :, 0].tolist() == [*range(10), *range(70, 170)]
    assert mx.array_equal(kept[1], kept[0] + 1).item()
