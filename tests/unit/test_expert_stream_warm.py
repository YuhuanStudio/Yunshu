"""Full arenas and the decode timers of the streamed switch: bits equal the resident ones."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

from tests.support.expert_stream_support import D, E, H, K, Layer
from yunshu_engine import expert_stream as es


class _Two(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.layers = [Layer(a), Layer(b)]


def _pair():
    out = []
    for seed in (7, 11):
        mx.random.seed(seed)
        sw = SwitchGLU(D, H, E)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        out.append(sw)
    return out


def _checkpoint(path):
    flat = {}
    for layer, sw in enumerate(_pair()):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(sw, proj)
            for kind in ("weight", "scales", "biases"):
                flat[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                    mod, kind
                )
    mx.save_safetensors(str(path / "model.safetensors"), flat)


def _counts():
    return {0: np.array([80.0, 20] + [0] * (E - 2)), 1: np.ones(E)}


def _run(model, resident):
    for step in range(6):
        x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
        r = np.random.RandomState(step)
        inds = mx.array(np.stack([r.permutation(E)[:K]]).astype(np.uint32))[None]
        for layer in (0, 1):
            want = resident[layer](x, inds)
            got = model.layers[layer].mlp.switch_mlp(x, inds)
            mx.eval(want, got)
            assert mx.array_equal(want, got), f"layer {layer} step {step}"


def test_full_arena_skips_the_sync_and_keeps_the_bits(tmp_path):
    _checkpoint(tmp_path)
    model = _Two(*_pair())
    # every expert resident: slot ids come from the device map
    arenas = es.attach(model, tmp_path, E, profile=None)
    assert all(a.slots == E and a.warm for a in arenas)
    _run(model, _pair())
    for a in arenas:
        # a full arena never waits
        assert a.t["calls"] == 6 and a.t["dec_calls"] == 0 and a.t["sync"] == 0.0


def test_streamed_layer_times_its_decode_calls_and_keeps_the_bits(tmp_path):
    _checkpoint(tmp_path)
    model = _Two(*_pair())
    arenas = es.attach(model, tmp_path, 8, profile=None)
    assert all(a.slots == 8 and not a.warm for a in arenas)
    _run(model, _pair())
    # a streamed decode call is timed
    assert all(a.t["dec_calls"] == 6 and a.t["dec_sync"] > 0.0 for a in arenas)


def test_loading_the_seed_is_not_counted_as_traffic(tmp_path):
    _checkpoint(tmp_path)
    arenas = es.attach(_Two(*_pair()), tmp_path, 12, profile=_counts())
    st = es.stats(arenas)
    assert st["resident"] > 0 and st["hits"] == st["misses"] == st["bytes_read"] == 0
