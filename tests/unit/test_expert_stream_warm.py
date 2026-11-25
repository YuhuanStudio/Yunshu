"""Warm layers (YUNSHU_ESTREAM_WARM_LAYERS) and the decode timers of the streamed switch: bits equal the resident ones."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

from tests.support.shared_expert_stream import D, E, H, K, Layer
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
                flat[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{kind}"] = getattr(mod, kind)
    mx.save_safetensors(str(path / "model.safetensors"), flat)


def _counts():
    return {0: np.array([80.0, 20] + [0] * (E - 2)), 1: np.ones(E)}


def test_warm_layer_is_full_skips_the_sync_and_keeps_the_bits(tmp_path):
    resident = _pair()
    _checkpoint(tmp_path)
    model = _Two(*_pair())
    arenas = es.attach(model, tmp_path, 12, profile=_counts(), warm=1)
    by = {a.layer: a for a in arenas}
    assert by[1].slots == E and by[1].warm and by[0].slots == 8 and not by[0].warm  # same 24 slots, layer 1 filled
    assert sum(a.slots for a in arenas) == 24
    for step in range(6):
        x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
        r = np.random.RandomState(step)
        inds = mx.array(np.stack([r.permutation(E)[:K]]).astype(np.uint32))[None]
        for layer in (0, 1):
            want = resident[layer](x, inds)
            got = model.layers[layer].mlp.switch_mlp(x, inds)
            mx.eval(want, got)
            assert mx.array_equal(want, got), f"layer {layer} step {step}"
    assert by[0].t["dec_calls"] == 6 and by[0].t["dec_sync"] > 0.0  # a streamed decode call is timed
    assert by[1].t["calls"] == 6 and by[1].t["dec_calls"] == 0 and by[1].t["sync"] == 0.0  # a warm one never waits


def test_warm_zero_attaches_the_concentration_allocation(tmp_path):
    _checkpoint(tmp_path)
    a = es.attach(_Two(*_pair()), tmp_path, 12, profile=_counts(), warm=0)
    b = es.attach(_Two(*_pair()), tmp_path, 12, profile=_counts())
    assert [x.slots for x in a] == [x.slots for x in b]


def test_loading_the_seed_is_not_counted_as_traffic(tmp_path):
    _checkpoint(tmp_path)
    arenas = es.attach(_Two(*_pair()), tmp_path, 12, profile=_counts())
    st = es.stats(arenas)
    assert st["resident"] > 0 and st["hits"] == st["misses"] == st["bytes_read"] == 0
