"""Cold-expert pruning (YUNSHU_ESTREAM_PRUNE, lossy): the kept set, the router mask, the arenas, admission bytes."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from tests.support.shared_expert_stream import D, E, H, K
from yunshu_engine import expert_policy, expert_stream as es


class Gate(nn.Module):
    """A biased router like DeepSeek / GLM: the bias only selects, the weights are the unbiased scores renormalized."""

    def __init__(self):
        super().__init__()
        self.top_k = K
        self.weight = mx.random.normal((E, D)) * 0.5
        self.e_score_correction_bias = mx.zeros((E,), dtype=mx.float32)

    def __call__(self, x):
        scores = mx.sigmoid((x @ self.weight.T).astype(mx.float32))
        biased = scores + self.e_score_correction_bias
        inds = mx.argpartition(-biased, kth=K - 1, axis=-1)[..., :K]
        w = mx.take_along_axis(scores, inds, axis=-1)
        return inds, w / w.sum(axis=-1, keepdims=True)


class Moe(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.gate = Gate()
        self.switch_mlp = switch

    def __call__(self, x):
        inds, w = self.gate(x)
        y = self.switch_mlp(x, inds)
        return (y * w[..., None].astype(y.dtype)).sum(axis=-2), inds


class Layer(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.mlp = Moe(switch)


class Model(nn.Module):
    def __init__(self, switches):
        super().__init__()
        self.layers = [Layer(s) for s in switches]


def _switches():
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
    for layer, sw in enumerate(_switches()):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(sw, proj)
            for kind in ("weight", "scales", "biases"):
                flat[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{kind}"] = getattr(mod, kind)
    mx.save_safetensors(str(path / "model.safetensors"), flat)


def _model():
    mx.random.seed(3)
    m = Model(_switches())
    mx.eval(m.parameters())
    return m


def _profile():
    hot = np.array([50.0, 30, 10, 5, 3, 1, 1, 0] + [0] * (E - 8))
    return {0: hot, 1: np.ones(E)}


def test_prune_keep_covers_the_traffic_and_never_goes_below_the_floor():
    counts = np.array([50.0, 30, 10, 5, 3, 1, 1, 0])
    assert expert_policy.prune_keep(counts, 0.8, 1) == [0, 1]
    assert expert_policy.prune_keep(counts, 0.9, 1) == [0, 1, 2]
    assert expert_policy.prune_keep(counts, 0.5, 4) == [0, 1, 2, 3]  # the router's top-k must exist
    assert expert_policy.prune_keep(np.zeros(8), 0.9, 2) == list(range(8))  # no traffic: nothing to judge by
    assert expert_policy.prune_keep(counts, 0.0, 1) == list(range(8))  # off


def test_pruned_router_never_picks_a_dropped_expert_and_renormalizes(tmp_path):
    _checkpoint(tmp_path)
    model = _model()
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile(), prune=0.9)
    keep0 = expert_policy.prune_keep(_profile()[0], 0.9, K)
    assert len(keep0) == K  # 0.9 of the traffic needs 3 experts, the floor lifts it to the router's top-k
    pruned = {a.layer: a for a in arenas}
    assert pruned[0].keep == keep0 and pruned[0].eligible == K and pruned[0].slots == K
    assert pruned[1].eligible == E - 1  # uniform traffic: 0.9 of it needs 15 of 16 experts
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16)
    y, inds = model.layers[0].mlp(x)
    mx.eval(y, inds)
    assert set(np.asarray(inds).reshape(-1).tolist()) <= set(keep0)
    # reference: the same router bias on the unstreamed switch gives the same bits (only the kept experts exist there)
    ref = _model()
    ref.layers[0].mlp.gate.e_score_correction_bias = model.layers[0].mlp.gate.e_score_correction_bias
    want, _ = ref.layers[0].mlp(x)
    mx.eval(want)
    assert mx.array_equal(want, y)
    weights = model.layers[0].mlp.gate(x)[1]
    assert np.allclose(np.asarray(weights.sum(axis=-1)), 1.0, atol=1e-5)  # renormalized over the kept experts
    assert pruned[0].warm  # every kept expert is resident: no host sync


def test_pruned_arenas_load_only_the_kept_experts(tmp_path):
    _checkpoint(tmp_path)
    full = es.attach(_model(), tmp_path, 1.0, profile=_profile())
    pruned = es.attach(_model(), tmp_path, 1.0, profile=_profile(), prune=0.9)
    assert sum(a.bytes_read for a in full) == 0  # fill is not traffic; compare resident slots instead
    assert sum(len(a.slot_of) for a in pruned) < sum(len(a.slot_of) for a in full)
    assert len({a.layer: a for a in pruned}[0].slot_of) == K


def test_pruning_needs_a_profile_and_a_prunable_layer(tmp_path):
    _checkpoint(tmp_path)
    with pytest.raises(es.StreamError, match="routing profile"):
        es.attach(_model(), tmp_path, 1.0, profile=None, prune=0.9)
    with pytest.raises(es.StreamError, match="no layer"):
        es.attach(_model(), tmp_path, 1.0, profile={0: np.ones(E), 1: np.ones(E)}, prune=0.999)


def test_a_pruned_session_does_not_teach_the_learned_profile(tmp_path):
    _checkpoint(tmp_path)
    arenas = es.attach(_model(), tmp_path, 1.0, profile=_profile(), prune=0.9)
    assert all(a.online is None and a.autosave is None for a in arenas)
    assert es.save_profile(arenas, tmp_path) is None


def test_off_changes_nothing(tmp_path):
    _checkpoint(tmp_path)
    a = es.attach(_model(), tmp_path, 8, profile=None)
    b = es.attach(_model(), tmp_path, 8, profile=None, prune=0.0)
    assert [(x.slots, x.eligible, x.keep) for x in a] == [(x.slots, x.eligible, x.keep) for x in b]


def test_admission_bytes_follow_the_kept_experts(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    monkeypatch.setattr(expert_policy, "load_profile", lambda *_a, **_k: _profile())
    eb = es.layer_expert_bytes(tmp_path) // E
    assert es.weights_delta(tmp_path, 1.0) == 0 and es.weights_delta(tmp_path, 0.5) == -(E // 2) * eb * 2
    kept0 = len(expert_policy.prune_keep(_profile()[0], 0.9, 1))
    kept1 = len(expert_policy.prune_keep(_profile()[1], 0.9, 1))
    assert es.weights_delta(tmp_path, 1.0, 0.9) == -((E - kept0) + (E - kept1)) * eb
    assert es.streamed_bytes(tmp_path, 1.0, 0.9) == -es.weights_delta(tmp_path, 1.0, 0.9)


def test_pruning_loads_full_kept_arenas_when_the_automatic_share_is_zero(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine import engine

    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "-1")
    monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "0")
    fake = SimpleNamespace(_config={})
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.0  # off: nothing changes
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE", "0.97")
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 1.0  # the kept experts, fully resident
    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "0")
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.0  # explicit never-stream wins
    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "0.8")
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.8
