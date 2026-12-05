"""Cold-expert pruning (YUNSHU_ESTREAM_PRUNE_COVERAGE, lossy): the kept set, the router mask, the arenas, admission bytes."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from tests.support.expert_stream_support import D, E, H, K
from yunshu_engine import expert_policy
from yunshu_engine import expert_stream as es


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
                flat[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                    mod, kind
                )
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
    # the router's top-k must exist
    assert expert_policy.prune_keep(counts, 0.5, 4) == [0, 1, 2, 3]
    # no traffic: nothing to judge by
    assert expert_policy.prune_keep(np.zeros(8), 0.9, 2) == list(range(8))
    assert expert_policy.prune_keep(counts, 0.0, 1) == list(range(8))  # off


def test_pruned_router_never_picks_a_dropped_expert_and_renormalizes(tmp_path):
    _checkpoint(tmp_path)
    model = _model()
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile(), prune=0.9)
    keep0 = expert_policy.prune_keep(_profile()[0], 0.9, K)
    # 0.9 of the traffic needs 3 experts, the floor lifts it to the router's top-k
    assert len(keep0) == K
    pruned = {a.layer: a for a in arenas}
    assert pruned[0].keep == keep0 and pruned[0].eligible == K and pruned[0].slots == K
    # uniform traffic: 0.9 of it needs 15 of 16 experts
    assert pruned[1].eligible == E - 1
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16)
    y, inds = model.layers[0].mlp(x)
    mx.eval(y, inds)
    assert set(np.asarray(inds).reshape(-1).tolist()) <= set(keep0)
    # reference: the same router bias on the unstreamed switch gives the same bits (only the kept experts exist there)
    ref = _model()
    ref.layers[0].mlp.gate.e_score_correction_bias = model.layers[
        0
    ].mlp.gate.e_score_correction_bias
    want, _ = ref.layers[0].mlp(x)
    mx.eval(want)
    assert mx.array_equal(want, y)
    weights = model.layers[0].mlp.gate(x)[1]
    # renormalized over the kept experts
    assert np.allclose(np.asarray(weights.sum(axis=-1)), 1.0, atol=1e-5)
    assert pruned[0].warm  # every kept expert is resident: no host sync


def test_pruned_arenas_load_only_the_kept_experts(tmp_path):
    _checkpoint(tmp_path)
    full = es.attach(_model(), tmp_path, 1.0, profile=_profile())
    pruned = es.attach(_model(), tmp_path, 1.0, profile=_profile(), prune=0.9)
    # fill is not traffic; compare resident slots instead
    assert sum(a.bytes_read for a in full) == 0
    assert sum(len(a.slot_of) for a in pruned) < sum(len(a.slot_of) for a in full)
    assert len({a.layer: a for a in pruned}[0].slot_of) == K


def test_pruning_needs_a_profile_and_a_prunable_layer(tmp_path):
    _checkpoint(tmp_path)
    with pytest.raises(es.StreamError, match="routing profile"):
        es.attach(_model(), tmp_path, 1.0, profile=None, prune=0.9)
    with pytest.raises(es.StreamError, match="no layer"):
        es.attach(
            _model(), tmp_path, 1.0, profile={0: np.ones(E), 1: np.ones(E)}, prune=0.999
        )


def test_a_pruned_session_does_not_teach_the_learned_profile(tmp_path):
    _checkpoint(tmp_path)
    arenas = es.attach(_model(), tmp_path, 1.0, profile=_profile(), prune=0.9)
    assert all(a.online is None and a.autosave is None for a in arenas)
    assert es.save_profile(arenas, tmp_path) is None


def test_off_changes_nothing(tmp_path):
    _checkpoint(tmp_path)
    a = es.attach(_model(), tmp_path, 8, profile=None)
    b = es.attach(_model(), tmp_path, 8, profile=None, prune=0.0)
    assert [(x.slots, x.eligible, x.keep) for x in a] == [
        (x.slots, x.eligible, x.keep) for x in b
    ]


def test_admission_bytes_follow_the_kept_experts(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    monkeypatch.setattr(expert_policy, "load_profile", lambda *_a, **_k: _profile())
    eb = es.layer_expert_bytes(tmp_path) // E
    assert (
        es.weights_delta(tmp_path, 1.0) == 0
        and es.weights_delta(tmp_path, 0.5) == -(E // 2) * eb * 2
    )
    kept0 = len(expert_policy.prune_keep(_profile()[0], 0.9, 1))
    kept1 = len(expert_policy.prune_keep(_profile()[1], 0.9, 1))
    assert es.weights_delta(tmp_path, 1.0, 0.9) == -((E - kept0) + (E - kept1)) * eb
    assert es.streamed_bytes(tmp_path, 1.0, 0.9) == -es.weights_delta(
        tmp_path, 1.0, 0.9
    )


def test_pruning_loads_full_kept_arenas_when_the_automatic_share_is_zero(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from yunshu_engine import engine

    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "-1")
    monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "0")
    fake = SimpleNamespace(_config={})
    # off: nothing changes
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.0
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE_COVERAGE", "0.97")
    # the kept experts, fully resident
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 1.0
    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "0")
    # explicit never-stream wins
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.0
    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "0.8")
    assert engine.Engine._resolve_estream_resident(fake, tmp_path) == 0.8


def test_criterion_chooses_which_experts_not_how_many():
    counts = np.array([50.0, 30, 10, 5, 3, 1, 1, 0])
    base = expert_policy.prune_keep(counts, 0.9, 1)  # [0, 1, 2]
    # expert 7 was never picked: its saliency is ignored
    sal = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 9.0, 0.1, 99.0])
    reap = expert_policy.prune_keep(
        counts, 0.9, 1, expert_policy.prune_scores(counts, sal, "reap")
    )
    assert len(reap) == len(base) == 3 and 5 in reap and 7 not in reap
    contrib = expert_policy.prune_keep(
        counts, 0.9, 1, expert_policy.prune_scores(counts, sal, "contribution")
    )
    # saliency x picks: expert 5 (9 x 1 = 9) beats expert 2 (0.1 x 10 = 1)
    assert contrib == [0, 1, 5]
    assert expert_policy.prune_scores(counts, None, "frequency") is None
    with pytest.raises(ValueError, match="saliency"):
        expert_policy.prune_scores(counts, None, "reap")
    with pytest.raises(ValueError, match="criterion"):
        expert_policy.prune_scores(counts, sal, "magic")


def test_reap_criterion_fails_closed_without_saliency_and_keeps_the_salient_expert(
    tmp_path,
):
    _checkpoint(tmp_path)
    with pytest.raises(es.StreamError, match="saliency"):
        es.attach(
            _model(),
            tmp_path,
            1.0,
            profile=_profile(),
            prune=0.9,
            prune_criterion="reap",
        )
    sal = {0: np.full(E, 0.1), 1: np.full(E, 0.1)}
    sal[0][7] = 5.0
    sal[0][0] = 0.0001  # the most picked expert is the least salient
    prof = _profile()
    prof[0] = prof[0] + 1.0  # every expert has traffic
    pruned = {
        a.layer: a
        for a in es.attach(
            _model(),
            tmp_path,
            1.0,
            profile=prof,
            prune=0.9,
            prune_criterion="reap",
            prune_saliency=sal,
        )
    }
    freq = {
        a.layer: a for a in es.attach(_model(), tmp_path, 1.0, profile=prof, prune=0.9)
    }
    assert (
        len(pruned[0].keep) == len(freq[0].keep)
        and 7 in pruned[0].keep
        and 0 not in pruned[0].keep
    )
    assert 0 in freq[0].keep and 7 not in freq[0].keep


def test_saliency_hook_sees_every_streamed_call(tmp_path):
    _checkpoint(tmp_path)
    model = _model()
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile())
    seen = []
    for a in arenas:
        a.saliency = lambda layer, inds, out: seen.append(
            (layer, tuple(inds.shape), tuple(out.shape))
        )
    x = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
    mx.eval(model.layers[0].mlp(x)[0])
    assert seen == [(0, (1, 3, K), (1, 3, K, D))]


def test_saliency_survives_the_profile_files_and_an_online_fold(tmp_path):
    home, model_dir = tmp_path / "home", tmp_path / "m"
    model_dir.mkdir()
    counts = {0: np.arange(1.0, 9.0)}
    sal = {0: np.linspace(0.5, 2.0, 8)}
    expert_policy.save_learned_profile(model_dir, counts, home, sal)
    assert np.array_equal(expert_policy.load_saliency(model_dir, home)[0], sal[0])
    online = expert_policy.OnlineProfile(model_dir, home)
    online.fold({0: np.full(8, 3.0)})
    # means stay, counts moved
    assert np.array_equal(expert_policy.load_saliency(model_dir, home)[0], sal[0])
    assert expert_policy.load_profile(model_dir, home)[0].sum() > counts[0].sum()
    assert expert_policy.load_saliency(model_dir, tmp_path / "other") is None


def test_calibration_tap_records_picks_and_router_weight_times_output_norm(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "bigmoe_calibrate",
        Path(__file__).resolve().parents[2] / "scripts/research/bigmoe_calibrate.py",
    )
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    _checkpoint(tmp_path)
    model = _model()
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile())
    cal = bc.Calib({a.layer: a.num_experts for a in arenas})
    state = {"cat": None, "calls": 0}
    bc.install_saliency(model, arenas, cal, state)
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16)
    mx.eval(model.layers[0].mlp(x)[0])
    assert state["calls"] == 0 and not cal.c  # not recording
    state["cat"] = "code"
    y, inds = model.layers[0].mlp(x)
    mx.eval(y, inds)
    state["cat"] = None  # the reference calls below are not recorded
    w = model.layers[0].mlp.gate(x)[1]
    outs = model.layers[0].mlp.switch_mlp(x, inds)  # [1, 5, K, D]
    want = np.zeros(E)
    norms = np.asarray(mx.sqrt(mx.sum(mx.square(outs.astype(mx.float32)), axis=-1)))
    np.add.at(want, np.asarray(inds).reshape(-1), (np.asarray(w) * norms).reshape(-1))
    assert cal.rows[("code", "p", 0)] == 5 and cal.c[("code", "p", 0)].sum() == 5 * K
    assert np.allclose(cal.s[("code", "p", 0)], want, rtol=1e-4)
    state["cat"] = "code"
    mx.eval(model.layers[0].mlp(x[:, :1])[0])
    assert cal.rows[("code", "d", 0)] == 1  # a single row is a decode step


def test_calibration_tap_sees_a_gate_that_calls_itself_per_token(tmp_path):
    """mlx_vlm's DeepSeek gate (hash layers too) runs a short chunk token by token through ``self(...)``: the tap must
    record the outermost call (the whole chunk), not the last inner token (the run died with "did not see this call")."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "bigmoe_calibrate",
        Path(__file__).resolve().parents[2] / "scripts/research/bigmoe_calibrate.py",
    )
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)

    class TokenwiseGate(Gate):
        def __call__(self, x):
            if 1 < x.shape[1] <= 8:
                parts = [self(x[:, i : i + 1]) for i in range(x.shape[1])]
                return tuple(
                    mx.concatenate(p, axis=1) for p in zip(*parts, strict=False)
                )
            return super().__call__(x)

    _checkpoint(tmp_path)
    model = _model()
    model.layers[0].mlp.gate.__class__ = TokenwiseGate
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile())
    cal = bc.Calib({a.layer: a.num_experts for a in arenas})
    state = {"cat": "code", "calls": 0}
    bc.install_saliency(model, arenas, cal, state)
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16)
    mx.eval(model.layers[0].mlp(x)[0])
    assert (
        state["calls"] == 1
        and cal.rows[("code", "p", 0)] == 5
        and cal.c[("code", "p", 0)].sum() == 5 * K
    )


def test_calibration_tap_matches_interleaved_calls_by_their_picks(tmp_path):
    """Layer-major prefill runs several spans through one layer interleaved: both routers answer before either switch
    call. Each call must get its own router weights (not "the last router call's", which has the same shape here)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "bigmoe_calibrate",
        Path(__file__).resolve().parents[2] / "scripts/research/bigmoe_calibrate.py",
    )
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    _checkpoint(tmp_path)
    model = _model()
    arenas = es.attach(model, tmp_path, 1.0, profile=_profile())
    cal = bc.Calib({a.layer: a.num_experts for a in arenas})
    state = {"cat": "code", "calls": 0}
    bc.install_saliency(model, arenas, cal, state)
    moe = model.layers[0].mlp
    x1, x2 = (mx.random.normal((1, 5, D)).astype(mx.bfloat16) for _ in range(2))
    i1, w1 = moe.gate(x1)
    # the second span's router before the first span's switch call
    i2, w2 = moe.gate(x2)
    o1, o2 = moe.switch_mlp(x1, i1), moe.switch_mlp(x2, i2)
    want = np.zeros(E)
    for i, w, o in ((i1, w1, o1), (i2, w2, o2)):
        norms = np.asarray(mx.sqrt(mx.sum(mx.square(o.astype(mx.float32)), axis=-1)))
        np.add.at(want, np.asarray(i).reshape(-1), (np.asarray(w) * norms).reshape(-1))
    assert state["calls"] == 2 and np.allclose(cal.s[("code", "p", 0)], want, rtol=1e-4)
    # a switch call with picks no router produced
    with pytest.raises(RuntimeError, match="did not see"):
        moe.switch_mlp(x1, mx.array(np.asarray(i1)))
