"""Pruning through the real DeepSeek-V4 and GLM-5 router classes (sigmoid / sqrt-softplus scores, score bias, top-k
renormalized by the router): a prune that drops no picked expert changes nothing, in both modes."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from tests.support.expert_stream_support import D, E, K
from tests.unit.test_expert_prune import _checkpoint, _switches
from yunshu_engine import expert_policy
from yunshu_engine import expert_stream as es


def _glm_gate():
    from mlx_vlm.models.glm5_next.language import MoEGate

    cfg = SimpleNamespace(
        num_experts_per_tok=K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        n_routed_experts=E,
        hidden_size=D,
    )
    return MoEGate(cfg)


def _ds_gate():
    from mlx_vlm.models.deepseek_v4.language import MoEGate

    cfg = SimpleNamespace(
        num_experts_per_tok=K,
        n_routed_experts=E,
        hidden_size=D,
        num_hash_layers=0,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
        norm_topk_prob=True,
        vocab_size=32,
        vision_n_layers=0,
    )
    return MoEGate(cfg, 3)


class Moe(nn.Module):
    def __init__(self, gate, switch):
        super().__init__()
        self.gate = gate
        self.switch_mlp = switch

    def __call__(self, x):
        inds, w = self.gate(x)
        y = self.switch_mlp(x, inds)
        return (y.astype(mx.float32) * w[..., None]).sum(axis=-2), inds, w


class Layer(nn.Module):
    def __init__(self, gate, switch):
        super().__init__()
        self.mlp = Moe(gate, switch)


class Model(nn.Module):
    def __init__(self, make_gate):
        super().__init__()
        mx.random.seed(5)
        self.layers = []
        for sw in _switches():
            g = make_gate()
            g.weight = mx.random.normal((E, D)).astype(mx.float32) * 0.7
            g.e_score_correction_bias = mx.random.normal((E,)).astype(mx.float32) * 0.1
            self.layers.append(Layer(g, sw))
        mx.eval(self.parameters())


@pytest.mark.parametrize(
    "make_gate", [_glm_gate, _ds_gate], ids=["glm5", "deepseek_v4"]
)
@pytest.mark.parametrize("mode", ["mask", "alias", "skip"])
def test_zero_drop_is_bit_equal_for_both_modes(tmp_path, make_gate, mode):
    _checkpoint(tmp_path)
    x = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
    ref = Model(make_gate)
    want = [ly.mlp(x) for ly in ref.layers]
    mx.eval(want)
    picked = [
        np.bincount(np.asarray(w[1]).reshape(-1), minlength=E).astype(np.float64)
        for w in want
    ]
    # a real prune: some experts unused, none of the used ones dropped
    assert all(0 < (p > 0).sum() < E for p in picked)
    prof = {i: p for i, p in enumerate(picked)}
    model = Model(make_gate)
    arenas = es.attach(
        model, tmp_path, 1.0, profile=prof, prune=0.999999, prune_mode=mode
    )
    by = {a.layer: a for a in arenas}
    assert [sorted(by[i].keep) for i in range(2)] == [
        sorted(np.flatnonzero(p).tolist()) for p in picked
    ]
    for ly, (y, inds, w) in zip(model.layers, want, strict=True):
        got = ly.mlp(x)
        mx.eval(got)
        assert (
            mx.array_equal(got[0], y)
            and mx.array_equal(got[1], inds)
            and mx.array_equal(got[2], w)
        )


@pytest.mark.parametrize(
    "make_gate", [_glm_gate, _ds_gate], ids=["glm5", "deepseek_v4"]
)
def test_modes_differ_in_what_a_dropped_pick_does(tmp_path, make_gate):
    _checkpoint(tmp_path)
    x = mx.random.normal((1, 40, D)).astype(mx.bfloat16)
    ref = Model(make_gate)
    _, inds0, w0 = ref.layers[0].mlp(x)
    mx.eval(inds0, w0)
    counts = np.bincount(np.asarray(inds0).reshape(-1), minlength=E).astype(np.float64)
    prof = {0: counts, 1: counts}
    scale = float(np.asarray(w0.sum(axis=-1)).reshape(-1)[0])
    keep = expert_policy.prune_keep(counts, 0.8, K)
    assert 0 < len(keep) < (counts > 0).sum()
    gone = np.setdiff1d(np.arange(E), keep)
    # mask: the router skips the dropped experts and its weights still sum to the router's scale (renormalized over the kept picks)
    m = Model(make_gate)
    es.attach(m, tmp_path, 1.0, profile=prof, prune=0.8, prune_mode="mask")
    _, mi, mw = m.layers[0].mlp(x)
    assert not set(np.asarray(mi).reshape(-1).tolist()) & set(gone.tolist())
    assert np.allclose(np.asarray(mw.sum(axis=-1)), scale, atol=1e-4)
    # alias: the router is unchanged (same picks and weights); the arena runs the stand-in for a dropped pick
    a = Model(make_gate)
    arenas = es.attach(a, tmp_path, 1.0, profile=prof, prune=0.8, prune_mode="alias")
    _, ai, aw = a.layers[0].mlp(x)
    assert mx.array_equal(ai, inds0) and mx.array_equal(aw, w0)
    arena0 = {x.layer: x for x in arenas}[0]
    assert sorted(arena0.keep) == keep
    table = np.asarray(arena0.alias)
    assert set(table[gone].tolist()) <= set(keep) and (table[keep] == keep).all()
    for e in gone:  # the stand-in is the kept expert with the closest router row
        rows = np.asarray(a.layers[0].mlp.gate.weight)
        rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        assert table[e] == keep[int(np.argmax(rows[keep] @ rows[e]))]
    # skip: the router is unchanged and a dropped pick adds nothing (its weight is lost)
    k = Model(make_gate)
    es.attach(k, tmp_path, 1.0, profile=prof, prune=0.8, prune_mode="skip")
    got, ki, kw = k.layers[0].mlp(x)
    assert mx.array_equal(ki, inds0) and mx.array_equal(kw, w0)
    full = ref.layers[0].mlp.switch_mlp(x, inds0).astype(mx.float32)
    live = mx.array(~np.isin(np.asarray(inds0), gone)).astype(mx.float32)
    want = (full * (w0 * live)[..., None]).sum(axis=-2)
    assert np.allclose(np.asarray(got), np.asarray(want), atol=2e-2, rtol=2e-2)
    # a real drop
    assert not np.allclose(
        np.asarray(got), np.asarray(ref.layers[0].mlp(x)[0]), atol=2e-2
    )
    with pytest.raises(es.StreamError, match="mask, alias or skip"):
        es.attach(
            Model(make_gate), tmp_path, 1.0, profile=prof, prune=0.8, prune_mode="merge"
        )


def test_alias_nearest_is_pure_and_identity_on_kept():
    rows = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0], [0.1, 0.9], [-1.0, 0]])
    out = expert_policy.alias_nearest(rows, [0, 2])
    assert out.tolist() == [0, 0, 2, 2, 2]
    assert expert_policy.alias_nearest(rows, list(range(5))).tolist() == list(range(5))


@pytest.mark.parametrize(
    ("attr", "value", "why"),
    [
        ("n_group", 2, "group-limited"),
        ("bias_vl", mx.zeros((E,)), "vision"),
        ("norm_topk_prob", False, "norm_topk_prob"),
    ],
)
def test_mask_mode_fails_closed_on_routers_it_cannot_renormalize(
    tmp_path, attr, value, why
):
    _checkpoint(tmp_path)
    m = Model(_glm_gate)
    setattr(m.layers[0].mlp.gate, attr, value)
    prof = {0: np.array([9.0, 5, 3, 2, 1, 1] + [0.1] * (E - 6)), 1: np.ones(E)}
    with pytest.raises(es.StreamError, match=why):
        es.attach(m, tmp_path, 1.0, profile=prof, prune=0.7, prune_mode="mask")
    # the stand-in modes do not depend on the router
    es.attach(m, tmp_path, 1.0, profile=prof, prune=0.7, prune_mode="alias")


def test_a_router_that_ignores_the_mask_is_refused_and_a_hash_layer_stays_whole(
    tmp_path,
):
    _checkpoint(tmp_path)

    class Leaky(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = K
            self.weight = mx.random.normal((E, D))
            self.e_score_correction_bias = mx.zeros((E,))

        def __call__(self, x):  # picks by raw score, never reads the bias
            inds = mx.argpartition(
                -(x @ self.weight.T).astype(mx.float32), kth=K - 1, axis=-1
            )[..., :K]
            return inds, mx.ones(inds.shape) / K

    m = Model(_glm_gate)
    m.layers[0].mlp.gate = Leaky()
    prof = {0: np.array([9.0, 5, 3, 2, 1, 1] + [0.1] * (E - 6)), 1: np.ones(E) * 10}
    with pytest.raises(es.StreamError, match="still picks"):
        es.attach(m, tmp_path, 1.0, profile=prof, prune=0.7)
    h = Model(_glm_gate)
    # hash routing: by token id, no score to mask
    h.layers[0].mlp.gate.tid2eid = mx.zeros((8, K), dtype=mx.int32)
    arenas = {a.layer: a for a in es.attach(h, tmp_path, 1.0, profile=prof, prune=0.7)}
    assert arenas[0].keep is None and arenas[1].keep is not None


def test_a_pruned_arena_refuses_a_routed_pruned_expert(tmp_path):
    _checkpoint(tmp_path)
    prof = {0: np.array([9.0, 5, 3, 2, 1, 1] + [0.1] * (E - 6)), 1: np.ones(E)}
    arenas = {
        a.layer: a
        for a in es.attach(Model(_glm_gate), tmp_path, 1.0, profile=prof, prune=0.7)
    }
    gone = sorted(set(range(E)) - set(arenas[0].keep))[0]
    with pytest.raises(es.StreamError, match="pruned experts"):
        arenas[0].ensure([arenas[0].keep[0], gone])


def test_admission_counts_the_routers_top_k_floor_and_leaves_hash_layers_whole(
    tmp_path, monkeypatch
):
    import json

    _checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps({"num_experts_per_tok": K, "num_hash_layers": 1})
    )
    prof = {
        0: np.array([50.0, 30, 10, 5, 3, 1, 1, 0] + [0] * (E - 8)),
        1: np.array([50.0, 30, 10, 5, 3, 1, 1, 0] + [0] * (E - 8)),
    }
    monkeypatch.setattr(expert_policy, "load_profile", lambda *_a, **_k: prof)
    sizes = es.kept_sizes(tmp_path, 0.9)
    # layer 0 hash-routed: whole; layer 1: 3 experts cover 0.9, the floor lifts it to top-k
    assert sizes[0] == E and sizes[1] == K
