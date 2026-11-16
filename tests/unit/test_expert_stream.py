"""Streamed experts equal resident experts bit for bit (SwitchGLU over an arena vs the stacked tensors)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from yunshu_engine import expert_stream as es

E, D, H, K = 16, 64, 64, 4


class Layer(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.switch_mlp = switch


class Model(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.layers = [Layer(switch)]


def _build(tmp_path, bits=4):
    mx.random.seed(7)
    sw = SwitchGLU(D, H, E)
    nn.quantize(sw, group_size=64, bits=bits)
    mx.eval(sw.parameters())
    flat = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj)
        for kind in ("weight", "scales", "biases"):
            flat[f"model.layers.0.mlp.switch_mlp.{proj}.{kind}"] = getattr(mod, kind)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    return sw


def _routes(t, seed):
    r = np.random.RandomState(seed)
    return mx.array(np.stack([r.permutation(E)[:K] for _ in range(t)]).astype(np.uint32))


@pytest.mark.parametrize("slots", [4, 6, 16])
@pytest.mark.parametrize("tokens", [1, 3, 40])
def test_streamed_equals_resident(tmp_path, slots, tokens):
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arenas = es.attach(Model(streamed), tmp_path, slots)
    for step in range(4):
        x = mx.random.normal((1, tokens, D)).astype(mx.bfloat16)
        inds = _routes(tokens, step)[None]
        want = resident(x, inds)
        got = es.StreamedSwitch(streamed, arenas[0])(x, inds)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"slots={slots} tokens={tokens} step={step}"
    assert arenas[0].misses > 0


def _build_streamed(tmp_path):
    # a second copy with identical parameters whose stacked weights stand in for the lazily loaded ones
    mx.random.seed(7)
    sw = SwitchGLU(D, H, E)
    nn.quantize(sw, group_size=64, bits=4)
    mx.eval(sw.parameters())
    return sw


def test_short_read_raises(tmp_path):
    _build(tmp_path)
    files = es.ExpertFiles(tmp_path)
    sl = files.layers[0][("gate_proj", "weight")]
    files.layers[0][("gate_proj", "weight")] = es.Slice(sl.path, sl.offset, sl.nbytes * 10**6, sl.shape, sl.dtype)
    with pytest.raises(es.StreamError):
        files.read(0, [E - 1])


def _arena(tmp_path, slots):
    _build(tmp_path)
    return es.LayerArena(es.ExpertFiles(tmp_path), 0, slots, _build_streamed(tmp_path))


def _fail_read(arena, calls):
    def read(layer, experts):
        calls.append(list(experts))
        raise OSError("injected read failure")

    arena.files.read = read


def test_failed_read_publishes_no_mapping(tmp_path):
    arena = _arena(tmp_path, slots=2)
    calls = []
    _fail_read(arena, calls)
    with pytest.raises(OSError):
        arena.ensure([3])
    assert 3 not in arena.slot_of
    # the next call must read again instead of hitting a slot that holds nothing for expert 3
    del arena.files.read
    arena.ensure([3])
    assert calls == [[3]]
    assert 3 in arena.slot_of


def test_failed_read_keeps_old_mapping_intact(tmp_path):
    arena = _arena(tmp_path, slots=2)
    arena.ensure([0, 1])
    before = dict(arena.slot_of)
    calls = []
    _fail_read(arena, calls)
    with pytest.raises(OSError):
        arena.ensure([2])  # would evict expert 0 if the eviction were published early
    assert dict(arena.slot_of) == before
    assert arena.evictions == 0
    del arena.files.read
    assert arena.ensure([0, 1]) == before


def test_failed_write_unmaps_evicted_experts(tmp_path):
    arena = _arena(tmp_path, slots=2)
    arena.ensure([0, 1])
    real_write = arena._write

    def broken(targets, data):
        real_write(targets, data)  # the write lands partially ...
        raise OSError("injected write failure")  # ... and then fails

    arena._write = broken
    with pytest.raises(OSError):
        arena.ensure([2])
    assert 2 not in arena.slot_of
    assert 0 not in arena.slot_of  # its slot may now hold expert 2's bytes: it must not be served
    assert sorted(arena.free) == sorted(set(range(2)) - set(arena.slot_of.values()))
    del arena._write
    arena.ensure([0, 2])
    assert set(arena.slot_of) == {0, 2}


def test_streamed_switch_hides_expert_projections():
    """Callers that probe a switch for its projections (verifier _switch_glu, fused kernels) must fall back to the call."""
    sw = es.StreamedSwitch(object(), None)
    for name in ("up_proj", "gate_proj", "down_proj", "gate_up_proj", "activation"):
        assert not hasattr(sw, name)


def test_full_arena_is_preloaded_and_warm(tmp_path):
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arena = es.attach(Model(streamed), tmp_path, E)[0]
    assert arena.warm and arena.misses == E  # all experts loaded at attach
    x = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
    inds = _routes(3, 1)[None]
    got = es.StreamedSwitch(streamed, arena)(x, inds)
    assert mx.array_equal(resident(x, inds), got) and arena.misses == E


def test_packed_records_read_identically(tmp_path):
    _build(tmp_path)
    plain = es.ExpertFiles(tmp_path)
    want = plain.read(0, [3, 11, 0])
    plain.close()
    es.pack(tmp_path)
    packed = es.ExpertFiles(tmp_path)
    assert 0 in packed.packed
    got = packed.read(0, [3, 11, 0])
    packed.close()
    assert want.keys() == got.keys() and all(np.array_equal(want[k], got[k]) for k in want)


def test_streamed_bytes_counts_only_the_experts_left_on_disk(tmp_path):
    _build(tmp_path)
    f = es.ExpertFiles(tmp_path)
    per = f.expert_bytes(0)
    f.close()
    assert es.streamed_bytes(tmp_path, 0.5) == (E - E // 2) * per
    assert es.streamed_bytes(tmp_path, 0.0) == 0 and es.streamed_bytes(tmp_path, 1.0) == 0


def test_over_capacity_step_runs_the_resident_call_on_staged_experts(tmp_path):
    """A step whose experts do not fit the arena is one resident call on the layer's staged stack: same bits."""
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arenas = es.attach(Model(streamed), tmp_path, 6)
    sw = es.StreamedSwitch(streamed, arenas[0])
    staged = []
    real = es.StreamedSwitch._staged
    es.StreamedSwitch._staged = lambda self, x, inds, d: staged.append(len(d)) or real(self, x, inds, d)
    try:
        for tokens in (3, 40, 3):
            x = mx.random.normal((1, tokens, D)).astype(mx.bfloat16)
            inds = _routes(tokens, tokens)[None]
            want = resident(x, inds)
            got = sw(x, inds)
            mx.eval(want, got)
            assert mx.array_equal(want, got), f"tokens={tokens}"
        assert staged and all(n > 6 for n in staged)
    finally:
        es.StreamedSwitch._staged = real
    # the arena's own weights are back in place after staging
    assert streamed.gate_proj.weight.shape[0] == 6


def test_streamed_switch_has_no_alternate_expert_call():
    """The streamed call reaches experts only through ``self.inner`` (the resident SwitchGLU call)."""
    import inspect

    src = inspect.getsource(es.StreamedSwitch)
    for banned in ("np.isin", "mx.where", "gather_qmm", "zeros_like", "do_sort", "_gather_sort"):
        assert banned not in src, banned
    assert src.count("self.inner(") == 3  # warm, fits the arena, staged


def test_slim_keeps_every_expert_in_the_pack_only(tmp_path):
    """After pack + slim the shards hold no routed experts, yet the layout, reads and placeholders come from the pack."""
    import json

    resident = _build(tmp_path)
    plain = es.ExpertFiles(tmp_path)
    want = plain.read(0, [2, 9, 15], packed=False)
    full = plain.expert_bytes(0) * E
    plain.close()
    es.pack(tmp_path)
    before = (tmp_path / "model.safetensors").stat().st_size
    out = es.slim(tmp_path)
    assert out["layers"] == 1 and out["freed_bytes"] >= full and not (tmp_path / "model.safetensors").exists()
    files = es.ExpertFiles(tmp_path)
    assert not files.in_shards and files.slim and files.num_experts[0] == E
    got = files.read(0, [2, 9, 15])
    files.close()
    assert all(np.array_equal(want[k], got[k]) for k in want)
    # the model's parameter names before quantization: only a ``weight`` per projection
    names = [f"model.layers.0.mlp.switch_mlp.{p}.weight" for p in es._PROJS] + ["model.layers.0.mlp.gate.weight"]
    ph = es.placeholders(tmp_path, names)
    assert len(ph) == 9 and ph["model.layers.0.mlp.switch_mlp.gate_proj.scales"].shape[0] == E
    assert es.weights_delta(tmp_path, 0.5) == (E // 2) * es.ExpertFiles(tmp_path).expert_bytes(0)
    assert before > full


def test_estream_setting_is_automatic_by_default_and_changes_nothing_when_off():
    """YUNSHU_ESTREAM_RESIDENT unset is automatic (-1): it streams only when the weights do not fit; off adds nothing."""
    from yunshu_engine import settings

    assert float(settings.get("YUNSHU_ESTREAM_RESIDENT")) == -1.0
    assert es.weights_delta("/nonexistent", 0.0) == 0 and es.weights_delta("/nonexistent", 1.0) == 0


def test_auto_resident_streams_only_when_weights_plus_context_do_not_fit(tmp_path):
    _build(tmp_path)
    f = es.ExpertFiles(tmp_path)
    experts = E * f.expert_bytes(0)
    f.close()
    gib = 1 << 30
    fixed = 3 * gib  # non-expert weights the shards hold besides the experts
    weights = experts + fixed
    # fits: nothing streams
    assert es.auto_resident(tmp_path, weights, weights + 10 * gib, 0, 0, 0, working=gib) == 0.0
    # the KV of the context takes the room: stream the share that fits
    kv = 1000  # bytes per token
    total = fixed + experts // 2 + 2 * gib  # room for about half of the experts after working set and context KV
    r = es.auto_resident(tmp_path, weights, total, 0, kv, 2 * gib // kv, working=0)
    assert 0.4 <= r <= 0.5
    # nothing fits even with the floor: the floor comes back and the admission check refuses with the numbers
    assert es.auto_resident(tmp_path, weights, fixed, 0, 0, 0, working=0) == es.MIN_RESIDENT
    # a checkpoint without stackable experts is left alone
    assert es.auto_resident(tmp_path / "missing", 10 * gib, gib, 0, 0, 0) == 0.0


def test_pack_is_a_sibling_directory_found_automatically(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    _build(model)
    es.pack(model)
    assert es.pack_dir(model) == tmp_path / "model.estream-pack"
    assert not (model / es.PACK_DIR).exists()  # the checkpoint's own folder is untouched
    files = es.ExpertFiles(model)
    assert 0 in files.packed
    files.close()
