"""Streamed experts equal resident experts bit for bit (SwitchGLU over an arena vs the stacked tensors)."""

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from tests.support.expert_stream_support import (  # noqa: F401,F811
    D,
    E,
    H,
    K,
    Layer,
    Model,
    _build,
    _build_streamed,
)
from yunshu_engine import expert_stream as es


def _routes(t, seed):
    r = np.random.RandomState(seed)
    return mx.array(
        np.stack([r.permutation(E)[:K] for _ in range(t)]).astype(np.uint32)
    )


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
    # a full arena was filled at attach: no traffic misses
    assert (arenas[0].misses > 0) == (slots < E)


def test_short_read_raises(tmp_path):
    _build(tmp_path)
    files = es.ExpertFiles(tmp_path)
    for key, sl in list(
        files.layers[0].items()
    ):  # every tensor now starts past the end of the file
        files.layers[0][key] = es.Slice(
            sl.path, os.path.getsize(sl.path) + 4096, sl.nbytes, sl.shape, sl.dtype
        )
    with pytest.raises(es.StreamError, match="past the end"):
        files.read_rows(0, [E - 1])


def _arena(tmp_path, slots):
    _build(tmp_path)
    return es.LayerArena(es.ExpertFiles(tmp_path), 0, slots, _build_streamed(tmp_path))


def _fail_read(arena, calls):
    def read_into(layer, experts, dests):
        calls.append(list(experts))
        raise OSError("injected read failure")

    arena.files.read_into = read_into


def test_failed_read_publishes_no_mapping(tmp_path):
    arena = _arena(tmp_path, slots=2)
    calls = []
    _fail_read(arena, calls)
    with pytest.raises(OSError):
        arena.ensure([3])
    assert 3 not in arena.slot_of
    # the next call must read again instead of hitting a slot that holds nothing for expert 3
    del arena.files.read_into
    arena.ensure([3])
    assert calls == [[3]]
    assert 3 in arena.slot_of


def test_failed_read_unmaps_the_evicted_experts(tmp_path):
    arena = _arena(tmp_path, slots=2)
    arena.ensure([0, 1])
    calls = []
    _fail_read(arena, calls)
    with pytest.raises(OSError):
        arena.ensure(
            [2]
        )  # loads in place over expert 0's slot: a failed load may have half-filled it
    assert (
        2 not in arena.slot_of and 0 not in arena.slot_of
    )  # so expert 0 must not be served from it
    assert 1 in arena.slot_of and arena.evictions == 0
    assert sorted(arena.free) == sorted(set(range(2)) - set(arena.slot_of.values()))
    del arena.files.read_into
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
    assert arena.warm and len(arena.slot_of) == E  # all experts loaded at attach
    assert arena.misses == 0 and arena.bytes_read == 0  # the fill is not traffic
    x = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
    inds = _routes(3, 1)[None]
    got = es.StreamedSwitch(streamed, arena)(x, inds)
    assert mx.array_equal(resident(x, inds), got) and arena.misses == 0


def test_streamed_bytes_counts_only_the_experts_left_on_disk(tmp_path):
    _build(tmp_path)
    f = es.ExpertFiles(tmp_path)
    per = f.expert_bytes(0)
    f.close()
    assert es.streamed_bytes(tmp_path, 0.5) == (E - E // 2) * per
    assert (
        es.streamed_bytes(tmp_path, 0.0) == 0 and es.streamed_bytes(tmp_path, 1.0) == 0
    )


def test_over_capacity_step_runs_the_resident_call_on_staged_experts(tmp_path):
    """A step whose experts do not fit the arena is one resident call on the layer's staged stack: same bits."""
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arenas = es.attach(Model(streamed), tmp_path, 6)
    sw = es.StreamedSwitch(streamed, arenas[0])
    staged = []
    real = es.StreamedSwitch._staged
    es.StreamedSwitch._staged = lambda self, x, inds, d: (
        staged.append(len(d)) or real(self, x, inds, d)
    )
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


def test_streamed_switch_has_no_alternate_expert_call(tmp_path):
    """The streamed call reaches experts only through ``inner`` (the resident SwitchGLU call): exactly one call per step, on
    each of the three paths (warm arena, fits the arena, staged over capacity)."""
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)

    class Counting:
        calls = 0

        def __init__(self, inner):
            self.inner = inner

        def __call__(self, x, inds):
            Counting.calls += 1
            return self.inner(x, inds)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    arena = es.attach(Model(streamed), tmp_path, 6)[0]
    sw = es.StreamedSwitch(Counting(streamed), arena)
    for tokens in (1, 3, 40):  # 40 tokens touch more experts than the arena holds
        x = mx.random.normal((1, tokens, D)).astype(mx.bfloat16)
        inds = _routes(tokens, tokens)[None]
        want = resident(x, inds)
        Counting.calls = 0
        got = sw(x, inds)
        mx.eval(want, got)
        assert Counting.calls == 1, tokens
        assert mx.array_equal(want, got), tokens
    streamed_full = _build_streamed(tmp_path)
    full = es.attach(Model(streamed_full), tmp_path, E)[0]  # preloaded: the warm path
    Counting.calls = 0
    sw = es.StreamedSwitch(Counting(streamed_full), full)
    sw(x, inds)
    assert Counting.calls == 1


def test_estream_setting_is_automatic_by_default_and_changes_nothing_when_off():
    """YUNSHU_ESTREAM_RESIDENT unset is automatic (-1): it streams only when the weights do not fit; off adds nothing."""
    from yunshu_engine import settings

    assert float(settings.get("YUNSHU_ESTREAM_RESIDENT")) == -1.0
    assert (
        es.weights_delta("/nonexistent", 0.0) == 0
        and es.weights_delta("/nonexistent", 1.0) == 0
    )


# GLM-5.3-Flash geometry (config.json): 45 layers, 64 heads, 4096 hidden, small MLA KV
GLM_LIKE = {
    "text_config": {
        "num_hidden_layers": 45,
        "num_attention_heads": 64,
        "hidden_size": 4096,
        "num_key_value_heads": 1,
        "head_dim": 192,
        "full_attention_interval": 4,
    }
}


def test_auto_share_fits_the_admission_gates_limit_at_a_108_gib_working_set():
    """The plan reads the gate's limit and estimate: weights + the planned context + working set + reserve stay
    under the 108 GiB working set (not the 128 GiB the machine has). The first planner used the machine memory and
    the KV alone, kept 83 percent resident and swapped 93 GB."""
    from yunshu_engine import memory_admission as ma

    gib = ma.GIB
    plan = ma.plan_resident(
        GLM_LIKE,
        weights_bytes=int(102.7 * gib),
        experts_bytes=int(87.7 * gib),
        total_bytes=128 * gib,
        working_set=108 * gib,
        ceiling_gb=None,
        reserve_bytes=int(6.4 * gib),
        context_tokens=131072,
        apc_bytes=5 * gib,
    )
    assert plan.limit == 108 * gib == ma.gate_limit(None, 108 * gib)
    assert 0.1 <= plan.share < 0.83
    assert (
        plan.used <= plan.limit and plan.limit - plan.used < 2 * gib
    )  # fits, and keeps no more than it must
    assert "headroom" in plan.describe()
    # a short context fits fully resident: no streaming
    short = ma.plan_resident(
        GLM_LIKE,
        weights_bytes=int(60 * gib),
        experts_bytes=int(50 * gib),
        total_bytes=128 * gib,
        working_set=108 * gib,
        ceiling_gb=None,
        reserve_bytes=int(6.4 * gib),
        context_tokens=32768,
    )
    assert short.share == 0.0
    # the user's ceiling lowers the limit the same way it lowers the gate's
    capped = ma.plan_resident(
        GLM_LIKE,
        weights_bytes=int(102.7 * gib),
        experts_bytes=int(87.7 * gib),
        total_bytes=128 * gib,
        working_set=108 * gib,
        ceiling_gb=96,
        reserve_bytes=int(6.4 * gib),
        context_tokens=131072,
    )
    assert capped.limit == 96 * gib and capped.share < plan.share
    # nothing to stream: the plan never streams
    assert (
        ma.plan_resident(
            GLM_LIKE,
            weights_bytes=200 * gib,
            experts_bytes=0,
            total_bytes=128 * gib,
            working_set=108 * gib,
            ceiling_gb=None,
            reserve_bytes=0,
            context_tokens=8192,
        ).share
        == 0.0
    )


def test_experts_total_counts_the_stacked_experts(tmp_path):
    _build(tmp_path)
    f = es.ExpertFiles(tmp_path)
    want = E * f.expert_bytes(0)
    f.close()
    assert (
        es.experts_total(tmp_path) == want
        and es.experts_total(tmp_path / "missing") == 0
    )


def test_recorder_sees_the_host_picks_of_every_call(tmp_path):
    """The optional ``recorder`` of an arena gets each layer call's expert ids: what the offline replay is fed."""
    streamed = _build_streamed(tmp_path)
    _build(tmp_path)
    arena = es.attach(Model(streamed), tmp_path, 8)[0]
    seen = []
    arena.recorder = lambda layer, host: seen.append((layer, host.shape))
    sw = es.StreamedSwitch(streamed, arena)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    sw(x, _routes(1, 3)[None])
    assert seen == [(0, (1, K))]


def test_dry_run_reads_no_expert_and_keeps_shapes(tmp_path):
    """The load-time memory probes run the forward in dry mode: no read, no host sync, same shapes; the normal call after
    it reads again."""
    arena = _arena(tmp_path, slots=4)
    sw = es.StreamedSwitch(_build_streamed(tmp_path), arena)
    x = mx.random.normal((1, 40, D)).astype(mx.bfloat16)
    inds = _routes(40, 1)[None]  # 40 tokens: more experts than the 4 slots
    calls = []
    _fail_read(arena, calls)
    with es.dry_run([arena]):
        out = sw(x, inds)
        mx.eval(out)
        assert [c for c in arena.chunks(inds[0])] == [(0, 40)]
    assert out.shape == (1, 40, K, D)
    assert calls == [] and arena.bytes_read == 0 and arena.misses == 0
    assert not arena.dry
    del arena.files.read_into
    mx.eval(sw(x, inds))
    assert arena.misses > 0


# ---- layer-major prefill: the spans of one prompt run layer by layer, each layer's experts read once ----

LAYERS, SPAN = 3, 8


class _Block(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.wq, self.wk, self.wv, self.wo = (
            nn.Linear(D, D, bias=False) for _ in range(4)
        )
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(D, E, bias=False)
        self.mlp.switch_mlp = switch
        self.mlp.top_k = K

    def __call__(self, h, cache):
        from mlx_lm.models.base import create_attention_mask

        q, k, v = (w(h)[:, None] for w in (self.wq, self.wk, self.wv))
        k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=D**-0.5, mask=create_attention_mask(h, cache)
        )
        h = h + self.wo(out[:, 0])
        scores = self.mlp.gate(h)
        inds = mx.argpartition(-scores, K - 1, axis=-1)[..., :K]
        w = mx.softmax(mx.take_along_axis(scores, inds, axis=-1), axis=-1)
        return h + (self.mlp.switch_mlp(h, inds) * w[..., None]).sum(-2)


class _Stack(nn.Module):
    def __init__(self, switches):
        super().__init__()
        self.layers = [_Block(s) for s in switches]

    def __call__(self, x, caches):
        for blk, c in zip(self.layers, caches, strict=True):
            x = blk(x, c)
        return x


def _stack_model(tmp_path, save=False):
    switches, flat = [], {}
    for i in range(LAYERS):
        mx.random.seed(100 + i)
        sw = SwitchGLU(D, H, E)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        switches.append(sw)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for kind in ("weight", "scales", "biases"):
                flat[f"model.layers.{i}.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                    getattr(sw, proj), kind
                )
    if save:
        mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    mx.random.seed(5)
    model = _Stack(switches)
    mx.eval(model.parameters())
    return model


def _prefill(model, chunks, layer_major):
    from mlx_lm.models.cache import KVCache

    caches = [KVCache() for _ in model.layers]
    if layer_major:
        outs = es.layer_major([lambda x=x: model(x, caches) for x in chunks])
    else:
        outs = [model(x, caches) for x in chunks]
    mx.eval(outs, [c.keys for c in caches])
    return outs, caches


def _count_reads(arenas):
    calls = []
    files = arenas[0].files
    orig = files.read_into
    files.read_into = lambda layer, experts, dests: (
        calls.append(layer),
        orig(layer, experts, dests),
    )[1]
    return calls


@pytest.mark.parametrize("slots", [4, 11])
def test_layer_major_prefill_equals_span_by_span_and_resident(tmp_path, slots):
    mx.random.seed(11)
    chunks = [mx.random.normal((1, SPAN, D)) for _ in range(5)]
    want, want_caches = _prefill(
        _stack_model(tmp_path, save=True), chunks, layer_major=False
    )
    streamed = _stack_model(tmp_path)
    arenas = es.attach(streamed, tmp_path, slots)
    es_calls = _count_reads(arenas)
    span_major, _ = _prefill(streamed, chunks, layer_major=False)
    span_reads = len(es_calls)
    es_calls.clear()
    before = dict(es.LAYER_MAJOR)
    got, caches = _prefill(streamed, chunks, layer_major=True)
    assert es.LAYER_MAJOR["steps"] == before["steps"] + 1 and es.LAYER_MAJOR[
        "spans"
    ] == before["spans"] + len(chunks)
    assert (
        es.LAYER_MAJOR["stacks"] > before["stacks"]
    )  # engaged: layer stacks were built for the shared reads
    for w, a, b in zip(want, span_major, got, strict=True):
        assert mx.array_equal(w, a) and mx.array_equal(w, b)
    for wc, c in zip(want_caches, caches, strict=True):
        assert (
            mx.array_equal(wc.keys[..., : wc.offset, :], c.keys[..., : c.offset, :])
            and c.offset == len(chunks) * SPAN
        )
    # every layer's experts were read once for the whole prompt, not once per span
    assert sorted(es_calls) == sorted(set(es_calls)) and len(es_calls) <= LAYERS
    assert span_reads > len(es_calls)


def test_layer_major_failure_unwinds_every_span(tmp_path):
    mx.random.seed(11)
    chunks = [mx.random.normal((1, SPAN, D)) for _ in range(3)]
    _stack_model(tmp_path, save=True)
    streamed = _stack_model(tmp_path)
    arenas = es.attach(streamed, tmp_path, 4)
    arenas[0].files.read_into = lambda *a, **k: (_ for _ in ()).throw(
        OSError("injected")
    )
    with pytest.raises(OSError):
        _prefill(streamed, chunks, layer_major=True)
    assert es._RUN is None
    # the staged tensors were put back: the model still runs span by span once reads work again
    del arenas[0].files.read_into
    _prefill(streamed, chunks, layer_major=False)


class _MixedStack(_Stack):
    """Even layers keep a recurrent state (an ArraysCache sum of the tokens seen), odd layers a KV cache."""

    def __init__(self, switches):
        super().__init__(switches)

    def __call__(self, x, caches):
        from mlx_vlm.models.cache import ArraysCache

        for _i, (blk, c) in enumerate(zip(self.layers, caches, strict=True)):
            if isinstance(c, ArraysCache):
                prev = c[0]
                s = (
                    x.sum(axis=1, keepdims=True)
                    if prev is None
                    else prev + x.sum(axis=1, keepdims=True)
                )
                c[0] = s
                x = x + 0.01 * s
                scores = blk.mlp.gate(x)
                inds = mx.argpartition(-scores, K - 1, axis=-1)[..., :K]
                w = mx.softmax(mx.take_along_axis(scores, inds, axis=-1), axis=-1)
                x = x + (blk.mlp.switch_mlp(x, inds) * w[..., None]).sum(-2)
            else:
                x = blk(x, c)
        return x


def _mixed_caches(n):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    return [ArraysCache(size=1) if i % 2 == 0 else KVCache() for i in range(n)]


def _state_of(c):
    from mlx_vlm.models.cache import ArraysCache

    if isinstance(c, ArraysCache):
        return [mx.array(c[0])]
    return [
        mx.array(c.keys[..., : c.offset, :]),
        mx.array(c.values[..., : c.offset, :]),
    ]


def test_layer_major_taps_snapshot_every_layer_at_each_span_end(tmp_path):
    """A checkpoint inside a layer-major pass is assembled from per-layer snapshots taken as the span passes each layer
    (KV and recurrent state): bit-equal to the caches a span-by-span prefill holds right after that span."""
    from mlx_vlm.apc_adapters import clone_cache_entry

    mx.random.seed(11)
    chunks = [mx.random.normal((1, SPAN, D)) for _ in range(4)]
    model = _MixedStack(
        _stack_model(tmp_path, save=True).layers
        and [b.mlp.switch_mlp for b in _stack_model(tmp_path).layers]
    )
    ref_caches = _mixed_caches(LAYERS)
    want, want_out = (
        [],
        [],
    )  # per span: per layer state right after that span, and the span's output
    for x in chunks:
        want_out.append(model(x, ref_caches))
        want.append([_state_of(c) for c in ref_caches])
        mx.eval(want_out[-1], [a for layer in want[-1] for a in layer])
    streamed = _MixedStack([b.mlp.switch_mlp for b in _stack_model(tmp_path).layers])
    es.attach(streamed, tmp_path, 4)
    caches = _mixed_caches(LAYERS)
    snaps = [[None] * LAYERS for _ in chunks]

    def tap_for(k):
        def tap(lo, hi):
            last = LAYERS - 1 if hi is None else hi
            for i in range(lo, last + 1):
                snaps[k][i] = clone_cache_entry(
                    caches[i], min_capacity_tokens=None, eval_targets=[]
                )
                mx.eval(_state_of(snaps[k][i]))

        return tap

    es.layer_major(
        [lambda x=x: streamed(x, caches) for x in chunks],
        [tap_for(k) for k in range(len(chunks))],
    )
    for k in range(len(chunks)):
        for i in range(LAYERS):
            assert snaps[k][i] is not None, (k, i)
            for a, b in zip(want[k][i], _state_of(snaps[k][i]), strict=True):
                assert mx.array_equal(a, b), f"span {k} layer {i}"
    # a checkpoint assembled from the snapshots restores like the span-by-span one: continuing from an interior
    # span's snapshot gives the outputs of the spans after it exactly
    for k in range(len(chunks) - 1):
        restored = [snaps[k][i] for i in range(LAYERS)]
        for j in range(k + 1, len(chunks)):
            got = streamed(chunks[j], restored)
            mx.eval(got)
            assert mx.array_equal(got, want_out[j]), (
                f"restore at span {k}, continue span {j}"
            )


def _fake_driver(layers, streamed=True):
    from types import SimpleNamespace

    from yunshu_engine.round_driver.driver import RoundDriver

    drv = SimpleNamespace(
        layer=SimpleNamespace(
            name="generic",
            caps=SimpleNamespace(upstream_rows=True),
            apc_view=lambda c: c,
        ),
        dflash=None,
        _streamed=streamed,
        lm=SimpleNamespace(model=SimpleNamespace(layers=[None] * layers)),
    )
    drv._can_snapshot = lambda row: RoundDriver._can_snapshot(drv, row)
    return drv, RoundDriver._ckpt_inline


def _fake_row(cache):
    from types import SimpleNamespace

    req = SimpleNamespace(
        embeds=None, position_ids=None, prompt_logprobs=None, cache_store=True
    )
    return SimpleNamespace(cache=cache, mtp_cache=None, req=req, snap_ok=None)


def test_a_cache_without_a_snapshot_form_keeps_the_step_ending_rule(monkeypatch):
    """No checkpoint is ever lost: a row with a cache type APC cannot clone is not run with checkpoints inside a step
    (it keeps the step-ending rule, counted), while ordinary KV / recurrent caches are."""
    from mlx_vlm.models.cache import ArraysCache, KVCache

    drv, inline = _fake_driver(3)
    ok = _fake_row([KVCache(), ArraysCache(size=1), KVCache()])
    assert inline(drv, ok) is True and ok.snap_ok is True

    class Opaque:
        pass

    before = es.LAYER_MAJOR["fallback_rows"]
    bad = _fake_row([KVCache(), Opaque(), KVCache()])
    assert inline(drv, bad) is False and bad.snap_ok is False
    assert es.LAYER_MAJOR["fallback_rows"] == before + 1
    assert (
        inline(drv, bad) is False and es.LAYER_MAJOR["fallback_rows"] == before + 1
    )  # decided once per row
    short = _fake_row([KVCache(), KVCache()])  # not one cache per decoder layer
    assert inline(drv, short) is False


def test_admission_estimate_counts_the_checkpoint_snapshots():
    from yunshu_engine import memory_admission as ma

    kv, fixed = 12 * 1024, 150 << 20
    gate = ma.MemoryGate(kv_per_token=kv, act_per_token=0)
    base = gate.estimate(65536, 0)
    assert gate.snapshot_bytes(65536) == 0  # not streaming: no term
    gate.ckpt_per_token, gate.ckpt_fixed, gate.ckpt_spans = kv, fixed, 7
    assert gate.snapshot_bytes(65536) == 7 * (
        65536 * kv + fixed
    )  # one copy per interior checkpoint a step holds
    assert gate.estimate(65536, 0) - base == gate.snapshot_bytes(65536)
    assert (
        gate.snapshot_bytes(3000) == 1 * (3000 * kv + fixed)
        and gate.snapshot_bytes(1000) == 0
    )


def test_the_plan_reserves_the_snapshots_and_counts_the_recurrent_state():
    from yunshu_engine import memory_admission as ma

    cfg = {"text_config": {**GLM_LIKE["text_config"]}}
    cfg["text_config"]["linear_attn_config"] = {
        "num_heads": 64,
        "head_dim": 128,
        "kda_layers": list(range(34)),
    }
    assert ma.recurrent_state_bytes(cfg) == 34 * 64 * 128 * 128 * 4
    assert ma.recurrent_state_bytes(GLM_LIKE) == 0
    gib = ma.GIB
    args = dict(
        weights_bytes=int(102.7 * gib),
        experts_bytes=int(87.7 * gib),
        total_bytes=128 * gib,
        working_set=108 * gib,
        ceiling_gb=None,
        reserve_bytes=int(6.4 * gib),
        context_tokens=65536,
        apc_bytes=5 * gib,
    )
    plain = ma.plan_resident(cfg, **args)
    snap = ma.plan_resident(cfg, snapshot_ckpts=True, **args)
    assert snap.context_bytes > plain.context_bytes and snap.share <= plain.share
    assert snap.used <= snap.limit


def test_layer_major_prefill_is_always_on_for_a_streamed_model_and_has_no_setting():
    """The layer-major prefill is the only streamed path (the YUNSHU_ESTREAM_LAYER_MAJOR flag was deleted 11-25: identical
    replies, cold 8K TTFT 64 s vs 217 s)."""
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine import settings

    drv, inline = _fake_driver(2)
    assert inline(drv, _fake_row([KVCache(), KVCache()])) is True
    assert "YUNSHU_ESTREAM_LAYER_MAJOR" not in settings.REGISTRY


def test_streaming_is_per_model_and_unloading_gives_the_experts_back(tmp_path):
    """Two models in one process, one streamed and one not: only the streamed one streams. The old process-global counter
    stayed true after the streamed model was unloaded, so the next (resident) model ran the streamed prefill path."""
    _build(tmp_path)
    plain = Model(_build_streamed(tmp_path))
    streamed = Model(_build_streamed(tmp_path))
    assert not es.streams(plain) and not es.streams(streamed)
    arenas = es.attach(streamed, tmp_path, 4)
    assert es.streams(streamed) and not es.streams(
        plain
    )  # the other model is untouched by the attach
    files = arenas[0].files
    es.release(arenas)  # the engine's unload
    assert all(a.files is None and not a.arrays for a in arenas)
    assert files._eio == {}  # Metal IO file handles closed
    es.release(arenas)  # idempotent
    # a model loaded after the unload is not a streamed one, whatever was attached before
    assert not es.streams(Model(_build_streamed(tmp_path)))
    assert not es.streams(object())


def test_a_resident_models_driver_never_takes_the_streamed_path(monkeypatch):
    """The round driver reads whether ITS model streams (not a process-wide flag): a resident model keeps the step-ending
    rule and the default step budget even while another model in the process streams."""
    from mlx_vlm.models.cache import KVCache

    drv, inline = _fake_driver(2, streamed=False)
    assert inline(drv, _fake_row([KVCache(), KVCache()])) is False
    drv, inline = _fake_driver(2, streamed=True)
    assert inline(drv, _fake_row([KVCache(), KVCache()])) is True


def _big_stack_model(tmp_path, layers, experts, d):
    """A layered MoE fixture whose expert stacks are large enough for the allocator's peak to show them."""
    import mlx_lm.models.switch_layers as sl

    switches, flat = [], {}
    for i in range(layers):
        mx.random.seed(300 + i)
        sw = sl.SwitchGLU(d, d, experts)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        switches.append(sw)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for kind in ("weight", "scales", "biases"):
                flat[f"model.layers.{i}.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                    getattr(sw, proj), kind
                )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    return switches


def test_layer_major_holds_at_most_two_expert_stacks(tmp_path):
    """The peak of a layer-major prefill step above what the model holds is bounded by a couple of one-layer expert stacks
    (the layer's union stack and the copy its scatter makes) and does not grow with the number of layers: a stack is
    evaluated, used by every span and dropped before the next layer reads its own."""
    d, experts, spans, span = 1024, 64, 6, 256
    grown, stack_bytes = {}, 0
    for layers in (4, 12):
        sub = tmp_path / f"l{layers}"
        sub.mkdir()
        switches = _big_stack_model(sub, layers, experts, d)

        class Blk(nn.Module):
            def __init__(self, sw):
                super().__init__()
                self.gate = nn.Linear(d, experts, bias=False)
                self.switch_mlp = sw

            def __call__(self, x):
                scores = self.gate(x)
                inds = mx.argpartition(-scores, 3, axis=-1)[..., :4]
                return x + self.switch_mlp(x, inds).mean(-2)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = []
                for sw in switches:
                    b = nn.Module()
                    b.mlp = Blk(sw)
                    b.mlp.top_k = 4
                    self.layers.append(b)

            def __call__(self, x):
                for b in self.layers:
                    x = b.mlp(x)
                return x

        mx.random.seed(2)
        net = Net()
        mx.eval(net.parameters())
        arenas = es.attach(net, sub, 0.5)
        stack_bytes = sum(
            int(np.prod((experts, *sl.shape))) * sl.dtype.size
            for sl in arenas[0].files.layers[0].values()
        )
        chunks = [mx.random.normal((1, span, d)) for _ in range(spans)]
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(es.layer_major([lambda x=x: net(x) for x in chunks]))
        grown[layers] = mx.get_peak_memory() - base
        mx.clear_cache()
        es.release(arenas)
    assert grown[12] <= 3 * stack_bytes, (
        f"{grown[12] / stack_bytes:.1f} stacks live at the peak"
    )
    assert grown[12] <= grown[4] + stack_bytes, (
        f"peak grows with the layer count: {grown[4]} -> {grown[12]} bytes"
    )


def _footprint_mib():
    """The process's physical footprint (what macOS charges it, incl. freed-but-not-returned heap), in MiB."""
    import os
    import re
    import subprocess

    out = subprocess.run(
        ["footprint", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    m = re.search(r"Footprint:\s+([\d.]+)\s*(KB|MB|GB)", out)
    assert m, out[:200]
    return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[m.group(2)]


def test_expert_reads_do_not_grow_the_process_footprint(tmp_path, capsys):
    """Reading missing experts layer after layer (the streamed prefill) must not accumulate memory: after many reads the
    process footprint stays within a bounded multiple of one read, not growing with the number of reads."""
    mx.random.seed(3)
    experts = 64
    sw = SwitchGLU(2048, 2048, experts)
    nn.quantize(sw, group_size=64, bits=4)
    mx.eval(sw.parameters())
    flat = {
        f"model.layers.0.mlp.switch_mlp.{p}.{k}": getattr(getattr(sw, p), k)
        for p in ("gate_proj", "up_proj", "down_proj")
        for k in ("weight", "scales", "biases")
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    files = es.ExpertFiles(tmp_path)
    one_read = (
        sum(files.layers[0][k].nbytes for k in files.layers[0]) * 48 / 2**20
    )  # MiB for 48 experts
    picks = list(range(48))
    files.read_rows(
        0,
        picks,
        # the one reader (Metal IO into fresh rows); warm-up so its queue and buffers exist
    )
    base = _footprint_mib()
    grown = []
    for i in range(30):
        rows = files.read_rows(0, picks)
        mx.eval(list(rows.values()))
        del rows
        if i % 10 == 9:
            grown.append(_footprint_mib() - base)
    with capsys.disabled():
        print(
            f"\nREADFP one_read={one_read:.0f} MiB footprint growth after 10/20/30 reads: {[round(g) for g in grown]} MiB"
        )
    assert grown[-1] <= 2.5 * one_read, (
        f"footprint grew {grown[-1]:.0f} MiB after 30 reads of {one_read:.0f} MiB"
    )
    files.close()


def test_profile_sizes_the_layers_and_seeds_the_arenas(tmp_path):
    """A routing profile beside the checkpoint gives layers with concentrated traffic fewer slots (same total) and
    starts every arena with its most used experts resident."""
    from yunshu_engine import expert_policy as ep

    layers, experts = [0, 1, 2], {0: 32, 1: 32, 2: 32}
    floors = {0: 2, 1: 2, 2: 2}
    focused = np.zeros(32)
    focused[[3, 7]] = [90, 10]  # two experts take all of it
    spread = np.ones(32)
    counts = {0: focused, 1: spread, 2: spread}
    slots = ep.layer_slots(counts, layers, experts, floors, total=30)
    assert (
        sum(slots.values()) == 30
        and slots[0] < slots[1]
        and slots[1] == slots[2]
        and slots[0] >= 2
    )
    assert ep.seed_order(focused) == [3, 7]
    # round trip and merge: the older counts fade, a layer only the old profile knew is kept
    ep.write_shipped_profile(tmp_path / "m", counts, source="test")
    assert ep.profile_path(tmp_path / "m").name == "m.estream-profile.npz"
    back = ep.load_profile(tmp_path / "m")
    assert set(back) == {0, 1, 2} and np.array_equal(back[0], focused)
    merged = ep.merge_counts(back, {0: np.eye(32)[5] * 10.0})
    assert merged[0][5] > 0 and merged[0][3] > 0 and set(merged) == {0, 1, 2}


def test_attach_with_a_profile_seeds_the_arena_and_the_session_updates_it(tmp_path):
    from yunshu_engine import expert_policy as ep

    model = tmp_path / "model"
    model.mkdir()
    resident = _build(model)
    streamed = _build_streamed(model)
    counts = np.zeros(E)
    counts[[9, 4, 1]] = [30, 20, 10]
    ep.write_shipped_profile(model, {0: counts}, source="test")
    arena = es.attach(Model(streamed), model, 4)[0]
    assert arena.slots == 4 and set(arena.slot_of) == {
        9,
        4,
        1,
    }  # seeded with the most used, no misses to come
    assert (
        arena.misses == 0 and arena.bytes_read == 0 and arena.count.sum() == 0
    )  # the seed itself is not traffic: not counted as misses or bytes read
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    inds = mx.array(np.array([[[9, 4, 1, 9]]], dtype=np.uint32))
    got = es.StreamedSwitch(streamed, arena)(x, inds)
    # all hits
    assert (
        mx.array_equal(resident(x, inds), got) and arena.misses == 0 and arena.hits == 3
    )
    path = es.save_profile([arena], model)
    assert path is not None and ep.load_profile(model, tmp_path / "home")[0][9] > 0


class _TwoLayers(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.layers = [Layer(a), Layer(b)]


def _two_layer_checkpoint(path):
    """Two quantized SwitchGLU layers written as one checkpoint, and a copy of the parameters for each arm."""
    sws = []
    flat = {}
    for layer, seed in enumerate((7, 11)):
        mx.random.seed(seed)
        sw = SwitchGLU(D, H, E)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        sws.append(sw)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(sw, proj)
            for kind in ("weight", "scales", "biases"):
                flat[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                    mod, kind
                )
    mx.save_safetensors(str(path / "model.safetensors"), flat)
    return sws


def _fresh_pair():
    out = []
    for seed in (7, 11):
        mx.random.seed(seed)
        sw = SwitchGLU(D, H, E)
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        out.append(sw)
    return out


def test_a_seeded_reallocated_arena_gives_the_same_bits_as_the_uniform_empty_one(
    tmp_path,
):
    """The policy changes only which experts are resident: outputs equal the resident ones and the empty uniform
    arena's, bit for bit, on routes with hits, misses and steps that need more experts than the slots."""
    from yunshu_engine import expert_policy as ep

    resident = _two_layer_checkpoint(tmp_path)
    # arm A: uniform, empty (no profile beside the model)
    a_dir = tmp_path / "a"
    a_dir.mkdir()
    _two_layer_checkpoint(a_dir)
    arms_a = es.attach(_TwoLayers(*_fresh_pair()), a_dir, 6)
    # arm B: a profile that concentrates layer 0 on two experts and spreads layer 1: slots move between the layers
    b_dir = tmp_path / "b"
    b_dir.mkdir()
    _two_layer_checkpoint(b_dir)
    focused = np.zeros(E)
    focused[[2, 5]] = [80, 20]
    ep.write_shipped_profile(b_dir, {0: focused, 1: np.ones(E)}, source="test")
    model_b = _TwoLayers(*_fresh_pair())
    arms_b = es.attach(model_b, b_dir, 6)
    by_layer = {a.layer: a for a in arms_b}
    assert [a.slots for a in arms_a] == [6, 6]
    assert (
        sum(a.slots for a in arms_b) == 12 and by_layer[0].slots < by_layer[1].slots
    )  # reallocated, same total
    assert (
        set(by_layer[0].slot_of) <= {2, 5}
        and len(by_layer[0].slot_of) == by_layer[0].slots
    )  # seeded
    model_a = _TwoLayers(*_fresh_pair())
    arms_a = es.attach(model_a, a_dir, 6)
    for step in range(6):
        t = (1, 3, 40)[step % 3]
        x = mx.random.normal((1, t, D)).astype(mx.bfloat16)
        inds = _routes(t, 100 + step)[None]
        for layer in (0, 1):
            want = resident[layer](x, inds)
            got_a = model_a.layers[layer].mlp.switch_mlp(x, inds)
            got_b = model_b.layers[layer].mlp.switch_mlp(x, inds)
            mx.eval(want, got_a, got_b)
            assert mx.array_equal(want, got_a), f"uniform arm layer {layer} step {step}"
            assert mx.array_equal(want, got_b), f"profile arm layer {layer} step {step}"


def test_the_profile_lives_beside_the_model_never_inside_it(tmp_path):
    from yunshu_engine import expert_policy as ep

    model = tmp_path / "models" / "m"
    model.mkdir(parents=True)
    ep.write_shipped_profile(model, {0: np.ones(4)})
    assert (
        ep.profile_path(model).parent == model.parent
        and ep.profile_path(model).name == "m.estream-profile.npz"
    )
    assert list(model.iterdir()) == []


def test_a_learned_profile_is_private_to_the_engine_home_and_never_written_beside_the_model(
    tmp_path, monkeypatch
):
    """Two engines with different HOMEs never see each other's learned profile (A/B arms stay independent), and stop()
    writes nothing beside the checkpoint: the shipped profile there is read-only."""
    from yunshu_engine import expert_policy as ep

    model = tmp_path / "models" / "m"
    model.mkdir(parents=True)
    _build(model)
    for _name, home in (("a", tmp_path / "home_a"), ("b", tmp_path / "home_b")):
        home.mkdir()
    before = sorted(p.name for p in model.parent.iterdir())

    monkeypatch.setenv("HOME", str(tmp_path / "home_a"))
    arena_a = es.attach(Model(_build_streamed(model)), model, 6)[0]
    sw = es.StreamedSwitch(_build_streamed(model), arena_a)
    sw(mx.random.normal((1, 1, D)).astype(mx.bfloat16), _routes(1, 5)[None])
    assert arena_a.count.sum() > 0
    written = es.save_profile([arena_a], model)
    assert written is not None and str(written).startswith(str(tmp_path / "home_a"))
    assert (
        sorted(p.name for p in model.parent.iterdir()) == before
    )  # nothing beside the model

    monkeypatch.setenv("HOME", str(tmp_path / "home_b"))
    from yunshu_engine import paths

    assert paths.home() == tmp_path / "home_b" / ".yunshu"
    assert ep.load_profile(model, paths.home()) is None  # engine B sees nothing of A's
    arena_b = es.attach(Model(_build_streamed(model)), model, 6)[0]
    assert len(arena_b.slot_of) == 0  # unseeded
    monkeypatch.setenv("HOME", str(tmp_path / "home_a"))
    assert ep.load_profile(model, paths.home()) is not None  # A still has its own
    # a shipped profile beside the model is read, not changed
    ep.write_shipped_profile(model, {0: np.arange(E, dtype=float)}, source="prepared")
    shipped = (model.parent / "m.estream-profile.npz").read_bytes()
    monkeypatch.setenv("HOME", str(tmp_path / "home_b"))
    arena_c = es.attach(Model(_build_streamed(model)), model, 6)[0]
    assert len(arena_c.slot_of) == 6  # seeded from the shipped profile
    sw = es.StreamedSwitch(_build_streamed(model), arena_c)
    sw(mx.random.normal((1, 1, D)).astype(mx.bfloat16), _routes(1, 6)[None])
    es.save_profile([arena_c], model)
    assert (model.parent / "m.estream-profile.npz").read_bytes() == shipped


def test_attach_takes_an_explicit_profile_or_none_for_the_plain_policy(tmp_path):
    """attach(profile=None) is the plain policy (equal slots, empty start) even when a profile exists; a dict is used as is."""
    _build(tmp_path)
    counts = np.zeros(E)
    counts[[3, 5, 9]] = [9.0, 5.0, 1.0]
    plain = es.attach(Model(_build_streamed(tmp_path)), tmp_path, 6, profile=None)
    assert len(plain[0].slot_of) == 0 and plain[0].slots == 6
    seeded = es.attach(
        Model(_build_streamed(tmp_path)), tmp_path, 6, profile={0: counts}
    )
    assert set(seeded[0].slot_of) >= {3, 5, 9}


# footprint minus MLX active (GiB), sampled during the requests of estream-diag-fu4 / fu5 / fu6 (streamed GLM-5.3 at 49 pct)
RECORDED_OUTSIDE_GIB = [
    10.5,
    18.9,
    13.7,
    19.3,
    15.5,
    14.2,
    15.2,
    5.9,
    11.3,
    11.4,
    11.4,
    11.4,
    8.8,
    10.3,
    15.5,
    11.5,
    10.8,
    10.5,
    9.3,
    11.3,
]


def test_the_outside_metal_term_covers_the_recorded_glm_footprint_gap():
    """T0 replay: the analytic term (non-expert weights + two copies of one layer's expert reads) covers the recorded
    footprint-minus-MLX-active of streamed GLM-5.3 and is not a blanket reserve."""
    from yunshu_engine import memory_admission as ma

    gib = ma.GIB
    weights, experts, layers = int(102.7 * gib), int(87.7 * gib), 42
    term = ma.outside_metal_bytes(weights, experts, experts // layers) / gib
    assert abs(term - (15.0 + 2 * 87.7 / 42)) < 0.05
    assert term >= 0.98 * max(RECORDED_OUTSIDE_GIB), (
        term,
        max(RECORDED_OUTSIDE_GIB),
    )  # the recorded maximum, within 2 pct
    assert term <= 1.1 * max(
        RECORDED_OUTSIDE_GIB
    )  # and not a blanket reserve beyond it
    assert (
        ma.outside_metal_bytes(10 * gib, 0, 0) == 10 * gib
        and ma.outside_metal_bytes(0, 0, 0) == 0
    )


def test_plan_resident_reserves_the_outside_term_only_when_it_streams():
    from yunshu_engine import memory_admission as ma

    gib = ma.GIB
    glm = {"text_config": {**GLM_LIKE["text_config"]}}
    args = dict(
        weights_bytes=int(102.7 * gib),
        experts_bytes=int(87.7 * gib),
        total_bytes=128 * gib,
        working_set=108 * gib,
        ceiling_gb=None,
        reserve_bytes=int(6.4 * gib),
        context_tokens=32768,
        apc_bytes=5 * gib,
    )
    outside = ma.outside_metal_bytes(
        int(102.7 * gib), int(87.7 * gib), int(87.7 * gib) // 42
    )
    plain = ma.plan_resident(glm, **args)
    plan = ma.plan_resident(glm, outside_bytes=outside, **args)
    assert plain.outside == 0 and plan.outside == outside
    assert (
        plan.share < plain.share and plan.share >= 0.1
    )  # the reserve costs resident share, never below the floor
    assert (
        plan.used <= plan.limit
        # weights + context + working + reserve + outside fit the limit (outside is in used)
    )
    assert "outside Metal" in plan.describe()
    # a model that fits resident is untouched: the outside gap is not measured for resident loads
    small = dict(args, weights_bytes=int(40 * gib), experts_bytes=int(30 * gib))
    assert ma.plan_resident(glm, outside_bytes=outside, **small).share == 0.0
    # the share drop equals the reserve spread over the experts (within the one-percent rounding of the plan)
    assert abs((plain.share - plan.share) * 87.7 - outside / gib) < 0.01 * 87.7 + 0.5


def test_the_load_time_plan_runs_for_a_streaming_sized_model(tmp_path, monkeypatch):
    """The automatic resident share is computed at load by Engine._resolve_estream_resident (plan_resident with the
    outside-Metal term): a NameError there (experts_bytes, main 610567bc9) made every streamed model fail to load."""
    from types import SimpleNamespace

    from yunshu_engine import engine

    _build(tmp_path)
    monkeypatch.setenv("YUNSHU_ESTREAM_RESIDENT", "-1")
    monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "1")
    monkeypatch.setenv("YUNSHU_MEMORY_RESERVE_GB", "0")
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1 << 20}
    )
    fake = SimpleNamespace(
        _config={"text_config": GLM_LIKE["text_config"]},
        _memory_total_bytes=lambda: 64 << 20,
        is_spec_model_type=lambda model_type: False,
    )
    share = engine.Engine._resolve_estream_resident(fake, tmp_path)
    assert (
        0.1 <= share <= 0.95
        # the weights do not fit the tiny working set: it streams, with the outside term in the plan
    )


@pytest.mark.parametrize("slots", [4, 6])
def test_metal_io_reader_equals_resident(tmp_path, slots):
    """The one reader (Metal fast resource loading) loads a missed expert straight into its arena slot and the output is the
    resident one bit for bit, across evictions."""
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arenas = es.attach(Model(streamed), tmp_path, slots)
    assert arenas[0]._addr, "the arena is not addressable in place"
    for step in range(6):
        x = mx.random.normal((1, 1, D)).astype(
            mx.bfloat16
        )  # one token: its experts fit the arena, so the slots are written in place
        inds = _routes(1, step)[None]
        want = resident(x, inds)
        got = es.StreamedSwitch(streamed, arenas[0])(x, inds)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"step {step}"
    assert arenas[0].misses > 0 and arenas[0].bytes_read > 0 and arenas[0].evictions > 0


def test_the_same_layer_twice_before_evaluating_stays_bit_identical(tmp_path):
    """A miss loads in place outside MLX's graph, so a lazy result of the previous call that still reads those slots must be
    evaluated first (the arena's pending readers). Two calls on one layer, no evaluation between, the second one evicting the
    slots the first reads: both equal resident."""
    resident = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arena = es.attach(Model(streamed), tmp_path, K)[0]
    switch = es.StreamedSwitch(streamed, arena)
    first = np.arange(K, dtype=np.uint32)
    second = (
        np.arange(K, dtype=np.uint32) + K
    ) % E  # disjoint experts: every slot of the first call is overwritten
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    inds = [mx.array(first)[None, None], mx.array(second)[None, None]]
    got = [switch(x, i) for i in inds]  # nothing evaluated in between
    assert arena.pending or arena.evictions > 0
    want = [resident(x, i) for i in inds]
    mx.eval(got, want)
    assert arena.evictions >= K
    for w, g in zip(want, got, strict=True):
        assert mx.array_equal(w, g)


def test_a_chunk_result_that_is_not_registered_raises(tmp_path):
    """The qwen4 consumer must hand each chunk's lazy result to arena.reads(): advancing without it is an error, not a race."""
    _build(tmp_path)
    arena = es.attach(Model(_build_streamed(tmp_path)), tmp_path, K + 2)[0]
    picks = _routes(
        8, 3
    )  # 8 rows x K experts cannot fit in K + 2 slots at once: several chunks
    with pytest.raises(es.StreamError, match="not registered"):
        for _lo, _hi in arena.chunks(picks):
            pass
    ok = []
    for lo, hi in arena.chunks(picks):
        ok.append((lo, hi))
        arena.reads(mx.zeros((1,)))
    assert len(ok) > 1 and not arena.unregistered


def test_expert_streaming_refuses_to_load_without_metal_io(tmp_path, monkeypatch):
    """No silent fallback: when Metal fast resource loading is unavailable the load fails with a clear error."""
    from yunshu_engine import estream_io

    _build(tmp_path)
    monkeypatch.setattr(estream_io, "available", lambda: False)
    with pytest.raises(es.StreamError, match="Metal fast resource loading"):
        es.attach(Model(_build_streamed(tmp_path)), tmp_path, 4)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "uint32"])
def test_arena_addresses_alias_every_dtype(dtype):
    arrays = {("p", "k"): mx.zeros((3, 4, 8), dtype=getattr(mx, dtype))}
    mx.eval(list(arrays.values()))
    addr = es._arena_addresses(arrays)
    assert set(addr) == {("p", "k")} and addr[("p", "k")] != 0


def test_a_short_streamed_call_starts_its_experts_on_the_gpu_and_equals_the_serial_result(
    tmp_path, monkeypatch
):
    """Decode-sized calls async_eval their result (the host builds the next layer meanwhile); the values equal the
    resident switch's, a wider call is not started early, and a later load over the slots still sees correct bytes."""
    ref = _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    arena = es.attach(Model(streamed), tmp_path, 4, profile=None)[0]
    sw = es.StreamedSwitch(streamed, arena)
    started = []
    real = mx.async_eval
    monkeypatch.setattr(mx, "async_eval", lambda *a: (started.append(a), real(*a))[1])
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    for seed in (
        1,
        2,
        3,
    ):  # later calls miss and load over slots a started result may still read
        inds = _routes(1, seed)[None]
        out = sw(x, inds)
        assert mx.array_equal(out, ref(x, inds))
    assert len(started) == 3 and arena.t["overlap"] == 3
    wide = 17
    sw(mx.random.normal((1, wide, D)).astype(mx.bfloat16), _routes(wide, 4)[None])
    assert len(started) == 3
