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


GLM_LIKE = {  # GLM-5.3-Flash geometry (config.json): 45 layers, 64 heads, 4096 hidden, small MLA KV
    "text_config": {"num_hidden_layers": 45, "num_attention_heads": 64, "hidden_size": 4096, "num_key_value_heads": 1,
                    "head_dim": 192, "full_attention_interval": 4}
}


def test_auto_share_fits_the_admission_gates_limit_at_a_108_gib_working_set():
    """The plan reads the gate's limit and estimate: weights + the planned context + working set + reserve stay
    under the 108 GiB working set (not the 128 GiB the machine has). The first planner used the machine memory and
    the KV alone, kept 83 percent resident and swapped 93 GB."""
    from yunshu_engine import memory_admission as ma

    gib = ma.GIB
    plan = ma.plan_resident(
        GLM_LIKE, weights_bytes=int(102.7 * gib), experts_bytes=int(87.7 * gib), total_bytes=128 * gib,
        working_set=108 * gib, ceiling_gb=None, reserve_bytes=int(6.4 * gib), context_tokens=131072,
        apc_bytes=5 * gib,
    )
    assert plan.limit == 108 * gib == ma.gate_limit(None, 108 * gib)
    assert 0.1 <= plan.share < 0.83
    assert plan.used <= plan.limit and plan.limit - plan.used < 2 * gib  # fits, and keeps no more than it must
    assert "headroom" in plan.describe()
    # a short context fits fully resident: no streaming
    short = ma.plan_resident(
        GLM_LIKE, weights_bytes=int(60 * gib), experts_bytes=int(50 * gib), total_bytes=128 * gib,
        working_set=108 * gib, ceiling_gb=None, reserve_bytes=int(6.4 * gib), context_tokens=32768,
    )
    assert short.share == 0.0
    # the user's ceiling lowers the limit the same way it lowers the gate's
    capped = ma.plan_resident(
        GLM_LIKE, weights_bytes=int(102.7 * gib), experts_bytes=int(87.7 * gib), total_bytes=128 * gib,
        working_set=108 * gib, ceiling_gb=96, reserve_bytes=int(6.4 * gib), context_tokens=131072,
    )
    assert capped.limit == 96 * gib and capped.share < plan.share
    # nothing to stream: the plan never streams
    assert ma.plan_resident(GLM_LIKE, weights_bytes=200 * gib, experts_bytes=0, total_bytes=128 * gib,
                            working_set=108 * gib, ceiling_gb=None, reserve_bytes=0, context_tokens=8192).share == 0.0


def test_experts_total_counts_the_stacked_experts(tmp_path):
    _build(tmp_path)
    f = es.ExpertFiles(tmp_path)
    want = E * f.expert_bytes(0)
    f.close()
    assert es.experts_total(tmp_path) == want and es.experts_total(tmp_path / "missing") == 0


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


def _cached_bytes(path):
    """Bytes of ``path`` resident in the page cache (mincore over a read-only mapping)."""
    import ctypes
    import mmap
    import os

    libc = ctypes.CDLL("libc.dylib", use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    size = os.path.getsize(path)
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), size, prot=mmap.PROT_READ) as m:
        arr = np.frombuffer(m, dtype=np.uint8)
        page = 16384
        vec = (ctypes.c_char * (-(-size // page)))()
        assert (
            libc.mincore(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(size), vec)
            == 0
        )
        n = sum(b & 1 for b in vec.raw)
        del arr
    return n * page


def _uncached_copy(path):
    """Rewrite ``path`` through an F_NOCACHE descriptor: the file starts with no pages in the cache."""
    import fcntl
    import os

    data = open(path, "rb").read()
    fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
    fcntl.fcntl(fd, es.F_NOCACHE, 1)
    os.write(fd, data)
    os.close(fd)


def test_expert_reads_do_not_fill_the_page_cache(tmp_path):
    """macOS honours F_NOCACHE only for reads at 4 KiB-aligned offsets; safetensors data starts at 8 + header bytes,
    so a streamed GLM left about half of every expert read in the page cache. Expert reads are widened to aligned spans."""
    mx.random.seed(7)
    sw = SwitchGLU(2048, 2048, E)  # 2 MiB weight slices: smaller unaligned F_NOCACHE reads (512 KiB) stay uncached
    nn.quantize(sw, group_size=64, bits=4)
    mx.eval(sw.parameters())
    flat = {
        f"model.layers.0.mlp.switch_mlp.{p}.{k}": getattr(getattr(sw, p), k)
        for p in ("gate_proj", "up_proj", "down_proj")
        for k in ("weight", "scales", "biases")
    }
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), flat, metadata={"pad": "x" * 41})
    _uncached_copy(path)
    size = path.stat().st_size
    assert _cached_bytes(path) < size // 20, (
        "fixture not evicted: the check below would prove nothing"
    )
    files = es.ExpertFiles(tmp_path, nocache=True)
    assert (
        files.layers[0][("gate_proj", "weight")].offset % es.NOCACHE_ALIGN != 0
    )  # the unaligned geometry of real shards
    got = files.read(0, list(range(E)))
    assert _cached_bytes(path) < size // 20
    ref = es.ExpertFiles(tmp_path, nocache=False).read(0, list(range(E)))
    assert all(np.array_equal(got[k], ref[k]) for k in ref)
    files.close()
    # the check can fail: the same reads without the widening (the old behaviour) do fill the cache
    _uncached_copy(path)
    old = es.ExpertFiles(tmp_path, nocache=True)
    old.align = 1
    old.read(0, list(range(E)))
    assert _cached_bytes(path) > size // 4
    old.close()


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
    del arena.files.read
    mx.eval(sw(x, inds))
    assert arena.misses > 0
