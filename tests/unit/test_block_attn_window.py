"""sliding_window_attention block (M-8): bit-identical to the module's own windowed forward on CPU float32.

Real upstream attention classes (mlx_lm gemma3_text, mlx_vlm gemma4) built from their own ModelArgs / TextConfig,
tiny and randomly initialised. The reference is the module's own forward over a KVCache with the stock sliding causal
mask; the block reads the same keys from ragged slots.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.nn as nn  # noqa: E402

from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.protocol import KVSpec  # noqa: E402
from yunshu_engine.round_driver.batch import KVPlan, Slots  # noqa: E402

WINDOW = 4


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def row_lane(T):
    """A row-exact linear lane: each row's T window tokens go through the module alone (a float GEMM over more rows
    reduces in another order; the engine's quantized lane has no such dependence)."""

    def lane(module, x):
        return mx.concatenate([module(x[i : i + T]) for i in range(0, x.shape[0], T)])

    return lane


class RowExact:
    """The module with its norms applied one batch row at a time. The CPU float ``rms_norm`` reduces in a different
    order when it gets more rows (observed: 1 ulp between 6 and 18 vectors); the GPU kernel rows are independent, so
    this stands in for that property in a CPU test. Everything else is the module's own."""

    def __init__(self, module):
        self._m = module

    def __getattr__(self, name):
        attr = getattr(self._m, name)
        if name in ("q_norm", "k_norm", "v_norm"):
            return lambda x: mx.concatenate(
                [attr(x[i : i + 1]) for i in range(x.shape[0])]
            )
        return attr


def _gemma3(layer_idx=0):
    from mlx_lm.models import gemma3_text as g

    mx.random.seed(1)
    args = g.ModelArgs.from_dict(
        dict(
            model_type="gemma3_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=32,
            sliding_window=WINDOW,
            sliding_window_pattern=2,
        )
    )
    attn = g.Attention(args, layer_idx)
    assert attn.is_sliding == (layer_idx == 0)
    mx.eval(attn.parameters())
    return attn, args


def _gemma4():
    from mlx_vlm.models.gemma4 import language as lang
    from mlx_vlm.models.gemma4.config import TextConfig

    mx.random.seed(2)
    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        vocab_size=32,
        sliding_window=WINDOW,
        sliding_window_pattern=2,
    )
    attn = lang.Attention(cfg, 0)
    assert attn.is_sliding
    mx.eval(attn.parameters())
    return attn, cfg


def _window_mask(n0, T, window):
    q = mx.arange(n0, n0 + T)[:, None]
    k = mx.arange(n0 + T)[None, :]
    return (k <= q) & (q - k < window)


class _WindowCache:
    """What a rotating-window cache hands the module: the last window - 1 keys, at the row's true rotary offset."""

    def __init__(self, keys, values, offset):
        self.keys, self.values, self.offset = keys, values, offset

    def update_and_fetch(self, k, v):
        return (
            mx.concatenate([self.keys, k], axis=2),
            mx.concatenate([self.values, v], axis=2),
        )


def _first(out):
    return (
        out[0] if isinstance(out, tuple) else out
    )  # gemma4 returns (out, (k, v), offset)


def _reference(attn, prefix, x, window):
    """The module's own forward: prefill ``prefix`` [1, n0, D], then the T window positions.

    Returns ``(exact, masked, key)``. ``exact``: one stock one-token decode per position over the window cache (no
    mask). ``masked``: one call over the whole window with the stock sliding causal mask (same math; the fallback
    softmax reduces over more keys, so it can differ in the last ulp). ``key``: the keys the window wrote."""
    from mlx_lm.models.cache import KVCache

    full = KVCache()
    n0, T = prefix.shape[1], x.shape[1]
    attn(prefix, mask="causal", cache=full)
    k0, v0 = full.keys[:, :, :n0], full.values[:, :, :n0]
    masked = _first(attn(x, mask=_window_mask(n0, T, window), cache=full))
    exact = []
    for j in range(T):
        n = n0 + j
        keep = max(0, n - (window - 1))
        pos = _WindowCache(full.keys[:, :, keep:n], full.values[:, :, keep:n], n)
        exact.append(_first(attn(x[:, j : j + 1], mask=None, cache=pos)))
    out = mx.concatenate(exact, axis=1)
    mx.eval(out, masked, k0, v0)
    return out[0], masked[0], full.keys[:, :, n0 : n0 + T]


def _slots_with_prefix(attn, prefixes):
    """Slots holding each row's prefix keys as the module's own prefill wrote them (the engine prefills through the
    model's own forward and copies the keys into the slot)."""
    from mlx_lm.models.cache import KVCache

    slots = Slots(1)
    for slot in range(len(prefixes)):
        assert slots.alloc() == slot
    slots.reserve(max(p.shape[1] for p in prefixes) + 8)
    for slot, pre in enumerate(prefixes):
        cache = KVCache()
        attn(pre, mask="causal", cache=cache)
        slots.write_prefix(0, slot, cache.keys, cache.values, pre.shape[1])
    mx.eval(slots.arrays())
    return slots


def _decode(block, slots, xs, ns):
    B, T = len(xs), xs[0].shape[0]
    plan = KVPlan.make(list(range(B)), list(ns), T)
    plan.offsets = mx.array(list(ns), dtype=mx.int32)
    out = block(mx.concatenate(xs), plan, row_lane(T), slots)
    mx.eval(out)
    return out.reshape(B, T, -1)


def _x(n, seed):
    mx.random.seed(seed)
    return mx.random.normal((n, 64))


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("maker", [_gemma3, _gemma4])
def test_rows_match_the_module_and_are_independent(maker, T):
    """T == 1: bit-identical to the module's own one-token decode. T == 3: the module's 3-token forward projects the
    window as one GEMM and masks over every key (the CPU fallback softmax then reduces over more keys than the block's
    sliced read), so it is equal to float rounding only; the block's own bits are what row-invariance pins."""
    attn, cfg = maker()
    block = registry.bind(
        "attention", "sliding_window_attention", RowExact(attn), cfg, 0
    )
    lens = [7, 11, 3]  # prefixes longer and shorter than the window
    pres = [_x(n, 10 + n)[None] for n in lens]
    xs = [_x(T, 40 + i) for i in range(3)]
    slots = _slots_with_prefix(attn, pres)
    batch = _decode(block, slots, xs, lens)
    for b in range(3):
        ref, masked, ref_key = _reference(attn, pres[b], xs[b][None], WINDOW)
        s = slots.k[0][b : b + 1, :, lens[b] : lens[b] + T]
        assert mx.array_equal(s, ref_key).item(), f"row {b} wrote another key"
        if T == 1:
            assert mx.array_equal(batch[b], ref).item(), f"row {b} differs"
        assert mx.allclose(batch[b], masked, atol=1e-6).item(), f"row {b} off"
    # row-invariance: row 1 alone gives the same bits as inside the batch
    slots1 = _slots_with_prefix(attn, [pres[1]])
    alone = _decode(block, slots1, [xs[1]], [lens[1]])
    assert mx.array_equal(alone[0], batch[1]).item()


def test_a_single_token_row_matches_too():
    attn, cfg = _gemma3()
    block = registry.bind("attention", "sliding_window_attention", attn, cfg)
    pre = _x(9, 5)[None]
    x = _x(1, 6)
    slots = _slots_with_prefix(attn, [pre])
    got = _decode(block, slots, [x], [9])
    ref, _, _ = _reference(attn, pre, x[None], WINDOW)
    assert mx.array_equal(got[0], ref).item()


def test_keys_before_the_window_do_not_change_the_output():
    attn, cfg = _gemma3()
    block = registry.bind("attention", "sliding_window_attention", attn, cfg)
    pre = _x(9, 5)[None]
    x = _x(1, 6)
    slots = _slots_with_prefix(attn, [pre])
    base = _decode(block, slots, [x], [9])
    slots.k[0][0, :, : 9 + 1 - WINDOW, :] = 1000.0  # poison keys the row must not read
    slots.v[0][0, :, : 9 + 1 - WINDOW, :] = 1000.0
    again = _decode(block, slots, [x], [9])
    assert mx.array_equal(base, again).item()


def test_kv_spec_and_bind_rules():
    attn, cfg = _gemma3()
    block = registry.bind("attention", "sliding_window_attention", attn, cfg)
    spec = block.kv_spec()
    assert spec == KVSpec("rotating_window", 2, 16, window=WINDOW)
    assert registry.get("attention", "sliding_window_attention").kind == (
        "sliding_window_attention"
    )
    bare = nn.Module()
    with pytest.raises(ValueError, match="window"):
        registry.get("attention", "sliding_window_attention").bind(bare, {})

    # window from cfg when the module lacks one
    class M:
        n_heads, n_kv_heads = 2, 1

    assert (
        registry.get("attention", "sliding_window_attention")
        .bind(M(), {"sliding_window": 128})
        .window
        == 128
    )


def test_native_is_bit_equal_to_the_gemma4_module_forward():
    """The block's per-row call (the generic layer's convention) runs the module's own arithmetic: prefill, a decode token
    over the native cache, and a shared-KV layer reading another layer's keys."""
    from mlx_vlm.models.cache import KVCache

    attn, cfg = _gemma4()
    block = registry.bind("attention", "sliding_window_attention", attn, cfg)
    x = mx.random.normal((1, 6, 64))
    own_cache, got_cache = KVCache(), KVCache()
    own = attn(x, "causal", own_cache)
    got = block.native(x, "causal", got_cache)
    assert mx.array_equal(own[0], got[0]).item()
    assert mx.array_equal(own[1][0], got[1][0]).item()
    assert mx.array_equal(own[1][1], got[1][1]).item()
    step = mx.random.normal((1, 1, 64))
    own2 = attn(step, None, own_cache)
    got2 = block.native(step, None, got_cache)
    assert mx.array_equal(own2[0], got2[0]).item()
    assert mx.array_equal(own2[2], got2[2]).item()
    shared = attn(step, None, None, shared_kv=own[1], offset=own[2])
    again = block.native(step, None, None, shared_kv=got[1], offset=got[2])
    assert mx.array_equal(shared[0], again[0]).item()


def test_a_shared_kv_layer_binds_and_runs_its_own_forward_natively():
    from mlx_vlm.models.cache import KVCache

    attn, cfg = _gemma4()
    attn.is_kv_shared_layer = True
    block = registry.bind("attention", "sliding_window_attention", attn, cfg)
    x = mx.random.normal((1, 3, 64))
    assert block.native(
        x, "causal", KVCache()
    )  # binds (no raise); the slot decode alone refuses a shared layer
    with pytest.raises(NotImplementedError, match="shared-KV"):
        block(x[0], None, None, None)


@pytest.mark.parametrize("T", [1, 3])
def test_a_shared_kv_layer_reads_its_sources_slot_keys(T):
    """Gemma-4's last layers own no keys: bound with ``kv_source`` the block reads the source layer's slot buffers and its
    rows equal the module's own shared-KV call over the same window keys (bit for bit at T == 1, row independent)."""
    from mlx_lm.models.cache import KVCache
    from mlx_vlm.models.gemma4 import language as lang

    from yunshu_engine.blocks.attn_window import kv_sources

    assert kv_sources(
        ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        2,
    ) == {
        2: 0,
        3: 1,
    }
    assert kv_sources(["full_attention"] * 2, 0) == {}
    src, cfg = _gemma4()
    shared = lang.Attention(cfg, 0, kv_shared_only=True)
    mx.eval(shared.parameters())
    shared.is_kv_shared_layer = True
    source = registry.bind(
        "attention", "sliding_window_attention", RowExact(src), cfg, 0
    )
    sharer = registry.bind(
        "attention", "sliding_window_attention", RowExact(shared), cfg, 1
    )
    sharer.kv_source = 0
    lens = [7, 3]
    pres = [_x(n, 10 + n)[None] for n in lens]
    xs = [_x(T, 40 + i) for i in range(2)]
    slots = _slots_with_prefix(src, pres)
    slots.k, slots.v = (
        slots.k + [None],
        slots.v + [None],
    )  # a second layer that never owns keys
    plan = KVPlan.make([0, 1], lens, T)
    plan.offsets = mx.array(lens, dtype=mx.int32)
    x = mx.concatenate(xs)
    source(x, plan, row_lane(T), slots)  # the source layer writes this step's keys
    got = sharer(x, plan, row_lane(T), slots).reshape(2, T, -1)
    mx.eval(got)
    assert slots.k[1] is None
    for b in range(2):
        full = KVCache()
        src(pres[b], mask="causal", cache=full)
        src(xs[b][None], mask=_window_mask(lens[b], T, WINDOW), cache=full)
        rows = []
        for j in range(T):
            n = lens[b] + j
            keep = max(0, n + 1 - WINDOW)
            kv = (full.keys[:, :, keep : n + 1], full.values[:, :, keep : n + 1])
            rows.append(
                _first(
                    shared(xs[b][None, j : j + 1], None, None, shared_kv=kv, offset=n)
                )
            )
        ref = mx.concatenate(rows, axis=1)[0]
        mx.eval(ref)
        if T == 1:
            assert mx.array_equal(got[b], ref).item(), f"row {b} differs"
        assert mx.allclose(got[b], ref, atol=1e-6).item()
    alone = _slots_with_prefix(src, [pres[1]])
    alone.k, alone.v = alone.k + [None], alone.v + [None]
    p1 = KVPlan.make([0], [lens[1]], T)
    p1.offsets = mx.array([lens[1]], dtype=mx.int32)
    source(xs[1], p1, row_lane(T), alone)
    one = sharer(xs[1], p1, row_lane(T), alone).reshape(1, T, -1)
    assert mx.array_equal(one[0], got[1]).item()


def test_the_window_is_found_under_every_config_name_families_use():
    block = registry.get("attention", "sliding_window_attention")

    class M:
        n_heads, n_kv_heads = 2, 1

    class Own(M):
        sliding = 64  # the module's own window (a global layer carries 0)

    assert block.bind(M(), {"sliding_window_size": 256}).window == 256
    assert block.bind(Own(), {}).window == 64
    cfg = type("Config", (), {"sliding_window_size": 32})()
    assert block.bind(type("Holder", (M,), {"config": cfg})(), {}).window == 32
    with pytest.raises(ValueError, match="window"):
        block.bind(type("Global", (M,), {"sliding": 0})(), {})
