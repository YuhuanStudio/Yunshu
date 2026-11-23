"""Ragged decode attention kernels (bf16 and int8) and the speculative lane's dense-lane route."""

import pytest

mx = pytest.importorskip("mlx.core")

if not mx.metal.is_available():  # pragma: no cover - CI without Apple GPU
    pytest.skip("needs an Apple GPU", allow_module_level=True)

from yunshu_engine.blocks import kv as ragged_kv  # noqa: E402
from yunshu_engine.kernels.ragged_attention import (  # noqa: E402
    ragged_decode_attention,
    tile_ready,
)

H, HKV, D = 24, 4, 256


def _ref(q, k, v, lengths, T):
    """Per-row stock SDPA over each row's own keys (causal inside the window)."""
    rows = []
    for b, n in enumerate(lengths):
        toks = []
        for t in range(T):
            m = n - (T - 1 - t)
            toks.append(
                mx.fast.scaled_dot_product_attention(
                    q[b : b + 1, :, t : t + 1],
                    k[b : b + 1, :, :m],
                    v[b : b + 1, :, :m],
                    scale=D**-0.5,
                )
            )
        rows.append(mx.concatenate(toks, axis=2))
    return mx.concatenate(rows, axis=0)


@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize(
    "lengths", [[37], [1030, 37], [5000, 1030, 37, 600], [17000, 37]]
)
def test_kernel_matches_sdpa_per_row(lengths, T):
    mx.random.seed(len(lengths) * 10 + T)
    cap = -(-max(lengths) // 256) * 256 + 256
    B = len(lengths)
    k = mx.random.normal((B, HKV, cap, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, HKV, cap, D)).astype(mx.bfloat16)
    q = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
    out = ragged_decode_attention(q, k, v, mx.array(lengths), D**-0.5, max(lengths))
    ref = _ref(q, k, v, lengths, T)
    err = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
    assert err < 4e-3


def test_row_result_independent_of_batch():
    mx.random.seed(3)
    lengths = [900, 4100, 37]
    cap = 4352
    k = mx.random.normal((3, HKV, cap, D)).astype(mx.bfloat16)
    v = mx.random.normal((3, HKV, cap, D)).astype(mx.bfloat16)
    q = mx.random.normal((3, H, 1, D)).astype(mx.bfloat16)
    full = ragged_decode_attention(q, k, v, mx.array(lengths), D**-0.5, 4100)
    alone = ragged_decode_attention(
        q[:1], k[:1], v[:1], mx.array(lengths[:1]), D**-0.5, 900
    )
    assert mx.array_equal(full[:1], alone)


def _q8(x):
    from yunshu_engine.kernels.ragged_attention import quantize_kv_reference

    return quantize_kv_reference(x)


def _dequant(codes, scales):
    *lead, d = codes.shape
    g = codes.astype(mx.float32).reshape(*lead, scales.shape[-1], -1)
    return (g * scales.astype(mx.float32)[..., None]).reshape(*lead, d)


def _cos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return (mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()


@pytest.mark.parametrize("outliers", [False, True])
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize(
    "lengths", [[37], [1030, 37], [5000, 1030, 37, 600], [17000, 37]]
)
def test_int8_kernel_close_to_bf16_reference(lengths, T, outliers):
    """int8 codes + group scales vs stock SDPA on the original bf16 K/V, per
    row: attention output (softmax-weighted V) and the pre-softmax logits."""
    mx.random.seed(len(lengths) * 10 + T + 100 * outliers)
    cap = -(-max(lengths) // 256) * 256 + 256
    B = len(lengths)
    k = mx.random.normal((B, HKV, cap, D))
    v = mx.random.normal((B, HKV, cap, D))
    if outliers:  # a few 20x channels, as real K caches have
        boost = mx.where(mx.arange(D) % 37 == 0, 20.0, 1.0)
        k, v = k * boost, v * boost
    k, v = k.astype(mx.bfloat16), v.astype(mx.bfloat16)
    q = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
    kq, ks = _q8(k)
    vq, vs = _q8(v)
    out = ragged_decode_attention(
        q, kq, vq, mx.array(lengths), D**-0.5, max(lengths), ks, vs
    )
    ref = _ref(q, k, v, lengths, T)
    err = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
    for b in range(B):
        assert _cos(out[b], ref[b]) > (0.997 if outliers else 0.9999)
    if not outliers:
        assert err < 0.03
    # logits: q . k over the dequantized keys vs the bf16 keys
    kd = _dequant(kq, ks)[:, :, : max(lengths)]
    qg = q.astype(mx.float32).reshape(B, HKV, H // HKV * T, D)
    lg = qg @ k[:, :, : max(lengths)].astype(mx.float32).swapaxes(-1, -2) * D**-0.5
    lq = qg @ kd.swapaxes(-1, -2) * D**-0.5
    rel = (mx.max(mx.abs(lg - lq)) / mx.max(mx.abs(lg))).item()
    assert rel < (0.03 if outliers else 0.01), rel


def test_int8_row_result_independent_of_batch():
    mx.random.seed(13)
    lengths = [900, 4100, 37]
    cap = 4352
    kq, ks = _q8(mx.random.normal((3, HKV, cap, D)).astype(mx.bfloat16))
    vq, vs = _q8(mx.random.normal((3, HKV, cap, D)).astype(mx.bfloat16))
    q = mx.random.normal((3, H, 1, D)).astype(mx.bfloat16)
    full = ragged_decode_attention(q, kq, vq, mx.array(lengths), D**-0.5, 4100, ks, vs)
    for b, n in enumerate(lengths):
        alone = ragged_decode_attention(
            q[b : b + 1],
            kq[b : b + 1],
            vq[b : b + 1],
            mx.array([n]),
            D**-0.5,
            n,
            ks[b : b + 1],
            vs[b : b + 1],
        )
        assert mx.array_equal(full[b : b + 1], alone)


@pytest.mark.parametrize("shape", [(3, HKV, 5, 64), (2, HKV, 1, D), (1, 2, 300, D)])
def test_quantize_kernel_matches_reference(shape):
    """The fused K/V quantize launch writes the reference's codes and scales,
    including all-zero groups (scale 0) and non-contiguous inputs."""
    from yunshu_engine.kernels.ragged_attention import quantize_kv_pair

    mx.random.seed(sum(shape))
    k = (mx.random.normal(shape) * 3).astype(mx.bfloat16)
    k = mx.where(mx.arange(shape[-1]) < 32, 0.0, k).astype(mx.bfloat16)
    v = mx.random.normal((shape[0], shape[2], shape[1], shape[3])).astype(mx.bfloat16)
    v = v.transpose(0, 2, 1, 3)
    kq, ks, vq, vs = quantize_kv_pair(k, v)
    for got, ref in zip((kq, ks, vq, vs), (*_q8(k), *_q8(v)), strict=True):
        assert got.dtype == ref.dtype and mx.array_equal(got, ref)


def test_int8_needs_scales():
    kq = mx.zeros((1, HKV, 64, D), mx.int8)
    q = mx.zeros((1, H, 1, D), mx.bfloat16)
    with pytest.raises(ValueError):
        ragged_decode_attention(q, kq, kq, mx.array([8]), D**-0.5)


def _rand_kv(lengths, T, seed):
    mx.random.seed(seed)
    cap = -(-max(lengths) // 256) * 256 + 256
    B = len(lengths)
    k = mx.random.normal((B, HKV, cap, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, HKV, cap, D)).astype(mx.bfloat16)
    q = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
    return q, k, v


def _attn(q, k, v, lengths, q8, **kw):
    if q8:
        kq, ks = _q8(k)
        vq, vs = _q8(v)
        kw.setdefault("max_length", None)
        return ragged_decode_attention(
            q, kq, vq, mx.array(lengths), D**-0.5, k_scales=ks, v_scales=vs, **kw
        )
    return ragged_decode_attention(q, k, v, mx.array(lengths), D**-0.5, **kw)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("T", [1, 4, 8])
def test_variants_match_reference_and_each_other(T, q8):
    """Chunk-boundary lengths (512, 513, 1024) and a short row; the key-parallel
    kernel (dense grid and work-list launch) and the per-head kernel agree
    with stock SDPA and with each other."""
    lengths = [1030, 37, 512, 513, 1024]
    q, k, v = _rand_kv(lengths, T, 40 + T)
    ref = _ref(q, k, v, lengths, T).astype(mx.float32)
    outs = {
        "per_head": _attn(q, k, v, lengths, q8, impl="per_head"),
        "key_parallel": _attn(q, k, v, lengths, q8, impl="key_parallel"),
        "key_parallel_wl": _attn(
            q, k, v, lengths, q8, impl="key_parallel", row_lengths=lengths
        ),
    }
    if not q8 and tile_ready():  # tensor-op tile kernel: bf16 only
        outs["tile"] = _attn(q, k, v, lengths, q8, impl="tile")
        outs["tile_wl"] = _attn(q, k, v, lengths, q8, impl="tile", row_lengths=lengths)
    for name, out in outs.items():
        err = mx.max(mx.abs(out.astype(mx.float32) - ref)).item()
        assert err < (0.04 if q8 else 1e-2), (name, err)
    # the work-list launches compute the same chunks: same bits
    assert mx.array_equal(outs["key_parallel"], outs["key_parallel_wl"])
    if "tile" in outs:
        assert mx.array_equal(outs["tile"], outs["tile_wl"])


@pytest.mark.parametrize("impl", ["key_parallel", "tile", "key_parallel_q8"])
@pytest.mark.parametrize("T", [2, 6, 8])
def test_verify_tokens_equal_one_token_decode(T, impl):
    """Verify token t's bits (T tokens in one call) equal a one-token call at
    that token's position — the property that makes speculative verify equal
    plain decode — for the key-parallel (bf16 / int8) and tile kernels, in a
    batch with slots. Lengths straddle chunk (512) and step (32 / 64)
    boundaries."""
    q8 = impl.endswith("_q8")
    kind = impl.removesuffix("_q8")
    if kind == "tile" and not tile_ready():
        pytest.skip("tensor-op tile kernel unavailable on this GPU")
    lengths = [1030, 37, 513, 520]
    q, k, v = _rand_kv(lengths, T, 70 + T)
    full = _attn(q, k, v, lengths, q8, impl=kind, row_lengths=lengths)
    for b, n in enumerate(lengths):
        for t in range(T):
            m = n - (T - 1 - t)
            one = _attn(
                q[b : b + 1, :, t : t + 1],
                k[b : b + 1],
                v[b : b + 1],
                [m],
                q8,
                impl=kind,
                row_lengths=[m],
            )
            assert mx.array_equal(full[b : b + 1, :, t : t + 1], one), (b, t)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("T", [1, 3, 8])
def test_key_parallel_row_bits_independent_of_batch(T, q8):
    """A row's output bits do not depend on its batch neighbours, the grid
    size (``max_length``) or the launch mode — the property speculative verify
    (T <= 8) vs plain decode relies on."""
    lengths = [2049, 700, 37, 512]
    q, k, v = _rand_kv(lengths, T, 60 + T)
    full = _attn(q, k, v, lengths, q8, row_lengths=lengths)
    dense = _attn(q, k, v, lengths, q8, max_length=8192)
    assert mx.array_equal(full, dense)
    for b, n in enumerate(lengths):
        sl = slice(b, b + 1)
        alone = _attn(q[sl], k[sl], v[sl], [n], q8, row_lengths=[n])
        assert mx.array_equal(full[sl], alone), b


def test_other_head_dim_falls_back_to_per_head():
    mx.random.seed(7)
    d = 128
    k = mx.random.normal((2, HKV, 512, d)).astype(mx.bfloat16)
    v = mx.random.normal((2, HKV, 512, d)).astype(mx.bfloat16)
    q = mx.random.normal((2, H, 1, d)).astype(mx.bfloat16)
    lengths = [300, 40]
    out = ragged_decode_attention(
        q, k, v, mx.array(lengths), d**-0.5, row_lengths=lengths
    )
    for b, n in enumerate(lengths):
        ref = mx.fast.scaled_dot_product_attention(
            q[b : b + 1], k[b : b + 1, :, :n], v[b : b + 1, :, :n], scale=d**-0.5
        )
        err = mx.max(mx.abs(out[b : b + 1].astype(mx.float32) - ref.astype(mx.float32)))
        assert err.item() < 4e-3
    with pytest.raises(ValueError):
        ragged_decode_attention(
            q, k, v, mx.array(lengths), d**-0.5, impl="key_parallel"
        )


@pytest.mark.parametrize("q8", [False, True])
def test_slots_address_buffer_rows(q8):
    """Query row b reads buffer row ``slots[b]``: a permuted, over-allocated
    buffer gives the same bits as the dense one."""
    lengths = [700, 37, 1030]
    q, k, v = _rand_kv(lengths, 2, 80)
    perm = [2, 0, 3]  # buffer row of each query row; row 1 is a free slot
    z = mx.zeros_like(k[:1])
    kb = mx.concatenate([k[1:2], z, k[0:1], k[2:3]])
    vb = mx.concatenate([v[1:2], z, v[0:1], v[2:3]])
    slots = mx.array(perm, dtype=mx.int32)
    for kw in ({"row_lengths": lengths}, {"max_length": 2048}, {"impl": "per_head"}):
        out = _attn(q, kb, vb, lengths, q8, slots=slots, **kw)
        assert mx.array_equal(out, _attn(q, k, v, lengths, q8, **kw)), kw


@pytest.mark.parametrize("batch_cache", [False, True])
def test_dense_lane_matches_ragged_cache_bits(batch_cache):
    """The speculative lane's one-row cache (KVCache, or the verify path's
    one-row BatchKVCache) through the lane kernel gives the same bits as the
    same row in a batch call of that kernel (decode T=1 and verify T=4), and
    nothing changes while the lane is off."""
    from mlx_vlm.models.cache import BatchKVCache as VlmBatchKVCache
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.blocks.kv import dense_lane_attention, set_dense_lane

    mx.random.seed(90)
    n = 1300
    k = mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16)
    for T in (1, 4):
        c = VlmBatchKVCache([0]) if batch_cache else KVCache()
        c.update_and_fetch(k, v)
        q = mx.random.normal((1, H, T, D)).astype(mx.bfloat16)
        nk = mx.random.normal((1, HKV, T, D)).astype(mx.bfloat16)
        c.update_and_fetch(nk, nk)
        assert dense_lane_attention(q, c, D**-0.5) is None  # lane off
        set_dense_lane(True)
        try:
            out = dense_lane_attention(q, c, D**-0.5)
        finally:
            set_dense_lane(False)
        kk = mx.concatenate([k, nk], axis=2)
        vv = mx.concatenate([v, nk], axis=2)
        other = mx.random.normal((1, HKV, n + T, D)).astype(mx.bfloat16)
        batch = ragged_decode_attention(
            mx.concatenate([q, q]),
            mx.concatenate([other, kk]),
            mx.concatenate([other, vv]),
            mx.array([40, n + T]),
            D**-0.5,
            row_lengths=[40, n + T],
            impl="tile" if tile_ready() else "auto",
        )
        assert mx.array_equal(out, batch[1:])


@pytest.mark.parametrize("prev", [1000, 1017, 1020, 1023])
@pytest.mark.parametrize("T", [1, 3, 7])
def test_dense_lane_verify_equals_decode_after_rollback_growth(prev, T):
    """After a rollback, a stock cache grows to ``offset + 256`` (a capacity
    that is not a multiple of 64). Each verify token through the lane kernel
    must still equal a one-token decode at its position over an aligned
    buffer — the tile kernel's key windows may not depend on the capacity."""
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.blocks.kv import dense_lane_attention, set_dense_lane

    if not tile_ready():
        pytest.skip("tensor-op tile kernel unavailable on this GPU")
    mx.random.seed(prev + T)
    total = prev + T
    k = mx.random.normal((1, HKV, 1280, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, 1280, D)).astype(mx.bfloat16)
    q = mx.random.normal((1, H, T, D)).astype(mx.bfloat16)
    c = KVCache()
    c.update_and_fetch(k[:, :, :1024], v[:, :, :1024])  # capacity 1024
    c.trim(1024 - prev)  # rollback to ``prev``
    c.update_and_fetch(k[:, :, prev:total], v[:, :, prev:total])
    assert c.offset == total
    set_dense_lane(True)
    try:
        out = dense_lane_attention(q, c, D**-0.5)
    finally:
        set_dense_lane(False)
    assert c.keys.shape[2] % 64 == 0
    for t in range(T):
        m = total - (T - 1 - t)
        one = ragged_decode_attention(
            q[:, :, t : t + 1],
            k,
            v,
            mx.array([m]),
            D**-0.5,
            row_lengths=[m],
            impl="tile",
        )
        assert mx.array_equal(out[:, :, t : t + 1], one), t


def test_tile_bits_independent_of_capacity():
    """Same keys in buffers of different capacities (multiples of 64): same
    bits (the lane pads other capacities to one)."""
    if not tile_ready():
        pytest.skip("tensor-op tile kernel unavailable on this GPU")
    mx.random.seed(5)
    k = mx.random.normal((1, HKV, 1600, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, 1600, D)).astype(mx.bfloat16)
    for n in (1000, 1023, 1025, 1087):
        q = mx.random.normal((1, H, 1, D)).astype(mx.bfloat16)
        outs = [
            ragged_decode_attention(
                q,
                mx.contiguous(k[:, :, :cap]),
                mx.contiguous(v[:, :, :cap]),
                mx.array([n]),
                D**-0.5,
                row_lengths=[n],
                impl="tile",
            )
            for cap in (-(-n // 64) * 64, 1536, 1600)
        ]
        assert all(mx.array_equal(outs[0], o) for o in outs[1:]), n


def test_supports_only_qwen3_5_attention():
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import language as lang

    class Other(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

    from types import SimpleNamespace

    from yunshu_engine.arch.qwen35.hooks import _is_qwen35_attention

    ragged_kv.register_attention_patcher(
        _is_qwen35_attention,
        ragged_kv.patch_qwen35_attention,
        ragged_kv.patch_qwen35_verify,
    )
    assert not ragged_kv.supports(Other())
    attn = lang.Qwen3_5Attention.__new__(lang.Qwen3_5Attention)
    nn.Module.__init__(attn)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [SimpleNamespace(self_attn=attn)]

    assert ragged_kv.supports(Holder())
    attn.q_proj = nn.Linear(4, 4)
    attn.q_proj.weight = attn.q_proj.weight.astype(mx.bfloat16)
    assert ragged_kv.supports(Holder())
    attn.q_proj.weight = attn.q_proj.weight.astype(mx.float16)
    assert not ragged_kv.supports(
        Holder()
    )  # bf16-only kernels, no fallback once ragged
    attn.q_proj = nn.QuantizedLinear(64, 64, bits=4)
    attn.q_proj.scales = attn.q_proj.scales.astype(mx.bfloat16)
    assert ragged_kv.supports(Holder())

    # the tuned 27B projections are packed modules: a uint32 weight and no scales attribute
    # (2026-10-20: reading uint32 as "not bf16" turned ragged KV off and broke spec on == off)
    class Packed(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((8, 8), dtype=mx.uint32)

    attn.q_proj = Packed()
    assert ragged_kv.supports(Holder())


def test_dense_lane_head_dim_128_takes_the_per_head_kernel():
    """The tile kernel is D=256 only; another head size must not select it (it would raise)."""
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.blocks.kv import dense_lane_attention, set_dense_lane

    d = 128
    mx.random.seed(91)
    k = mx.random.normal((1, HKV, 256, d)).astype(mx.bfloat16)
    c = KVCache()
    c.update_and_fetch(k, k)
    q = mx.random.normal((1, H, 1, d)).astype(mx.bfloat16)
    c.update_and_fetch(k[:, :, :1], k[:, :, :1])
    set_dense_lane(True)
    try:
        out = dense_lane_attention(q, c, d**-0.5)
    finally:
        set_dense_lane(False)
    assert out is not None and out.shape == q.shape
