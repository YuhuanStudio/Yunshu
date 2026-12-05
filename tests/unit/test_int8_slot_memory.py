"""Memory of the int8 slot pool (YUNSHU_KV_PRECISION=int8): the option must save memory, not add transients.

Metal-only (the quantize kernel); runs on the M3 under m3run. A pool of L layers holds one row of N keys: int8 codes
plus fp16 scales must resident-cost <= 0.55 x the bf16 pool, writing the row must not peak above the pool plus one
layer's bf16 source, and growing the pool for decode must not hold two copies of more than one layer."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

if not mx.metal.is_available():
    pytest.skip("int8 KV kernels need the Metal GPU", allow_module_level=True)

from yunshu_engine.round_driver.batch import Slots  # noqa: E402

L, HKV, D, N = 4, 4, 256, 8192
LAYER_BF16 = 2 * HKV * N * D * 2  # K + V bf16 of one layer, bytes
# The int8 write's measured peak is one of two values: within the bound, or 241172512 B = bound + 2 MiB + 32 B (2 of 25 runs on the M3, the same number each time): a small
# transient (the quantize call's scale / index buffers, allocator page granularity) that is alive at the peak or not, by timing. The claim is "no full extra copy" (one layer = 32 MiB
# per write), so 4 MiB of slack keeps the test sensitive to a layer-sized copy.
ALLOC_SLACK = 4 * 2**20


def _settle():
    """Drop what MLX still holds after the last evaluation. The command buffer of the previous eval keeps its inputs and
    outputs referenced until a later dispatch flushes it (one quantize call's K, V, codes and scales = 51 MiB here, seen
    as a constant "residual" that was no leak of the pool): flush with a trivial eval, then free the allocator cache."""
    last = None
    # until two readings agree: how many dispatches the command buffer needs to let go is not fixed (D11: held 128 vs 192 MiB run to run)
    for _ in range(8):
        _drain()
        mx.clear_cache()
        now = mx.get_active_memory()
        if now == last:
            break
        last = now


def _drain():
    """Complete the queued work and flush the command buffer with a trivial dispatch: MLX releases a freed buffer when the command buffer that used it completes, so without
    this the peak of a loop that drops a source and allocates the next one depends on that timing (the 168-200 MiB spread of the per-layer join against a ~192 MiB bound)."""
    mx.synchronize()
    mx.eval(mx.zeros(1) + 1)
    mx.synchronize()


@pytest.fixture(autouse=True)
def gpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(previous)


def _fill(kv_format: str):
    _settle()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    slots = Slots(L, kv_format)
    slots.reserve(N)
    slot = slots.alloc()
    sources = []
    for _i in range(L):
        k = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        v = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        mx.eval(k, v)
        sources.append((k, v))
    # the last layer's float32 normal samples (64 MiB here) stay referenced by the unflushed command buffer until a later
    # dispatch: whether they were still counted decided ``held`` run to run (bf16 128 MiB, int8 192 MiB on a failing run)
    _settle()
    # the row's own bf16 cache, from its arrays (an active-memory difference carried whatever the command buffer still held)
    held = sum(k.nbytes + v.nbytes for k, v in sources)
    peak0 = mx.get_peak_memory()
    mx.reset_peak_memory()
    for i, (k, v) in enumerate(sources):
        slots.write_prefix(i, slot, k, v, N)
        mx.eval(*slots.arrays())
    peak = mx.get_peak_memory() - base
    pool = sum(a.nbytes for a in slots.arrays())
    del sources, k, v  # the loop variables hold the last layer's source otherwise
    _settle()
    steady = mx.get_active_memory() - base
    return slots, pool, held, peak, steady, peak0


def test_int8_pool_costs_about_half_of_bf16_and_the_write_adds_no_full_copy():
    _s, pool16, held, peak16, steady16, _ = _fill("bf16")
    _s, pool8, held8, peak8, steady8, _ = _fill("int8")
    assert abs(held - held8) < 2**20
    assert pool8 <= 0.55 * pool16, (pool8, pool16)
    assert steady8 <= 0.55 * steady16 + 1024, (steady8, steady16)
    # writing: the row's bf16 cache + the int8 pool + at most one layer of scratch
    assert peak8 <= held8 + pool8 + LAYER_BF16 + ALLOC_SLACK, (peak8, held8, pool8)


def test_growing_the_int8_pool_for_decode_copies_one_layer_at_a_time():
    slots, pool, *_ = _fill("int8")
    _settle()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    slots.reserve(N + 2048)
    mx.eval(*slots.arrays())
    peak = mx.get_peak_memory() - base
    grown = sum(a.nbytes for a in slots.arrays()) - pool
    one_layer = pool // L
    assert peak <= grown + 2 * one_layer, (peak, grown, one_layer)


def test_a_layer_write_leaves_nothing_resident_but_the_pool():
    """After each layer's write the resident memory is the row's bf16 cache + the pool so far: no codes, scales or
    quantize outputs kept alive next to the pool (the residual per layer is the assertion message)."""
    slots = Slots(L, "int8")
    slots.reserve(N)
    slot = slots.alloc()
    _settle()
    base = mx.get_active_memory()
    sources = []
    for _i in range(L):
        k = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        v = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        mx.eval(k, v)
        sources.append((k, v))
    k = v = None
    held = mx.get_active_memory() - base
    residual = []
    for i, (k, v) in enumerate(sources):
        slots.write_prefix(i, slot, k, v, N)
        mx.eval(*slots.arrays())
        _settle()
        pool = sum(a.nbytes for a in slots.arrays())
        residual.append(mx.get_active_memory() - base - held - pool)
    assert max(residual) < 2**21, residual


def test_dropping_each_source_after_its_write_frees_it_for_both_formats():
    """The join frees a row's bf16 layer once it is written: resident must fall to pool + the layers not yet written,
    for bf16 and int8 alike (the residual per layer and format is the assertion message)."""
    out = {}
    for kv_format in ("bf16", "int8"):
        slots = Slots(L, kv_format)
        slots.reserve(N)
        slot = slots.alloc()
        _settle()
        base = mx.get_active_memory()
        sources = []
        for _i in range(L):
            k = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
            v = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
            mx.eval(k, v)
            sources.append((k, v))
        k = v = None
        residual = []
        for i in range(L):
            k, v = sources[i]
            slots.write_prefix(i, slot, k, v, N)
            mx.eval(*slots.arrays())
            sources[i] = None
            k = v = None
            _settle()
            pool = sum(a.nbytes for a in slots.arrays())
            left = (L - 1 - i) * LAYER_BF16
            residual.append(mx.get_active_memory() - base - pool - left)
        out[kv_format] = residual
    assert max(max(r) for r in out.values()) < 2**21, out


def test_where_the_int8_quantize_call_leaves_memory_behind():
    """Bisect of the int8 write: the residual resident bytes after (A) only quantizing and dropping the outputs,
    (B) quantizing and storing into a pool buffer, each with the source dropped."""
    from yunshu_engine.kernels import ragged_attention as ra

    res = {}
    for stage in ("A_quantize_only", "B_store"):
        _settle()
        base = mx.get_active_memory()
        k = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        v = mx.random.normal((1, HKV, N, D)).astype(mx.bfloat16)
        mx.eval(k, v)
        kq, ks, vq, vs = ra.quantize_kv_pair(k[:, :, :N, :], v[:, :, :N, :])
        mx.eval(kq, ks, vq, vs)
        if stage == "B_store":
            buf = mx.zeros((1, HKV, N, D), mx.int8)
            buf[0, :, :N, :] = kq[0]
            mx.eval(buf)
            keep = buf.nbytes
        else:
            keep = 0
        del k, v, kq, ks, vq, vs
        _settle()
        res[stage] = mx.get_active_memory() - base - keep
    assert max(res.values()) < 2**21, res


def _join_peak(kv_format: str, per_layer: bool):
    """(total peak, row cache bytes, pool bytes), all above the idle level, of the join into the slot pool. ``per_layer``
    False is the join as it was (every layer written lazily, one evaluation of the whole pool afterwards, the row cache
    dropped at the end); True is the join now: ``Slots.settle_layer`` and the layer's row cache dropped before the next."""
    slots = Slots(L, kv_format)
    sources = []
    _settle()
    base = mx.get_active_memory()
    for _i in range(L):
        k = mx.random.normal((1, HKV, N, D), dtype=mx.bfloat16)
        v = mx.random.normal((1, HKV, N, D), dtype=mx.bfloat16)
        mx.eval(k, v)
        sources.append([k, v])
    k = v = None
    held = 2 * L * HKV * N * D * 2
    # room beyond the row, as the driver reserves: a write covering the whole buffer could alias
    slots.reserve(N + 512)
    slot = slots.alloc()
    _settle()
    mx.reset_peak_memory()
    for i in range(L):
        k, v = sources[i]
        slots.write_prefix(i, slot, k, v, N)
        k = v = None
        if per_layer:
            slots.settle_layer(i)
            sources[i] = None
            # the layer's source is released before the next layer allocates, as the claim says; its release is not left to a race with the next dispatch
            _drain()
    if not per_layer:
        mx.eval(*slots.arrays())
        sources.clear()
    peak = mx.get_peak_memory() - base
    pool = sum(a.nbytes for a in slots.arrays())
    return peak, held, pool


def test_a_join_that_settles_each_layer_peaks_at_the_row_cache_plus_one_layer_not_plus_the_pool():
    out = {}
    for fmt in ("bf16", "int8"):
        for per_layer in (False, True):
            out[(fmt, per_layer)] = _join_peak(fmt, per_layer)
    detail = {
        f"{f}/{'layer' if p else 'all'}": tuple(x // 2**20 for x in v)
        for (f, p), v in out.items()
    }
    # (peak, row cache, pool) in MiB. Measured on the M3: bf16 264 / 168-200 and int8 336 / 180 (all-at-once / per layer)
    for fmt in ("bf16", "int8"):
        peak, held, pool = out[(fmt, True)]
        # the row cache + about one layer
        assert peak <= held + 2 * pool // L + LAYER_BF16, detail
        # clearly below the all-at-once join (bf16 per layer measured 168-200)
        assert peak < out[(fmt, False)][0] - pool // 4, detail
    # the symptom of the 27B: the all-at-once int8 join peaked above the bf16 one (transient quantize outputs of every layer)
    assert out[("int8", False)][0] > out[("bf16", False)][0], detail
