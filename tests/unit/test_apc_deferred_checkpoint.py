"""Checkpoint snapshots precede mutation; their admission follows first-token delivery."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from tests.support.apc_manager_support import _coordinator, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def test_checkpoint_is_deferred_and_its_lazy_arrays_survive_live_mutation(monkeypatch):
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 2, 3)), mx.ones((1, 2, 3)) * 7]
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 3)
    calls = []

    def store(ids, cache, **kwargs):
        calls.append((ids, cache, kwargs))
        return True

    monkeypatch.setattr(manager, "store_exact_cache", store)
    assert coordinator.store_checkpoint(list(range(32)), [rec, kv], extra_hash=91)
    assert calls == []
    # Mutate the same mx.array objects, replace state, and append KV before evaluating
    # the snapshot. A borrowed cache (or a shallow Python copy) fails this assertion.
    rec.cache[0][:] = 9
    rec.cache[1] = mx.zeros((1, 2, 3))
    kv.keys[:, :, :32, :] = 8
    kv.update_and_fetch(mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 4)))
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1
    ids, frozen, kwargs = calls[0]
    assert ids == tuple(range(32))
    assert kwargs == {"extra_hash": 91, "_generation": 0, "_owned": True}
    assert frozen[1].offset == 32
    assert frozen[0].cache[0].tolist() == [[[1.0] * 3] * 2]
    assert frozen[0].cache[1].tolist() == [[[7.0] * 3] * 2]
    assert frozen[1].keys[:, :, :32, :].tolist() == [[[[1.0] * 4] * 32]]
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1


def test_cancel_before_first_token_drops_pending_checkpoint(monkeypatch):
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    coordinator.store_checkpoint(list(range(32)), [rec])
    coordinator.discard_deferred_checkpoints()
    coordinator.flush_deferred_checkpoints()
    assert calls == []


def test_zero_budget_still_defers_and_never_writes_inline(monkeypatch):
    """SPEC-65c Q2: a zero tier budget no longer forces the synchronous upstream store.

    The budget gate used to send every over-budget capture to _store_unfenced -- upstream's
    synchronous serialization on the calling (driver) thread. before10 measured it: a
    249856-token checkpoint (6280 MiB over a 2 GiB tier) held the driver thread 3386 ms
    ("deferred=True, other rows 1") and silenced the streaming row 4429.6 ms. A capturable
    store now ALWAYS defers; the per-row flush hands it to the writer (lead ruling
    12-20 16:3x, design note rsi/s65c/q2-design.md).
    """
    from mlx_vlm.apc import _cache_nbytes

    manager = _mgr()
    manager.memory_max_bytes = 0
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    coordinator.store_checkpoint(list(range(32)), [rec])
    assert calls == []  # nothing inline on the calling thread, at any budget
    assert coordinator._deferred_bytes == _cache_nbytes([rec])
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1


def test_batch_rows_use_upstream_extraction(monkeypatch):
    from mlx_vlm.models.cache import BatchKVCache

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    kv = BatchKVCache(mx.array([0, 0]))
    kv.update_and_fetch(mx.ones((2, 1, 32, 4)), mx.ones((2, 1, 32, 4)))
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    coordinator.store_checkpoint(list(range(32)), [kv], batch_idx=1)
    assert len(calls) == 1
    assert getattr(coordinator, "_deferred_bytes", 0) == 0


def test_single_speculative_batch_captures_a_normalized_lazy_kv_row(monkeypatch):
    from mlx_vlm.models.cache import BatchKVCache

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    kv = BatchKVCache([0])
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 2)
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    assert coordinator.store_checkpoint(list(range(32)), [kv], batch_idx=0)
    assert calls == []
    kv.keys[:, :, :32, :] = 9
    coordinator.flush_deferred_checkpoints()
    snapshot = calls[0][1][0]
    assert type(snapshot) is KVCache
    assert snapshot.offset == 32
    assert snapshot.keys.tolist() == [[[[1.0] * 4] * 32]]
    assert snapshot.values.tolist() == [[[[2.0] * 4] * 32]]


def test_pending_captures_always_defer_even_over_the_budget(monkeypatch):
    """SPEC-65c Q2: the tier budget tracks deferred captures but no longer caps them.

    Two over-budget captures both defer (the old gate stored the second one synchronously);
    _deferred_bytes stays honest for the accounting and the flush stores both.
    """
    from mlx_vlm.apc import _cache_nbytes

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    size = _cache_nbytes([rec])
    manager.memory_max_bytes = size
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    coordinator.store_checkpoint(list(range(32)), [rec])
    coordinator.store_checkpoint(list(range(48)), [rec])
    assert calls == []  # both deferred; neither written inline on the calling thread
    assert coordinator._deferred_bytes == 2 * size  # tracked, not capped
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 2
    assert coordinator._deferred_bytes == 0  # the flush resets the accounting


def test_full_tier_defers_captures_instead_of_storing_inline(monkeypatch):
    """SPEC-65c Q2: resident entries filling the tier no longer push new captures inline.

    The old gate read resident_bytes() and refused to defer once resident + pending + size
    exceeded the tier; the capture went to the synchronous store on the driver thread. The
    deferred footprint is still tracked (_deferred_bytes) -- the handoff's outstanding-bytes
    accounting at flush time is the pressure valve, not a capture-time refusal.
    """
    from mlx_vlm.apc import _cache_nbytes

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    size = _cache_nbytes([rec])
    manager.memory_max_bytes = size
    monkeypatch.setattr(manager, "resident_bytes", lambda: size)
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    coordinator.store_checkpoint(list(range(32)), [rec])
    assert calls == []  # deferred even with the tier full
    assert coordinator._deferred_bytes == size
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1


def test_publication_preserves_the_capturing_request_generation():
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    manager.begin_request()
    coordinator.store_checkpoint(list(range(128)), [rec], extra_hash=91)
    manager.begin_request()  # another group starts while the snapshot is pending
    coordinator.flush_deferred_checkpoints()
    assert list(manager._born.values()) == [1]
    assert manager._generation == 2
    manager.store_exact_cache(list(range(160)), [rec], extra_hash=91)
    assert [len(e.token_ids) for e in manager._exact_cache.values()] == [160]
    assert manager._born[next(iter(manager._exact_cache))] == 2


def test_late_capture_keeps_its_groups_generation():
    manager = _mgr()
    first = _coordinator(manager)
    first.checkpoint_lengths(list(range(128)), set())
    other = _coordinator(manager)
    other.checkpoint_lengths(list(range(160)), set())
    first.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    first.store_checkpoint(list(range(127)), [rec])
    first.flush_deferred_checkpoints()
    assert list(manager._born.values()) == [1]


def test_lone_row_arithmetic_revision_is_in_apc_identity():
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.engine import Engine

    engine = Engine.__new__(Engine)
    engine._model = SimpleNamespace(
        language_model=SimpleNamespace(
            named_modules=lambda: [
                ("proj", lane_linear.LaneLinear.__new__(lane_linear.LaneLinear))
            ]
        )
    )
    assert engine._prefill_kernel_id().endswith("+single-row-invariant-v1")


def test_sg8_target_also_versions_its_lone_row_arithmetic(monkeypatch):
    import mlx.nn as nn

    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import batch_invariant

    monkeypatch.setitem(batch_invariant._STATE, "installed", True)
    engine = Engine.__new__(Engine)
    proj = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=4)
    engine._model = SimpleNamespace(
        language_model=SimpleNamespace(named_modules=lambda: [("proj", proj)])
    )
    assert engine._prefill_kernel_id().endswith("+single-row-invariant-v1")


def test_single_restore_preserves_capacity_without_aliasing_array_handles():
    manager = _mgr()
    coordinator = _coordinator(manager)
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 2)
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    mx.eval(kv.keys, kv.values, rec.state)
    caches, prefix = coordinator.merge_rows([{"warm_cache": [rec, kv]}], [32])
    batch = caches[1]
    assert prefix == batch._idx == 32
    assert batch.keys.shape == kv.keys.shape  # 256-token reservation survives
    assert batch.keys is not kv.keys
    assert batch.values is not kv.values
    batch.keys[..., :32, :] = 9
    assert kv.keys[..., :32, :].tolist() == [[[[1.0] * 4] * 32]]
    source_capacity = batch.keys.shape[2]
    batch.update_and_fetch(mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 4)))
    assert batch.keys.shape[2] == source_capacity
    assert kv.offset == 32


def test_multirow_restore_keeps_upstream_merge():
    manager = _mgr()
    coordinator = _coordinator(manager)
    rows = []
    for n in (32, 48):
        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
        rows.append({"warm_cache": [kv]})
    merged, prefix = coordinator.merge_rows(rows, [32, 48])
    assert prefix == 48
    assert merged[0].keys.shape[:3] == (2, 1, 48)


def test_deferred_policy_survives_prefill_descriptor_release():
    from mlx_vlm.apc import _sequence_hash

    manager = _mgr()
    coordinator = _coordinator(manager)
    ids = list(range(300))
    policy = {"points": [(80, 300), (113, 3600)], "writes": [(113, 3600)], "written": 0}
    coordinator.set_request(ids, policy)
    coordinator.checkpoint_lengths(ids, set())
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    assert not coordinator.store_checkpoint(ids[:80], [rec])
    assert coordinator.store_checkpoint(ids[:113], [rec])
    assert policy["written"] == 0
    assert manager._span_plans == {}
    coordinator.release_request(ids, policy)
    coordinator.flush_deferred_checkpoints()
    key = _sequence_hash(tuple(ids[:113]), 0, manager.block_size)
    assert policy["written"] == 113
    assert manager._span_plans[key] == (80,)
    assert manager._retention[key][1] == 3600


def test_rejected_deferred_admission_does_not_publish_policy(monkeypatch):
    manager = _mgr()
    coordinator = _coordinator(manager)
    ids = list(range(300))
    policy = {"points": [(113, 300)], "written": 0}
    coordinator.set_request(ids, policy)
    coordinator.checkpoint_lengths(ids, set())
    coordinator.defer_checkpoint_stores = True
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    assert coordinator.store_checkpoint(ids[:113], [rec])
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: False)
    coordinator.flush_deferred_checkpoints()
    assert policy["written"] == 0
    assert manager._retention == {}
    assert manager._span_plans == {}


@pytest.mark.parametrize(
    "slots", [(False, False), (False, True), (True, False), (True, True)]
)
def test_private_arrays_restore_view_matches_upstream_state_and_metadata(slots):
    from yunshu_engine.apc_manager import single_native_arrays_row

    source = ArraysCache(2)
    source.cache = [
        mx.full((1, 2, 3), i + 2) if present else None
        for i, present in enumerate(slots)
    ]
    source.lengths = mx.array([12])
    source.left_padding = mx.array([3])
    expected = ArraysCache.merge([source])
    restored = single_native_arrays_row(source)
    assert restored is not None
    mx.eval(expected.state, restored.state)
    for a, b in zip(restored.state, expected.state, strict=True):
        if b is None:
            assert a is None
        else:
            assert mx.array_equal(a, b).item()
    assert restored.lengths is expected.lengths is None
    assert (restored.left_padding is None) == (expected.left_padding is None)
    if expected.left_padding is not None:
        assert restored.left_padding.tolist() == expected.left_padding.tolist()
    assert source.lengths.tolist() == [12]
    assert source.left_padding.tolist() == [3]
    if not source.empty():
        index = next(i for i, a in enumerate(source.cache) if a is not None)
        assert restored[index] is not source[index]
        original = source[index].tolist()
        restored[index][:] = 99
        assert source[index].tolist() == original
        source[index][:] = 17
        assert restored[index].tolist() == [[[99.0] * 3] * 2]


def test_private_arrays_restore_view_rejects_multirow_and_custom_contracts():
    from yunshu_engine.apc_manager import single_native_arrays_row

    source = ArraysCache(1)
    source.cache = [mx.ones((2, 2, 3))]
    assert single_native_arrays_row(source) is None

    class CustomArraysCache(ArraysCache):
        pass

    assert single_native_arrays_row(CustomArraysCache(1)) is None


@pytest.mark.parametrize("fresh", [1, 63, 64])
def test_arrays_restore_view_only_for_known_suffix_prefill(monkeypatch, fresh):
    from mlx_vlm import apc_adapters

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.prepare_prefill([32 + fresh], prefill_step_size=2048)
    source = ArraysCache(1)
    source.cache = [mx.ones((1, 2, 3))]
    calls = []
    merge = apc_adapters.merge_cache_entries

    def observed(entries, prefix_lens):
        calls.append(entries[0])
        return merge(entries, prefix_lens)

    monkeypatch.setattr(apc_adapters, "merge_cache_entries", observed)
    restored, prefix = coordinator.merge_rows([{"warm_cache": [source]}], [32])
    assert calls == ([] if fresh >= 64 else [source])
    assert prefix == 32
    assert restored[0][0].tolist() == source[0].tolist()
    assert restored[0][0] is not source[0]


def test_flush_frees_superseded_checkpoints_before_copying_the_new_ones(monkeypatch):
    from yunshu_engine import apc_manager

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)))
    log = []
    real_release = manager.release_superseded
    monkeypatch.setattr(
        manager,
        "release_superseded",
        lambda *a, **kw: (log.append("release"), real_release(*a, **kw))[1],
    )
    monkeypatch.setattr(
        apc_manager, "materialize", lambda lists, *a, **kw: log.append("copy")
    )
    monkeypatch.setattr(
        manager, "store_exact_cache", lambda *a, **kw: log.append("store") or True
    )
    assert coordinator.store_checkpoint(list(range(32)), [kv])
    coordinator.flush_deferred_checkpoints()
    assert log == ["release", "copy", "store"]


def test_superseded_checkpoint_is_gone_before_the_copy_is_made():
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    old = KVCache()
    old.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)))
    manager.begin_request()
    assert manager.store_exact_cache(list(range(32)), [old])
    assert len(manager._exact_cache) == 1
    manager.begin_request()
    live = KVCache()
    live.update_and_fetch(mx.ones((1, 1, 48, 4)), mx.ones((1, 1, 48, 4)))
    seen = []
    from yunshu_engine import apc_manager

    real = apc_manager.materialize
    apc_manager.materialize = lambda lists, *a, **kw: (
        seen.append(len(manager._exact_cache)),
        real(lists, *a, **kw),
    )[1]
    try:
        assert coordinator.store_checkpoint(list(range(48)), [live])
        coordinator.flush_deferred_checkpoints()
    finally:
        apc_manager.materialize = real
    assert seen == [0]  # the 32-token checkpoint was released before the copy
    assert [len(e.token_ids) for e in manager._exact_cache.values()] == [48]


def test_materialize_groups_by_bytes_with_identical_values(
    monkeypatch,
):
    from yunshu_engine.apc_manager import materialize

    lists = [[mx.ones((2, 2)) * (10 * j + i) + 0 for i in range(10)] for j in range(2)]
    calls = []
    real = mx.eval
    monkeypatch.setattr(mx, "eval", lambda xs: (calls.append(len(xs)), real(xs))[1])
    materialize(lists, limit_bytes=64)  # each array is 16 bytes: 2 positions per eval
    assert calls == [4, 4, 4, 4, 4]
    calls.clear()
    materialize(
        lists
    )  # a small cache is one evaluation (each one is a synchronization)
    assert calls == [20]
    assert [x.tolist()[0][0] for x in lists[1]] == [10.0 + i for i in range(10)]
    # unequal lengths still evaluate everything
    ragged = [[mx.ones(3) + 1 for _ in range(5)], [mx.ones(3) + 2 for _ in range(2)]]
    materialize(ragged, limit_bytes=24)
    assert ragged[1][1].tolist() == [3.0, 3.0, 3.0]


def test_materialize_of_nothing_is_a_noop():
    from yunshu_engine.apc_manager import materialize

    materialize([])
    materialize([[]])


def _pending(n, kv_rows, extra_hash=0, generation=1, with_state=True):
    kv = KVCache()
    kv.keys = mx.arange(kv_rows * 4, dtype=mx.float32).reshape(1, 1, kv_rows, 4)
    kv.values = kv.keys + 1000
    kv.offset = kv_rows
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2)) * n]
    targets = [rec.cache[0], kv.keys, kv.values]
    return (tuple(range(n)), [rec, kv], extra_hash, targets, generation, None, ())


def test_shorter_checkpoint_becomes_views_of_the_longer_one_with_equal_bits():
    from yunshu_engine.apc_manager import share_prefix_rows

    short, long_ = _pending(32, 32), _pending(48, 48)
    own_keys = short[1][1].keys
    expected = own_keys.tolist()
    views = share_prefix_rows([short, long_])
    mx.eval(views)
    kv_s = short[1][1]
    assert kv_s.keys is not own_keys  # its own copy is dropped, never evaluated
    assert kv_s.keys.shape == (1, 1, 32, 4)
    assert kv_s.keys.tolist() == expected  # identical rows
    assert kv_s.values.tolist() == (own_keys + 1000).tolist()
    assert len(short[3]) == 1  # only the recurrent state is still copied on its own
    assert len(long_[3]) == 3
    assert short[1][0].cache[0].tolist() == [[32.0, 32.0]]  # recurrent state untouched


def test_prefix_rows_are_not_shared_beyond_the_tail_across_requests_or_keys():
    from yunshu_engine.apc_manager import share_prefix_rows

    far = (_pending(32, 32), _pending(32 + 5000, 8))  # > max_tail apart
    assert share_prefix_rows(list(far)) == []
    other_key = (_pending(32, 32), _pending(48, 48, extra_hash=7))
    assert share_prefix_rows(list(other_key)) == []
    other_gen = (_pending(32, 32), _pending(48, 48, generation=2))
    assert share_prefix_rows(list(other_gen)) == []
    divergent = _pending(48, 48)
    divergent = (tuple(range(1, 49)), *divergent[1:])
    assert share_prefix_rows([_pending(32, 32), divergent]) == []


def test_flush_stores_the_shared_checkpoint_without_copying_its_rows(monkeypatch):
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    live = KVCache()
    live.update_and_fetch(mx.ones((1, 1, 48, 4)), mx.ones((1, 1, 48, 4)) * 3)
    short = KVCache()
    short.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 3)
    coordinator.store_checkpoint(list(range(32)), [short])
    coordinator.store_checkpoint(list(range(48)), [live])
    coordinator.flush_deferred_checkpoints()
    entries = {len(e.token_ids): e for e in manager._exact_cache.values()}
    assert set(entries) == {32, 48}
    s, big = entries[32].prompt_cache[0], entries[48].prompt_cache[0]
    assert s.keys.tolist() == big.keys[..., :32, :].tolist()
    assert s.offset == 32 and big.offset == 48


def test_restore_with_growth_equals_upstream_clone_bit_for_bit_in_one_copy():
    import mlx_vlm.apc as upstream

    from yunshu_engine import apc_manager  # noqa: F401  (installs the clone)

    clone = upstream._clone_prompt_cache_for_apc
    original = clone._upstream
    for rows, capacity in ((40, 300), (40, 40), (300, 100), (257, 600)):
        kv = KVCache()
        kv.keys = mx.arange(rows * 4, dtype=mx.float32).reshape(1, 1, rows, 4)
        kv.values = kv.keys * 3 + 1
        kv.offset = rows
        rec = ArraysCache(1)
        rec.cache = [mx.ones((1, 2))]
        a = clone([rec, kv], min_capacity_tokens=capacity)
        b = original([rec, kv], min_capacity_tokens=capacity)
        assert a[1].keys.shape == b[1].keys.shape
        assert a[1].offset == b[1].offset == rows
        assert a[1].keys.tolist() == b[1].keys.tolist()
        assert a[1].values.tolist() == b[1].values.tolist()
        assert a[0].cache[0].tolist() == b[0].cache[0].tolist()
        assert a[1].keys is not kv.keys  # a private copy


def test_restore_of_a_strided_view_checkpoint_matches_upstream():
    import mlx_vlm.apc as upstream

    from yunshu_engine import apc_manager  # noqa: F401

    clone = upstream._clone_prompt_cache_for_apc
    donor = mx.arange(64 * 4, dtype=mx.float32).reshape(1, 1, 64, 4)
    view = KVCache()
    view.keys = donor[..., :48, :]
    view.values = donor[..., :48, :] + 5
    view.offset = 48
    a = clone([view], min_capacity_tokens=70)
    b = clone._upstream([view], min_capacity_tokens=70)
    assert a[0].keys.tolist() == b[0].keys.tolist()
    assert a[0].values.tolist() == b[0].values.tolist()


def test_flush_does_not_clear_the_allocator_pool(monkeypatch):
    import yunshu_engine.apc_manager as am

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    events = []
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear"))
    monkeypatch.setattr(am, "RELEASE_FREED_BYTES", 1)
    monkeypatch.setattr(
        manager, "store_exact_cache", lambda *a, **k: events.append("store") or True
    )
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)))
    assert coordinator.store_checkpoint(list(range(32)), [kv], extra_hash=0)
    coordinator.flush_deferred_checkpoints()
    assert "store" in events and "clear" not in events


def test_sliding_window_checkpoint_is_deferred_and_survives_live_mutation(monkeypatch):
    from mlx_vlm.models.cache import RotatingKVCache

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    rot = RotatingKVCache(max_size=64)
    rot.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 3)
    calls = []
    monkeypatch.setattr(
        manager,
        "store_exact_cache",
        lambda ids, cache, **kw: calls.append(cache) or True,
    )
    # Gemma-style local layers: the capture must not store (and copy) before the first token.
    assert coordinator.store_checkpoint(list(range(32)), [rot], extra_hash=5)
    assert calls == []
    rot.update_and_fetch(mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 4)))
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1
    frozen = calls[0][0]
    assert frozen.offset == 32
    assert frozen.keys[:, :, :32, :].tolist() == [[[[1.0] * 4] * 32]]


def test_qsa_checkpoint_is_deferred_with_its_indexer_and_matches_the_synchronous_copy(
    monkeypatch,
):
    """Flash-Next's QSAKVCache (K/V + indexer keys, positions, block summaries) is captured lazily
    like KVCache: nothing is copied before the first token, live mutation afterwards does not
    reach the capture, and it equals what upstream's clone makes of the live cache."""
    from mlx_vlm.apc_adapters import clone_cache_entry
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    qsa = QSAKVCache()
    qsa.update_and_fetch(mx.ones((1, 1, 32, 4)) * 2, mx.ones((1, 1, 32, 4)) * 3)
    qsa.update_indexer(mx.ones((1, 32, 4)) * 5, mx.arange(32)[None, None, :])
    qsa.index_block_keys = mx.ones((1, 2, 4)) * 6
    qsa.index_block_ratio = 16
    mx.eval(qsa.keys, qsa.values, qsa.index_keys, qsa.index_position_ids)
    reference = clone_cache_entry(qsa, min_capacity_tokens=None, eval_targets=[])
    calls = []
    monkeypatch.setattr(
        manager, "store_exact_cache", lambda ids, c, **kw: calls.append(c) or True
    )
    assert coordinator.store_checkpoint(list(range(32)), [qsa], extra_hash=1)
    assert calls == []  # deferred, not copied on the first-token path
    qsa.keys[:, :, :32, :] = 0
    qsa.index_keys = mx.zeros((1, 32, 4))
    coordinator.flush_deferred_checkpoints()
    (frozen,) = calls[0]
    assert type(frozen) is QSAKVCache and frozen.offset == 32
    for got, want in zip(frozen.state[:5], reference.state[:5], strict=True):
        assert got.tolist() == want.tolist()
    assert frozen.index_block_ratio == reference.index_block_ratio == 16


def _qsa_pending(n, extra_hash=0):
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    q = QSAKVCache()
    q.keys = mx.arange(n * 4, dtype=mx.float32).reshape(1, 1, n, 4)
    q.values = q.keys + 1000
    q.offset = n
    q.index_keys = mx.arange(n * 2, dtype=mx.float32).reshape(1, n, 2) + 5000
    q.index_position_ids = mx.arange(n).reshape(1, 1, n)
    q.index_block_keys = mx.ones((1, 2, 2)) * n
    q.index_block_ratio = 16
    targets = [q.keys, q.values, q.index_keys, q.index_position_ids, q.index_block_keys]
    return (tuple(range(n)), [q], extra_hash, targets, 1, None, ())


def test_qsa_shorter_checkpoint_shares_kv_and_indexer_rows_of_the_longer_one():
    from yunshu_engine.apc_manager import share_prefix_rows

    short, long_ = _qsa_pending(32), _qsa_pending(48)
    q = short[1][0]
    want = [q.keys.tolist(), q.index_keys.tolist(), q.index_position_ids.tolist()]
    own_keys = q.keys
    views = share_prefix_rows([short, long_])
    mx.eval(views)
    assert len(views) == 4 and q.keys is not own_keys
    assert [
        q.keys.tolist(),
        q.index_keys.tolist(),
        q.index_position_ids.tolist(),
    ] == want
    assert q.index_keys.shape == (1, 32, 2) and q.offset == 32
    assert q.index_block_keys.tolist() == [
        [[32.0] * 2] * 2
    ]  # block summaries stay its own copy
    assert len(short[3]) == 1  # only the block summaries are still copied on their own
    assert len(long_[3]) == 5


def test_the_checkpoint_below_the_final_serves_a_follow_up_that_diverges_after_it(
    monkeypatch,
):
    """qwen3.5-9b day A/B: a 2688-token prompt stores [2048, 2688]; a follow-up that keeps the document and asks a new
    question diverges after 2048, so only the 2048 checkpoint can serve it (the 2688 one includes the old question).
    Skipping it as 'near the final' left cached_tokens 0 (and, at 128K, would re-prefill the whole document)."""
    from yunshu_engine import apc_manager

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    monkeypatch.setattr(apc_manager, "materialize", lambda lists, *a, **kw: None)
    doc = list(range(2400))
    first = doc + [9001, 9002, 9003]
    for n in (16, 40, 48):
        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
        coordinator.store_checkpoint(first[:n] if n < 48 else list(range(n)), [kv])
    coordinator.flush_deferred_checkpoints()
    lengths = sorted(len(e.token_ids) for e in manager._exact_cache.values())
    assert lengths == [16, 40, 48]
    # the follow-up shares the first 41 tokens and diverges: the 40-token checkpoint is its restore point
    follow_up = list(range(41)) + [7777, 7778]
    _, cached = manager.lookup_exact_cache(follow_up)
    assert cached == 40


def _two_pending(monkeypatch):
    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    for n in (32, 64):
        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
        coordinator.store_checkpoint(list(range(n)), [kv])
    finished = []
    monkeypatch.setattr(
        manager, "finish_anchor_sharing", lambda *a, **k: finished.append(1)
    )
    return manager, coordinator, finished


def test_a_failing_store_does_not_lose_the_other_pending_checkpoints(monkeypatch):
    manager, coordinator, finished = _two_pending(monkeypatch)
    stored = []

    def store(ids, cache, **kwargs):
        if len(ids) == 32:
            raise RuntimeError("boom")
        stored.append(len(ids))
        return True

    monkeypatch.setattr(manager, "store_exact_cache", store)
    with pytest.raises(RuntimeError):
        coordinator.flush_deferred_checkpoints()
    assert stored == [64]
    assert finished == [1]


def test_a_failing_materialize_still_finishes_anchor_sharing(monkeypatch):
    manager, coordinator, finished = _two_pending(monkeypatch)
    import yunshu_engine.apc_manager as am

    def boom(*a, **k):
        raise RuntimeError("alloc")

    monkeypatch.setattr(am, "materialize", boom)
    with pytest.raises(RuntimeError):
        coordinator.flush_deferred_checkpoints()
    assert finished == [1]


def test_qsa_prefix_share_reports_its_viewed_bytes_for_the_resident_accounting():
    """Flash-Next's fork points are QSAKVCache views: the share record must carry their bytes (K/V and indexer rows) or the byte budget counts
    every fork point at full size (60K prompt: 8.8 GiB of 'resident' fork points under a 1.9 GiB tip)."""
    from yunshu_engine.apc_manager import share_prefix_rows

    short, long_ = _qsa_pending(32), _qsa_pending(48)
    shared: list = []
    mx.eval(share_prefix_rows([short, long_], shared_out=shared))
    ((tokens, donor, extra, viewed, root),) = shared
    assert len(tokens) == 32 and len(donor) == 48
    assert (
        viewed == (32 * 4 * 4) * 2 + 32 * 2 * 4 + 32 * 4
    )  # keys + values, index keys, positions of 32 rows
    assert root > viewed
