"""SPEC-32: an APC restore of a QSA checkpoint shares its K/V rows with the row; the checkpoint a row stores is a view of
the same rows plus its own tail; evicting the source while rows read it changes nothing they see."""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import APCExactCacheEntry  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from tests.support.qsa_segments import install_reader  # noqa: E402
from yunshu_engine import apc_manager as apm  # noqa: E402
from yunshu_engine import engagement
from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_and_patch(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(cap, "index_step", 8)
    monkeypatch.setattr(cap, "seg_min", 16)
    monkeypatch.setattr(cap, "seg_tail", 8)
    monkeypatch.setattr(cap, "seg_rows_max", 2)
    install_reader(monkeypatch)
    cap.install()
    yield
    cap.uninstall()
    mx.set_default_device(previous)


def _qsa(n=20):
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    c = QSAKVCache()
    base = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
    k = mx.broadcast_to(base, (1, 2, n, 4)).astype(mx.bfloat16)
    c.update_and_fetch(k, k + 1000)
    keys = (mx.arange(n * 4, dtype=mx.float32).reshape(1, n, 4) + 7).astype(mx.bfloat16)
    c.update_indexer(keys, mx.arange(n, dtype=mx.int64)[None])
    mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids)
    return c


def _rows(n, start):
    base = mx.arange(start, start + n, dtype=mx.float32).reshape(1, 1, n, 1)
    return mx.broadcast_to(base, (1, 2, n, 4)).astype(mx.bfloat16)


def _restore(entry_cache, capacity):
    from mlx_vlm.apc import _clone_prompt_cache_for_apc

    return _clone_prompt_cache_for_apc([entry_cache], min_capacity_tokens=capacity)[0]


def test_restore_shares_rows_and_counts(monkeypatch):
    seen = []
    monkeypatch.setattr(
        apm._engagement, "count", lambda name, *a, **kw: seen.append(name)
    )
    src = _qsa(20)
    row = _restore(src, 40)
    assert type(row) is type(src) and row._seg_shared and row.offset == 20
    assert "apc_shared_restore" in seen
    assert row._k.shape[2] == 20  # exactly the checkpoint's rows: no capacity pad
    assert mx.array_equal(row.keys[..., :20, :], src.keys[..., :20, :])


@pytest.fixture(autouse=True)
def _shared_prefix_on(monkeypatch):
    """The setting is opt-in (default off): these tests exercise the shared restore, so they turn it on."""
    from yunshu_engine import settings

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda n, *a, **k: True if n == "YUNSHU_SHARED_PREFIX" else real(n, *a, **k),
    )


def test_flag_off_restores_a_private_padded_copy(monkeypatch):
    from yunshu_engine import settings

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda n, *a, **k: False if n == "YUNSHU_SHARED_PREFIX" else real(n, *a, **k),
    )
    row = _restore(_qsa(20), 40)
    assert not getattr(row, "_seg_shared", False)


def test_rows_stored_as_split_checkpoints_and_restored_again():
    src = _qsa(20)
    a = _restore(src, 40)
    a.update_segments(_rows(5, 20), _rows(5, 1020))
    merges = engagement.value("qsa.index_capacity.merges")
    targets: list = []
    entry = apm._alias_or_clone(
        a, min_capacity_tokens=None, eval_targets=targets, alias=True
    )
    assert (
        engagement.value("qsa.index_capacity.merges") == merges
    )  # the store reads the buffers, it never merges
    assert entry._seg_frozen and entry.offset == 25
    mx.eval(*targets)
    a.update_segments(_rows(2, 25), _rows(2, 1025))  # the live row moves on
    again = _restore(entry, 60)
    assert again.offset == 25 and again._seg_shared and again._seg_t == 5
    assert mx.array_equal(again.keys[..., 20:25, :], _rows(5, 20))


def test_evicting_the_source_while_rows_alias_it_changes_nothing():
    mgr = _mgr()
    src = _qsa(20)
    want = src.keys[..., :20, :]
    mx.eval(want)
    rows = [_restore(src, 40) for _ in range(3)]
    for i, r in enumerate(rows):
        r.update_segments(_rows(3, 20 + i), _rows(3, 1000 + i))
    mgr._exact_cache.clear()  # the APC drops the checkpoint
    del src
    for i, r in enumerate(rows):
        mx.eval(*r.kv_buffers())
        assert mx.array_equal(
            r.keys[..., :20, :], want
        )  # its own flattened read of the shared rows
        assert mx.array_equal(r.keys[..., 20:23, :], _rows(3, 20 + i))


def test_probe_shared_prefix_reports_tokens_and_bytes():
    mgr = _mgr()
    ids = tuple(range(20))
    src = _qsa(20)
    key = apm._sequence_hash(ids, 0, mgr.block_size)
    mgr._exact_cache[key] = APCExactCacheEntry(
        token_ids=ids, extra_hash=0, prompt_cache=[src]
    )
    tokens, kv = mgr.probe_shared_prefix(list(ids) + [99, 98])
    assert tokens == 20 and kv == src.kv_nbytes() > 0
    assert mgr.probe_shared_prefix(list(ids)) == (0, 0)  # not a strict prefix
    assert mgr.probe_shared_prefix([5] + list(ids)) == (0, 0)


def test_restore_bytes_of_a_resident_checkpoint_excludes_the_shared_rows():
    mgr = _mgr()
    ids = tuple(range(20))
    src = _qsa(20)
    prompt_cache = [src]
    key = apm._sequence_hash(ids, 0, mgr.block_size)
    mgr._exact_cache[key] = APCExactCacheEntry(
        token_ids=ids, extra_hash=0, prompt_cache=prompt_cache
    )
    resident = mgr.memory_plan.restore_bytes(prompt_cache, 20, 40)
    loaded = mgr.memory_plan.restore_bytes(
        [src], 20, 40
    )  # a list that is not the table's: an SSD load
    assert resident < loaded


def test_an_ssd_promotion_stores_the_loaded_entry_and_hands_the_row_a_shared_restore():
    """Inside a lookup, the storage clone of a loaded entry makes no copy: the entry is stored frozen and the loaded list
    now holds a shared restore of it, which reads the same K/V buffers (neither a pad nor a storage copy)."""
    from mlx_vlm.apc import _clone_prompt_cache_for_apc, reserve_checkpoint_capacity

    loaded = _qsa(20)
    k_before = loaded._k
    prompt_cache = [loaded]
    token = apm._DISK_RESTORE.set([None])
    try:
        reserve_checkpoint_capacity(loaded, min_capacity_tokens=64, eval_targets=[])
        assert loaded._k is k_before  # no padded copy
        stored = _clone_prompt_cache_for_apc(prompt_cache)
    finally:
        apm._DISK_RESTORE.reset(token)
    assert stored[0] is loaded and loaded._seg_frozen
    row = prompt_cache[0]
    assert row is not loaded and row._seg_shared and row.offset == 20
    assert row._k.shape[2] == 20
    row.update_and_fetch(
        _rows(2, 100), _rows(2, 200)
    )  # the row appends: the stored entry does not change
    assert loaded.offset == 20 and mx.array_equal(
        loaded.keys[..., :20, :], _qsa(20).keys[..., :20, :]
    )
    assert row.index_keys is not loaded.index_keys


def test_flag_off_an_ssd_promotion_is_the_ordinary_pad_and_storage_copy(monkeypatch):
    """The default path does not depend on shared K/V: the pad is made, the storage entry is a copy, the row keeps its own list entry."""
    from mlx_vlm.apc import _clone_prompt_cache_for_apc, reserve_checkpoint_capacity

    from yunshu_engine import settings

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda n, *a, **k: False if n == "YUNSHU_SHARED_PREFIX" else real(n, *a, **k),
    )
    loaded = _qsa(20)
    prompt_cache = [loaded]
    token = apm._DISK_RESTORE.set([None])
    try:
        reserve_checkpoint_capacity(loaded, min_capacity_tokens=64, eval_targets=[])
        assert loaded._k.shape[2] >= 64  # padded
        stored = _clone_prompt_cache_for_apc(prompt_cache)
    finally:
        apm._DISK_RESTORE.reset(token)
    assert stored[0] is not loaded and prompt_cache[0] is loaded
    assert not getattr(loaded, "_seg_frozen", False)
    assert not getattr(prompt_cache[0], "_seg_shared", False)
