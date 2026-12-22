"""APC SSD tier: a checkpoint is rewritten only when it adds enough to what is on disk (R3-STORAGE S4). Real cache
classes and the real writer thread."""

import pytest

mx = pytest.importorskip("mlx.core")


from tests.support.apc_write_behind_support import (  # noqa: E402
    _cache,
    _disk_mgr,
    _files,
    _ids,
)
from yunshu_engine.apc.disk_budget import DiskBudget  # noqa: E402

GAIN = 64


def _mgr(tmp_path, **kw):
    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=GAIN, **kw)
    return m


def _store(m, n_tokens, n_rows):
    m.begin_request()
    assert m.store_exact_cache(_ids(2000, n_tokens), _cache(n_rows))
    m.disk.flush()


def test_a_small_step_past_the_disk_copy_is_not_written(tmp_path):
    m = _mgr(tmp_path)
    _store(m, 96, 96)
    first = _files(tmp_path)
    assert len(first) == 1
    _store(m, 128, 128)  # 32 tokens more
    assert _files(tmp_path) == first
    assert m.persist_deferred == 1
    assert len(m._unpersisted) == 0  # nothing holds the entry's arrays for later
    _store(m, 176, 176)  # 80 past the disk copy: due
    assert len(_files(tmp_path)) >= 1 and _files(tmp_path) != first


def test_a_short_conversation_is_written_at_close_and_restores(tmp_path):
    ids = _ids(2000, 48)
    m = _mgr(tmp_path)
    _store(m, 48, 48)
    assert _files(tmp_path) == []
    m.close()
    assert len(_files(tmp_path)) == 1
    fresh = _disk_mgr(tmp_path)
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 48 and cache is not None
    fresh.close()


def test_a_deferred_entry_evicted_from_ram_reaches_the_disk(tmp_path):
    m = _mgr(tmp_path)
    _store(m, 48, 48)
    assert _files(tmp_path) == []
    assert m.shed_ram(1 << 40) > 0
    m.disk.flush()
    assert len(_files(tmp_path)) == 1


def test_after_a_kill_the_disk_copy_serves_and_its_bytes_are_the_stored_ones(tmp_path):
    ids = _ids(2000, 128)
    m = _mgr(tmp_path)
    _store(m, 96, 96)
    _store(m, 128, 128)  # deferred
    fresh = _disk_mgr(tmp_path)  # the first manager is never closed
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    want = _cache(96)
    got, exp = cache[1].keys[..., :96, :], want[1].keys[..., :96, :]
    assert bool(mx.array_equal(got, exp).item())
    fresh.close()


def test_the_default_manager_still_writes_every_store(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    _store(m, 96, 96)
    _store(m, 128, 128)
    assert m.persist_deferred == 0 and m.persist_queued == 2


def test_written_bytes_are_counted_per_day(tmp_path):
    m = _mgr(tmp_path)
    m.disk.attach_budget(
        DiskBudget(tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0)
    )
    _store(m, 96, 96)
    (path,) = list(tmp_path.rglob("*.safetensors"))
    assert m.disk.budget.written_today() == path.stat().st_size


def test_the_engine_turns_the_threshold_on():
    # source-scan: guard that the engine wires the persistence threshold
    import inspect

    from yunshu_engine import runner_build

    assert runner_build.PERSIST_MIN_GAIN_TOKENS == 8192
    assert "persist_min_gain=PERSIST_MIN_GAIN_TOKENS" in inspect.getsource(runner_build)


def _over_the_tier(tmp_path, **kw):
    """A manager whose RAM tier holds nothing: every store goes to the SSD on the calling thread, or nowhere."""
    m = _disk_mgr(tmp_path, **kw)
    m.memory_max_bytes = 1
    m._tier_unreliable = lambda size: False
    return m


def _put(m, n):
    m.begin_request()
    stored = m.store_exact_cache(_ids(2000, n), _cache(n))
    m.disk.flush()
    return stored


def test_a_checkpoint_over_the_ram_tier_follows_the_same_rule(tmp_path):
    m = _over_the_tier(tmp_path, persist_on_store=True, persist_min_gain=GAIN)
    assert _put(m, 96)
    first = _files(tmp_path)
    assert not _put(m, 128)  # 32 tokens past the disk copy: not written
    assert _files(tmp_path) == first and m.persist_deferred == 1
    fresh = _disk_mgr(tmp_path)  # the worst case after a crash: the older copy
    cache, n = fresh.lookup_exact_cache(_ids(2000, 128) + [9, 9])
    assert n == 96 and cache is not None
    fresh.close()
    assert _put(m, 176)
    assert _files(tmp_path) != first


def test_evict_only_mode_still_writes_every_oversized_checkpoint(tmp_path):
    m = _over_the_tier(tmp_path, persist_min_gain=GAIN)
    assert _put(m, 96) and _put(m, 128)
    assert m.persist_deferred == 0
