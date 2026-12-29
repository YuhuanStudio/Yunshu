"""Write counters describe published bytes and label estimated avoided payloads."""

from __future__ import annotations

import errno
import logging

import mlx.core as mx
import pytest
from mlx_vlm.apc import _sequence_hash

from tests.support.apc_manager_support import _cache
from tests.support.apc_write_behind_support import _disk_mgr
from yunshu_engine import apc_chunks
from yunshu_engine.apc.disk_budget import DiskBudget
from yunshu_engine.apc_manager import _Held


def _ids(n):
    return tuple(range(2000, 2000 + n))


def _key(n):
    return _sequence_hash(_ids(n), 0, 16)


def _put(m, n):
    assert m.disk.write_now(_key(n), _ids(n), 0, _cache(n), True)


def _files(m):
    return [
        p for p in m.disk.dir.iterdir() if p.suffix in (".safetensors", ".apcchunk")
    ]


@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize("budgeted", (False, True))
def test_published_bytes_are_counted_once_including_shared_chunks(
    tmp_path, monkeypatch, chunked, budgeted
):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    m = _disk_mgr(tmp_path)
    if budgeted:
        m.disk.attach_budget(
            DiskBudget(tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0)
        )
    if chunked:
        m.disk.enable_chunks()
    _put(m, 256)
    _put(m, 448)
    expected = sum(p.stat().st_size for p in _files(m))
    assert m.snapshot()["disk_written_bytes"] == expected
    if budgeted:
        assert m.disk.budget.written_today() == expected
    _put(m, 448)  # exact-file dedup never adds physical writes
    assert m.snapshot()["disk_written_bytes"] == expected
    m.close()


def test_published_chunks_count_even_when_the_rest_of_the_write_fails(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    m = _disk_mgr(tmp_path)
    m.disk.enable_chunks()
    _put(m, 256)
    before = m.snapshot()["disk_written_bytes"]
    existing = set(_files(m))
    real = apc_chunks.write_safetensors
    wrote = []

    def full(path, *args, **kwargs):
        if wrote:
            raise OSError(errno.ENOSPC, "No space left on device")
        size = real(path, *args, **kwargs)
        wrote.append(size)
        return size

    with monkeypatch.context() as patch:
        patch.setattr(apc_chunks, "write_safetensors", full)
        assert not m.disk.write_now(_key(448), _ids(448), 0, _cache(448), True)
    assert len(set(_files(m)) - existing) == 1
    assert m.snapshot()["disk_written_bytes"] == before + sum(wrote)
    assert _key(448) not in m.disk._exact_index
    m.close()


def test_deferred_eviction_reports_its_gap_and_estimates_the_payload_without_eval(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    m = _disk_mgr(tmp_path, persist_min_gain=64)
    m.disk.enable_chunks()
    _put(m, 256)
    pc = _cache(288)
    mx.eval([c.state for c in pc])
    old_written = m.disk.written_bytes
    expected = sum(int(a.nbytes) for a in pc[0].state)
    # Three 64-row chunks are shared; the remaining 96 rows and recurrent state
    # would be emitted. Headers are intentionally not claimed in the estimate.
    expected += sum(int(a.nbytes) * 96 // 288 for a in pc[1].state)
    # The token list is payload, not a header: a chunked file writes it as text beside the arrays
    expected += sum(len(str(t)) for t in _ids(288)) + 287

    def forbidden(*args, **kwargs):
        pytest.fail("a size estimate must not evaluate MLX arrays")

    with monkeypatch.context() as patch, caplog.at_level(logging.INFO):
        patch.setattr(mx, "eval", forbidden)
        m._spill(_key(288), _Held(_ids(288), 0, pc))
    snap = m.snapshot()
    assert snap["disk_write_avoided_estimate_bytes"] == expected
    assert snap["disk_written_bytes"] == old_written
    assert snap["disk_persist_deferred"] == 1
    assert snap["dropped_unpersisted_lost"] == 0
    assert "deferred, the disk has 32 tokens fewer" in caplog.text
    m.close()


def test_oversized_store_reports_deferral_and_preserves_the_idle_reply(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import _refused_for_room

    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=64)
    m.memory_max_bytes = 1
    m._tier_unreliable = lambda size: False
    m.begin_request()
    assert m.store_exact_cache(_ids(96), _cache(96))
    m.disk.flush()
    m.begin_request()
    assert not m.store_exact_cache(_ids(128), _cache(128))
    assert m.last_store_refusal == "deferred, the disk has 32 tokens fewer"
    assert _refused_for_room(SimpleNamespace(manager=m, offer_standing=lambda: None))
    assert m.snapshot()["disk_write_avoided_estimate_bytes"] > 0
    # Equality at the gain boundary writes and clears the deferral flag.
    m.begin_request()
    assert m.store_exact_cache(_ids(160), _cache(160))
    m.disk.flush()
    assert not m.last_store_deferred
    m.begin_request()
    assert not m.store_exact_cache(_ids(192), _cache(192))
    assert m.last_store_deferred
    # A later real disk refusal must not inherit the previous deferral's reason.
    m.disk.attach_budget(
        DiskBudget(tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0)
    )
    monkeypatch.setattr(m.disk.budget, "allow_write", lambda size: False)
    m.begin_request()
    assert not m.store_exact_cache(_ids(240), _cache(240))
    assert m.last_store_refusal == "spilled to the disk, which refused it"
    assert not m.last_store_deferred
    m.close()
