"""B-675: a slow writer keeps all conversations' durable restart points.

The historical ``[64]`` node used a 64-token persistence gain, with sixteen
agents. Its sixteen 160 -> 128 restores were bounded deferrals, not cache misses.
This replay actually uses 64 agents and controls every writer completion.
"""

from __future__ import annotations

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_write_behind_support import _cache, _disk_mgr  # noqa: E402


def _ids(agent, n):
    return list(range(10, 74)) + [1000 * (agent + 1) + i for i in range(n - 64)]


@pytest.mark.parametrize("min_gain", [0, 64])
def test_sixty_four_agents_restore_with_a_slow_writer(tmp_path, min_gain, monkeypatch):
    manager = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=min_gain)
    manager._memory_headroom = lambda: 64 << 30
    one = sum(c.nbytes for c in _cache(256))
    manager.memory_max_bytes = 4 * one
    manager.disk.queue_max_bytes = one
    gate, started = threading.Event(), threading.Event()
    real_write = manager.disk._write_payload_impl
    real_spill = manager._exact_cache.spill
    trace = []
    max_pending = 0

    def slow_write(shard, hashes, payload):
        trace.append(("start", payload.token_ids[64], len(payload.token_ids)))
        started.set()
        assert gate.wait(20), "test did not release its writer"
        ok = real_write(shard, hashes, payload)
        trace.append(
            (
                "published" if ok else "failed",
                payload.token_ids[64],
                len(payload.token_ids),
            )
        )
        return ok

    def evicted(key, entry):
        trace.append(("evict", entry.token_ids[64], len(entry.token_ids)))
        return real_spill(key, entry)

    monkeypatch.setattr(manager.disk, "_write_payload_impl", slow_write)
    monkeypatch.setattr(manager._exact_cache, "spill", evicted)
    previous = {}
    restored = []
    try:
        for turn in range(4):
            for agent in range(64):
                n = 128 + 32 * turn
                manager.begin_request()
                if agent in previous:
                    cache, hit = manager.lookup_exact_cache(_ids(agent, n))
                    trace.append(("restore", 1000 * (agent + 1), hit))
                    assert cache is not None, trace
                    assert 0 <= previous[agent] - hit < max(1, min_gain), trace
                    assert cache[-1].offset == hit
                    assert mx.all(cache[0].cache[1] == hit).item()
                    restored.append((turn, agent, hit))
                manager.begin_request()
                started.clear()
                gate.clear()
                trace.append(("store", 1000 * (agent + 1), n))
                assert manager.store_exact_cache(_ids(agent, n), _cache(n)), trace
                pending = manager.disk.pending_bytes
                max_pending = max(max_pending, pending)
                assert pending <= one
                if pending:
                    assert started.wait(10), trace
                    # The writer is stopped before serialization, so its payload
                    # cannot be mistaken for a durable file.
                    assert manager.disk.in_flight()
                gate.set()
                manager.disk.flush()
                assert manager.disk.pending_bytes == 0
                assert not manager.disk.in_flight()
                trace.append(("flushed", 1000 * (agent + 1), n))
                previous[agent] = n
        assert len(restored) == 192
        assert max_pending > 0
        assert manager.dropped_lost == 0
        assert manager._resident_bytes_locked() <= manager.memory_max_bytes
        assert not [e for e in trace if e[0] == "failed"]
        # Reproduce the historical numbers deliberately: with gain 64, all 64
        # turn-three lookups restore 128 rather than the unwritten 160 tip.
        assert {hit for turn, _agent, hit in restored if turn == 2} == {
            128 if min_gain else 160
        }
        written = [e for e in trace if e[0] == "published"]
        assert written
        assert any(e[0] == "evict" for e in trace)
        for index, (action, agent, n) in enumerate(trace):
            if action == "restore":
                assert ("published", agent, n) in trace[:index], trace
        for _action, agent, n in written:
            start = trace.index(("start", agent, n))
            published = trace.index(("published", agent, n))
            flushed = trace.index(("flushed", agent, n))
            assert start < published < flushed
    finally:
        gate.set()
        manager.close()
