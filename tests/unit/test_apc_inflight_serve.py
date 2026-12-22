"""SPEC-67 DEFECT-4 + the lead's 02:45 scope notes: a pending prefix write is never abandoned
for a cold prefill, and the serve happens BEFORE the wait.

Prod 12-21 00:17 (lead 00:5x): turn 954126's 954112-token reference checkpoint went over the RAM
budget to the SSD writer (23818 MiB, owned snapshot); the next turn 955603 was admitted 2 s later;
its scoped wait found the handoff but the 15 s HANDOFF_WAIT_MAX_S cap abandoned it (the write
needed 19.2 s — the file landed 2.1 s AFTER the wait gave up) -> hit=0 -> the 955K turn
re-prefilled cold (~6.5 min). The payload was in memory the whole time — the owned snapshot is the
row's own buffers and the writer only reads it — so the lookup serves it instead (the lead's
preferred option; scaling the wait was rejected: it stalls the driver thread on exactly the
deep-context turns this spec makes fast).

The shape: SpillDiskStore captures the payload of every exact-cache write that is actually in
flight (_serve registry; _finish_write pops every completion path), and the lookup serves the
longest prefix-matched payload:

- BEFORE the wait (scope note 2, lead 02:45): when the payload strictly beats what the lookup can
  serve now — canonical: the locked boundary; non-canonical: the RAM coverage — the serve fires
  immediately and the bounded wait never runs: the defect-4 shape has no 15 s stall at all.
- Scope note 1 (lead 02:45): the canonical long-payload case — a payload ABOVE the locked boundary
  is served too (a longer boundary is still exact; the drift rule keeps its meaning), including
  the canonical-zero-boundary early return, which the serve check now guards. Serving is not
  waiting: the lead 09:5x scoping (never WAIT for a file longer than the need) is untouched.
- The abandonment fallback: the wait's own window times out and the lookup served nothing (the
  pre-wait scan missed a payload whose capture raced it) — the timeout serve still fires.

Served entries are shallow copies: the caller adopts the returned cache as the row's working cache
(the driver sets row.cache = warm[:n]; decode appends to it) while the writer still serializes
the payload — the writer keeps the originals (detached slices, offset fixed at queue time, arrays
extracted at write start); the row mutates its copies. The array views are shared: the writer
reads [:n] read-only and the row's first append regrows its own buffer (the detached slice has no
spare capacity) — nothing writes the shared arrays in place.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

from mlx_vlm.models.cache import _BaseCache  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.apc_manager import (  # noqa: E402
    HANDOFF_WAIT_MIN_TOKENS,
    SpillDiskStore,
)

PROMPT_N = HANDOFF_WAIT_MIN_TOKENS + 1000  # past the wait block's prompt gate
PAYLOAD_N = PROMPT_N - 500  # the in-flight write covers most of the prompt
PROMPT = list(range(PROMPT_N))


class _Cell(_BaseCache):
    """A cache entry stand-in: an nbytes contract (the writer's size accounting) and a tag."""

    nbytes = 4096

    def __init__(self):
        self.tag = "payload"


def _bare_disk():
    """A SpillDiskStore without __init__: the serve registry is __dict__-based."""
    return object.__new__(SpillDiskStore)


def _payload(tokens, extra=0):
    return SimpleNamespace(
        token_ids=tuple(tokens),
        extra_hash=extra,
        prompt_cache=[_Cell()],
    )


def _regs(disk):
    state = disk.__dict__.get("_serve")
    return {} if state is None else state[1]


# --- the registry and the scan ------------------------------------------------------------------


def test_capture_and_the_scan_find_the_longest_prefix_write():
    disk = _bare_disk()
    disk._serve_capture([111], _payload(PROMPT[:100]))
    disk._serve_capture([222], _payload(PROMPT[:80]))
    # a longer write that diverges inside is not a prefix: it never serves
    diverged = list(range(120))
    diverged[50] = 777
    disk._serve_capture([333], _payload(diverged))
    got = disk.serveable_prefix_write(PROMPT, 0, 0, None)
    assert got is not None and got[0] == 100 and got[2] == 111


def test_the_scan_respects_the_window_and_the_namespace():
    disk = _bare_disk()
    disk._serve_capture([111], _payload(PROMPT[:100]))
    disk._serve_capture([222], _payload(PROMPT[:80], extra=7))
    assert disk.serveable_prefix_write(PROMPT, 0, 110, None) is None  # below the floor
    assert disk.serveable_prefix_write(PROMPT, 0, 0, 90) is None  # above the ceiling
    got = disk.serveable_prefix_write(PROMPT, 7, 0, None)
    assert (
        got is not None and got[0] == 80 and got[2] == 222
    )  # the namespace picks its own
    assert (
        disk.serveable_prefix_write(PROMPT, 0, 0, None)[2] == 111
    )  # extra 0: only 111


def test_a_diverged_write_is_never_served():
    disk = _bare_disk()
    tokens = list(range(100))
    tokens[50] = 777
    disk._serve_capture([111], _payload(tokens))
    assert disk.serveable_prefix_write(PROMPT, 0, 0, None) is None


def test_pop_clears_the_entry_and_an_empty_registry_is_none():
    disk = _bare_disk()
    assert disk.serveable_prefix_write(PROMPT, 0, 0, None) is None
    disk._serve_capture([111], _payload(PROMPT[:100]))
    disk._serve_pop([111])
    assert 111 not in _regs(disk)
    assert disk.serveable_prefix_write(PROMPT, 0, 0, None) is None


def test_layer_major_payloads_are_never_captured():
    disk = _bare_disk()
    disk._serve_capture([111], SimpleNamespace(layer_keys=[], layer_values=[]))
    assert _regs(disk) == {}


# --- the capture / pop hooks on the real enqueue and finish paths -------------------------------


def test_enqueue_captures_the_payload_and_finish_pops_it(tmp_path):
    from mlx_vlm.apc import _DiskExactCacheSnapshot

    disk = SpillDiskStore(
        tmp_path, namespace="inflight-serve", num_workers=1, max_bytes=1 << 30
    )
    disk.queue_max_bytes = 1 << 30
    try:
        snap = _DiskExactCacheSnapshot(
            cache_hash=777,
            token_ids=tuple(range(100)),
            extra_hash=0,
            prompt_cache=[_Cell()],
        )
        gate = threading.Event()
        entered = threading.Event()

        def slow(shard_id, block_hashes, payload):
            entered.set()
            gate.wait(10)
            return True

        disk._write_payload_impl = slow
        disk._enqueue_exact_snapshot(snap, synchronous=False)
        assert entered.wait(5), "the writer never picked the item up"
        # in flight: the payload is captured and serveable while the writer holds it
        assert 777 in _regs(disk)
        got = disk.serveable_prefix_write(list(range(150)), 0, 0, 149)
        assert got is not None and got[0] == 100 and got[2] == 777
        gate.set()
        disk.flush()  # the writer finishes: _finish_write pops the registry
        assert 777 not in _regs(disk)
    finally:
        disk.close()


# --- the lookup injection ------------------------------------------------------------------------


class _FakeWaitDisk(SpillDiskStore):
    """A SpillDiskStore whose wait machinery reports one handoff and a timed-out wait, and whose
    serve registry is whatever the test puts there (the scan itself is the real one). wait_calls
    counts the bounded waits: scope note 2's serve-before-wait must leave it at 0."""

    def __init__(self, *, serve=None, still=1):
        self.__dict__["_serve"] = (threading.Lock(), serve if serve is not None else {})
        self.__dict__["_still"] = still
        self.wait_calls = 0

    def handoff_outstanding_bytes(self):
        return 23818 << 20

    def queued_write_count(self):
        return 1

    def handoff_marks_beyond(self, min_tokens, exact=None):
        return {111: (23818 << 20, PAYLOAD_N)}

    def queued_useful_writes(self, *a, **k):
        return []

    def wait_scoped(self, hands, targets, timeout_s=15.0):
        self.wait_calls += 1
        return (15000.0, self.__dict__["_still"])

    def find_exact_prefix(self, *a, **k):
        return None  # the unchanged lookup serves nothing (the defect-4 shape: hit=0)


class _RaceWaitDisk(_FakeWaitDisk):
    """The capture raced the pre-wait scan: the registry is empty at the scan, the payload
    appears while the wait runs, the wait times out — the abandonment fallback must serve it."""

    def __init__(self, serve):
        super().__init__(serve={}, still=1)
        self._payload = serve

    def wait_scoped(self, hands, targets, timeout_s=15.0):
        self.wait_calls += 1
        lock, regs = self.__dict__["_serve"]
        with lock:
            regs.update(self._payload)
        return (15000.0, 1)


def _manager_with_disk(disk):
    mgr = _mgr()
    mgr.disk = disk
    return mgr


def test_the_inflight_payload_is_served_before_the_wait(caplog):
    """Scope note 2 (lead 02:45) + DEFECT-4: a serveable payload is served BEFORE the wait —
    the defect-4 shape has no 15 s stall at all: wait_scoped never runs, the hit is the
    payload, and the file lands behind it."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    cell = _Cell()
    disk = _FakeWaitDisk(serve={555: (tuple(PROMPT[:PAYLOAD_N]), [cell], 0)})
    mgr = _manager_with_disk(disk)
    before = engagement._counts.get("apc_lookup_served_inflight", 0)
    stats_before = (mgr.stats.exact_hits, mgr.stats.hits, mgr.stats.matched_tokens)
    cache, n = mgr._lookup_exact_cache(PROMPT)
    assert n == PAYLOAD_N and cache is not None
    assert disk.wait_calls == 0, "the serve must skip the bounded wait entirely"
    # shallow copies: the row's working cache is not the writer's payload object
    assert cache[0] is not cell
    assert cache[0].tag == "payload"
    assert (mgr.stats.exact_hits, mgr.stats.hits, mgr.stats.matched_tokens) == (
        stats_before[0] + 1,
        stats_before[1] + 1,
        stats_before[2] + PAYLOAD_N,
    )
    assert engagement._counts.get("apc_lookup_served_inflight", 0) == before + 1
    assert mgr.lookups[-1].tier == "ram" and mgr.lookups[-1].cached == PAYLOAD_N
    assert mgr._last_hit == (tuple(PROMPT[:PAYLOAD_N]), 0)
    assert f"serving {PAYLOAD_N} tokens from the in-flight write" in caplog.text


def test_the_abandonment_fallback_serves_a_payload_that_raced_the_scan(caplog):
    """The pre-wait scan found nothing (the capture raced it), the wait timed out, and the
    lookup served nothing — the timeout serve still fires (the defect-4 original shape)."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    disk = _RaceWaitDisk({555: (tuple(PROMPT[:PAYLOAD_N]), [_Cell()], 0)})
    mgr = _manager_with_disk(disk)
    before = engagement._counts.get("apc_lookup_served_inflight", 0)
    cache, n = mgr._lookup_exact_cache(PROMPT)
    assert n == PAYLOAD_N and cache is not None
    assert disk.wait_calls == 1  # the wait ran (no payload to serve before it)
    assert engagement._counts.get("apc_lookup_served_inflight", 0) == before + 1
    assert f"serving {PAYLOAD_N} tokens from the in-flight write" in caplog.text


def test_a_wait_without_a_payload_runs_and_serves_nothing(caplog):
    """No payload in the registry: the bounded wait runs (unchanged) and, with nothing to
    serve, the cold path is the unchanged one."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    disk = _FakeWaitDisk(serve={}, still=0)
    mgr = _manager_with_disk(disk)
    before = engagement._counts.get("apc_lookup_served_inflight", 0)
    cache, n = mgr._lookup_exact_cache(PROMPT)
    assert cache is None and n == 0
    assert disk.wait_calls == 1
    assert engagement._counts.get("apc_lookup_served_inflight", 0) == before
    assert "serving" not in caplog.text


def test_a_timed_out_wait_without_a_payload_is_unchanged(caplog):
    """The wait times out and the registry holds nothing serveable: the cold path is the
    unchanged one (no serve, no counter) — the fix only replaces abandonment WITH a payload."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    disk = _FakeWaitDisk(serve={})
    mgr = _manager_with_disk(disk)
    before = engagement._counts.get("apc_lookup_served_inflight", 0)
    cache, n = mgr._lookup_exact_cache(PROMPT)
    assert cache is None and n == 0
    assert disk.wait_calls == 1
    assert engagement._counts.get("apc_lookup_served_inflight", 0) == before
    assert "serving" not in caplog.text


# --- scope note 1: the canonical long-payload case ------------------------------------------------


def _canonical(mgr):
    from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

    return _CANONICAL_LOOKUP.set((id(mgr), 16, 0, 0, frozenset(), 0))


def test_the_canonical_zero_boundary_serves_the_inflight_payload(caplog):
    """Scope note 1: a canonical lookup whose boundary locks at zero serves the in-flight
    payload instead of the cold canonical-none return (extend from 0 beats the cold path)."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    disk = _FakeWaitDisk(serve={555: (tuple(PROMPT[:PAYLOAD_N]), [_Cell()], 0)})
    mgr = _manager_with_disk(disk)
    token = _canonical(mgr)
    try:
        before = engagement._counts.get("apc_lookup_served_inflight", 0)
        cache, n = mgr._lookup_exact_cache(PROMPT)
    finally:
        from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

        _CANONICAL_LOOKUP.reset(token)
    assert n == PAYLOAD_N and cache is not None
    assert disk.wait_calls == 0
    assert engagement._counts.get("apc_lookup_served_inflight", 0) == before + 1
    assert f"serving {PAYLOAD_N} tokens from the in-flight write" in caplog.text


def test_the_canonical_locked_boundary_yields_to_a_longer_payload(caplog):
    """Scope note 1: a payload ABOVE the locked boundary is served (a longer boundary is
    still exact — the drift rule keeps its meaning); the locked entry stays for the indexed
    path (the serve retires nothing)."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    locked_n = PAYLOAD_N - 200
    mgr = _manager_with_disk(
        _FakeWaitDisk(serve={555: (tuple(PROMPT[:PAYLOAD_N]), [_Cell()], 0)})
    )
    key = 424242
    mgr._exact_cache[key] = SimpleNamespace(
        token_ids=tuple(PROMPT[:locked_n]),
        extra_hash=0,
        prompt_cache=[_Cell()],
    )
    token = _canonical(mgr)
    try:
        cache, n = mgr._lookup_exact_cache(PROMPT)
    finally:
        from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

        _CANONICAL_LOOKUP.reset(token)
    assert n == PAYLOAD_N and cache is not None  # the payload beats the locked boundary
    assert key in mgr._exact_cache  # the indexed entry is not retired by the serve
    assert f"serving {PAYLOAD_N} tokens from the in-flight write" in caplog.text


def test_the_serve_honours_the_callers_maximum_and_minimum():
    """A refused boundary comes back with a lower maximum (``_Coordinator.lookup``); serving the same payload again spun
    the MLX thread until the file landed (R2-MEMORY M8)."""
    disk = _FakeWaitDisk(serve={555: (tuple(PROMPT[:PAYLOAD_N]), [_Cell()], 0)})
    mgr = _manager_with_disk(disk)
    cache, n = mgr._lookup_exact_cache(PROMPT, max_prefix_tokens=PAYLOAD_N - 1)
    assert not n and cache is None
    cache, n = mgr._lookup_exact_cache(PROMPT, min_prefix_tokens=PAYLOAD_N + 1)
    assert not n and cache is None
    cache, n = mgr._lookup_exact_cache(PROMPT, max_prefix_tokens=PAYLOAD_N)
    assert n == PAYLOAD_N
