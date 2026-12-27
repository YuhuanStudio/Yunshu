"""A resumable SSD restore (apc_restore.RestoreTicket): the same arrays as the synchronous restore, built one chunk per
round, with the chunks pinned meanwhile and every ending (done, cancel, torn chunk) leaving nothing behind."""

from __future__ import annotations

import types

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine import apc_chunks
from yunshu_engine.apc import disk_budget
from yunshu_engine.apc_manager import SpillDiskStore

S = 64
BLOCK = 16


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", S)


def _rows(n, seed, heads=2, dim=8):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1, heads, n, dim)).astype(np.float32)


def _cache(k, v, idx):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    n = k.shape[2]
    kv = KVCache()
    kv.keys = mx.array(k).astype(mx.bfloat16)
    kv.values = mx.array(v).astype(mx.bfloat16)
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.array(idx[:, :n]).astype(mx.int32), mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _base(n_max=400, seed=0):
    k, v = _rows(n_max, seed), _rows(n_max, seed + 1)
    idx = np.arange(n_max, dtype=np.int32)[None, :] * 3
    return k, v, idx


def _store(tmp_path):
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    budget = disk_budget.DiskBudget(
        tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0
    )
    store.attach_budget(budget)
    store.enable_chunks()
    return store


def _put(store, n, base):
    from mlx_vlm.apc import _sequence_hash

    k, v, idx = base
    tokens = tuple(range(1, n + 1))
    key = _sequence_hash(tokens, 0, BLOCK)
    assert store.write_now(key, tokens, 0, _cache(k[:, :, :n], v[:, :, :n], idx), True)
    store.flush()
    return key, tokens


def _chunk_files(store):
    return sorted(store.dir.glob(f"*{apc_chunks.SUFFIX}"))


def _path(store, key):
    return store._shard_path_of(key)


def _same(a, b, n):
    (ac_a, kv_a), (ac_b, kv_b) = a, b
    assert kv_a.offset == kv_b.offset == n
    assert bool(mx.array_equal(kv_a.keys[..., :n, :], kv_b.keys[..., :n, :]).item())
    assert bool(mx.array_equal(kv_a.values[..., :n, :], kv_b.values[..., :n, :]).item())
    assert bool(mx.array_equal(ac_a.cache[0][:, :n], ac_b.cache[0][:, :n]).item())
    assert bool(mx.array_equal(ac_a.cache[1], ac_b.cache[1]).item())


def _run(ticket, limit=10_000):
    for _ in range(limit):
        if ticket.step() != "running":
            return
    raise AssertionError("ticket did not finish")


def test_stepped_restore_equals_the_synchronous_one(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)  # 4 full chunks + a 44-token tail
    _t, _e, want = store.load_exact_cache(key, prefix_len=300)
    ticket = store.restore_begin(_path(store, key), tokens, 0)
    assert ticket is not None and ticket.state == "running"
    _run(ticket)
    assert ticket.done
    # a unit is about a chunk: 4 chunks + tail, and the zero fill of every padded array, never one block
    assert ticket.n_steps >= 5
    # the lookup builds nothing again: the staged arrays are taken over
    calls = []
    real = store._chunked_arrays_steps
    store._chunked_arrays_steps = lambda *a, **k: calls.append(1) or real(*a, **k)
    _t, _e, got = store.load_exact_cache(key, prefix_len=300)
    assert calls == []
    _same(got, want, 300)
    k, v, idx = base
    assert bool(
        mx.array_equal(
            got[1].keys[..., :300, :], mx.array(k[:, :, :300]).astype(mx.bfloat16)
        ).item()
    )
    assert ticket.state == "closed"
    assert not store.live_tickets() and not store._staged_tickets()
    assert not store._chunks.pending


def test_the_pins_hold_chunks_whose_checkpoint_goes(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    path = _path(store, key)
    ticket = store.restore_begin(path, tokens, 0)
    assert ticket is not None
    assert store._chunks.pending
    # the checkpoint loses its references (a newer turn superseded it): its chunks stay while pinned
    freed = store._chunks.drop(path)
    store._delete_chunks(freed)
    assert len(_chunk_files(store)) == 4
    _run(ticket)
    assert ticket.done  # built from the chunks that were pinned
    # once the ticket ends the orphans go
    ticket.close()
    assert _chunk_files(store) == []
    assert not store._chunks.pending


def test_a_pinned_chunk_is_not_evicted_by_the_budget(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    ticket = store.restore_begin(_path(store, key), tokens, 0)
    assert ticket is not None
    chunk = _chunk_files(store)[0]
    assert store._evict_path(chunk) is False
    assert chunk.exists()
    ticket.close()
    assert not store._chunks.pending


def test_cancel_at_every_step_boundary_leaves_nothing(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    path = _path(store, key)
    # how many steps a full run takes
    full = store.restore_begin(path, tokens, 0)
    _run(full)
    steps = full.n_steps
    full.close()
    for cut in range(steps + 1):
        ticket = store.restore_begin(path, tokens, 0)
        assert ticket is not None
        for _ in range(cut):
            ticket.step()
        ticket.close()
        assert ticket.state in ("closed", "failed")
        assert not store._chunks.pending, f"cut {cut}"
        assert not store.live_tickets() and not store._staged_tickets(), f"cut {cut}"
        assert ticket.arrays == {}
    # and the checkpoint still restores
    assert store.load_exact_cache(key, prefix_len=300) is not None


@pytest.mark.parametrize("damage", ["deleted", "truncated"])
def test_a_torn_chunk_fails_the_ticket_and_the_lookup_goes_cold(tmp_path, damage):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    path = _path(store, key)
    ticket = store.restore_begin(path, tokens, 0)
    assert ticket is not None
    victim = _chunk_files(store)[
        2
    ]  # damaged behind the ticket's back (not through the GC), before it reads the file
    if damage == "deleted":
        victim.unlink()
    else:
        victim.write_bytes(victim.read_bytes()[: victim.stat().st_size // 2])
    _run(ticket)
    assert ticket.state == "failed", ticket.reason
    assert not store._chunks.pending and not store._staged_tickets()
    assert not store.live_tickets()
    # the lookup that follows has its own say: it drops the checkpoint and restores nothing
    assert store.load_exact_cache(key, prefix_len=300) is None


def test_a_chunk_removed_after_it_was_opened_does_not_tear_the_restore(tmp_path):
    """The ticket opens every chunk in its first unit; an open file outlives its unlink, so the bytes are the stored ones."""
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    _t, _e, want = store.load_exact_cache(key, prefix_len=300)
    ticket = store.restore_begin(_path(store, key), tokens, 0)
    ticket.step()
    _chunk_files(store)[2].unlink()
    _run(ticket)
    assert ticket.done
    _t, _e, got = store.load_exact_cache(key, prefix_len=300)
    _same(got, want, 300)


def test_begin_refuses_when_a_chunk_is_already_gone(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    _chunk_files(store)[1].unlink()
    assert store.restore_begin(_path(store, key), tokens, 0) is None
    assert not store._chunks.pending


def test_two_rows_share_one_ticket(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    first = store.restore_begin(_path(store, key), tokens, 0)
    second = store.restore_begin(_path(store, key), tokens, 0)
    assert first is second and first.holders == 2
    first.release()
    assert first.state == "running"
    first.release()
    assert first.state == "closed" and not store._chunks.pending


def test_a_staged_ticket_for_other_chunks_is_not_taken(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    ticket = store.restore_begin(_path(store, key), tokens, 0)
    _run(ticket)
    ticket.info = dict(ticket.info, ids=list(reversed(ticket.info["ids"])))
    info = {"ids": [], "n": 300}
    assert store._take_staged(_path(store, key), info, None) is None
    ticket.close()


def test_headroom_keeps_out_what_a_ticket_has_still_to_allocate(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    ticket = store.restore_begin(_path(store, key), tokens, 0)
    ticket.step()  # the plan unit and the first zero fill
    assert ticket.reserved > 0
    assert store.staged_headroom_adjust() == ticket.reserved - ticket.allocated > 0
    _run(ticket)
    assert store.staged_headroom_adjust() == 0
    ticket.close()


# -- the batch runner's side: one unit per slice, release on every ending ------------------------------------------


class _FakeTicket:
    def __init__(self, units=3):
        self.units, self.n, self.released = units, 1000, 0
        self.steps = 0

    @property
    def ended(self):
        return self.steps >= self.units

    def step(self):
        self.steps += 1

    def release(self):
        self.released += 1


class _Runner:
    def __init__(self, manager):
        from yunshu_engine.batch_runner import BatchRunner

        self.apc_manager = manager
        self.driver = types.SimpleNamespace(apc_salt=lambda e, d, n: e + d + n)
        for name in (
            "_restore_wait",
            "_restore_release",
            "_restore_pause",
            "_step_restore",
        ):
            setattr(self, name, getattr(BatchRunner, name).__get__(self))

    @staticmethod
    def _driver_extra_hash(job):
        return 0


def _runner(manager):
    return _Runner(manager)


class _Job:
    def __init__(self):
        self.priority, self.ngram, self.cache_plan, self.ids = 0, False, None, [1, 2, 3]


def _job():
    return _Job()


def test_the_runner_holds_a_job_one_unit_per_slice_and_admits_when_it_ends():
    ticket = _FakeTicket(units=3)
    manager = types.SimpleNamespace(restore_begin=lambda ids, salts: ticket)
    runner = _runner(manager)
    job, other = _job(), _job()
    assert runner._restore_wait(job, [other]) is True
    for expected in (1, 2, 3):
        runner._step_restore()
        assert ticket.steps == expected
    runner._step_restore()
    assert ticket.steps == 3  # an ended ticket gets no more units
    assert runner._restore_wait(job, [other]) is False  # admit: the lookup takes over
    runner._restore_release(job)
    assert ticket.released == 1
    runner._restore_release(job)
    assert ticket.released == 1  # once


def test_a_lone_request_also_restores_through_the_ticket():
    """SPEC-65c Q1: the empty-batch refusal is gone. Production 12-20: the memory-held requests
    released at the moment the last row finished met `not running`, got no ticket, and ran the
    whole plain loop on the MLX thread (4-14 s; one cold chunk eval up to 2780 ms) with every
    arrival inside the window waiting behind the busy executor. A lone job is held and stepped
    like any other: one unit per slice, the slice loop alive through the held job, the lookup
    takes the finished arrays over."""
    ticket = _FakeTicket(units=3)
    manager = types.SimpleNamespace(restore_begin=lambda ids, salts: ticket)
    runner = _runner(manager)
    job = _job()
    assert runner._restore_wait(job, []) is True
    runner._step_restore()
    assert ticket.steps == 1
    runner._step_restore()
    runner._step_restore()
    assert ticket.ended
    assert runner._restore_wait(job, []) is False  # admit: the lookup takes over
    runner._restore_release(job)
    assert ticket.released == 1


def test_one_restore_unit_per_slice_across_tickets():
    first, second = _FakeTicket(units=2), _FakeTicket(units=2)
    tickets = iter([first, second])
    manager = types.SimpleNamespace(restore_begin=lambda ids, salts: next(tickets))
    runner = _runner(manager)
    a, b, other = _job(), _job(), _job()
    assert runner._restore_wait(a, [other]) and runner._restore_wait(b, [other])
    runner._step_restore()
    assert (first.steps, second.steps) == (1, 0)
    runner._step_restore()
    assert (first.steps, second.steps) == (2, 0)
    runner._step_restore()
    assert (first.steps, second.steps) == (2, 1)


def test_a_begin_that_raises_admits_the_job():
    def boom(ids, salts):
        raise RuntimeError("no")

    runner = _runner(types.SimpleNamespace(restore_begin=boom))
    assert runner._restore_wait(_job(), [_job()]) is False


# -- through the manager: begin, steps, then the unchanged lookup -----------------------------------------------------


def _manager_over(store):
    from tests.support.apc_manager_support import _mgr

    m = _mgr()
    m.disk = store
    m.memory_reserve_bytes = 0
    m._prefill_reserve_bytes = 0
    return m


def test_the_manager_begins_steps_and_the_lookup_takes_the_arrays_over(tmp_path):
    from yunshu_engine import engagement

    def cnt(name):
        return engagement.snapshot().get(name, {}).get("count", 0)

    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    plain_before = cnt("apc_restore_plain_chunked")
    _t, _e, want = store.load_exact_cache(key, prefix_len=300)
    # the engagement proof of SPEC-65c Q1: the plain whole-loop build is counted, the ticketed
    # paths are not
    assert cnt("apc_restore_plain_chunked") == plain_before + 1
    m = _manager_over(store)
    m._memory_headroom = lambda: 1 << 40
    prompt = list(tokens) + [7, 8]
    begun_before, done_before = (
        cnt("apc_restore_ticket"),
        cnt("apc_restore_ticket_done"),
    )
    ticket = m.restore_begin(prompt, [0], min_bytes=0)
    assert ticket is not None and ticket.n == 300
    assert cnt("apc_restore_ticket") == begun_before + 1
    _run(ticket)
    assert cnt("apc_restore_ticket_done") == done_before + 1
    assert ticket.done and store._staged_tickets()
    plain_mid = cnt("apc_restore_plain_chunked")
    cache, n = m.lookup_exact_cache(prompt, extra_hash=0)
    assert n == 300
    _same(cache, want, 300)
    assert (
        cnt("apc_restore_plain_chunked") == plain_mid
    )  # the staged arrays were taken over
    assert not store._staged_tickets() and not store._chunks.pending
    assert m.stats.disk_hits == 1  # counted once, by the lookup


def test_no_ticket_for_a_ram_hit_a_small_file_or_no_room(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    m = _manager_over(store)
    prompt = list(tokens) + [7, 8]
    m._memory_headroom = lambda: 1 << 40
    assert m.restore_begin(prompt, [0], min_bytes=1 << 40) is None  # small
    assert m.restore_begin([9] * 50, [0], min_bytes=0) is None  # no hit
    m._memory_headroom = lambda: 1  # no room: the plain lookup refuses and counts it
    assert m.restore_begin(prompt, [0], min_bytes=0) is None
    assert not store._chunks.pending


def test_a_finished_ticket_is_prepaid_in_the_lookups_admission(tmp_path, monkeypatch):
    """The padded arrays exist when the lookup asks for room: the headroom it sees adds them back, once."""
    import yunshu_engine.apc_manager as am

    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    m = _manager_over(store)
    monkeypatch.setattr(am.APCManager, "_memory_headroom", lambda self: 1 << 40)
    prompt = list(tokens) + [7, 8]
    ticket = m.restore_begin(prompt, [0], min_bytes=0)
    _run(ticket)
    allocated = ticket.allocated
    assert allocated > 0
    seen = []
    real = m._make_room
    m._make_room = lambda *a, **k: (seen.append(m._memory_headroom()), real(*a, **k))[1]
    _cache_out, n = m.lookup_exact_cache(prompt, extra_hash=0)
    assert n == 300
    assert seen and seen[0] == (1 << 40) + allocated
    assert all(
        s == 1 << 40 for s in seen[1:]
    )  # taken over: the arrays count as used from then on
    assert m._memory_headroom() == 1 << 40


def test_a_stepped_restore_passes_the_row_count_validator_like_the_plain_load(tmp_path):
    """beside-decode5: a ticket padded to the prompt's capacity gave a cache whose row count was not its token count; Qwen4's
    validator (rows == offset == tokens) dropped the checkpoint and the request prefilled cold. The ticket builds at the
    stored rows, exactly as the plain disk load does."""
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)

    def validator(stored_tokens, cache):
        kv = cache[1]
        return kv.keys.shape[2] == kv.offset == len(stored_tokens)

    store.validator = validator
    m = _manager_over(store)
    m._memory_headroom = lambda: 1 << 40
    prompt = list(tokens) + list(range(1000, 1200))
    ticket = m.restore_begin(prompt, [0], min_bytes=0)
    assert ticket is not None and ticket.min_capacity is None
    _run(ticket)
    cache, n = m.lookup_exact_cache(prompt, extra_hash=0)
    assert n == 300, "a stepped restore must restore, never go cold"
    assert store._exact_index  # the checkpoint was not dropped


def test_a_ticket_that_does_not_match_leaves_the_lookup_its_synchronous_restore(
    tmp_path,
):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    m = _manager_over(store)
    m._memory_headroom = lambda: 1 << 40
    prompt = list(tokens) + [7, 8]
    ticket = m.restore_begin(prompt, [0], min_bytes=0)
    _run(ticket)
    ticket.min_capacity = 4096  # built for something else: the lookup must not take it
    cache, n = m.lookup_exact_cache(prompt, extra_hash=0)
    assert n == 300 and cache is not None
    ticket.close()


def test_evicting_and_deleting_chunks_from_two_threads_does_not_deadlock(tmp_path):
    """R3-STORAGE S2: enforce holds the budget lock and takes refs.lock to evict a chunk; _delete_chunks took them the
    other way round."""
    import threading

    store = _store(tmp_path)
    ids = [f"{i:032x}" for i in range(3000)]
    for i in ids:
        apc_chunks.chunk_path(store.dir, i).write_bytes(b"x" * 64)
    store.budget.cap_bytes = 1
    a = threading.Thread(target=lambda: store.budget.enforce(keep={"ns"}), daemon=True)
    b = threading.Thread(target=lambda: store._delete_chunks(ids[::-1]), daemon=True)
    a.start()
    b.start()
    a.join(20)
    b.join(20)
    assert not a.is_alive() and not b.is_alive()
