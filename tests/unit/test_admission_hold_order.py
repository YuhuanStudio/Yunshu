"""A request held for memory is not overtaken for good, and does not wait for good (R2 E8)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_ledger import MemoryLedger
from yunshu_engine.serving.work_scheduler import AGING_S, POLICY


def _job(name, priority=0, held_for=0.0):
    stats = SimpleNamespace(
        queue_reason=None, queue_detail=None, extra={}, finish_reason=None, t_first=0
    )
    return SimpleNamespace(
        name=name,
        priority=priority,
        subagent=False,
        stats=stats,
        cancel_event=None,
        abandoned=False,
        terminal=False,
        last_service=time.perf_counter() - 100.0,
        queued=time.perf_counter() - 100.0,
        mem_held_at=time.perf_counter() - held_for if held_for else 0.0,
        mem_est=100,
    )


def _slice(jobs, held):
    """One slice over ``jobs``; the named ``held`` ones are held for memory. Returns the admitted names and the queue."""
    r = object.__new__(BatchRunner)
    r.driver = None  # "has work" asks it whether a live talk has a step due
    r._lock = threading.Lock()
    r._pending = list(jobs)
    r._driver_jobs = {}
    r._prefix_producers = []
    r._vocab_owner = None
    granted = []
    r.ledger = SimpleNamespace(note_interactive_grant=granted.append)
    r.inflight = lambda: len(jobs)
    admitted = []
    r._memory_wait = lambda job, active: job.name in held
    r._restore_wait = r._disk_prefetch_wait = lambda job, running: False
    r._prefix_wait = lambda job: False
    r._restore_release = lambda job: None
    r._track_prefix_producer = lambda job: None
    r._admit = lambda job, alone: admitted.append(job.name)
    r._shed_under_pressure = r._step_restore = lambda *a: None
    r._after_slice = lambda resubmit: None
    r._drive_slice_body(False)
    # what an interactive request was granted is kept free for its next turn; background work asks for nothing
    assert len(granted) == sum(j.priority >= 0 and j.name in admitted for j in jobs)
    return admitted, [j.name for j in r._pending]


def test_a_long_held_request_is_not_overtaken():
    jobs = [_job("big", held_for=AGING_S + 1), _job("small"), _job("title", -1)]
    admitted, queued = _slice(jobs, {"big"})
    assert admitted == []
    assert queued == ["big", "small", "title"]
    assert jobs[1].stats.queue_reason == "memory"


def test_a_recently_held_request_may_be_passed():
    admitted, queued = _slice([_job("big", held_for=1.0), _job("small")], {"big"})
    assert admitted == ["small"] and queued == ["big"]


def test_a_held_auxiliary_request_blocks_nobody():
    jobs = [_job("bg", -1, held_for=AGING_S + 1), _job("small")]
    assert _slice(jobs, {"bg"})[0] == ["small"]
    assert not POLICY.blocks_later(-1, 1e9)


class _Gate:
    """Holds everything."""

    kv_per_token = flush_per_token = 1
    holds = 0

    def estimate(self, n, max_tokens):
        return 1 << 30

    def needs_held_release(self, est):
        return False

    def hard_free(self):
        return None


def _runner():
    r = object.__new__(BatchRunner)
    r.memory_gate = _Gate()
    ledger = MemoryLedger()
    ledger.judge = lambda *a, **k: ma.Decision(False, "memory", "no room")
    r.ledger = ledger
    r.apc_manager = None
    return r


def _held_job(priority, held_for):
    job = _job("j", priority, held_for)
    job.ids, job.max_tokens, job.mem_est, job.cache_store = [1, 2], 4, 0, False
    return job


def test_the_wait_is_bounded_for_an_interactive_request():
    r = _runner()
    assert r._memory_wait(_held_job(0, ma.HELD_MAX_S - 5), []) is True
    with pytest.raises(ma.MemoryBusyError) as exc:
        r._memory_wait(_held_job(0, ma.HELD_MAX_S + 1), [])
    assert exc.value.retry_after_s > 0
    with pytest.raises(ma.MemoryBusyError):  # auxiliary work has the bound too
        r._memory_wait(_held_job(-1, ma.HELD_MAX_S + 1), [])


def test_the_busy_refusal_stays_a_retryable_503_through_the_error_text():
    from yunshu_gateway.wire.errors import classify

    back = ma.memory_limit_error(ma.refusal_text(ma.MemoryBusyError("busy now", 7)))
    assert isinstance(back, ma.MemoryBusyError) and back.retry_after_s == 7
    assert str(back) == "busy now"
    assert classify(back).status == 503


def test_a_later_request_passes_when_it_cannot_delay_the_blocker():
    jobs = [_job("big", held_for=AGING_S + 1), _job("small")]
    seen = []

    def fits(self, job, blocker, running):
        seen.append((job.name, blocker.name))
        return True

    real, BatchRunner._fits_beside = BatchRunner._fits_beside, fits
    try:
        assert _slice(jobs, {"big"})[0] == ["small"]
    finally:
        BatchRunner._fits_beside = real
    assert seen == [("small", "big")]


@pytest.mark.parametrize("small, passes", [(100, True), (7000, False)])
def test_fits_beside_counts_what_the_running_rows_will_give_back(small, passes):
    r = object.__new__(BatchRunner)
    r.memory_gate = SimpleNamespace(
        available=lambda: 4000, reserve=1000, estimate=lambda n, m: small
    )
    blocker, job = (
        SimpleNamespace(mem_est=5000),
        SimpleNamespace(mem_est=0, ids=[1], max_tokens=1),
    )
    r._committed_bytes = lambda running: (
        0
    )  # the running row has allocated all it asked for
    assert r._fits_beside(job, blocker, [SimpleNamespace(mem_est=4000)]) is passes
    r._committed_bytes = lambda running: (
        4000
    )  # it holds nothing yet: it gives nothing back on top of what is free
    assert r._fits_beside(job, blocker, [SimpleNamespace(mem_est=4000)]) is False


def test_background_memory_never_makes_an_interactive_request_busy():
    r = _runner()
    r.yield_background = lambda: True
    assert r._memory_wait(_held_job(0, ma.HELD_MAX_S + 1), []) is True
    with pytest.raises(ma.MemoryBusyError):  # a background request yields to nobody
        r._memory_wait(_held_job(-1, ma.HELD_MAX_S + 1), [])
