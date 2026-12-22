"""One admission rule, idle or busy (core step 1a, B-047 / B-044).

A request that fits the host runs at once; else our own idle caches are released; else it waits a short, stated time and
is refused as busy (503, retry). "Prompt too long" is only for what can never fit the working set: an agent compacts its
conversation on it for good.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_ledger import Kind, MemoryLedger

GIB = 1 << 30
KV = 1 << 20  # bytes per token
N = 8192
RESERVE = 6 * GIB


def _job(max_tokens=100):
    stats = SimpleNamespace(
        queue_reason=None,
        queue_detail=None,
        extra={},
        cached_tokens=0,
        prefill_done=0,
        generated=0,
    )
    return SimpleNamespace(
        ids=list(range(N)),
        priority=0,
        max_tokens=max_tokens,
        stats=stats,
        mem_est=0,
        mem_held_at=0.0,
        idle_held_at=0.0,
        terminal=False,
        shared_tokens=0,
    )


class _Apc:
    """Idle RAM entries of ``held`` bytes: shedding them frees host memory."""

    def __init__(self, state, held):
        self.state, self.held, self.shed = state, held, []

    def shed_ram(self, want):
        freed = min(want, self.held)
        self.held -= freed
        self.state["free"] += freed
        self.shed.append(want)
        return freed


def _setup(*, cached=0, hard=None, level=1):
    state = {"free": 0, "now": 0.0}
    gate = ma.MemoryGate(
        kv_per_token=KV,
        act_per_token=1,
        reserve_bytes=RESERVE,
        ceiling_free=lambda: hard,
        read=lambda: ma.HostMemory(128 * GIB, state["free"], 0, level),
        ttl_s=60.0,  # a release must be seen at once all the same
        clock=lambda: state["now"],
    )
    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = gate
    r.ledger = MemoryLedger()
    r.apc_manager = _Apc(state, cached) if cached else None
    job = _job()
    need = int(gate.estimate(N, job.max_tokens) * (1 + ma.ESTIMATE_MARGIN))
    state["free"] = need + RESERVE
    return r, job, need, state


def test_a_request_that_fits_never_waits():
    r, job, _, _ = _setup()
    assert r._memory_wait(job, []) is False
    assert job.stats.queue_reason is None and not job.idle_held_at


def test_our_idle_cache_is_released_first_and_the_request_runs_at_once():
    r, job, _, state = _setup(cached=4 * GIB)
    state["free"] -= 2 * GIB
    assert r._memory_wait(job, []) is False
    assert r.apc_manager.shed and not job.idle_held_at


def test_another_programs_memory_is_a_short_wait_then_busy_never_too_long(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr("time.perf_counter", lambda: now["t"])
    r, job, need, state = _setup()
    state["free"] = need // 2
    assert r._memory_wait(job, []) is True
    assert job.stats.queue_reason == "memory"
    assert f"{ma.IDLE_WAIT_S:.0f} s" in job.stats.queue_detail
    now["t"] += ma.IDLE_WAIT_S - 0.1
    assert r._memory_wait(job, []) is True
    now["t"] += 0.2
    with pytest.raises(
        ma.MemoryBusyError
    ) as exc:  # half the estimate is free: it does not fit at all
        r._memory_wait(job, [])
    assert not isinstance(exc.value, ma.PromptTooLongError)
    assert exc.value.retry_after_s > 0


def test_critical_pressure_on_an_idle_server_holds_too():
    r, job, _, state = _setup(level=ma.LEVEL_CRITICAL)
    state["free"] = 100 * GIB
    assert r._memory_wait(job, []) is True
    assert "pressure" in job.stats.queue_detail


def test_what_can_never_fit_is_still_prompt_too_long_at_once():
    r, job, need, _ = _setup()
    r.memory_gate._ceiling_free = lambda: need // 2
    with pytest.raises(ma.PromptTooLongError):
        r._memory_wait(job, [])


def test_memory_freed_during_the_wait_admits_and_clears_the_idle_wait():
    r, job, need, state = _setup()
    state["free"] = need // 2
    assert r._memory_wait(job, []) is True
    state["free"] = need + RESERVE
    state["now"] = 100.0  # past the host reading's ttl
    assert r._memory_wait(job, []) is False
    assert job.stats.queue_reason is None and not job.idle_held_at


def test_another_hosts_work_is_neither_idle_nor_free_memory():
    r, job, need, state = _setup()
    lease = r.ledger.reserve("image", Kind.WORKSPACE, 4 * GIB)
    try:
        assert r._memory_wait(job, []) is True  # its promise comes off the room
        assert not job.idle_held_at  # waiting for it, not for another program
    finally:
        lease.release()
    assert r._memory_wait(job, []) is False


def test_the_slice_does_not_sleep_while_a_restore_is_stepping():
    # source-scan: guard the slice scheduling condition
    import inspect

    body = "".join(inspect.getsource(BatchRunner._drive_slice_body).split())
    assert "_restore_tickets" in body[body.index("idle_hold=") :][:200]


def _wait_out(monkeypatch, r, job):
    now = {"t": 1000.0}
    monkeypatch.setattr("time.perf_counter", lambda: now["t"])
    assert r._memory_wait(job, []) is True
    now["t"] += ma.IDLE_WAIT_S + 0.1
    return r._memory_wait(job, [])


def test_after_the_wait_what_fits_without_the_reserve_is_served(monkeypatch):
    r, job, need, state = _setup()
    state["free"] = need  # nothing of the reserve is left
    assert _wait_out(monkeypatch, r, job) is False


@pytest.mark.parametrize("level", [ma.LEVEL_CRITICAL])
def test_pressure_delays_an_idle_request_but_never_refuses_it(monkeypatch, level):
    r, job, need, state = _setup(level=level, cached=4 * GIB)
    state["free"] = 100 * GIB
    assert _wait_out(monkeypatch, r, job) is False
    assert (
        r.apc_manager.shed == []
    )  # pressure is not a size: nothing is released for it


def test_the_caches_are_released_once_per_wait():
    r, job, need, state = _setup(cached=GIB)
    state["free"] = need // 2
    for _ in range(5):
        assert r._memory_wait(job, []) is True
    assert len(r.apc_manager.shed) == 1


def test_a_request_another_host_holds_for_memory_is_not_work():
    ledger = MemoryLedger()
    ledger.add_busy_source(lambda: True)  # a runner with only a held request
    ledger.register_running_source("llm:b", lambda: False)
    assert ledger.busy() and not ledger.working(exclude="llm:a")
    ledger.register_running_source("llm:b", lambda: True)
    assert ledger.working(exclude="llm:a") and not ledger.working(exclude="llm:b")


def test_a_request_being_admitted_is_work_and_yieldable_memory_is_not_pressure(
    monkeypatch,
):
    ledger = MemoryLedger()
    assert not ledger.working()
    ledger._admitting = 1
    assert ledger.working()
    monkeypatch.setenv("YUNSHU_MEMORY_PRESSURE_REJECT", "0.95")
    ledger.active_bytes = lambda: 96 * GIB
    ledger.working_set_bytes = lambda: 100 * GIB
    assert ledger.pressure_refusal(1) is not None
    ledger.register_yieldable("llm:bg", lambda: 10 * GIB)
    assert ledger.pressure_refusal(1) is None
