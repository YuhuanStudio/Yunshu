"""Memory a job's own SSD restore ticket already holds is counted once at admission.

The ticket allocates the padded arrays before the job is admitted, so the host's available memory is already lower by
those bytes while the job's estimate still bills the whole prompt KV: a long turn was held by its own restore until the
other row finished (production 12-08..12-22: 170 of 423 restores, 67 minutes).
"""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import memory_admission as ma
from yunshu_engine.apc_restore import RestoreTicket
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_ledger import MemoryLedger

GIB = 1 << 30
KV = 1 << 20  # bytes per token
N = 8192
RESERVE = 6 * GIB
ARRAYS = N * KV  # the ticket's padded K/V: 8 GiB


class _Store:
    def _stage(self, t):
        pass

    def _unstage(self, t):
        pass

    def _release(self, p):
        pass

    def _unpin_chunks(self, ids):
        pass


def _ticket(ids, *, finish=True, allocated=ARRAYS):
    def steps():
        yield ("plan", ARRAYS)
        yield ("zero", allocated)
        yield ("read", ARRAYS)  # a later unit: the ticket is still running here
        return {"logical": True}

    t = RestoreTicket(
        _Store(),
        "path",
        {"n": len(ids) - 1, "ids": ["c"]},
        steps(),
        {},
        [],
        tokens=tuple(ids[:-1]),
        extra_hash=0,
        min_capacity=None,
    )
    t.step(budget_bytes=allocated)
    if finish:
        while not t.ended:
            t.step(budget_bytes=4 * ARRAYS)
    return t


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
        max_tokens=max_tokens,
        stats=stats,
        mem_est=0,
        mem_held_at=0.0,
        terminal=False,
        shared_tokens=0,
    )


def _setup(*, spare=GIB):
    """A runner whose host has room for the job's estimate only if the ticket's bytes are not billed again:
    available = what is left after the ticket allocated ``ARRAYS``."""
    state = {"available": 0}
    gate = ma.MemoryGate(
        kv_per_token=KV,
        act_per_token=1,
        reserve_bytes=RESERVE,
        read=lambda: ma.HostMemory(128 * GIB, state["available"], 0),
        ttl_s=0.0,
    )
    job = _job()
    estimate = gate.estimate(N, job.max_tokens)
    need_after_ticket = int((estimate - ARRAYS) * (1 + ma.ESTIMATE_MARGIN))
    state["available"] = RESERVE + need_after_ticket + spare
    assert state["available"] - int(estimate * 1.12) < RESERVE  # billed twice: held
    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = gate
    r.ledger = MemoryLedger()
    r.apc_manager = None
    running = _job()
    running.mem_est = 1  # nothing left to grow
    return r, job, running


def _held(r, job, running):
    return r._memory_wait(job, [running])


def test_without_a_ticket_the_job_is_held():
    r, job, running = _setup()
    assert _held(r, job, running) is True


def test_a_finished_ticket_is_not_billed_again():
    r, job, running = _setup()
    job._restore_ticket = _ticket(job.ids)
    assert _held(r, job, running) is False


def test_a_running_ticket_counts_what_it_has_allocated():
    r, job, running = _setup()
    job._restore_ticket = _ticket(job.ids, finish=False)
    assert job._restore_ticket.state == "running"
    assert _held(r, job, running) is False


def test_a_partly_allocated_ticket_counts_only_that_part():
    r, job, running = _setup()
    job._restore_ticket = _ticket(job.ids, finish=False, allocated=GIB)
    assert _held(r, job, running) is True


def test_a_dropped_or_taken_ticket_counts_nothing_and_the_estimate_is_unchanged():
    r, job, running = _setup()
    job._restore_ticket = _ticket(job.ids)
    assert _held(r, job, running) is False
    billed = job.mem_est
    assert billed == r.memory_gate.estimate(N, job.max_tokens)  # not mutated
    job._restore_ticket.close()  # taken over by a lookup, or released
    assert _held(r, job, running) is True


def test_a_failed_ticket_counts_nothing():
    r, job, running = _setup()
    t = _ticket(job.ids, finish=False)
    t._fail("torn chunk")
    job._restore_ticket = t
    assert _held(r, job, running) is True


def test_a_tip_that_will_be_adopted_and_a_ticket_are_never_both_discounted():
    r, job, running = _setup()
    job._restore_ticket = _ticket(job.ids)
    r.apc_manager = SimpleNamespace(
        adoptable_protected_prefix=lambda ids: (N // 2, ARRAYS // 2)
    )
    # billed: the estimate less the adopted tip only; with the ticket on top it would be admitted
    assert _held(r, job, running) is True
    assert job.adopted_tokens == N // 2


def test_a_refused_job_releases_its_ticket_in_the_slice():
    import inspect

    body = inspect.getsource(BatchRunner._drive_slice_body)
    refusal = "".join(body[body.index("except MemoryError as exc") :].split())
    assert refusal.index("self._restore_release(") < refusal.index(
        "self._emit(job,exc)"
    )


def test_a_ticket_that_ends_drops_the_cached_host_reading():
    r, job, _ = _setup()
    forgot = []
    r.memory_gate.forget = lambda: forgot.append(1)
    t = _ticket(job.ids, finish=False)
    r._restore_tickets = [t]
    while not t.ended:
        r._step_restore()
    assert forgot == [1]


def test_the_discount_never_exceeds_the_prompt_kv():
    r, job, running = _setup(spare=-GIB)  # short even with the arrays counted once
    job._restore_ticket = _ticket(job.ids, allocated=4 * ARRAYS)
    assert _held(r, job, running) is True


def test_an_idle_runner_does_not_refuse_a_job_for_its_own_ticket():
    r, job, _ = _setup()
    estimate = int(r.memory_gate.estimate(N, job.max_tokens) * 1.12)
    hard = estimate - ARRAYS // 2  # what is free now, the ticket's arrays already out
    r.memory_gate._ceiling_free = lambda: hard
    job._restore_ticket = _ticket(job.ids)
    assert r._memory_wait(job, []) is True  # under the reserve: the short idle wait
    job.idle_held_at -= ma.IDLE_WAIT_S
    assert r._memory_wait(job, []) is False  # it fits without the reserve
