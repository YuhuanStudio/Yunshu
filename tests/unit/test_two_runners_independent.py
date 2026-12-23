"""MS-018 (audit D13): two loaded LLMs have two runners, each with its own slice loop state.

What they share by design is the process: the memory ledger, the scheduling POLICY constants, the buffer pool and the one MLX
thread their slices take turns on (each engine's ``ScopedExecutor`` over it). What they must not share is any loop state: the
lock, the ``_driving`` flag, the queues, the busy meters, the driver. This does not add a cross-model scheduling policy
(D13's other half); it pins that no policy-free sharing exists today.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.nn as nn
import pytest

from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.slice_host import SliceHost


class _Exec:
    def __init__(self):
        self.queue = []

    def submit(self, fn):
        self.queue.append(fn)


def _runner():
    return BatchRunner(
        model=nn.Sequential(nn.Linear(8, 8)), processor=None, executor=_Exec()
    )


def _job(name):
    return SimpleNamespace(name=name, driver=None, terminal=False, priority=0)


def test_no_class_level_mutable_state_on_the_runner_or_the_driver():
    for cls in (SliceHost, BatchRunner, RoundDriver):
        shared = {
            k: type(v).__name__
            for klass in cls.__mro__
            if klass is not object
            for k, v in vars(klass).items()
            if isinstance(v, list | dict | set) and not k.startswith("__")
        }
        assert not shared, (
            f"{cls.__name__}: class-level mutable state is shared by every instance: {shared}"
        )


def test_two_runners_share_no_loop_state():
    a, b = _runner(), _runner()
    for attr in (
        "_lock",
        "_pending",
        "_driver_jobs",
        "_prefix_producers",
        "busy_meter",
        "driver_busy_meter",
        "_ledger_owners",
    ):
        assert getattr(a, attr) is not getattr(b, attr), attr
    assert (
        a._executor is not b._executor
        and a._busy_token != b._busy_token
        and a._idle_owner != b._idle_owner
    )


def test_work_failure_and_crash_on_one_runner_leave_the_other_alone():
    a, b = _runner(), _runner()
    emitted = []
    a._emit = lambda job, item: (
        emitted.append((job.name, item)) or setattr(job, "terminal", True)
    )
    b._emit = lambda job, item: pytest.fail("runner b emitted for a's job")
    jb = _job("b")
    b._driver_jobs = {1: jb}
    b._pending = [_job("b2")]
    b._driving = True
    ja = _job("a")
    a._driver_jobs = {1: ja}
    a._driving = True
    assert a.busy() and b.busy()
    a.driver = SimpleNamespace(remove=lambda j: None)
    a._fail_all(RuntimeError("a is gone"))
    assert emitted == [("a", emitted[0][1])] and not a.busy()
    assert (
        b.busy()
        and b._driving is True
        and b._driver_jobs == {1: jb}
        and len(b._pending) == 1
    )
    # a slice that crashes outside its handler on a ends a's requests, not b's
    a._driver_jobs = {2: _job("a2")}
    a._driving = True
    a._hold_wired_limit = lambda: (_ for _ in ()).throw(OSError("wired probe"))
    a._drive_slice()
    assert a._driving is False and not a._driver_jobs
    assert b._driving is True and b._driver_jobs == {1: jb}


def test_each_runner_queues_its_own_slice_on_its_own_executor():
    a, b = _runner(), _runner()
    a._submit(_new_job())
    assert (
        len(a._executor.queue) == 1
        and b._executor.queue == []
        and b._driving is False
        and not b.busy()
    )
    b._submit(_new_job())
    assert len(b._executor.queue) == 1 and len(a._executor.queue) == 1


def _new_job():
    return SimpleNamespace(
        name="j",
        driver=None,
        terminal=False,
        priority=0,
        subagent=False,
        queued=0.0,
        last_service=0.0,
        stats=SimpleNamespace(),
    )
