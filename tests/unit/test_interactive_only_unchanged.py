"""With no background request in the process, request classes change nothing: the slice trace of interactive traffic is
the one the runner produced before they existed (recorded on integ-1222 4036c08d6; this file passes there too)."""

import contextlib
from types import SimpleNamespace

from tests.support.vlm_runner_batching_support import FakeDriver
from yunshu_engine import batch_runner as vbr


def _job(ids, max_tokens):
    return vbr._Job(
        ids=list(ids),
        max_tokens=max_tokens,
        greedy=True,
        sampling=None,
        use_draft=False,
        logprobs=False,
        top_logprobs=0,
        processors=[],
        prompt_kwargs={},
        salt=None,
        seed=None,
        cancel_event=None,
        stats=vbr.RunStats(),
    )


def _drained(job):
    out = []
    with contextlib.suppress(Exception):
        while True:
            item = job.out.get_nowait()
            out.append("done" if item is vbr._DONE else item[0])
    return out


def test_interactive_traffic_takes_the_same_slices():
    trace, queue = [], []
    runner = vbr.BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    runner._executor = SimpleNamespace(submit=lambda fn, *a: queue.append(fn))
    runner.driver = driver = FakeDriver()
    held = {"left": 2}
    add, step = driver.add, driver.step

    def traced_add(req):
        trace.append(("add", len(req.ids), req.use_apc, req.cache_store))
        return add(req)

    def traced_step():
        trace.append(("step", len(driver.rows)))
        return step()

    def memory_wait(job, active):
        """The third request is held for two slices while others run."""
        hold = len(job.ids) == 3 and held["left"] > 0
        held["left"] -= hold
        job.stats.queue_reason = "memory" if hold else None
        trace.append(("judge", len(job.ids), len(active), hold))
        return hold

    driver.add, driver.step = traced_add, traced_step
    runner._memory_wait = memory_wait
    jobs = [_job([1], 4), _job([1, 2], 2), _job([1, 2, 3], 2)]

    runner._submit(jobs[0])
    trace.append(("queued", len(queue)))
    queue.pop(0)()
    runner._submit(jobs[1])
    runner._submit(jobs[2])
    trace.append(("queued", len(queue)))
    while queue:
        assert len(queue) == 1  # one slice at a time, scheduled at once
        queue.pop(0)()
    runner._executor = None

    assert trace == [
        ("queued", 1),
        ("judge", 1, 0, False),
        ("add", 1, False, True),
        ("step", 1),
        ("queued", 1),
        ("judge", 2, 1, False),
        ("add", 2, False, True),
        ("judge", 3, 2, True),
        ("step", 2),
        ("judge", 3, 2, True),
        ("step", 2),
        ("judge", 3, 1, False),
        ("add", 3, False, True),
        ("step", 2),
        ("step", 1),
    ]
    assert [_drained(j) for j in jobs] == [
        [1, 2, 3, 4, "done"],
        [101, 102, "done"],
        [201, 202, "done"],
    ]
    assert driver.removed == []
    assert not runner.busy()
    assert all(j.stats.finish_reason == "length" for j in jobs)
