"""BatchRunner.aiter_tokens: the same row as iter_tokens, consumed on the event loop (no consumer thread)."""
# ruff: noqa: F811

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.support.vlm_runner_batching_support import FakeDriver, runner  # noqa: F401,F811
from yunshu_engine import batch_runner as vbr


async def _collect(rn, n, **kw):
    return [
        t
        async for t in rn.aiter_tokens([1, 2, 3], max_tokens=n, prompt_kwargs={}, **kw)
    ]


@pytest.mark.asyncio
async def test_same_tokens_as_the_thread_consumer_inline(runner):
    assert await _collect(runner, 3) == [1, 2, 3]
    assert not runner.busy()


@pytest.mark.asyncio
async def test_tokens_arrive_from_the_executor_without_a_consumer_thread(
    runner, monkeypatch
):
    runner._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-fake")
    loop = asyncio.get_running_loop()

    def forbidden(*a, **k):
        raise AssertionError("the consumer must not park a thread on the row's queue")

    monkeypatch.setattr(asyncio, "to_thread", forbidden)
    monkeypatch.setattr(loop, "run_in_executor", forbidden)
    got = await asyncio.wait_for(_collect(runner, 5), 5)
    assert got == [1, 2, 3, 4, 5]
    # the terminal reaches the consumer before the slice clears its driving flag: wait for that, bounded
    for _ in range(500):
        if not runner.busy():
            break
        await asyncio.sleep(0.01)
    assert runner._pending == [] and not runner.busy()


@pytest.mark.asyncio
async def test_failed_row_raises_in_the_coroutine(runner):
    class Broken:
        def submit(self, *a, **k):
            raise RuntimeError("cannot schedule new futures after shutdown")

    runner._executor = Broken()
    with pytest.raises(RuntimeError, match="cannot schedule"):
        await asyncio.wait_for(_collect(runner, 3), 5)


@pytest.mark.asyncio
async def test_closing_the_stream_abandons_the_row(runner):
    ev = threading.Event()
    stats = vbr.RunStats()
    it = runner.aiter_tokens(
        [1], max_tokens=50, prompt_kwargs={}, cancel_event=ev, stats=stats
    )
    assert await it.__anext__() == 1
    await it.aclose()  # consumer stops early
    runner._drive_slice(resubmit=False)
    assert len(runner.driver.removed) == 1 and not runner.driver.rows


@pytest.mark.asyncio
async def test_cancel_event_finishes_with_cancel(runner):
    ev = threading.Event()
    stats = vbr.RunStats()
    it = runner.aiter_tokens(
        [1], max_tokens=50, prompt_kwargs={}, cancel_event=ev, stats=stats
    )
    assert await it.__anext__() == 1
    ev.set()
    assert [t async for t in it] == []
    assert stats.finish_reason == "cancel"
