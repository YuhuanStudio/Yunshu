"""The stream's terminal items (end sentinel, error) survive a full bounded queue."""

import asyncio
import threading

from yunshu_engine.engine_generate import _ThreadSafeQueue
from yunshu_engine.request import RequestOutput


def test_terminal_items_are_not_dropped_when_the_queue_is_full():
    async def main():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        safe = _ThreadSafeQueue(q, loop)
        q.put_nowait("a")
        q.put_nowait("b")  # a slow SSE client: the queue is full
        err = RequestOutput(
            request_id="r", finish_reason="error", finished=True, error="x"
        )
        t = threading.Thread(
            target=lambda: (safe.put_nowait(err), safe.put_nowait(None))
        )
        t.start()
        t.join()
        got = []
        for _ in range(4):
            got.append(await asyncio.wait_for(q.get(), 2))
        return got, err

    got, err = asyncio.run(main())
    assert got == ["a", "b", err, None]  # nothing lost, order kept


def test_close_cancels_the_drain_task_of_a_gone_consumer():
    async def main():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        safe = _ThreadSafeQueue(q, loop)
        q.put_nowait("a")  # full, and nobody reads it any more
        t = threading.Thread(target=lambda: safe.put_nowait(None))
        t.start()
        t.join()
        await asyncio.sleep(0.05)
        drain = safe._drain
        assert drain is not None and not drain.done()  # parked, waiting for room
        safe.close()
        await asyncio.sleep(0)
        assert drain.cancelled()
        safe._put_terminal(None)  # a late terminal item from the runner thread
        assert not safe._backlog and q.qsize() == 1

    asyncio.run(main())


def test_put_bounded_with_room_is_a_plain_put_nowait():
    class Spy(asyncio.Queue):
        puts = 0

        async def put(self, item):
            Spy.puts += 1
            await super().put(item)

    async def main():
        q = Spy(maxsize=4)
        safe = _ThreadSafeQueue(q, asyncio.get_running_loop())
        before = len(asyncio.all_tasks())
        ok = [await safe.put_bounded(i, None) for i in range(3)]
        return ok, list(q._queue), Spy.puts, len(asyncio.all_tasks()) - before

    ok, items, puts, new_tasks = asyncio.run(main())
    assert ok == [True] * 3 and items == [0, 1, 2]
    assert puts == 0 and new_tasks == 0


def test_put_bounded_on_a_full_queue_returns_false_when_cancelled():
    async def main():
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        safe = _ThreadSafeQueue(q, asyncio.get_running_loop())
        q.put_nowait("a")
        cancel = threading.Event()
        cancel.set()
        ok = await safe.put_bounded("b", cancel)
        await asyncio.sleep(0)  # a leaked put task would land "b" once room appears
        q.get_nowait()
        await asyncio.sleep(0)
        return ok, q.qsize()

    ok, left = asyncio.run(main())
    assert ok is False
    assert left == 0  # the abandoned put was cancelled, nothing was delivered late


def test_put_bounded_on_a_full_queue_completes_when_the_consumer_makes_room():
    async def main():
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        safe = _ThreadSafeQueue(q, asyncio.get_running_loop())
        q.put_nowait("a")
        put = asyncio.ensure_future(safe.put_bounded("b", threading.Event()))
        await asyncio.sleep(0)
        assert not put.done()  # parked behind the full queue
        first = await q.get()  # the consumer drains one item
        ok = await put
        return first, ok, q.get_nowait()

    assert asyncio.run(main()) == ("a", True, "b")
