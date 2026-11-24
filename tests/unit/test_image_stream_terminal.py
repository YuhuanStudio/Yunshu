"""MS-092: the image stream's terminal event never waits on a consumer (it runs on the shared MLX thread)."""

from __future__ import annotations

import queue
import threading

from yunshu_engine.image_engine import put_terminal


def test_terminal_goes_in_at_once_when_nobody_is_reading():
    q: queue.Queue = queue.Queue(maxsize=3)
    for i in range(3):
        q.put({"step": i, "is_final": False})
    done = threading.Event()

    def run():
        put_terminal(q, {"is_final": True})
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(1.0), "put_terminal waited on a consumer that is not reading"
    items = [q.get_nowait() for _ in range(q.qsize())]
    assert items[-1] == {"is_final": True} and len(items) == 3
