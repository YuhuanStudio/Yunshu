"""Shared helpers of test_orphan_adoption.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import asyncio
import threading

from yunshu_engine.request import RequestOutput


class FakeEngine:
    """Generates n tokens, one per `tick` seconds; counts tokens actually produced."""

    def __init__(self, n=20, tick=0.01):
        self.n, self.tick = n, tick
        self.produced = 0
        self.starts = 0
        self.cancels: list[threading.Event] = []

    def start(self, real_cancel):
        self.starts += 1
        self.cancels.append(real_cancel)
        return self._gen(real_cancel)

    async def _gen(self, cancel):
        for i in range(self.n):
            if cancel.is_set():
                yield RequestOutput(
                    request_id="r", finished=True, finish_reason="cancel"
                )
                return
            await asyncio.sleep(self.tick)
            self.produced += 1
            last = i == self.n - 1
            yield RequestOutput(
                request_id="r",
                new_text=f"t{i} ",
                completion_tokens=i + 1,
                finished=last,
                finish_reason="stop" if last else None,
            )


async def _take(it, k):
    out = []
    async for o in it:
        out.append(o)
        if len(out) >= k:
            break
    return out
