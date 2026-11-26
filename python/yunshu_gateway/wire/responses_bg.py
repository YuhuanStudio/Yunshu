"""Background Responses plumbing that holds no router state: the request a detached generation runs under
and the replayable SSE frame buffer of a background stream."""

from __future__ import annotations

import asyncio
import contextlib
import json

from yunshu_engine import settings
from yunshu_engine.sse_frames import SSEFramer


class DetachedRequest:
    """The request a background generation runs under: the same state, headers and body, but it
    never reports a client disconnect (a background response outlives its HTTP request)."""

    def __init__(self, request):
        self._request = request

    def __getattr__(self, name):
        return getattr(self._request, name)

    async def is_disconnected(self) -> bool:
        return False


class BgStream:
    """Every SSE frame of a background stream, kept so a client can reconnect (``GET
    /v1/responses/{id}?stream=true&starting_after=N``) and read on from any sequence number."""

    def __init__(self, owner: str):
        self.owner = owner
        self.frames: list[tuple[int | None, bytes]] = []
        self.dropped = 0  # frames dropped from the front (the per-stream cap)
        self.dropped_max_seq: int | None = None  # highest sequence number among them
        self.done = False
        self._cond: asyncio.Condition | None = None
        self._framer = SSEFramer()

    def _c(self) -> asyncio.Condition:
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    async def push(self, chunk) -> None:
        new: list[tuple[int | None, bytes]] = []
        for frame in self._framer.feed(chunk):
            seq = None
            if frame.data and frame.data.strip() != "[DONE]":
                with contextlib.suppress(ValueError, AttributeError):
                    v = frame.json().get("sequence_number")
                    seq = v if isinstance(v, int) else None
            new.append((seq, frame.raw))
        if new:
            cap = settings.get_int("YUNSHU_BG_STREAM_MAX_FRAMES") or 4096
            async with self._c():
                self.frames.extend(new)
                over = len(self.frames) - cap
                if over > 0:
                    for seq, _ in self.frames[:over]:
                        if seq is not None:
                            self.dropped_max_seq = (
                                seq
                                if self.dropped_max_seq is None
                                else max(self.dropped_max_seq, seq)
                            )
                    del self.frames[:over]
                    self.dropped += over
                self._c().notify_all()

    async def finish(self) -> None:
        async with self._c():
            tail = self._framer.finish()
            if tail is not None:
                self.frames.append((None, tail.raw))
            self.done = True
            self._c().notify_all()

    def gap_after(self, after: int | None) -> bool:
        """True when a replay from ``after`` would miss frames the cap dropped."""
        if self.dropped_max_seq is None:
            return False
        return after is None or after < self.dropped_max_seq

    async def follow(self, after: int | None = None):
        i = 0  # absolute frame index (dropped frames count)
        while True:
            async with self._c():
                while i >= self.dropped + len(self.frames) and not self.done:
                    await self._c().wait()
                if i < self.dropped and self.gap_after(after):
                    lost = True
                    batch = []
                else:
                    lost = False
                    batch = self.frames[max(i - self.dropped, 0) :]
                i = self.dropped + len(self.frames)
                finished = self.done
            if lost:
                yield bg_gap_frame()
                return
            for seq, raw in batch:
                if after is None or seq is None or seq > after:
                    yield raw
            if finished and i >= self.dropped + len(self.frames):
                return


def bg_gap_frame() -> bytes:
    err = {
        "type": "error",
        "code": "stream_frames_dropped",
        "message": "Frames this stream still owed were dropped by the per-stream cap; start over.",
    }
    return f"event: error\ndata: {json.dumps(err)}\n\n".encode()


def account_background_usage(key_id: str, response_id: str) -> None:
    """Release a background generation's concurrency slot and account its final usage to the key."""
    from .. import stored_responses
    from ..security import key_store

    usage = (stored_responses.get_stored_response(response_id) or {}).get("usage") or {}
    store = key_store.get_store()
    store.release(key_id)
    store.account(
        key_id,
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
        int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0),
    )
