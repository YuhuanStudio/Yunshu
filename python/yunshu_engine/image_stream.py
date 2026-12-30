"""Bounded image progress stream. Preview decoding runs in the producing engine task."""

from __future__ import annotations

import asyncio
import contextlib
import queue
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any


async def picture_stream(
    produce: Callable[[Callable[[int, Any], None]], Awaitable[bytes]],
    preview: Callable[[Any], bytes],
    total: int,
    interval: int,
    cancel_event: Any = None,
) -> AsyncIterator[dict[str, Any]]:
    from .image_engine import preview_due, put_terminal

    events: queue.Queue = queue.Queue(maxsize=64)

    def on_step(t: int, latents: Any) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("image generation cancelled")
        step = t + 1
        event = {
            "step": step,
            "total_steps": total,
            "progress": step / total,
            "image": preview(latents) if preview_due(step, total, interval) else None,
            "is_final": False,
        }
        with contextlib.suppress(queue.Full):
            events.put_nowait(event)

    async def run() -> None:
        try:
            png = await produce(on_step)
        except asyncio.CancelledError:
            put_terminal(events, None)
        except Exception as exc:  # noqa: BLE001 - forwarded to the reader
            put_terminal(events, exc)
        else:
            put_terminal(
                events,
                {
                    "step": total,
                    "total_steps": total,
                    "progress": 1.0,
                    "image": png,
                    "is_final": True,
                },
            )

    task = asyncio.create_task(run())
    try:
        while True:
            try:
                event = events.get_nowait()
            except queue.Empty:
                if task.done():
                    break
                await asyncio.sleep(0.01)
                continue
            if event is None:
                break
            if isinstance(event, BaseException):
                raise event
            yield event
            if event["is_final"]:
                break
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
