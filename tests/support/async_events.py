"""Helpers for tests that feed or read the engine's async token / event streams."""

from __future__ import annotations

import asyncio
import functools


def agen(fn):
    """An async-generator function that yields what the sync generator function ``fn`` yields (a stand-in for
    ``BatchRunner.aiter_tokens`` / ``Engine._runner_events`` built from the old sync fakes)."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        for item in fn(*args, **kwargs):
            yield item

    return wrapper


def drain(stream) -> list:
    """Every item of an async generator, collected on a fresh event loop."""

    async def collect():
        return [item async for item in stream]

    return asyncio.run(collect())
