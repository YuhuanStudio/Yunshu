"""Measured choice between the checkpoint's MTP head and plain decode, once per device + checkpoint, inside the engine.

Spec on == spec off is token-identical, so picking the faster of the two is lossless. A load never waits for the measurement:
it serves with the remembered verdict (one of an earlier engine version too), and without any with the checkpoint's head.
When no verdict of this engine version is remembered, ``IdleCalibration`` measures while nothing else runs: ``TOKENS``
tokens of a short greedy request with drafts and without (the same rows as any request, so no second model load), decode
tok/s with the first token excluded. A pass another piece of work ran beside is stopped and taken again later; the
finished passes are kept. The faster wins (the head must beat plain by ``MARGIN``), the new mode applies to requests that
arrive after, and the verdict goes to ``device_certs.json`` under the device fingerprint, the checkpoint fingerprint and
the engine version (``kernels.gpu_probe``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, cast

logger = logging.getLogger(__name__)

MARGIN = 1.03  # the head must decode at least this much faster than plain to be chosen
TOKENS = 192
PROMPT = "Write a long, detailed story about a lighthouse keeper, with many events."
IDLE_S = 30.0  # nothing has run for this long before a pass starts
TICK_S = 0.05
# raised when the draft path's speed changes within a version: a verdict of an earlier revision is served until measured again
# 2: heads with fp32 norms no longer copy the vocabulary head (12-24)
DRAFT_PATH_REVISION = 2


def decide(mtp_tps: float, plain_tps: float) -> str:
    """ "mtp" when the head decodes faster than plain by MARGIN, else "none"."""
    return "mtp" if mtp_tps > plain_tps * MARGIN else "none"


def cache_name(model_path: str) -> str:
    """Remembered-value name: the checkpoint's fingerprint, the engine version and the draft path's revision (the device is the
    cache's own key)."""
    from .apc.fingerprint import checkpoint_fingerprint
    from .version import yunshu_version

    return f"spec_choice|{checkpoint_fingerprint(model_path)}|{yunshu_version()}+d{DRAFT_PATH_REVISION}"


def _file():
    from . import paths

    return paths.home() / "cache" / "device_certs.json"


def cached_choice(model_path: str) -> str | None:
    """ "mtp" / "none" remembered for this device + checkpoint + engine version, else None (never measures)."""
    from .kernels import gpu_probe

    try:
        return cast("str | None", gpu_probe.recall(cache_name(model_path))["choice"])
    except (KeyError, TypeError, OSError, ValueError):
        return None


def remembered(model_path: str) -> tuple[str | None, bool]:
    """The verdict to serve with, and whether this engine version measured it: this version's, else the last one an
    earlier version stored for the checkpoint on this device, else none."""
    now = cached_choice(model_path)
    if now is not None:
        return now, True
    from .kernels import gpu_probe

    try:
        older = gpu_probe.recall_like(cache_name(model_path).rsplit("|", 1)[0] + "|")
        return cast("str", older[-1]["choice"]), False
    except (IndexError, KeyError, TypeError, OSError, ValueError):
        return None, False


def store_choice(model_path: str, mtp_tps: float, plain_tps: float) -> str:
    from .kernels import gpu_probe

    choice = decide(mtp_tps, plain_tps)
    gpu_probe.remember(
        cache_name(model_path),
        {
            "choice": choice,
            "mtp_tps": round(mtp_tps, 1),
            "plain_tps": round(plain_tps, 1),
        },
    )
    return choice


async def stream_rate(
    tokens: AsyncIterator[Any], *, clock: Callable[[], float] = time.perf_counter
) -> float | None:
    """Decode tok/s of a token stream, first token excluded; None when it ended short of half ``TOKENS``."""
    stamps = []
    async for _ in tokens:
        stamps.append(clock())
    if len(stamps) < TOKENS // 2 or stamps[-1] <= stamps[0]:
        return None
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


async def quiet_for(
    busy: Callable[[], bool],
    idle_s: float = IDLE_S,
    tick_s: float = TICK_S,
    now: Callable[[], bool] = lambda: False,
) -> None:
    """Return once nothing has run for ``idle_s``: what measuring beside a server waits for. ``now`` true: at once."""
    since: float | None = None
    while True:
        if now():
            return
        if busy():
            since = None
        elif since is None:
            since = time.monotonic()
        if since is not None and time.monotonic() - since >= idle_s:
            return
        await asyncio.sleep(tick_s)


class IdleCalibration:
    """The four passes (compile, time; with drafts, then without), each only while nothing else runs.

    ``run_pass(draft, cancel)`` decodes one pass and returns its tok/s, ending early when ``cancel`` is set;
    ``busy()`` says other work is running. A pass is taken again when anything ran beside it."""

    def __init__(
        self,
        run_pass: Callable[[bool, threading.Event], Awaitable[float | None]],
        busy: Callable[[], bool],
        *,
        idle_s: float = IDLE_S,
        tick_s: float = TICK_S,
    ):
        self.run_pass, self.busy = run_pass, busy
        self.idle_s, self.tick_s = idle_s, tick_s
        self.given_way = 0

    async def _quiet(self) -> None:
        await quiet_for(self.busy, self.idle_s, self.tick_s)

    async def _alone(self, draft: bool) -> float | None:
        while True:
            await self._quiet()
            cancel = threading.Event()

            async def watch(cancel: threading.Event = cancel) -> None:
                while not self.busy():
                    await asyncio.sleep(self.tick_s)
                cancel.set()

            watcher = asyncio.ensure_future(watch())
            try:
                rate = await self.run_pass(draft, cancel)
            finally:
                watcher.cancel()
            if not cancel.is_set() and not self.busy():
                return rate
            self.given_way += 1

    async def rates(self) -> tuple[float, float] | None:
        """(with the head, plain) in tok/s, or None when a pass of its own failed."""
        await self._alone(True)  # compiles the shapes the timed pass uses
        with_head = await self._alone(True)
        if with_head is None:
            return None
        await self._alone(False)
        plain = await self._alone(False)
        return None if plain is None else (with_head, plain)


__all__ = [
    "IDLE_S",
    "IdleCalibration",
    "MARGIN",
    "TOKENS",
    "PROMPT",
    "quiet_for",
    "cached_choice",
    "decide",
    "json",
    "remembered",
    "store_choice",
    "stream_rate",
]
