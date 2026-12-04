"""Measured choice between the checkpoint's MTP head and plain decode, once per device + checkpoint, inside the engine.

Spec on == spec off is token-identical, so picking the faster of the two is lossless. At the first warm-up of a checkpoint on this
device the engine decodes ``TOKENS`` tokens of a short greedy request with the head and the same request with the head suspended
(the shared decode step, as it serves plain rows: no second model load, no child process), compares decode tok/s (first token
excluded), keeps the faster (the head must beat plain by ``MARGIN``) and remembers the verdict in ``device_certs.json`` under the
device fingerprint, the checkpoint fingerprint and the engine version (``kernels.gpu_probe``). A failed pass stores nothing and
the per-shape table (``arch`` ``MEASURED_MTP_LOSS``) decides. ``spec_select`` reads the remembered verdict at the next load, so a
checkpoint measured plain never loads its head.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

logger = logging.getLogger(__name__)

MARGIN = 1.03  # the head must decode at least this much faster than plain to be chosen
TOKENS = 192
PROMPT = "Write a long, detailed story about a lighthouse keeper, with many events."


def decide(mtp_tps: float, plain_tps: float) -> str:
    """ "mtp" when the head decodes faster than plain by MARGIN, else "none"."""
    return "mtp" if mtp_tps > plain_tps * MARGIN else "none"


def cache_name(model_path: str) -> str:
    """Remembered-value name: the checkpoint's fingerprint and the engine version (the device is the cache's own key)."""
    from .apc.fingerprint import checkpoint_fingerprint
    from .version import yunshu_version

    return f"spec_choice|{checkpoint_fingerprint(model_path)}|{yunshu_version()}"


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


__all__ = [
    "MARGIN",
    "TOKENS",
    "PROMPT",
    "cached_choice",
    "decide",
    "json",
    "store_choice",
    "stream_rate",
]
