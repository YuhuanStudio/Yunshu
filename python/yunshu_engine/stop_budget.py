"""How long a server stop may take, and who has to hurry.

A stop begins at the first SIGINT / SIGTERM (``begin``). Every slow step then shares one deadline: running
replies get the drain timeout, then the engine wait and the cache writes, and the service definition gives
launchd that total plus a margin, so launchd does not kill a server that is still within its bound.
No MLX here: the CLI reads the same numbers to write the service definition.
"""

from __future__ import annotations

import math
import plistlib
import time
from pathlib import Path

from . import settings

# Engine.stop() waits this long for requests still running.
ENGINE_WAIT_SECONDS = 10.0
# Shutdown spill of RAM-only checkpoints to the SSD tier, then the writer queue.
CLOSE_FLUSH_SECONDS = 20.0
DISK_DRAIN_SECONDS = 60.0
# What launchd waits beyond the bound: joining the write in progress and leaving the interpreter.
EXIT_MARGIN_SECONDS = 30.0
# Replies still running this long before the drain ends are ended with an error they can read.
REPLY_NOTICE_SECONDS = 2.0

_began: float | None = None


def total_seconds(drain: float | None = None) -> float:
    if drain is None:
        drain = float(settings.get("YUNSHU_DRAIN_TIMEOUT"))
    return drain + ENGINE_WAIT_SECONDS + CLOSE_FLUSH_SECONDS + DISK_DRAIN_SECONDS


def exit_timeout_seconds(drain: float | None = None) -> int:
    """``ExitTimeOut`` of the service definition."""
    return math.ceil(total_seconds(drain) + EXIT_MARGIN_SECONDS)


def stale_exit_timeout(dest: Path) -> str | None:
    """Why the installed service definition would kill a stopping server early, else None."""
    try:
        have = plistlib.loads(dest.read_bytes()).get("ExitTimeOut")
    except (OSError, plistlib.InvalidFileException):
        return None
    want = exit_timeout_seconds()
    if have is not None and have >= want:
        return None
    return (
        f"{dest.name} has ExitTimeOut {have or 'unset (launchd default, 5 s)'}, below the {want} s "
        "a stop may take; run `yunshu service install` again."
    )


def begin() -> None:
    global _began
    if _began is None:
        _began = time.monotonic()


def reset() -> None:
    global _began
    _began = None


def overdue() -> bool:
    """True when a stop is under way and has passed its bound."""
    return _began is not None and time.monotonic() > _began + total_seconds()


def limit(seconds: float) -> float:
    """``seconds``, cut to what is left of the whole stop when one is under way."""
    if _began is None:
        return seconds
    return max(0.0, min(seconds, _began + total_seconds() - time.monotonic()))


def drain_left() -> float:
    """What is left of the drain (all of it when no stop has begun)."""
    drain = float(settings.get("YUNSHU_DRAIN_TIMEOUT"))
    if _began is None:
        return drain
    return max(0.0, _began + drain - time.monotonic())


def replies_must_end() -> bool:
    """True when a running reply has to end now to be told before the server cuts its connection."""
    return _began is not None and drain_left() <= REPLY_NOTICE_SECONDS
