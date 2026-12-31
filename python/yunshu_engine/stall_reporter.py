"""Log where the MLX thread is stuck when it stays on one line for seconds.

Production showed first tokens held 4-7 s by an APC checkpoint store with no log line saying why, and macOS needs
root for an external sampler. This daemon reads the MLX thread's stack twice a second (``sys._current_frames``, no
signal, no lock the engine takes); when the same stack stays unchanged past ``STALL_S`` and the thread is not idle
waiting for work, it logs every thread's stack once for that stall. It changes no output and costs one frame
walk per tick.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from typing import Any

from yunshu_common.background import FailedTicks

logger = logging.getLogger(__name__)

TICK_S = 0.5
STALL_S = 2.0
THREAD_PREFIX = "mlx-global"
DEPTH = 8
# the executor worker between tasks: not a stall
_IDLE = ("_worker", "get", "wait")

_started = False
_lock = threading.Lock()
# bumped by the round driver at every step: a decode loop samples as the same stack (each step waits on the GPU at
# the same line), so only a stack that stays the same WITHIN one step is a stall
_beats = 0


def beat() -> None:
    global _beats
    _beats += 1


# bumped as GPU work completes inside one step (a prefill layer): one long prefill sits on one line for seconds
# while it moves, which is a slow step and not a stall (production 12-22: 255 of 323 reports)
_progress = 0


def progress() -> None:
    global _progress
    _progress += 1


def _key(frame) -> tuple:
    out: list[tuple] = []
    while frame is not None and len(out) < DEPTH:
        out.append((frame.f_code.co_filename, frame.f_lineno))
        frame = frame.f_back
    return tuple(out)


def _idle(frame) -> bool:
    names: list[str] = []
    while frame is not None and len(names) < 4:
        names.append(frame.f_code.co_name)
        frame = frame.f_back
    return any(n == "_worker" for n in names) and names[0] in _IDLE


def _dump(stuck_for: float, name: str) -> str:
    threads = {t.ident: t.name for t in threading.enumerate()}
    parts = [
        f"stall: thread {name} on the same stack for {stuck_for:.1f} s; all threads:"
    ]
    for ident, frame in sys._current_frames().items():
        parts.append(f"--- {threads.get(ident, ident)}")
        parts.append("".join(traceback.format_stack(frame, limit=25)).rstrip())
    return "\n".join(parts)


def watch(
    stop: threading.Event | None = None, *, tick: float = TICK_S, stall: float = STALL_S
) -> None:
    failed = FailedTicks(logger, "a stall sample")
    last: dict[int, tuple] = {}
    since: dict[int, float] = {}
    reported: set[int] = set()
    busy: set[int] = set()  # long steps already noted
    moved: dict[int, tuple[int, float]] = {}  # progress count and when it last changed
    frames: dict[int, Any] | None = None
    frame: Any = None
    while not (stop and stop.is_set()):
        time.sleep(tick)
        now = time.monotonic()
        try:
            frames = sys._current_frames()
            for t in threading.enumerate():
                if not t.name.startswith(THREAD_PREFIX) or t.ident not in frames:
                    continue
                frame = frames[t.ident]
                key = (_beats, _key(frame))
                if key != last.get(t.ident) or _idle(frame):
                    if t.ident in reported and last.get(t.ident) is not None:
                        # The park this reported has ended, so its length is finally known. The line above is the first
                        # tick past STALL_S and nothing more: production 12-27 piled 847 of 864 reports into [2.0, 2.6] s,
                        # which is this sampler's crossing point, so no report ever said how long a park really lasted
                        # (SPEC-142 part 1 could not tell a 2.1 s park from a 21 s one). One line per park, when it ends.
                        logger.warning(
                            "park ended: thread %s left the stack after %.1f s without progress",
                            t.name,
                            now - max(since[t.ident], moved[t.ident][1]),
                        )
                    last[t.ident], since[t.ident] = key, now
                    reported.discard(t.ident)
                    busy.discard(t.ident)
                    moved[t.ident] = (_progress, now)
                    continue
                if moved[t.ident][0] != _progress:
                    moved[t.ident] = (_progress, now)
                stuck = now - max(since[t.ident], moved[t.ident][1])
                if stuck >= stall and t.ident not in reported:
                    reported.add(t.ident)
                    logger.warning(_dump(stuck, t.name))
                elif now - since[t.ident] >= stall and t.ident not in busy | reported:
                    busy.add(t.ident)
                    logger.info(
                        "long step: thread %s on the same line for %.1f s, GPU layers completing",
                        t.name,
                        now - since[t.ident],
                    )
        except Exception:  # noqa: BLE001 - a bad sample does not end the reporter
            failed()
        # the sample holds the MLX thread's live frames (every local, the model included) across the next sleep
        frames = frame = None


def start() -> None:
    """Start the reporter once per process."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=watch, name="stall-reporter", daemon=True).start()
