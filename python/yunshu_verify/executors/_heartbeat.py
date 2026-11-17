"""The one long-request heartbeat: any cell that runs past ``HEARTBEAT_S`` prints a progress line every period.

gpuq stops a job whose log is silent for STALL_MIN minutes, and the server answers nothing until a long prefill (a
streamed 128K prompt takes ~18 min) is done, so the waiting side speaks. ``runner.run_cell`` wraps every cell in it,
so speed_long, longqa, the long-context quality cells and the memory ladder share this one mechanism.
"""

from __future__ import annotations

import contextlib
import re
import threading
import time

from . import Ctx

HEARTBEAT_S = 60.0
PREFILL_LINES = re.compile(r"prefill step|layer-major prefill|prefill: ")


def read_log(ctx: Ctx, offset: int = 0) -> tuple[str, int]:
    """The server log from ``offset`` on and the new offset; ("", 0) when the session has no server log."""
    path = ctx.vars.get("server_log") if ctx.vars else None
    if not path:
        return "", 0
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return "", offset
    return data.decode("utf-8", "replace"), offset + len(data)


@contextlib.contextmanager
def heartbeat(ctx: Ctx, label: str, every_s: float = HEARTBEAT_S, out=None):
    """Print a line every ``every_s`` seconds while the block runs: elapsed time, how far the server log grew since the
    block started and how many prefill lines it holds."""
    out = out or (lambda line: print(line, flush=True))
    done = threading.Event()
    start = time.monotonic()
    _, offset0 = read_log(ctx)

    def beat() -> None:
        while not done.wait(every_s):
            log, _ = read_log(ctx, offset0)
            out(
                f"[verify] {label}: running {time.monotonic() - start:.0f} s, server log +{len(log)} bytes, "
                f"{len(PREFILL_LINES.findall(log))} prefill lines"
            )

    t = threading.Thread(target=beat, daemon=True, name="verify-heartbeat")
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(timeout=2)
