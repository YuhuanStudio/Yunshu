"""E8 probe: the idle trim returns a wired limit that generation raised even when no heartbeat ran.

One gpuq job, no model: raises the limit through hold_wired_for_generation(), drains an IdleMemory (heartbeat off,
short trim), and reads the limit back (mx.set_wired_limit returns the previous value). Fails closed: nonzero exit
unless the hold engaged (limit raised) and the limit returned to its starting value after the trim.
"""

from __future__ import annotations

import json
import sys
import time


def verdict(start: int, raised: int, after: int, released_logged: bool) -> dict:
    """CPU-testable pass/fail from the three limits read around the hold."""
    engaged = raised != start
    returned = after == start
    return {
        "start": start,
        "raised": raised,
        "after_trim": after,
        "engaged": engaged,
        "returned": returned,
        "pass": engaged and returned,
    }


def main() -> int:
    import mlx.core as mx

    from yunshu_engine import idle_memory

    start = mx.set_wired_limit(0)  # read, then restore below
    mx.set_wired_limit(start)
    idle_memory.hold_wired_for_generation()
    raised = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    idle = idle_memory.IdleMemory(
        lambda fn: fn(),
        lambda: False,
        collect_after_s=0.2,
        trim_after_s=1.0,
        collect=lambda: None,
        trim=lambda: None,
        heartbeat_s=0.0,
    )
    idle.drained()
    t0 = time.monotonic()
    while idle.trims < 1 and time.monotonic() - t0 < 10:
        time.sleep(0.05)
    time.sleep(0.2)
    after = mx.set_wired_limit(0)
    mx.set_wired_limit(after)
    out = verdict(start, raised, after, idle.trims == 1)
    out["trim_s"] = round(time.monotonic() - t0, 2)
    print("RECOVER_IDLE_WIRED " + json.dumps(out))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
