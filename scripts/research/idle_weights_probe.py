"""Where the pages of an idle model are, and what it costs to keep them wired (run under gpuq; no model needed).

    idle_weights_probe.py --gib 8 --out F.json

Fills ``gib`` GiB of MLX arrays like loaded weights and reads the kernel's page counts through the life of a served
model: allocated, wired for a request, 5 s after it with and without the heartbeat, released, idle 10 s, wired again.
For each step: wired / active / inactive / anonymous / file-backed / free bytes as a difference to the start, and how
long the wired-limit call, a heartbeat and a read of all arrays took.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

GIB = 1 << 30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine import idle_memory, memory_admission

    def pages() -> dict:
        read = memory_admission._vm_pages()
        assert read is not None
        s, page = read
        g = {
            "wired": s.wire_count,
            "active": s.active_count,
            "inactive": s.inactive_count,
            "anonymous": s.internal_page_count,
            "file": s.external_page_count,
            "free": s.free_count,
            "compressor": s.compressor_page_count,
        }
        return {k: v * page / GIB for k, v in g.items()}

    start = pages()
    rows = []

    def step(name: str, seconds: float | None = None) -> None:
        now = pages()
        row = {"step": name, **{k: round(now[k] - start[k], 2) for k in now}}
        row["available"] = round((memory_admission.available_bytes() or 0) / GIB, 2)
        row["unclaimed"] = round((memory_admission.unclaimed_bytes() or 0) / GIB, 2)
        if seconds is not None:
            row["ms"] = round(seconds * 1000, 2)
        rows.append(row)
        print(json.dumps(row), flush=True)

    def timed(fn) -> float:
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0

    n = int(a.gib * 4)
    arrays = []

    def fill() -> None:
        for i in range(n):  # 256 MiB each, as the weights of a layer
            arrays.append(mx.random.uniform(shape=(1 << 26,), key=mx.random.key(i)))
            mx.eval(arrays[-1])
        mx.synchronize()
        mx.clear_cache()

    def touch() -> None:
        mx.eval([x[:: 1 << 12].sum() for x in arrays])

    step("start")
    step("allocated", timed(fill))
    step("read", timed(touch))
    hold = idle_memory.hold_wired_for_generation
    for round_ in (1, 2):
        step(f"{round_}: wired limit raised", timed(hold))
        step(f"{round_}: read", timed(touch))
        time.sleep(5)
        step(f"{round_}: 5 s without a heartbeat")
        step(f"{round_}: read", timed(touch))
        beats = []
        for _ in range(10):
            time.sleep(1)
            beats.append(timed(idle_memory._beat))
        step(f"{round_}: 10 s of heartbeats", sum(beats) / len(beats))
        step(f"{round_}: read", timed(touch))
        step(f"{round_}: limit released", timed(idle_memory._release_wired))
        time.sleep(10)
        step(f"{round_}: 10 s idle, unwired")
        time.sleep(35)
        step(f"{round_}: 45 s idle, unwired")
        if round_ == 1:
            step("read unwired", timed(touch))
            time.sleep(10)
            step("10 s after it")
    Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
