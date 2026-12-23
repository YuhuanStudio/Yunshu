"""What keeping an idle model wired costs in power (run on a Mac that does nothing else).

    heartbeat_power.py --gib 6 [--part-s 300] [--rounds 2] [--out F.json]

Fills ``gib`` GiB of MLX arrays, then alternates parts with the one-second heartbeat of ``idle_memory`` and parts without
it. Prints mean watts of GPU, CPU and memory for each 30 s and each part, and the difference of the two kinds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=6)
    ap.add_argument("--part-s", type=float, default=300)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine import idle_memory
    from yunshu_engine.telemetry.apple import EnergySampler

    arrays = [
        mx.random.uniform(shape=(1 << 26,), key=mx.random.key(i))
        for i in range(int(a.gib * 4))
    ]
    mx.eval(arrays)
    mx.synchronize()
    mx.clear_cache()
    sampler = EnergySampler()
    parts: list[dict] = []
    for i in range(2 * a.rounds):
        beat = i % 2 == 0
        if beat:
            idle_memory.hold_wired_for_generation("power measurement")
            mx.eval([x[:: 1 << 12].sum() for x in arrays])
        else:
            idle_memory._release_wired()
            time.sleep(10)
        sampler.read()
        rows, end = [], time.monotonic() + a.part_s
        while time.monotonic() < end:
            stop = min(end, time.monotonic() + 30)
            while time.monotonic() < stop:
                time.sleep(1)
                if beat:
                    idle_memory._beat()
            r = sampler.read()
            d = r.as_dict()
            rows.append({k: d[k] for k in ("gpu_w", "cpu_w", "dram_w", "gpu_active")})
            print(json.dumps({"beat": beat, **rows[-1]}), flush=True)
        parts.append({"beat": beat, "rows": rows})
    out: dict = {"gib": a.gib, "parts": parts}
    for key in ("gpu_w", "cpu_w", "dram_w", "gpu_active"):
        kind = {}
        for beat in (True, False):
            values = [
                r[key]
                for p in parts
                if p["beat"] is beat
                for r in p["rows"]
                if r[key] is not None
            ]
            kind[beat] = round(statistics.median(values), 4) if values else None
        out[key] = {"with": kind[True], "without": kind[False]}
    print(json.dumps({k: v for k, v in out.items() if k != "parts"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
