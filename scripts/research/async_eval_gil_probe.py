"""Does mx.async_eval release the GIL while it encodes? A thread calls async_eval on a deep lazy graph while the main thread builds
a second graph; reports the main thread's graph-build time alone vs overlapped, and the encode time alone vs overlapped.

    python scripts/research/async_eval_gil_probe.py [--ops 3000]       (gpuq only; one JSON line)
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time


def spin(n_ops: int, x):
    for _i in range(n_ops):
        x = x * 1.0001 + 0.5
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    import mlx.core as mx

    base = mx.ones((64, 64))
    mx.eval(base)

    def build_ms() -> float:
        t0 = time.perf_counter()
        y = spin(a.ops, base)
        dt = (time.perf_counter() - t0) * 1e3
        mx.eval(y)
        return dt

    def encode_ms() -> float:
        y = spin(a.ops, base)
        t0 = time.perf_counter()
        mx.async_eval(y)
        dt = (time.perf_counter() - t0) * 1e3
        mx.eval(y)
        return dt

    alone_build = statistics.median(build_ms() for _ in range(a.reps))
    alone_encode = statistics.median(encode_ms() for _ in range(a.reps))
    both: list[tuple[float, float, float]] = []
    for _ in range(a.reps):
        y = spin(a.ops, base)
        box: dict[str, float] = {}

        def enc(y=y, box=box):
            t0 = time.perf_counter()
            mx.async_eval(y)
            box["enc"] = (time.perf_counter() - t0) * 1e3

        th = threading.Thread(target=enc)
        t0 = time.perf_counter()
        th.start()
        z = spin(a.ops, base)
        build = (time.perf_counter() - t0) * 1e3
        th.join()
        total = (time.perf_counter() - t0) * 1e3
        mx.eval(y, z)
        both.append((build, box["enc"], total))
    row = {
        "ops": a.ops,
        "build_alone_ms": round(alone_build, 2),
        "encode_alone_ms": round(alone_encode, 2),
        "overlapped_build_ms": round(statistics.median(b[0] for b in both), 2),
        "overlapped_encode_ms": round(statistics.median(b[1] for b in both), 2),
        "overlapped_total_ms": round(statistics.median(b[2] for b in both), 2),
    }
    row["serial_sum_ms"] = round(alone_build + alone_encode, 2)
    print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
