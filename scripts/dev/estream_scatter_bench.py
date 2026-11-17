"""Does writing a missed expert into an arena slot copy the whole arena? (ES-K2: the per-layer cost of a miss besides the read.)

  estream_scatter_bench.py [--slots 144] [--experts-mib 2]

Times ``arena[idx] = rows; mx.eval(arena)`` for one and two missing experts on an arena of ``slots`` slots, the way
LayerArena._write does it (the array is referenced by a dict and by a module attribute), against a plain memcpy of the arena.
If a write costs about a memcpy of the whole arena, MLX did not update it in place."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=144)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--cols", type=int, default=256)
    a = ap.parse_args()
    shape = (a.slots, a.rows, a.cols)
    nbytes = int(np.prod(shape)) * 4
    arena = mx.zeros(shape, dtype=mx.uint32)
    mx.eval(arena)
    holders = {"k": arena}  # a second reference, as LayerArena.arrays + module attribute
    mod = type("M", (), {})()
    mod.w = arena
    del arena

    def write(n, rep):
        idx = mx.array(np.arange(n, dtype=np.int32) + rep % 7)
        rows = mx.array(np.random.randint(0, 2**31, (n, a.rows, a.cols), dtype=np.uint32))
        mx.eval(rows, idx)
        t0 = time.perf_counter()
        arr = mod.w
        arr[idx] = rows
        mx.eval(arr)
        return time.perf_counter() - t0

    for n in (1, 2, 8):
        ts = sorted(write(n, r) for r in range(20))[2:-2]
        print(f"scatter of {n} experts into a {nbytes / 2**20:.0f} MiB arena: median {1e3 * ts[len(ts) // 2]:.3f} ms (min {1e3 * ts[0]:.3f})", flush=True)
    src = mx.zeros(shape, dtype=mx.uint32)
    mx.eval(src)
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        cp = src + 0
        mx.eval(cp)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    print(f"copy of the whole arena ({nbytes / 2**20:.0f} MiB): median {1e3 * ts[len(ts) // 2]:.3f} ms", flush=True)
    del holders
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
