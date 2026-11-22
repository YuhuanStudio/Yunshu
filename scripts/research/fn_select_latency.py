"""Latency of the fused QSA block selection vs upstream's relu / sum / divide / mask / argpartition / sort chain.

Per (rows, blocks): median ms per call over 50 evaluated calls, each evaluated alone (a warm-hit prefill row count
or a decode / verify window). Run through gpuq.
"""

from __future__ import annotations

import json
import math
import statistics
import time

import mlx.core as mx
import numpy as np

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as qfs

TOPK, HI = 512, 4


def chain(raw, complete):
    scores = mx.sum(mx.maximum(raw, 0), axis=1) / math.sqrt(128)
    valid = mx.arange(raw.shape[-1], dtype=mx.int32)[None, None] < complete[..., None]
    scores = mx.where(valid, scores, -mx.inf)
    picked = mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:].astype(mx.int32)
    picked = mx.where(picked < complete[..., None], picked, -1)
    return mx.sort(picked, axis=-1)


def timeit(fn, reps=50):
    for _ in range(5):
        mx.eval(fn())
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times)


def main() -> None:
    rng = np.random.default_rng(1)
    for rows in (1, 2, 8, 16, 64, 256):
        for blocks in (2048, 8192, 32768):
            raw = mx.array(rng.normal(size=(1, HI, rows, blocks)).astype(np.float32))
            complete = mx.full((1, rows), blocks, dtype=mx.int32)
            mx.eval(raw, complete)
            a = timeit(lambda: chain(raw, complete))
            b = timeit(lambda: qfs.select_blocks(raw, complete, TOPK, math.sqrt(128)))
            print(
                json.dumps(
                    {
                        "rows": rows,
                        "blocks": blocks,
                        "chain_ms": round(a, 3),
                        "fused_ms": round(b, 3),
                    }
                ),
                flush=True,
            )
    print("complete")


if __name__ == "__main__":
    main()
