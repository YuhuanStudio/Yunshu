"""Encode cost per dispatch: mx.async_eval time of a chain of N dependent one-row projections, lane kernel vs stock quantized_matmul.

    python scripts/research/encode_cost_bench.py [--n 400] [--k 4096]            (gpuq only; one JSON line)

Per arm: graph-build us per call (the Python + primitive construction), encode us per call (async_eval returning: the command-buffer
encoding the GPU thread waits on), and GPU-complete us per call. The projection step's host cost is build + encode.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def split_times(make_chain, n: int, reps: int):
    """(build_us, encode_us, total_us) per call, medians over reps; ``make_chain(n)`` returns the lazy output."""
    import mlx.core as mx

    b, e, t = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = make_chain(n)
        t1 = time.perf_counter()
        mx.async_eval(y)
        t2 = time.perf_counter()
        mx.eval(y)
        t3 = time.perf_counter()
        b.append((t1 - t0) / n * 1e6)
        e.append((t2 - t1) / n * 1e6)
        t.append((t3 - t0) / n * 1e6)
    return [round(statistics.median(v), 2) for v in (b, e, t)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_engine.blocks.linear import LaneLinear
    from yunshu_engine.kernels.tensorfold import lane_qmm

    lane_qmm.ready()
    q = nn.QuantizedLinear(a.k, a.k, bias=False, group_size=64, bits=4)
    mx.eval(q.parameters())
    lin = LaneLinear.from_quantized(q)
    mx.eval(lin.parameters())
    x0 = (mx.random.normal((1, a.k)) * 0.05).astype(mx.bfloat16)
    mx.eval(x0)
    w, s, bi = q.weight, q.scales, q.biases

    def stock(n):
        x = x0
        for _ in range(n):
            x = mx.quantized_matmul(x, w, s, bi, transpose=True, group_size=64, bits=4)
        return x

    def lane(n):
        x = x0
        for _ in range(n):
            x = lin(x)
        return x

    kern = lane_qmm._kernel("main_tiled_ss" if lin.tiled else "main_ss")
    sk = lin.sk or lane_qmm.split_k(a.k, a.k)
    mdims = lane_qmm._mdims(1, 16)
    nt = lane_qmm.NT
    wt, sbt = lin["weight"], lin["sbt"]
    template = [
        ("TMR", 1),
        ("N", a.k),
        ("K", a.k),
        ("NT", nt),
        ("SK", sk),
        ("GS", 64),
        ("EDGE", 0),
    ]

    def bare(n):
        x = x0
        for _ in range(n):
            x = kern(
                inputs=[x, wt, sbt, mdims],
                template=template,
                grid=(-(-a.k // nt) * 32 * sk, 1, 1),
                threadgroup=(32 * sk, 1, 1),
                output_shapes=[(1, a.k)],
                output_dtypes=[mx.bfloat16],
            )[0]
        return x

    row = {"n": a.n, "k": a.k}
    for name, fn in (
        ("stock_qmv", stock),
        ("lane_linear", lane),
        ("lane_bare_kernel", bare),
    ):
        build, enc, total = split_times(fn, a.n, a.reps)
        row[name] = {"build_us": build, "encode_us": enc, "total_us": total}
    print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
