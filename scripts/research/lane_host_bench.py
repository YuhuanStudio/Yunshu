"""Host (graph-build) microseconds of one lane projection call at one row: LaneLinear.__call__, lane_matmul, and the bare metal kernel.

    python scripts/research/lane_host_bench.py [--calls 400] [--reps 7]       (gpuq only; one JSON line)

Nothing is evaluated inside the timed loop (the lazy graph is built, then dropped after a final eval outside it): the number is the
Python + MLX dispatch-building cost the pipelined decode step pays per projection. 191 projections a step on Qwen3.5-35B-A3B, so
host microseconds a call x 191 is the step's projection share of the host time (the GPU waits when host > GPU busy).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def per_call_us(fn, calls: int, reps: int) -> float:
    """Median over ``reps`` of (time of ``calls`` back-to-back calls / calls), in microseconds."""
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        keep = [fn() for _ in range(calls)]
        out.append((time.perf_counter() - t0) / calls * 1e6)
        del keep
    return round(statistics.median(out), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--k", type=int, default=2048)
    ap.add_argument("--n", type=int, default=4096)
    a = ap.parse_args()
    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_engine.blocks.linear import LaneLinear
    from yunshu_engine.kernels.tensorfold import lane_qmm

    lane_qmm.ready()
    q = nn.QuantizedLinear(a.k, a.n, bias=False, group_size=64, bits=4)
    mx.eval(q.parameters())
    lin = LaneLinear.from_quantized(q)
    mx.eval(lin.parameters())
    x = (mx.random.normal((1, 1, a.k)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    x2 = x.reshape(1, a.k)
    w, sbt = lin["weight"], lin["sbt"]
    ref = lin(x)
    mx.eval(ref)
    row = {
        "k": a.k,
        "n": a.n,
        "tiled": bool(lin.tiled),
        "LaneLinear_us": per_call_us(lambda: lin(x), a.calls, a.reps),
        "lane_matmul_us": per_call_us(
            lambda: lane_qmm.lane_matmul(
                x2,
                w,
                sbt,
                tiled=lin.tiled,
                nt=lin.nt,
                group=64,
                row_limit=512,
                sk=lin.sk,
            ),
            a.calls,
            a.reps,
        ),
    }
    kern = lane_qmm._kernel("main_tiled_ss" if lin.tiled else "main_ss")
    sk = lin.sk or lane_qmm.split_k(a.n, a.k)
    mdims = lane_qmm._mdims(1, 16)
    nt = lane_qmm.NT
    template = [
        ("TMR", 1),
        ("N", a.n),
        ("K", a.k),
        ("NT", nt),
        ("SK", sk),
        ("GS", 64),
        ("EDGE", 0),
    ]
    row["bare_kernel_us"] = per_call_us(
        lambda: kern(
            inputs=[x2, w, sbt, mdims],
            template=template,
            grid=(-(-a.n // nt) * 32 * sk, 1, 1),
            threadgroup=(32 * sk, 1, 1),
            output_shapes=[(1, a.n)],
            output_dtypes=[mx.bfloat16],
        )[0],
        a.calls,
        a.reps,
    )
    same = bool(
        mx.array_equal(
            lane_qmm.lane_matmul(
                x2,
                w,
                sbt,
                tiled=lin.tiled,
                nt=lin.nt,
                group=64,
                row_limit=512,
                sk=lin.sk,
            ),
            ref.reshape(1, a.n),
        ).item()
    )
    fast = lin(x)
    mx.eval(fast)
    same = (
        same
        and bool(mx.array_equal(fast, ref).item())
        and lin._one is not None
        and lin._one.plan is not None
    )
    row["same"] = same
    print(json.dumps(row), flush=True)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
