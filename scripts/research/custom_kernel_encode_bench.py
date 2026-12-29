#!/usr/bin/env python3
"""Host cost per dispatch: graph build and ``async_eval`` encode of N independent launches of each kind.

Tiny launches (the GPU side is ~2-4 us each, well under the host cost), so the wall time of async_eval is the host's
encode time. Kinds: ``add`` (built-in elementwise), ``qmm`` (built-in quantized matvec), ``custom1`` (a trivial
mx.fast.metal_kernel, one input), ``custom5`` (the same with five inputs and two template-baked ints, like the lane /
vector projection kernels), ``lane_qmv`` (the real vector kernel). Fails nonzero without timings.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def main() -> int:
    import mlx.core as mx

    from yunshu_engine.kernels import lane_qmv
    from yunshu_engine.kernels.tensorfold import lane_qmm

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    n = a.n
    x = mx.ones((1, 2048), dtype=mx.bfloat16)
    ws = [
        mx.random.normal((512, 2048), key=mx.random.key(i)).astype(mx.bfloat16)
        for i in range(8)
    ]
    qs = [mx.quantize(w, group_size=64, bits=4) for w in ws]
    lane = [
        (lane_qmm.tile_weight(q[0], 32, 64, bits=4), lane_qmm.pack_scales(q[1], q[2]))
        for q in qs
    ]
    mx.eval(x, qs, lane)
    k1 = mx.fast.metal_kernel(
        name="enc_bench_1",
        input_names=["a"],
        output_names=["o"],
        source="uint i = thread_position_in_grid.x; o[i] = a[i];",
    )
    k5 = mx.fast.metal_kernel(
        name="enc_bench_5",
        input_names=["a", "b", "c", "d", "e"],
        output_names=["o"],
        source="constexpr int N = 2048; constexpr int K = 4; uint i = thread_position_in_grid.x; o[i] = a[i];",
    )
    kinds = {
        "add": lambda i: x + float(i + 1),
        "qmm": lambda i: mx.quantized_matmul(
            x,
            qs[i % 8][0],
            qs[i % 8][1],
            qs[i % 8][2],
            transpose=True,
            group_size=64,
            bits=4,
        ),
        "custom1": lambda i: k1(
            inputs=[x],
            grid=(2048, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 2048)],
            output_dtypes=[mx.bfloat16],
        )[0],
        "custom5": lambda i: k5(
            inputs=[x, x, x, x, x],
            grid=(2048, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 2048)],
            output_dtypes=[mx.bfloat16],
        )[0],
        "lane_qmv": lambda i: lane_qmv.qmv_one(
            x, lane[i % 8][0], lane[i % 8][1], 512, 2048, 8
        ),
    }
    rows = []
    for name, fn in kinds.items():
        build, enc = [], []
        for rep in range(7):
            mx.synchronize()
            t0 = time.perf_counter()
            outs = [fn(i) for i in range(n)]
            t1 = time.perf_counter()
            mx.async_eval(outs)
            t2 = time.perf_counter()
            mx.eval(outs)
            if rep >= 2:
                build.append((t1 - t0) * 1e6 / n)
                enc.append((t2 - t1) * 1e6 / n)
        rows.append(
            {
                "kind": name,
                "build_us": round(statistics.median(build), 2),
                "encode_us": round(statistics.median(enc), 2),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    a.out.write_text(json.dumps(rows, indent=1))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
