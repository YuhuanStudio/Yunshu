"""One-row QSA block selection at long context: Yunshu's fp32 score gemm + select kernel vs oMLX's plain MLX ops
(matmul, relu-sum, argpartition, sort). 10 layers' selections in one graph, evaluated together (as a decode step does).

Run only through gpuq:  python scripts/research/qsa_select_bench.py --src <worktree> [--out f.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

HEADS, DIM, RATIO, TOPK = 4, 128, 4, 512


def omlx_select(query, keys_f32, complete, top_k, divisor):
    """oMLX batched_causal_block_selection's block choice: query [B, H, 1, D], keys [B, 1, N, D] fp32, complete [B, 1]."""
    import mlx.core as mx

    scores = query.astype(mx.float32) @ keys_f32.transpose(0, 1, 3, 2)  # [B, H, 1, N]
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / divisor  # [B, 1, N]
    n = scores.shape[-1]
    scores = mx.where(mx.arange(n)[None, None] < complete[..., None], scores, -mx.inf)
    return mx.sort(
        mx.argpartition(scores, kth=-top_k, axis=-1)[..., -top_k:].astype(mx.int32),
        axis=-1,
    )


def summarize(samples: list[float], layers: int) -> float:
    return round(statistics.median(samples) / layers * 1e6, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.src) / "python"))
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fs

    out: dict = {}
    for ctx in (32768, 131072):
        blocks = ctx // RATIO
        keys = [
            mx.random.normal((1, 1, blocks, DIM)).astype(mx.float32)
            for _ in range(args.layers)
        ]
        queries = [
            mx.random.normal((1, HEADS, 1, DIM)).astype(mx.bfloat16)
            for _ in range(args.layers)
        ]
        complete = mx.array([[blocks]], dtype=mx.int32)
        mx.eval(keys, queries, complete)
        div = math.sqrt(DIM)

        def ours(i):
            return fs.select_blocks(
                queries[i].astype(mx.float32) @ keys[i].transpose(0, 1, 3, 2),
                complete,
                TOPK,
                div,
            )

        def theirs(i):
            return omlx_select(queries[i], keys[i], complete, TOPK, div)

        a, b = mx.sort(ours(0), axis=-1), theirs(0)
        mx.eval(a, b)
        if not mx.array_equal(a.reshape(-1), b.reshape(-1)).item():
            print(
                f"FAIL ctx={ctx}: the two selections pick different blocks",
                file=sys.stderr,
            )
            return 1
        for name, fn in (("ours", ours), ("omlx_ops", theirs)):
            times = []
            for _ in range(args.reps):
                t0 = time.perf_counter()
                mx.eval([fn(i) for i in range(args.layers)])
                times.append(time.perf_counter() - t0)
            out[f"{name}_{ctx}_us_per_layer"] = summarize(times, args.layers)
            print(name, ctx, out[f"{name}_{ctx}_us_per_layer"], flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
