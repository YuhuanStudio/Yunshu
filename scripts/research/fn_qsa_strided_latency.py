"""Strided sparse QSA kernel vs upstream's (which copies K / V first), on cache-style slice views and on contiguous inputs.

Separates the saved copy from any per-load cost of the stride arithmetic. Run through gpuq.
"""

from __future__ import annotations

import json
import statistics
import time

import mlx.core as mx
import numpy as np

from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided as qds
from yunshu_engine.arch.qwen4.family import qwen4_first_module

H, KV, D, TOPK, BLOCK = 24, 2, 256, 512, 4


def timeit(fn, reps=40):
    for _ in range(4):
        mx.eval(fn())
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        times.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(times), 3)


def main() -> None:
    up = qwen4_first_module("qsa_kernel")
    rng = np.random.default_rng(0)
    for keys in (2200, 8200, 33000, 131072):
        for rows in (1, 2):
            cap = keys + 128
            q = mx.array(rng.normal(size=(1, H, rows, D)).astype(np.float32)).astype(
                mx.bfloat16
            )
            k = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
                mx.bfloat16
            )
            v = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
                mx.bfloat16
            )
            kv, vv = k[:, :, :keys, :], v[:, :, :keys, :]
            kc, vc = mx.contiguous(kv), mx.contiguous(vv)
            ends = np.arange(keys - rows + 1, keys + 1, dtype=np.int32)
            blocks = np.full((1, rows, TOPK), -1, dtype=np.int32)
            for i, end in enumerate(ends):
                pick = rng.permutation(int(end) // BLOCK)[:TOPK]
                blocks[0, i, : len(pick)] = np.sort(pick)
            bi, qe = mx.array(blocks), mx.array(ends[None])
            mx.eval(q, k, v, kc, vc, bi, qe)
            kw = {"scale": D**-0.5, "block_size": BLOCK}
            out = {
                "keys": keys,
                "rows": rows,
                "upstream_views_ms": timeit(
                    lambda: up.qsa_sparse_attention(
                        q, kv, vv, bi, qe, allow_sparse_decode=True, **kw
                    )
                ),
                "strided_views_ms": timeit(lambda: qds.attend(q, kv, vv, bi, qe, **kw)),
                "upstream_contig_ms": timeit(
                    lambda: up.qsa_sparse_attention(
                        q, kc, vc, bi, qe, allow_sparse_decode=True, **kw
                    )
                ),
                "strided_contig_ms": timeit(
                    lambda: qds.attend(q, kc, vc, bi, qe, **kw)
                ),
            }
            print(json.dumps(out), flush=True)
    print("complete")


if __name__ == "__main__":
    main()
