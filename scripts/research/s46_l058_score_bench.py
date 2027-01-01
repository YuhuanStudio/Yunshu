"""SPEC-46 L058 bench: zen_select (the tiled64 cooperative matmul2d score + 2-pass ballot select,
no fp32 workspace) vs select_tiled (the per-row fp32 score path whose workspace grows with the
context — ~10 KB per context token). Synthetic indexer shapes (query [B, heads, T, D] bf16,
pooled_keys [B, 1, blocks, D] bf16), the picks-identical assertion the zen_select docstring
claims, and median ms per call over evaluated calls (fn_select_latency's methodology).

Run through gpuq (--quiet; no model load, small memory). The blocks sweep covers the indexer's
context band (the competitor's claimed msv_qsa_score band was 64K-256K context).
"""

from __future__ import annotations

import json
import statistics
import time

import mlx.core as mx

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fs
from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as zs

HEADS, D = (
    4,
    128,
)  # the indexer geometry the module docstring names (M = 32 rows x 4 heads, D = 128)
TOP_K = 512
DIVISOR = float(D) ** 0.5  # the contract: score / sqrt(head_dim)
REPS = 20


def timeit(fn) -> float:
    for _ in range(3):
        mx.eval(fn())
    samples = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        mx.eval(fn())
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main() -> None:
    mx.random.seed(0)
    out = []
    for blocks in (512, 2048, 8192):
        for T in (64, 2048):
            query = mx.random.normal((1, HEADS, T, D)).astype(mx.bfloat16)
            keys = mx.random.normal((1, 1, blocks, D)).astype(mx.bfloat16)
            complete = mx.full((1, T), blocks)
            a = zs.zen_select(query, keys, complete, TOP_K, DIVISOR)
            b = fs.select_tiled(query, keys, complete, TOP_K, DIVISOR)
            mx.eval(a, b)
            same = bool((a == b).all().item())
            zen_ms = timeit(
                lambda: zs.zen_select(query, keys, complete, TOP_K, DIVISOR)
            )
            tiled_ms = timeit(
                lambda: fs.select_tiled(query, keys, complete, TOP_K, DIVISOR)
            )
            row = {
                "blocks": blocks,
                "rows": T,
                "zen_ms": round(zen_ms, 3),
                "tiled_ms": round(tiled_ms, 3),
                "speedup": round(tiled_ms / zen_ms, 2) if zen_ms else None,
                "picks_identical": same,
            }
            out.append(row)
            print(json.dumps(row), flush=True)
    print(json.dumps({"complete": all(r["picks_identical"] for r in out)}), flush=True)


if __name__ == "__main__":
    main()
