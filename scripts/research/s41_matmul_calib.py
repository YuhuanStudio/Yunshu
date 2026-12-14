"""SPEC-41 calibration: sustained TFLOPS of the three kernels an H3 DiT step is made of, at H3's shapes.

gpuq only (quiet timing job). Prints JSON: bf16 matmul, 8-bit quantized matmul (group 64), and SDPA at long sequences.
The roofline (s41_roofline.py --tflops) uses these instead of a guessed peak.
"""

from __future__ import annotations

import json
import time

import mlx.core as mx

HIDDEN, ATTN, FFN, HEADS, HD = 5376, 7168, 14336, 56, 128


def bench(fn, flops: float, iters: int = 8) -> float:
    for _ in range(2):
        mx.eval(fn())
    mx.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    dt = (time.perf_counter() - t) / iters
    return flops / dt / 1e12


def main() -> None:
    out: dict[str, float] = {}
    for n in (2048, 8192, 16384):
        x = mx.random.normal((n, HIDDEN)).astype(mx.bfloat16)
        w = mx.random.normal((2 * FFN, HIDDEN)).astype(mx.bfloat16)
        out[f"bf16_matmul_fc1_n{n}"] = bench(
            lambda: x @ w.T, 2.0 * n * HIDDEN * 2 * FFN
        )
        wq, sc, bi = mx.quantize(w, group_size=64, bits=8)
        out[f"q8_qmm_fc1_n{n}"] = bench(
            lambda: mx.quantized_matmul(
                x, wq, sc, bi, transpose=True, group_size=64, bits=8
            ),
            2.0 * n * HIDDEN * 2 * FFN,
        )
    for n in (4096, 16384, 32768):
        q = mx.random.normal((1, HEADS, n, HD)).astype(mx.bfloat16)
        k, v = q * 0.5, q * 0.25
        out[f"sdpa_n{n}"] = bench(
            lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=HD**-0.5),
            4.0 * n * n * HEADS * HD,
            iters=3,
        )
    out["peak_gib"] = mx.get_peak_memory() / 2**30
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
