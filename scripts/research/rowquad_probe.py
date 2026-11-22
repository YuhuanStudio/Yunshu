"""Quad-K qmv identity probe: the row-exact quad tile equals MLX's one-row call on K in {64, 128} (glm5-like shapes).

Exits nonzero on the first mismatch or if the quad tile did not engage. usage: rowquad_probe.py  (GPU: through gpuq)
"""

from __future__ import annotations

import sys

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.arch.qwen35.kernels.omlx import row_exact_qmv as rq

SHAPES = [(128, 8, 64, n) for n in (64, 192, 2048, 6144, 12288)] + [
    (128, 4, 64, 4096),
    (128, 4, 32, 256),
    (64, 8, 64, 1024),
    (64, 4, 64, 512),
]


def main() -> int:
    bad = 0
    for k, bits, gs, n in SHAPES:
        lin = nn.Linear(k, n, bias=False)
        lin.weight = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        q = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits)
        q.set_dtype(mx.bfloat16)
        for rows in (2, 3, 4, 7, 8, 16):
            x = (mx.random.normal((1, rows, k)) * 0.7).astype(mx.bfloat16)
            before = rq.QUAD_STATS["calls"]
            out = rq.quantized_linear(q, x)
            ref = mx.concatenate([q(x[:, r : r + 1]) for r in range(rows)], axis=1)
            mx.eval(out, ref)
            engaged = rq.QUAD_STATS["calls"] == before + 1
            same = bool(mx.array_equal(out, ref).item())
            print(
                f"K={k} bits={bits} gs={gs} N={n} rows={rows} engaged={engaged} identical={same}",
                flush=True,
            )
            bad += (not engaged) + (not same)
    print("FAIL" if bad else "OK", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
