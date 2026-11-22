"""GPUQ-only: peak memory and time of mx.fast.scaled_dot_product_attention for one prefill span at depth (Flash-Next shape).

    mlxmain_sdpa_probe.py [--heads 24 --kv-heads 2 --dim 256 --span 2048 --depth 32768]

Prints one JSON line per mask mode. Exit 1 when a value is not finite."""

from __future__ import annotations

import argparse
import json
import sys
import time


def modes(span: int, depth: int) -> list[str]:
    return ["causal", "array_bool", "array_add"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads", type=int, default=24)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--span", type=int, default=2048)
    p.add_argument("--depth", type=int, default=32768)
    a = p.parse_args(argv)
    import mlx.core as mx

    mx.random.seed(0)
    q = mx.random.normal((1, a.heads, a.span, a.dim)).astype(mx.bfloat16)
    k = mx.random.normal((1, a.kv_heads, a.depth, a.dim)).astype(mx.bfloat16)
    v = mx.random.normal((1, a.kv_heads, a.depth, a.dim)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    qi = mx.arange(a.depth - a.span, a.depth)[:, None]
    ki = mx.arange(a.depth)[None]
    bm = qi >= ki
    masks = {
        "causal": "causal",
        "array_bool": bm,
        "array_add": mx.where(bm, 0.0, -1e9).astype(mx.bfloat16),
    }
    scale = a.dim**-0.5
    bad = False
    for name in modes(a.span, a.depth):
        m = masks[name]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m)
        mx.eval(out)
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for _ in range(3):
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m)
            mx.eval(out)
        ms = (time.perf_counter() - t0) / 3 * 1000
        peak = mx.get_peak_memory() - before
        bad = bad or not (ms == ms and peak >= 0)
        print(
            json.dumps(
                {
                    "mask": name,
                    "mlx": mx.__version__,
                    "ms": round(ms, 2),
                    "temp_gib": round(peak / 2**30, 2),
                }
            ),
            flush=True,
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
