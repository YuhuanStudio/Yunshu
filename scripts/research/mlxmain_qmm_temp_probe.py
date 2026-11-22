"""GPUQ-only: peak temporary memory and time of stock mx.quantized_matmul for prefill-shaped calls (Flash-Next widths).

    mlxmain_qmm_temp_probe.py [--m 2048]

One JSON line per (K, N, bits, group). Exit 1 when a value is not finite."""

from __future__ import annotations

import argparse
import json
import sys
import time

SHAPES = [
    (2560, 248320, 8, 64),
    (2560, 248320, 4, 64),
    (2560, 248320, 2, 64),
    (2560, 6144, 8, 64),
    (2560, 2560, 5, 128),
    (6144, 2560, 5, 128),
    (2560, 640, 2, 64),
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m", type=int, default=2048)
    a = p.parse_args(argv)
    import mlx.core as mx

    bad = False
    for k, n, bits, group in SHAPES:
        w = mx.random.normal((n, k)).astype(mx.bfloat16)
        wq, s, b = mx.quantize(w, group_size=group, bits=bits)
        x = mx.random.normal((a.m, k)).astype(mx.bfloat16)
        mx.eval(wq, s, b, x)
        del w
        mx.clear_cache()
        out = mx.quantized_matmul(
            x, wq, s, b, transpose=True, group_size=group, bits=bits
        )
        mx.eval(out)
        del out
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for _ in range(3):
            out = mx.quantized_matmul(
                x, wq, s, b, transpose=True, group_size=group, bits=bits
            )
            mx.eval(out)
        ms = (time.perf_counter() - t0) / 3 * 1000
        peak = mx.get_peak_memory() - before
        out_gib = a.m * n * 2 / 2**30
        bad = bad or not (ms == ms and peak >= 0)
        print(
            json.dumps(
                {
                    "mlx": mx.__version__,
                    "K": k,
                    "N": n,
                    "bits": bits,
                    "group": group,
                    "ms": round(ms, 2),
                    "peak_gib": round(peak / 2**30, 2),
                    "out_gib": round(out_gib, 2),
                }
            ),
            flush=True,
        )
        del out, wq, s, b, x
        mx.clear_cache()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
