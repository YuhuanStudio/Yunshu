"""Achievable memory bandwidth on this machine for the Inkling decode regime: 24 distinct bf16 weight matrices (q_proj shape) read by a one-row matvec, a plain
row-sum (read-only reduction) and a copy-out, each chained in one eval.

    inkling2_bw_ceiling.py                (gpuq only)"""

from __future__ import annotations

import sys
import time


def main() -> int:
    import mlx.core as mx

    n, rows, cols = 24, 3072, 2304
    ws = [(mx.random.normal((rows, cols)) * 0.02).astype(mx.bfloat16) for _ in range(n)]
    x = mx.random.normal((1, 1, cols)).astype(mx.bfloat16)
    mx.eval(ws, x)
    nbytes = n * rows * cols * 2

    def timed(fn):
        mx.eval(fn())
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append(time.perf_counter() - t0)
        return sorted(ts)[len(ts) // 2]

    for name, fn in (
        ("matvec x@W.T", lambda: [x @ w.T for w in ws]),
        ("row sum", lambda: [w.sum(axis=1) for w in ws]),
        ("W*2 copy-out (read+write)", lambda: [w * 2 for w in ws]),
    ):
        t = timed(fn)
        print(
            f"BW {name}: {t * 1e3:.2f} ms for {nbytes / 1e6:.0f} MB read, {nbytes / t / 1e9:.0f} GB/s",
            flush=True,
        )
    big = [mx.random.normal((16384, 16384)).astype(mx.bfloat16)]
    mx.eval(big)
    t = timed(lambda: [big[0].sum(axis=1)])
    print(f"BW one 512 MB row sum: {big[0].nbytes / t / 1e9:.0f} GB/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
