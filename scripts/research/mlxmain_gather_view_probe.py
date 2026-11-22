"""GPUQ-only: temporary memory of mx.gather_qmm when the expert bank is a view (slice of a fused bank) instead of a contiguous array.

One JSON line per variant. Exit 1 when a value is not finite."""

from __future__ import annotations

import json
import sys
import time

EXPERTS, TOPK, HIDDEN, INTER, TOKENS, BITS = 512, 10, 2560, 640, 2048, 2


def measure(name, fn):
    import mlx.core as mx

    out = fn()
    mx.eval(out)
    del out
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(3):
        out = fn()
        mx.eval(out)
    ms = (time.perf_counter() - t0) / 3 * 1000
    peak = mx.get_peak_memory() - before
    print(
        json.dumps(
            {
                "variant": name,
                "mlx": mx.__version__,
                "ms": round(ms, 2),
                "temp_gib": round(peak / 2**30, 3),
            }
        ),
        flush=True,
    )
    return ms == ms and peak >= 0


def main() -> int:
    import mlx.core as mx

    mx.random.seed(0)
    w = mx.random.normal((EXPERTS, 2 * INTER, HIDDEN)).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=BITS)
    mx.eval(wq, s, b)
    del w
    x = mx.random.normal((TOKENS * TOPK, 1, HIDDEN)).astype(mx.bfloat16)
    idx = mx.sort(mx.random.randint(0, EXPERTS, (TOKENS * TOPK,)).astype(mx.uint32))
    mx.eval(x, idx)
    ok = True
    run = lambda W, S, B: mx.gather_qmm(
        x,
        W,
        S,
        B,
        rhs_indices=idx,
        transpose=True,
        group_size=64,
        bits=BITS,
        sorted_indices=True,
    )  # noqa: E731
    gate = (wq[:, :INTER], s[:, :INTER], b[:, :INTER])
    ok &= measure(
        "contiguous_bank",
        lambda: run(
            wq[:, :INTER] + 0 if False else mx.contiguous(wq[:, :INTER]),
            mx.contiguous(s[:, :INTER]),
            mx.contiguous(b[:, :INTER]),
        ),
    )
    ok &= measure("sliced_view_bank", lambda: run(*gate))
    ok &= measure(
        "swapaxes_roundtrip_view",
        lambda: run(
            mx.swapaxes(mx.swapaxes(wq[:, :INTER], 1, 2), 1, 2),
            s[:, :INTER],
            b[:, :INTER],
        ),
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
