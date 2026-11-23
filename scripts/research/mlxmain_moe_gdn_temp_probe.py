"""GPUQ-only: peak temporary memory and time of Flash-Next prefill ops on one 2048-token span: stock gather_qmm
(sorted rhs, 512 experts, top 10) and mx.fast.gated_delta_update (chunked). One JSON line per op; exit 1 when not finite."""

from __future__ import annotations

import json
import sys
import time

EXPERTS, TOPK, HIDDEN, INTER, TOKENS = 512, 10, 2560, 640, 2048


def measure(name: str, fn, extra: dict | None = None) -> bool:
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
                "op": name,
                "mlx": mx.__version__,
                "ms": round(ms, 2),
                "peak_gib": round(peak / 2**30, 2),
                **(extra or {}),
            }
        ),
        flush=True,
    )
    return ms == ms and peak >= 0


def main() -> int:
    import mlx.core as mx

    mx.random.seed(0)
    ok = True
    for bits in (2, 3, 4):
        for k, n, tag in ((HIDDEN, INTER, "gate_up"), (INTER, HIDDEN, "down")):
            w = mx.random.normal((EXPERTS, n, k)).astype(mx.bfloat16)
            wq, s, b = mx.quantize(w, group_size=64, bits=bits)
            mx.eval(wq, s, b)
            del w
            x = mx.random.normal((TOKENS * TOPK, 1, k)).astype(mx.bfloat16)
            idx = mx.sort(
                mx.random.randint(0, EXPERTS, (TOKENS * TOPK,)).astype(mx.uint32)
            )
            mx.eval(x, idx)
            ok &= measure(
                f"gather_qmm_{tag}_{bits}bit",
                lambda x=x, wq=wq, s=s, b=b, idx=idx, bits=bits: mx.gather_qmm(
                    x,
                    wq,
                    s,
                    b,
                    rhs_indices=idx,
                    transpose=True,
                    group_size=64,
                    bits=bits,
                    sorted_indices=True,
                ),
            )
            del wq, s, b, x, idx
            mx.clear_cache()
    hk, hv, d = 16, 48, 128
    q = mx.random.normal((1, TOKENS, hk, d)).astype(mx.bfloat16)
    k_ = mx.random.normal((1, TOKENS, hk, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, TOKENS, hv, d)).astype(mx.bfloat16)
    g = -mx.abs(mx.random.normal((1, TOKENS, hv))) * 0.1
    beta = mx.sigmoid(mx.random.normal((1, TOKENS, hv))).astype(mx.bfloat16)
    s0 = mx.zeros((1, hv, d, d), dtype=mx.float32)
    mx.eval(q, k_, v, g, beta, s0)
    ok &= measure(
        "gated_delta_update",
        lambda: mx.fast.gated_delta_update(q, k_, v, g, beta, s0, None),
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
