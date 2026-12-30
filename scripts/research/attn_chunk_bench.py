#!/usr/bin/env python3
"""One-token decode attention (the ragged tile kernel) per call at each key-chunk size, against MLX's fused sdpa.

Qwen3.5-35B-A3B geometry (16 q heads, 2 KV heads, head dim 256), one row, T=1. ``ragged_attention.CHUNK`` is the kernel's
split-K chunk (a template argument). Ten distinct K/V buffers rotate (one per attention layer, cold in cache) and the
ten calls are evaluated together. Also reports the max abs difference to a float32 reference. Exits nonzero without timings.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    import mlx.core as mx

    from yunshu_engine.kernels import ragged_attention as ra

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ctx",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 4096, 8192, 16384, 32768],
    )
    ap.add_argument("--chunks", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from metalrt_step_profile import DYLIB, Tracer

    tracer = Tracer(DYLIB)
    H, HKV, D = 16, 2, 256
    scale = D**-0.5
    rows = []
    for ctx in a.ctx:
        cap = ctx + 64
        ks = [
            mx.random.normal((1, HKV, cap, D), key=mx.random.key(i)).astype(mx.bfloat16)
            for i in range(a.layers)
        ]
        vs = [
            mx.random.normal((1, HKV, cap, D), key=mx.random.key(100 + i)).astype(
                mx.bfloat16
            )
            for i in range(a.layers)
        ]
        q = mx.random.normal((1, H, 1, D), key=mx.random.key(7)).astype(mx.bfloat16)
        mx.eval(ks, vs, q)
        n = ctx + 1
        lengths = mx.array([n], dtype=mx.int32)
        ref = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32),
            ks[0][:, :, :n].astype(mx.float32),
            vs[0][:, :, :n].astype(mx.float32),
            scale=scale,
        )
        variants = {}
        for ck in a.chunks:

            def f(i, ck=ck):
                ra.CHUNK = ck
                ra._WORK.clear()
                return ra.ragged_decode_attention(
                    q,
                    ks[i],
                    vs[i],
                    lengths,
                    scale,
                    max_length=n,
                    row_lengths=(n,),
                    impl="tile",
                )

            variants[f"tile_ck{ck}"] = f
        variants["sdpa"] = lambda i: mx.fast.scaled_dot_product_attention(
            q, ks[i][:, :, :n], vs[i][:, :, :n], scale=scale
        )
        for name, fn in variants.items():
            try:
                for _ in range(2):
                    mx.eval([fn(i) for i in range(a.layers)])
                times = []
                for _ in range(5):
                    # kernel time from the interposer's replay of the captured dispatches (host work excluded)
                    mx.synchronize()
                    tracer.cap_begin()
                    mx.eval([fn(i) for i in range(a.layers)])
                    mx.synchronize()
                    if tracer.cap_end() == 0:
                        raise RuntimeError("capture recorded zero dispatches")
                    prof = tracer.profile(20)
                    times.append(
                        sum(
                            r["total_us"]
                            for r in prof["top"]
                            if "ragged_attn" in r["name"] or "sdpa" in r["name"]
                        )
                        / a.layers
                    )
                err = float(mx.max(mx.abs(fn(0).astype(mx.float32) - ref)).item())
                rows.append(
                    {
                        "ctx": ctx,
                        "variant": name,
                        "us_per_call": round(statistics.median(times), 2),
                        "max_err_vs_f32": err,
                    }
                )
            except Exception as e:  # noqa: BLE001
                rows.append({"ctx": ctx, "variant": name, "error": str(e)[:80]})
            print(json.dumps(rows[-1]), flush=True)
        ra.CHUNK = 512
        ks = vs = None
        mx.clear_cache()
    a.out.write_text(json.dumps(rows, indent=1))
    return 0 if any("us_per_call" in r for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
