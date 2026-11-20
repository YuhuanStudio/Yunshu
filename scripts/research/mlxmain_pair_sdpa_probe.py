"""GPUQ-only: peak temporary memory of N two-query SDPA calls (the QSA ordered-pair path) in ONE lazy graph at depth.

    mlxmain_pair_sdpa_probe.py [--pairs 1024 --depth 32768 --heads 24 --kv-heads 2 --dim 256]

One JSON line per mode (none / causal / array). Exit 1 when a value is not finite."""

from __future__ import annotations

import argparse
import json
import sys


def pair_modes() -> list[str]:
    return ["none", "causal", "array"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=1024)
    p.add_argument("--depth", type=int, default=32768)
    p.add_argument("--heads", type=int, default=24)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--dim", type=int, default=256)
    a = p.parse_args(argv)
    import mlx.core as mx

    q = mx.random.normal((1, a.heads, 2 * a.pairs, a.dim)).astype(mx.bfloat16)
    k = mx.random.normal((1, a.kv_heads, a.depth, a.dim)).astype(mx.bfloat16)
    v = mx.random.normal((1, a.kv_heads, a.depth, a.dim)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    bad = False
    for mode in pair_modes():
        outs = []
        for i in range(a.pairs):
            qi = q[:, :, 2 * i : 2 * i + 2]
            if mode == "none":
                m = None
            elif mode == "causal":
                m = "causal"
            else:
                m = mx.arange(a.depth)[None] <= (a.depth - 2 + mx.arange(2)[:, None])
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    qi, k, v, scale=a.dim**-0.5, mask=m
                )
            )
        out = mx.concatenate(outs, axis=2)
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(out)
        peak = (mx.get_peak_memory() - before) / 2**30
        bad = bad or not peak >= 0
        print(
            json.dumps(
                {
                    "mode": mode,
                    "mlx": mx.__version__,
                    "pairs": a.pairs,
                    "temp_gib": round(peak, 2),
                }
            ),
            flush=True,
        )
        del out, outs
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
