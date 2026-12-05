"""Does a two-position window's first query get the plain step's bits? MLX SDPA at the key counts around 1024 and beyond.

For each key count N the plain step attends one query over N keys with no mask; upstream's pair attends two queries over N + 1 keys
with an explicit causal mask (query 0 sees the first N). The per-position form (what the Flash-Next dense attention now does) calls
SDPA once per query over exactly the keys that query sees. Prints the N where the pair's first row differs from the plain step's, and
checks that the per-position form never does. A GPU job (gpuq); the CPU part is ``differing``.

    sdpa_pair_bits.py --lo 900 --hi 2200 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def differing(rows: dict[int, bool]) -> list[int]:
    """The key counts whose first row was NOT bit-equal."""
    return sorted(n for n, equal in rows.items() if not equal)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=int, default=900)
    ap.add_argument("--hi", type=int, default=2200)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import mlx.core as mx

    mx.random.seed(0)
    scale = a.dim**-0.5
    pair_equal: dict[int, bool] = {}
    split_equal: dict[int, bool] = {}
    for n in range(a.lo, a.hi):
        k = mx.random.normal((1, a.kv_heads, n + 1, a.dim)).astype(mx.bfloat16)
        v = mx.random.normal((1, a.kv_heads, n + 1, a.dim)).astype(mx.bfloat16)
        q = mx.random.normal((1, a.heads, 2, a.dim)).astype(mx.bfloat16)
        plain = mx.fast.scaled_dot_product_attention(
            q[:, :, :1], k[:, :, :n], v[:, :, :n], scale=scale
        )
        mask = (
            mx.arange(n + 1)[None, None, None, :]
            < (n + mx.arange(2) + 1)[None, None, :, None]
        )
        pair = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        split = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(
                    q[:, :, i : i + 1], k[:, :, : n + i], v[:, :, : n + i], scale=scale
                )
                for i in range(2)
            ],
            axis=2,
        )
        mx.eval(plain, pair, split)
        pair_equal[n] = bool(mx.array_equal(pair[:, :, :1], plain).item())
        split_equal[n] = bool(mx.array_equal(split[:, :, :1], plain).item())
    result = {
        "range": [a.lo, a.hi],
        "pair_differs_at": differing(pair_equal),
        "split_differs_at": differing(split_equal),
    }
    Path(a.out).write_text(json.dumps(result))
    print(json.dumps({k: (v if k == "range" else len(v)) for k, v in result.items()}))
    print("pair first differences:", result["pair_differs_at"][:12])
    return 1 if result["split_differs_at"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
