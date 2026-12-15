"""Does ragged decode attention pay a kernel compile at every new 512-key chunk count? (NC / CAP are Metal template arguments)

Calls ``ragged_attention._attend`` (key_parallel, D=256, work list) with row lengths walking across the 512 / 1024 / 1536 chunk boundaries and
times the first and the repeat call at each length. Run through gpuq only.

usage: ragged_nc_compile_probe.py [--rows 4] [--cap 4096] [--out F]
"""

from __future__ import annotations

import argparse
import json
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.kernels import ragged_attention as ra

    B, H, HKV, D, T = a.rows, 8, 2, 256, 1
    mx.random.seed(0)
    keys = mx.random.normal((B, HKV, a.cap, D)).astype(mx.bfloat16)
    values = mx.random.normal((B, HKV, a.cap, D)).astype(mx.bfloat16)
    q = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
    mx.eval(keys, values, q)

    def call(n: int):
        lens = [n - i for i in range(B)]
        t0 = time.perf_counter()
        out = ra._attend(
            q,
            keys,
            values,
            mx.array(lens, dtype=mx.int32),
            0.0625,
            max_length=n,
            row_lengths=lens,
        )
        mx.eval(out)
        return 1e3 * (time.perf_counter() - t0), out

    call(300)  # global warm-up (library load, allocator)
    call(300)
    rows = []
    for n in (
        list(range(500, 530, 4))
        + list(range(1018, 1050, 4))
        + list(range(1530, 1560, 4))
    ):
        first, o1 = call(n)
        second, o2 = call(n)
        third, _ = call(n)
        rows.append(
            {
                "max_length": n,
                "nc": -(-n // 512),
                "first_ms": first,
                "repeat_ms": min(second, third),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    new = [r for r in rows if r["first_ms"] > 3 * r["repeat_ms"] + 2]
    print(
        f"calls whose first call cost > 3x repeat + 2 ms: {[(r['max_length'], round(r['first_ms'] - r['repeat_ms'], 1)) for r in new]}"
    )
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    print("complete: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
