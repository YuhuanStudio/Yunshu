"""Load-time peak of stacking the resident PLE shards: one concatenate (the first version) against the preallocated fill (ple_device.stack).

    ple_stack_peak.py --out F.json [--shards 128] [--rows 1250028]

Builds ``--shards`` materialized quantized shards of the real Qwen4-35B-A3B size (rows x 16 uint32 weight, rows x 4 bf16 scales and biases: 12.8 GB in all),
stacks them each way (peak memory above the active memory before, seconds) and checks the two tables are equal. Exits 1 if they differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from types import SimpleNamespace


def build(mx, shards: int, rows: int):
    out = []
    for i in range(shards):
        w = mx.full((rows, 16), i + 1, dtype=mx.uint32)
        s = mx.full((rows, 4), 0.01 * (i % 7 + 1), dtype=mx.bfloat16)
        b = mx.full((rows, 4), -0.02 * (i % 5 + 1), dtype=mx.bfloat16)
        mx.eval(w, s, b)
        out.append(
            SimpleNamespace(
                weight=w, scales=s, biases=b, bits=4, group_size=32, mode="affine"
            )
        )
    return SimpleNamespace(shards=out)


def peak_of(mx, fn):
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    result = fn()
    secs = time.perf_counter() - t0
    peak = mx.get_peak_memory()
    return result, {
        "peak_over_start_gb": round((peak - base) / 1e9, 2),
        "seconds": round(secs, 2),
        "active_after_gb": round((mx.get_active_memory() - base) / 1e9, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=128)
    ap.add_argument("--rows", type=int, default=1250028)
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.arch.qwen4 import ple_device

    res: dict = {
        "kind": "ple_stack_peak",
        "shards": a.shards,
        "rows": a.rows,
        "complete": False,
    }
    table = build(mx, a.shards, a.rows)

    def concat():
        w = mx.concatenate([s.weight for s in table.shards], axis=0)
        sc = mx.concatenate([s.scales for s in table.shards], axis=0)
        bi = mx.concatenate([s.biases for s in table.shards], axis=0)
        mx.eval(w, sc, bi)
        for (
            s
        ) in table.shards:  # the first version dropped the shards after the concatenate
            s.weight = s.scales = s.biases = None
        table.shards = []
        return w, sc, bi

    (w1, s1, b1), res["concatenate"] = peak_of(mx, concat)
    ref = (mx.array(w1[::997]), mx.array(s1[::997]), mx.array(b1[::997]))
    mx.eval(*ref)
    del w1, s1, b1
    table = build(mx, a.shards, a.rows)

    def fill():
        assert ple_device.stack(table)
        return (
            table.stacked_weight,
            table.stacked_scales,
            table.stacked_biases,
        )  # lists: one array a group

    (w2, s2, b2), res["grouped"] = peak_of(mx, fill)
    same = all(
        bool(mx.array_equal(mx.concatenate(x, axis=0)[::997], y).item())
        for x, y in zip((w2, s2, b2), ref, strict=True)
    )
    res["tables_equal"] = same
    res["complete"] = True
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res), flush=True)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
