"""Peak memory of filling a preallocated table shard by shard: does MLX update it in place? (one process, via gpuq)

    slice_update_peak.py --out F.json [--shards 32] [--rows 125003]

Materialized shards (rows x 16 uint32) are the start; variants copy them into one table and drop each source after its copy:
``setitem`` (table[a:b] = shard), ``slice_update`` (mx.slice_update with array starts), ``chunked`` (concatenate groups of 8, then the groups). The result is each
variant's peak memory above the start, in table sizes. In place, a variant's peak is about one table (the sources it frees pay for the table it fills).
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--rows", type=int, default=125003)
    a = ap.parse_args()
    import mlx.core as mx

    def make():
        out = []
        for i in range(a.shards):
            w = mx.full((a.rows, 16), i + 1, dtype=mx.uint32)
            mx.eval(w)
            out.append(w)
        return out

    table_bytes = a.shards * a.rows * 16 * 4
    res: dict = {
        "table_gb": round(table_bytes / 1e9, 3),
        "variants": {},
        "complete": False,
    }

    def run(name, fn):
        shards = make()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        out = fn(shards)
        mx.eval(out)
        res["variants"][name] = {
            "peak_over_start_tables": round(
                (mx.get_peak_memory() - base) / table_bytes, 2
            ),
            "active_after_tables": round(
                (mx.get_active_memory() - base) / table_bytes, 2
            ),
        }
        print(name, res["variants"][name], flush=True)

    def setitem(shards):
        t = mx.zeros((a.shards * a.rows, 16), dtype=mx.uint32)
        mx.eval(t)
        at = 0
        for i in range(len(shards)):
            t[at : at + a.rows] = shards[i]
            mx.eval(t)
            shards[i] = None
            at += a.rows
        return t

    def slice_update(shards):
        t = mx.zeros((a.shards * a.rows, 16), dtype=mx.uint32)
        mx.eval(t)
        at = 0
        for i in range(len(shards)):
            t = mx.slice_update(t, shards[i], mx.array([at, 0]), (0, 1))
            mx.eval(t)
            shards[i] = None
            at += a.rows
        return t

    def chunked(shards):
        groups = []
        for lo in range(0, len(shards), 8):
            groups.append(mx.concatenate(shards[lo : lo + 8], axis=0))
            mx.eval(groups[-1])
            for i in range(lo, min(lo + 8, len(shards))):
                shards[i] = None
        return mx.concatenate(groups, axis=0)

    for name, fn in (
        ("setitem", setitem),
        ("slice_update", slice_update),
        ("chunked", chunked),
    ):
        run(name, fn)
    res["complete"] = True
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
