#!/usr/bin/env python3
"""Prefix-lookup time against the number of resident APC entries (is the match linear and slow?).

  PYTHONPATH=python:. apc_lookup_scale.py [--tokens 8192] [--out R.json]

For N in 16 / 64 / 256 / 1024 resident entries of --tokens tokens each (distinct prompts, tiny KV: the lookup walks token ids, not tensors), the median
milliseconds of ``probe_exact_length`` (read-only match), ``lookup_exact_cache`` that misses (the scan of every entry) and one that hits the newest entry.
CPU only; run through gpuq so no timing job shares the host.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time


def median_ms(samples: list[float]) -> float:
    if not samples:
        raise ValueError("no samples")
    return statistics.median(samples) * 1e3


def timed(fn, reps: int) -> float:
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return median_ms(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--out")
    a = ap.parse_args()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from tests.support.apc_manager_support import _cache, _mgr

    rows = {}
    for n in (16, 64, 256, 1024):
        manager = _mgr(max_entries=n)
        small = _cache(a.tokens)
        last = None
        for i in range(n):
            ids = [100_000 * (i + 1) + k for k in range(a.tokens)]
            assert manager.store_exact_cache(ids, small, extra_hash=7)
            last = ids
        assert len(manager._exact_cache) == n, (len(manager._exact_cache), n)
        miss = [7] * (a.tokens + 1)
        hit = [*last, 5]  # extends the newest entry by one token
        row = {
            "entries": n,
            "probe_miss_ms": timed(
                lambda m=manager, p=miss: m.probe_exact_length(p, 7, len(p) - 1, 0), 9
            ),
            "probe_hit_ms": timed(
                lambda m=manager, p=hit: m.probe_exact_length(p, 7, len(p) - 1, 0), 9
            ),
            "lookup_miss_ms": timed(
                lambda m=manager, p=miss: m.lookup_exact_cache(p, extra_hash=7), 5
            ),
        }
        rows[n] = row
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
