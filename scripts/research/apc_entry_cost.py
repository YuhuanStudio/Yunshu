#!/usr/bin/env python3
"""C35: what each request of a long-lived server pays per stored APC entry.

  PYTHONPATH=python:. apc_entry_cost.py [--tokens 1100] [--out R.json] [--profile]

For N resident entries (distinct ~1K-token prompts with reply-style tails, so anchors and retention bookkeeping exist) one repeated 1K prompt goes through the
request-side calls in order: the plan (``checkpoint_lengths``), the lookup (``Coordinator.lookup``), the deferred-checkpoint store and the budget enforcement.
Prints the median milliseconds of each stage per N and the slope in microseconds per entry; ``--profile`` adds the cProfile functions whose own time grows
most between the smallest and the largest N. CPU only (tiny arrays); run through gpuq so no timing job shares the host.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import statistics
import time


def median_ms(samples: list[float]) -> float:
    if not samples:
        raise ValueError("no samples")
    return statistics.median(samples) * 1e3


def slope_us_per_entry(rows: dict) -> float:
    """Least-squares slope of the per-request total (microseconds) against the entry count."""
    xs = sorted(rows)
    if len(xs) < 2:
        raise ValueError("need two entry counts")
    ys = [rows[x] * 1e3 for x in xs]
    mx_, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx_) ** 2 for x in xs)
    return sum((x - mx_) * (y - my) for x, y in zip(xs, ys, strict=True)) / den


def build(n: int, tokens: int):
    from tests.support.apc_manager_support import _cache, _coordinator, _mgr

    manager = _mgr(
        max_entries=max(2 * n + 8, 16), prefill_stride=2048, prefill_alignment=64
    )
    coordinator = _coordinator(manager)
    cache = _cache(tokens)
    for i in range(n):
        ids = [100_000 * (i + 1) + k for k in range(tokens)]
        manager.begin_request()
        assert manager.store_exact_cache(ids, cache, extra_hash=7, _any_length=True)
        reply = [*ids, *range(900_000 + i * 8, 900_000 + i * 8 + 8)]
        assert manager.store_exact_cache(
            reply, _cache(len(reply)), extra_hash=7, _any_length=True
        )
    if len(manager._exact_cache) != 2 * n:
        raise SystemExit(
            f"stored {len(manager._exact_cache)} entries, expected {2 * n}"
        )
    return manager, coordinator


def one_request(manager, coordinator, ids, stages: dict) -> None:
    def stage(name, fn):
        t0 = time.perf_counter()
        out = fn()
        stages.setdefault(name, []).append(time.perf_counter() - t0)
        return out

    stage("begin", manager.begin_request)
    stage("plan", lambda: coordinator.checkpoint_lengths(ids, set()))
    stage(
        "lookup",
        lambda: coordinator.lookup(
            ids,
            extra_hash=7,
            safe_lookup_min=0,
            suffix_is_text_only=lambda _: True,
            prefix_has_media=lambda _: False,
        ),
    )
    stage("budget", manager.enforce_anchor_budget)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    rows, totals, profiles = {}, {}, {}
    for n in (13, 64, 256):
        manager, coordinator = build(n, a.tokens)
        ids = [100_000 * (n // 2 + 1) + k for k in range(a.tokens)]
        stages: dict = {}
        prof = cProfile.Profile() if a.profile else None
        for _ in range(3):
            one_request(manager, coordinator, ids, {})  # warm
        if prof:
            prof.enable()
        for _ in range(a.reps):
            one_request(manager, coordinator, ids, stages)
        if prof:
            prof.disable()
            profiles[n] = pstats.Stats(prof).stats
        row = {k: round(median_ms(v), 3) for k, v in stages.items()}
        row["entries"] = len(manager._exact_cache)
        totals[n] = sum(v for k, v in row.items() if k != "entries")
        rows[n] = row
        print(json.dumps(row), flush=True)
    print(
        f"slope: {slope_us_per_entry(totals):.1f} us per entry per request", flush=True
    )
    if profiles:
        lo, hi = profiles[13], profiles[256]
        grown = []
        for func, stat in hi.items():
            base = lo.get(func)
            grown.append(
                (
                    (stat[2] - (base[2] if base else 0)) / a.reps * 1e3,
                    func,
                    stat[0] / a.reps,
                )
            )
        for ms, func, calls in sorted(grown, reverse=True)[:14]:
            print(
                f"  +{ms:7.3f} ms/request own time  calls/request {calls:8.1f}  {func[2]} ({func[0].split('/')[-1]}:{func[1]})",
                flush=True,
            )
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
