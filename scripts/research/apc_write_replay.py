#!/usr/bin/env python3
"""Size-only SPEC-157 replay; no MLX import, prompt text, or cache arrays.

Rules mirror YunshuAPCManager: store gain, eviction spill, supersede, LRU byte
budget and writer handoff. This is a synthetic workload, not a recovered trace:
the census has neither conversation IDs nor individual tail/chunk write sizes.
The census loss tuples are replayed separately without inventing those IDs.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from dataclasses import asdict, dataclass

GIB = 1 << 30
MIB = 1 << 20
BPT = int(26.35 * 1024)
STATE = 95 * MIB
GAIN = 8192
CENSUS_GIB = 917.4
# (evicted MiB, outstanding MiB), READY-S153 out/final.txt, all 35 losses.
CENSUS_LOSSES = (
    (1862, 2607),
    (1348, 3344),
    (2025, 3344),
    (2069, 4128),
    (2071, 4128),
    (2072, 4128),
    (2135, 2771),
    (1630, 3216),
    (2201, 4271),
    (3139, 6275),
    (2633, 3689),
    (4270, 5359),
    (1287, 3682),
    (1177, 3368),
    (1603, 3099),
    (2004, 3940),
    (2042, 3940),
    (1797, 2310),
    (1513, 3082),
    (1711, 3131),
    (2002, 3021),
    (1518, 2981),
    (1523, 2634),
    (1861, 3383),
    (1313, 2940),
    (1728, 3107),
    (1687, 3298),
    (1499, 2720),
    (1738, 3005),
    (2020, 2203),
    (1652, 3198),
    (1883, 3704),
    (1451, 3406),
    (1964, 3919),
    (2106, 2704),
)


@dataclass
class Result:
    budget_gib: int
    conversations: int
    gain_on_evict: bool
    piece_tokens: int
    writes: int = 0
    written_bytes: int = 0
    avoided_bytes: int = 0
    deferred: int = 0
    lost: int = 0
    prefilled_again: int = 0
    max_return_gap: int = 0


def replay(
    budget_gib=16,
    conversations=6,
    *,
    gain_on_evict=False,
    piece_tokens=16384,
    turns=2702,
    seed=157,
    evict_gain=GAIN,
) -> Result:
    """``evict_gain``: tokens the SSD may be behind when the RAM copy goes (``gain_on_evict``)."""
    rng = random.Random(seed)
    out = Result(budget_gib, conversations, gain_on_evict, piece_tokens)
    ram: collections.OrderedDict[int, int] = collections.OrderedDict()
    disk: dict[int, int] = {}
    chunks: dict[int, int] = {}
    lengths = [60000 + i * 14000 for i in range(conversations)]
    epochs = [0] * conversations
    budget = budget_gib * GIB

    def size(n):
        return STATE + n * BPT

    def write(cid, n, *, force=False):
        have = disk.get(cid, 0)
        if have == n:
            return
        if not force and gain_on_evict and have and 0 < n - have < evict_gain:
            out.deferred += 1
            out.avoided_bytes += STATE + ((n - 1) % piece_tokens + 1) * BPT
            return
        full = (n - 1) // piece_tokens
        new = max(0, full - chunks.get(cid, 0)) * piece_tokens
        out.written_bytes += STATE + (new + n - full * piece_tokens) * BPT
        out.writes += 1
        disk[cid] = n
        chunks[cid] = max(full, chunks.get(cid, 0))

    for _ in range(turns):
        c = rng.randrange(conversations)
        cid = epochs[c] * conversations + c
        previous = lengths[c]
        if cid not in ram and cid in disk:
            gap = max(0, previous - disk[cid])
            out.prefilled_again += gap
            out.max_return_gap = max(out.max_return_gap, gap)
        n = previous + rng.choice((200, 512, 1024, 2048, 4096, 6000))
        if n > 300000:
            epochs[c] += 1
            cid = epochs[c] * conversations + c
            n = 60000
        lengths[c] = n
        # Store's existing gain rule; eviction historically ignores it.
        if n - disk.get(cid, 0) >= GAIN:
            write(cid, n)
        ram.pop(cid, None)  # newer tip supersedes the older RAM checkpoint
        if size(n) > budget:
            write(cid, n)
            continue
        while ram and sum(size(v) for v in ram.values()) + size(n) > budget:
            victim, vn = ram.popitem(last=False)
            write(victim, vn)
        ram[cid] = n
    # A successful orderly close writes every remaining RAM-only tip.
    for cid, n in ram.items():
        write(cid, n, force=True)
    return out


def census_losses(*, half=False, outstanding_scale=1.0):
    """Recorded queue snapshots, not a causal trace. Scaling is explicitly an estimate."""
    return sum(
        int(behind * outstanding_scale) + size
        > max(16384 // (2 if half else 4), 2 * size)
        for size, behind in CENSUS_LOSSES
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = []
    for conversations in (3, 6, 8):
        for budget in (1, 4, 16):
            for gain, piece in (
                (False, 16384),
                (True, 16384),
                (True, 1024),
                (True, 2048),
                (True, 4096),
            ):
                row = asdict(
                    replay(
                        budget, conversations, gain_on_evict=gain, piece_tokens=piece
                    )
                )
                row["written_gib"] = round(row["written_bytes"] / GIB, 3)
                rows.append(row)
    baseline = replay(4, 8)
    gain = replay(4, 8, gain_on_evict=True)
    # Fewer writes shorten the writer-held lifetime; no measured arrival trace
    # exists, so this proportional backlog is an estimate, never a guarantee.
    scale = gain.written_bytes / baseline.written_bytes
    report = {
        "assumptions": "synthetic 2702 turns; 60K..300K; 200..6000 growth; "
        "26.35 KiB/token + 95 MiB state; completed writes between turns; "
        "no disk-cap/reserve pressure; superseded RAM tips removed",
        "baseline_shape": "8 conversations, 4 GiB; compare bytes, not event identity",
        "baseline_write_tasks": baseline.writes,
        "baseline_census_error_pct": round(
            100 * (baseline.written_bytes / GIB / CENSUS_GIB - 1), 2
        ),
        "census_queue_losses": {
            "quarter": census_losses(),
            "half": census_losses(half=True),
            "half_scaled_backlog_estimate": census_losses(
                half=True, outstanding_scale=scale
            ),
        },
        "rows": rows,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["assumptions"])
        print(
            f"baseline vs 917.4 GiB census: {report['baseline_census_error_pct']:+0.2f}%"
        )
        print("recorded loss snapshots:", report["census_queue_losses"])
        print("convs budget gain piece writes GiB deferred re-prefill max-gap")
        for r in rows:
            print(
                r["conversations"],
                r["budget_gib"],
                int(r["gain_on_evict"]),
                r["piece_tokens"],
                r["writes"],
                r["written_gib"],
                r["deferred"],
                r["prefilled_again"],
                r["max_return_gap"],
            )


if __name__ == "__main__":
    main()
