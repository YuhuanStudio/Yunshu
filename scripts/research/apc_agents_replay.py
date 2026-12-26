#!/usr/bin/env python3
"""CPU-only APC replay with simulated cache sizes; no model or tensor allocations.

The synthetic workload has one checkpoint per request and no common system head,
SSD, in-flight allocations, or retained branch points. These are explicit model
assumptions, not a measurement of an actual server's cache hit rate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import mlx_vlm.apc as upstream

from yunshu_engine.apc_manager import YunshuAPCManager, _sequence_hash
from yunshu_engine.memory_admission import kv_bytes_per_token

GIB = 1 << 30


@dataclass(frozen=True)
class Turn:
    time: float
    conversation: int  # 0 is the main conversation
    prompt_length: int
    reply_length: int


@dataclass
class FakeCache:
    nbytes: int


def synthetic(bursts: bool) -> list[Turn]:
    """60 main turns, and 16 finite agents each with four growing turns."""
    turns = []
    for i in range(60):
        turns.append(Turn(i * 60.0, 0, 60_000 + (140_000 * i // 59), 300))
    for agent in range(1, 17):
        start = (10 + ((agent - 1) % 4)) if bursts else (2 + 3 * (agent - 1))
        for j in range(4):
            t = (start + j * (1 if bursts else 3)) * 60 + agent
            turns.append(Turn(t, agent, 5_000 + j * (agent * 35_000 // 16) // 3, 100))
    return sorted(turns, key=lambda x: x.time)


def log_trace(path: Path) -> tuple[list[Turn], dict]:
    """Approximate groups by the first logged hash; never retain any log text.

    Shared hashes do not prove identity or exact checkpoint matches. Missing hashes
    are excluded. Non-increasing prompts cannot extend the invented token stream.
    """
    rows = []
    with path.open() as f:
        for line in f:
            try:
                row = json.loads(line)
                h = (row.get("prefix_hash") or {}).get("4096")
                t, n, reply = (
                    row.get("t_start"),
                    row.get("prompt_tokens"),
                    row.get("completion_tokens"),
                )
                if (
                    h
                    and isinstance(t, (int, float))
                    and isinstance(n, int)
                    and n > 0
                    and isinstance(reply, int)
                ):
                    rows.append((t, h, n, reply))
            except (ValueError, TypeError, AttributeError):
                continue
    counts = Counter(h for _, h, _, _ in rows)
    if not counts:
        return [], {"accepted": 0, "groups": 0}
    main = counts.most_common(1)[0][0]
    group_ids = {main: 0}
    trace = []
    for t, h, n, reply in sorted(rows):
        if h not in group_ids:
            group_ids[h] = len(group_ids)
        trace.append(Turn(t, group_ids[h], n, reply))
    return trace, {
        "accepted": len(trace),
        "groups": len(group_ids),
        "main_rows": counts[main],
        "grouping": "4096 hash; exact ancestry unknown",
    }


def run(trace: list[Turn], budget: int, per_token: int, rule: str) -> list[dict]:
    """Run real manager stores/lookups and byte-pressure eviction with fake bytes.

    Each conversation's invented token stream is a repeated distinct positive ID,
    so an earlier prompt is an exact prefix of a longer prompt. A checkpoint is
    stored at the prompt end. Simulated timestamps drive the actual activity guard.
    """
    if rule not in {"real", "lru", "active"}:
        raise ValueError(rule)
    manager = YunshuAPCManager(
        num_blocks=8, block_size=16, overrides={"memory_max_gb": budget / GIB}
    )
    manager._memory_headroom = lambda: 1 << 60
    manager.memory_plan.observe_cache = lambda *args, **kwargs: 0
    # The comparison rules vary only the victim-selection guard, leaving the
    # manager's lookup, supersession, admission, and accounting unchanged.
    newest = {}
    owners = {}
    if rule == "lru":
        manager._exact_cache.protect = None
    elif rule == "active":
        # The simple rule protects only each conversation's newest checkpoint
        # for 30 minutes, with ordinary LRU when all candidates are protected.
        manager._exact_cache.protect = lambda key: any(
            k == key and now[0] - t <= 1800 for k, t in newest.values()
        )

        def first_unprotected():
            cache = manager._exact_cache
            victim = next((k for k in cache if not cache.protect(k)), None)
            if victim is not None:
                super(type(cache), cache).move_to_end(victim, last=False)

        manager._exact_cache._victim_to_front = first_unprotected
    now = [0.0]
    prior = {}
    output = []
    events_since_main = []
    with (
        patch.object(
            upstream, "_cache_nbytes", lambda caches: sum(c.nbytes for c in caches)
        ),
        patch.object(
            upstream,
            "_clone_prompt_cache_for_apc",
            lambda caches, **kwargs: list(caches),
        ),
        patch("yunshu_engine.apc_manager.time.monotonic", lambda: now[0]),
    ):
        for turn in trace:
            now[0] = turn.time
            ids = [turn.conversation + 1] * turn.prompt_length
            previous = prior.get(turn.conversation, 0)
            possible = previous if previous < turn.prompt_length else 0
            _, restored = manager.lookup_exact_cache(ids)
            before = manager.observation.serial
            key = _sequence_hash(ids, 0, manager.block_size)
            owners[str(key)] = turn.conversation
            newest[turn.conversation] = (key, turn.time)
            manager.begin_request()
            stored = manager.store_exact_cache(
                ids, [FakeCache(turn.prompt_length * per_token)]
            )
            evictions = [
                e
                for e in manager.observation.events
                if e["id"] > before and e["action"] == "eviction"
            ]
            events_since_main.extend(
                {
                    "conversation": owners.get(e["entry_id"]),
                    "tokens": e["tokens"],
                    "reason": e["reason"],
                }
                for e in evictions
            )
            if turn.conversation == 0:
                output.append(
                    {
                        "time": turn.time,
                        "prompt": turn.prompt_length,
                        "restored": restored,
                        "possible": possible,
                        "stored": stored,
                        "evicted": events_since_main,
                    }
                )
                events_since_main = []
            prior[turn.conversation] = turn.prompt_length
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="model config.json")
    parser.add_argument("--budget-gib", type=int, choices=(16, 32, 64), required=True)
    parser.add_argument(
        "--shape", choices=("continuous", "bursts", "log"), required=True
    )
    parser.add_argument("--rule", choices=("real", "lru", "active"), required=True)
    parser.add_argument(
        "--log", type=Path, help="serve_log.jsonl (required for log shape)"
    )
    args = parser.parse_args()
    per_token = kv_bytes_per_token(json.loads(args.config.read_text()))
    if per_token <= 0:
        parser.error("model config has no readable K/V geometry")
    if args.shape == "log":
        if args.log is None:
            parser.error("--log is required for log shape")
        trace, info = log_trace(args.log)
    else:
        trace, info = synthetic(args.shape == "bursts"), {}
    print(
        json.dumps(
            {
                "bytes_per_token": per_token,
                "trace": info,
                "turns": run(trace, args.budget_gib * GIB, per_token, args.rule),
            }
        )
    )


if __name__ == "__main__":
    main()
