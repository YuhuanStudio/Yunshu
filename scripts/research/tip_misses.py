"""How often a long request misses the prefix its conversation already had (B-117), from the serve log alone:
``python scripts/research/tip_misses.py ~/.yunshu/logs/serve_log.jsonl*``.

Lines carry keyed hashes of the prompt's first 4096, 8192, ... tokens (``token_prefix.prefix_hashes``). A request
that shares the first N tokens with a request of the last ``WINDOW_S`` seconds could have restored them; it missed
when it got less than half of N from the cache. N is a doubling, so the shared length is a lower bound."""

from __future__ import annotations

import json
import sys

WINDOW_S = 1800.0


def measure(events) -> tuple[int, int]:
    """``(requests that could have restored a shared opening, of them missed)``; ``events`` in any order."""
    seen: dict[tuple, float] = {}
    could = missed = 0
    for e in sorted(events, key=lambda e: e["t_end"]):
        hashes = e.get("prefix_hash") or {}
        start = e.get("t_start") or e["t_end"]
        shared = max(
            (
                int(n)
                for n, h in hashes.items()
                if 0 <= start - seen.get((e.get("model"), n, h), -1e18) <= WINDOW_S
            ),
            default=0,
        )
        if shared:
            could += 1
            missed += (e.get("cached_tokens") or 0) < shared / 2
        for n, h in hashes.items():
            seen[(e.get("model"), n, h)] = e["t_end"]
    return could, missed


def main(paths: list[str]) -> int:
    events = []
    for path in paths:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
    events = [e for e in events if isinstance(e.get("t_end"), (int, float))]
    could, missed = measure(events)
    hashed = sum(bool(e.get("prefix_hash")) for e in events)
    print(f"{len(events)} requests, {hashed} with a prefix hash")
    print(f"could restore a shared opening: {could}, missed it: {missed}")
    return 0 if hashed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
