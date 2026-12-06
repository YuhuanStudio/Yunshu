"""Summarise TRACE_OUT files of round_trace_site (CPU only).

    python round_trace_report.py TRACE.jsonl [GAP_S]

Splits the trace into requests at host gaps > GAP_S (default 0.5 s) and prints per request: rounds, committed tokens per
round, round ms, a histogram of draft depth with the mean landed drafts and round ms per depth, and the acceptance per
draft position (landed at position j among rounds that drafted more than j).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict


def load(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def split(recs: list[dict], gap: float) -> list[list[dict]]:
    segs: list[list[dict]] = []
    last = None
    for r in recs:
        if last is None or r["t"] - last > gap:
            segs.append([])
        segs[-1].append(r)
        last = r["t"]
    return segs


def summarize(seg: list[dict]) -> dict:
    rounds = [r for r in seg if r["k"] == "round"]
    steps = [r for r in seg if r["k"] == "step"]
    if len(rounds) < 2:
        return {"rounds": len(rounds)}
    dur = seg[-1]["t"] - seg[0]["t"]
    tokens = sum(r["landed"] + 1 for r in rounds)
    plain = max(len(steps) - len(rounds), 0)
    tokens += plain
    by_depth: dict[int, list[float]] = defaultdict(list)
    land: dict[int, list[float]] = defaultdict(list)
    pos_n: dict[int, int] = defaultdict(int)
    pos_hit: dict[int, int] = defaultdict(int)
    prev = rounds[0]["t"]
    for r in rounds[1:]:
        d = r["drafted"]
        by_depth[d].append((r["t"] - prev) * 1e3)
        land[d].append(r["landed"])
        for j in range(d):
            pos_n[j] += 1
            pos_hit[j] += int(r["landed"] > j)
        prev = r["t"]
    return {
        "rounds": len(rounds),
        "plain_steps": plain,
        "tok_per_s": round(tokens / dur, 1) if dur else None,
        "tok_per_round": round(tokens / (len(rounds) + plain), 3),
        "round_ms": round(dur * 1e3 / (len(rounds) + plain), 2),
        "depth": {
            d: {
                "n": len(v),
                "ms": round(sum(v) / len(v), 2),
                "landed": round(sum(land[d]) / len(land[d]), 2),
            }
            for d, v in sorted(by_depth.items())
        },
        "accept_pos": {j: round(pos_hit[j] / pos_n[j], 3) for j in sorted(pos_n)},
    }


def main() -> int:
    recs = load(sys.argv[1])
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    for i, seg in enumerate(split(recs, gap)):
        s = summarize(seg)
        if s.get("rounds", 0) >= 50:
            print(i, json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
