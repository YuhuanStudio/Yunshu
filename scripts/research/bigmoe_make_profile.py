"""Build a routing profile (per-layer decode pick counts) from a bigmoe_trace.py trace, leaving chosen source files out.

  bigmoe_make_profile.py TRACE.npz OUT.npz [--exclude agent-32k-0 agent-8k-0]

OUT.npz is the engine's profile format (``c/<layer>`` float64 [E] + meta): drop it at ``<model>.estream-profile.npz`` to ship
it, or install it under the engine state dir as a learned profile (bigmoe_serve_probe does the latter per arm). Excluding the
source files a measurement prompts with keeps that measurement held out. Numpy only.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def stem(session: str) -> str:
    return session.split("@")[0].split("_", 1)[1]


def build(trace: str, exclude: set[str]) -> tuple[dict[int, np.ndarray], list[str]]:
    z = np.load(trace)
    meta = json.loads(str(z["meta"]))
    experts = {int(k): int(v) for k, v in meta["num_experts"].items()}
    counts: dict[int, np.ndarray] = {}
    used: set[str] = set()
    for key in z.files:
        if not key.startswith("d/"):
            continue
        _, sid, layer = key.split("/", 2)
        if stem(sid) in exclude:
            continue
        used.add(sid)
        ly = int(layer)
        c = np.bincount(z[key].reshape(-1), minlength=experts[ly])[: experts[ly]].astype(np.float64)
        counts[ly] = counts.get(ly, 0) + c
    return counts, sorted(used)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    counts, used = build(a.trace, set(a.exclude))
    if not counts:
        print("no decode counts left after the exclusions", file=sys.stderr)
        return 1
    np.savez(
        a.out,
        meta=np.array(json.dumps({"version": 1, "source": f"trace {a.trace}, excluded {sorted(a.exclude)}, sessions {len(used)}"})),
        **{f"c/{k}": v for k, v in counts.items()},
    )
    print(f"{len(used)} sessions, {len(counts)} layers -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
