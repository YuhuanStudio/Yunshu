"""Build a routing profile (per-layer decode pick counts) from a bigmoe_trace.py trace, leaving chosen source files out.

  bigmoe_make_profile.py TRACE.npz OUT.npz [--exclude agent-32k-0 agent-8k-0] [--kinds d|p|pd]
  bigmoe_make_profile.py --calib CALIB.npz OUT.npz [--cats agent code ...]     (bigmoe_calibrate.py output: counts + REAP saliency)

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


def build(
    trace: str, exclude: set[str], kinds: str = "d"
) -> tuple[dict[int, np.ndarray], list[str]]:
    """Per-layer pick counts of the sessions left in. ``kinds``: "d" decode steps only (the shipped profile's kind), "p"
    prefill rows only, "pd" both with equal weight (each kind normalized to the decode total, so 8K of prefill does not
    drown 250 decode steps). A pruned layer's kept set is judged on the traffic it must serve: prompt tokens as well as
    generated ones."""
    if not kinds or set(kinds) - {"d", "p"}:
        raise ValueError(f"kinds must be d, p or pd, not {kinds!r}")
    z = np.load(trace)
    meta = json.loads(str(z["meta"]))
    experts = {int(k): int(v) for k, v in meta["num_experts"].items()}
    by_kind: dict[str, dict[int, np.ndarray]] = {k: {} for k in kinds}
    used: set[str] = set()
    for key in z.files:
        if key[:2] not in tuple(f"{k}/" for k in kinds):
            continue
        kind, sid, layer = key.split("/", 2)
        if stem(sid) in exclude:
            continue
        used.add(sid)
        ly = int(layer)
        c = np.bincount(z[key].reshape(-1), minlength=experts[ly])[
            : experts[ly]
        ].astype(np.float64)
        by_kind[kind][ly] = by_kind[kind].get(ly, 0) + c
    if len(kinds) == 1:
        return by_kind[kinds], sorted(used)
    counts: dict[int, np.ndarray] = {}
    for ly in by_kind["d"]:
        if ly not in by_kind["p"]:
            continue
        d, p = by_kind["d"][ly], by_kind["p"][ly]
        counts[ly] = d + p * (d.sum() / max(p.sum(), 1.0))
    return counts, sorted(used)


def build_calib(
    path: str, cats: set[str] | None = None
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], int]:
    """Counts and mean saliency per layer from a bigmoe_calibrate.py file: prefill and decode with equal weight (prefill
    scaled to the decode total, as ``build`` does), over the categories in ``cats`` (default all). Mean saliency is the
    weighted sum of router weight x output norm over the weighted picks (REAP's mean over the tokens an expert serves);
    an expert never picked gets 0. Returns (counts, saliency, number of prefill rows of the first layer)."""
    z = np.load(path)
    sums: dict[tuple[str, int], np.ndarray] = {}
    rows = 0
    first = None
    for key in z.files:
        if key == "meta":
            continue
        t, cat, kind, layer_s = key.split("/")
        if cats is not None and cat not in cats:
            continue
        layer = int(layer_s)
        if t == "n":
            first = layer if first is None else first
            rows += int(z[key]) if kind == "p" and layer == first else 0
            continue
        k = (f"{t}{kind}", layer)
        sums[k] = sums.get(k, 0.0) + z[key].astype(np.float64)
    counts, sal = {}, {}
    for ly in sorted({ly for (_, ly) in sums}):
        cp, cd, sp, sd = (sums.get((n, ly), 0.0) for n in ("cp", "cd", "sp", "sd"))
        f = float(np.sum(cd)) / max(float(np.sum(cp)), 1.0)
        c = cd + cp * f
        counts[ly] = c
        sal[ly] = np.divide(sd + sp * f, c, out=np.zeros_like(c), where=c > 0)
    return counts, sal, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?")
    ap.add_argument("out")
    ap.add_argument(
        "--calib",
        help="a calibration file (bigmoe_calibrate.py): write counts and REAP mean saliency, no TRACE",
    )
    ap.add_argument(
        "--cats", nargs="*", help="with --calib: only these source categories"
    )
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument(
        "--kinds",
        default="d",
        help="d (decode, default), p (prefill) or pd (both, equal weight)",
    )
    a = ap.parse_args()
    if a.calib:
        counts, sal, rows = build_calib(a.calib, set(a.cats) if a.cats else None)
        if not counts:
            print("no calibration counts", file=sys.stderr)
            return 1
        np.savez(
            a.out,
            meta=np.array(
                json.dumps(
                    {
                        "version": 1,
                        "source": f"calib {a.calib}, cats {a.cats or 'all'}, {rows} prefill rows",
                    }
                )
            ),
            **{f"c/{k}": v for k, v in counts.items()},
            **{f"r/{k}": v for k, v in sal.items()},
        )
        print(f"{len(counts)} layers, {rows} prefill rows -> {a.out}")
        return 0
    if not a.trace:
        ap.error("a TRACE or --calib is required")
    counts, used = build(a.trace, set(a.exclude), a.kinds)
    if not counts:
        print("no decode counts left after the exclusions", file=sys.stderr)
        return 1
    np.savez(
        a.out,
        meta=np.array(
            json.dumps(
                {
                    "version": 1,
                    "source": f"trace {a.trace}, excluded {sorted(a.exclude)}, kinds {a.kinds}, sessions {len(used)}",
                }
            )
        ),
        **{f"c/{k}": v for k, v in counts.items()},
    )
    print(f"{len(used)} sessions, {len(counts)} layers -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
