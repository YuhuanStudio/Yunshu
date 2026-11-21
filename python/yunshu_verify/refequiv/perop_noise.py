"""M31 noise floor from a multi-profile ``perop`` run (trees listed in ABBA order): per-kernel A-vs-B difference of the mean GPU time.

``python -m yunshu_verify.refequiv.perop_noise abba.json [more.json ...]`` reads the ``profiles`` of one or more perop outputs (the same two trees
in ``trees`` order), pools them, and prints, for the kernels above ``--share`` percent of the round, the mean A/B gpu_us, the A-vs-B delta in
percent and the spread (stdev of the per-profile values over their mean). An A/A run (identical code in both trees) shows the floor.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def pool(runs: list[dict]) -> tuple[dict[str, list[dict]], list[str]]:
    """``({tree: [by_kernel dict per profile]}, tree order)`` over the runs; a profile with unfinished ops raises (fail closed)."""
    by_tree: dict[str, list[dict]] = {}
    order: list[str] = []
    for r in runs:
        for t, p in zip(r["trees"], r["profiles"], strict=True):
            d = p["decode"]
            if d.get("unfinished"):
                raise ValueError(f"{t}: {d['unfinished']} unfinished ops")
            by_tree.setdefault(t, []).append(
                {
                    k: v["gpu_us"]
                    for k, v in d["by_kernel"].items()
                    if isinstance(v, dict)
                }
                | {"": d["gpu_us"]}
            )
            if t not in order:
                order.append(t)
    return by_tree, order


def floor(runs: list[dict], share_pct: float = 1.0) -> dict:
    by_tree, order = pool(runs)
    if len(order) != 2:
        raise ValueError(f"need exactly two trees, got {len(order)}")
    a, b = (by_tree[t] for t in order)
    mean = statistics.fmean
    tot_a, tot_b = mean(p[""] for p in a), mean(p[""] for p in b)
    rows = []
    for k in sorted(a[0]):
        if k == "":
            continue
        va = [p.get(k, 0.0) for p in a]
        vb = [p.get(k, 0.0) for p in b]
        ma, mb = mean(va), mean(vb)
        if ma / tot_a * 100 < share_pct:
            continue
        both = va + vb
        rows.append(
            {
                "kernel": k,
                "share_pct": ma / tot_a * 100,
                "a_us": ma,
                "b_us": mb,
                "delta_pct": (mb - ma) / ma * 100,
                "spread_pct": (statistics.pstdev(both) / mean(both) * 100)
                if len(both) > 1
                else 0.0,
            }
        )
    d = [abs(r["delta_pct"]) for r in rows]
    return {
        "n_a": len(a),
        "n_b": len(b),
        "total_delta_pct": (tot_b - tot_a) / tot_a * 100,
        "median_abs_delta_pct": statistics.median(d) if d else None,
        "max_abs_delta_pct": max(d) if d else None,
        "median_spread_pct": statistics.median(r["spread_pct"] for r in rows)
        if rows
        else None,
        "kernels": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--share", type=float, default=1.0)
    a = ap.parse_args(argv)
    res = floor([json.loads(f.read_text()) for f in a.files], a.share)
    for r in res["kernels"]:
        print(
            f"{r['share_pct']:5.1f}%  A {r['a_us']:9.1f}  B {r['b_us']:9.1f}  delta {r['delta_pct']:+6.2f}%  spread {r['spread_pct']:5.2f}%  {r['kernel'][:60]}"
        )
    print(
        f"A={res['n_a']} B={res['n_b']} profiles; total delta {res['total_delta_pct']:+.2f}%; per-kernel |delta| median "
        f"{res['median_abs_delta_pct']}, max {res['max_abs_delta_pct']}; median spread {res['median_spread_pct']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
