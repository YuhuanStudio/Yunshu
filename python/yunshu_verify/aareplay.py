"""Replay recorded A/A pair events (same commit on both arms) through the current interval rule.

A/A must never regress: every ``regression`` verdict from a subsample of a real A/A series is a false alarm of the rule. Subsamples
of n pairs are drawn repeatedly; per workload the share regression / ok / improvement / inconclusive is reported (CPU only).
``python -m yunshu_verify.aareplay RUN_DIR ...`` (a RUN_DIR holds ``speed.pairs*.events.jsonl``).
"""

from __future__ import annotations

import collections
import glob
import json
import random
import sys
from pathlib import Path

from . import pairedspeed as ps


def load_series(run_dir: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{run_dir}/speed.pairs*.events.jsonl")):
        for line in Path(f).read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("t") == "pair":
                out[e["workload"]].append((float(e["base"]), float(e["cand"])))
    return out


def workload_of(name: str) -> ps.Workload:
    kind, _, rest = (
        name.partition(":")
        if name.startswith("decode")
        else (name.split("@")[0], "", "")
    )
    if name.startswith("decode"):
        return ps.Workload("decode", tag=rest)
    return ps.Workload(kind, size=1)


def replay(series, n, trials=300, seed=7, tol=ps.TOL_PCT):
    rng = random.Random(seed)
    res: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for name, pairs in series.items():
        if len(pairs) < n:
            continue
        w = workload_of(name)
        for _ in range(trials):
            pick = rng.sample(pairs, n)
            res[name][
                ps.summarize(w, [b for b, _ in pick], [c for _, c in pick], tol)[
                    "verdict"
                ]
            ] += 1
    return res


def main(argv: list[str]) -> int:
    for r in argv:
        s = load_series(r)
        for n in (12, 20):
            for name, c in replay(s, n).items():
                tot = sum(c.values())
                print(
                    f"{Path(r).name[:24]:24} n={n:2} {name:16} "
                    + " ".join(f"{k}={v / tot:.2f}" for k, v in sorted(c.items()))
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
