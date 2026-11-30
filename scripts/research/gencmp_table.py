#!/usr/bin/env python3
"""Tables from gencmp.py results: one per model, engine rows x cell columns (median of non-warmup reps).

  gencmp_table.py RESULT_ROOT/TAG [--ref yunshu]
A file without a final {"record": "done"} line is reported as INCOMPLETE and excluded (fail closed).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

COLS = [
    ("d1k ttft", "d1k", "cold", "ttft_s", "s"),
    ("d1k tok/s", "d1k", "cold", "tok_s", "t"),
    ("d1k cached ttft", "d1k", "cached", "ttft_s", "s"),
    ("c4 agg", "c4", "agg", "agg_tok_s", "t"),
    ("c4 p50/p95 s", "c4", "agg", ("lat_p50", "lat_p95"), "p"),
    ("c8 agg", "c8", "agg", "agg_tok_s", "t"),
    ("c8 p50/p95 s", "c8", "agg", ("lat_p50", "lat_p95"), "p"),
    ("30K ttft", "long", "cold", "ttft_s", "s"),
    ("30K tok/s", "long", "cold", "tok_s", "t"),
    ("30K cached ttft", "long", "cached", "ttft_s", "s"),
]


def load(path: Path):
    rows, done = [], False
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("record") == "done":
            done = True
        elif r.get("record") == "cell" and not r.get("warmup"):
            rows.append(r)
    return rows, done


def med(rows, cell, kind, key):
    vals = [r[key] for r in rows if r["cell"] == cell and r["kind"] == kind]
    return statistics.median(vals) if vals else None


def fmt(v, mode):
    if v is None:
        return "-"
    return f"{v:.2f}" if mode == "s" else f"{v:.1f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--ref", default="yunshu")
    args = ap.parse_args()
    for mdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        data = {}
        for f in sorted(mdir.glob("*.jsonl")):
            rows, done = load(f)
            if not done:
                print(f"# INCOMPLETE {f}", file=sys.stderr)
                continue
            data[f.stem] = rows
        if not data:
            continue
        print(f"\n### {mdir.name}\n")
        print("| engine | " + " | ".join(c[0] for c in COLS) + " |")
        print("|" + "---|" * (len(COLS) + 1))
        ref = data.get(args.ref)
        for eng, rows in data.items():
            cells = []
            for name, cell, kind, key, mode in COLS:
                if mode == "p":
                    a, b = med(rows, cell, kind, key[0]), med(rows, cell, kind, key[1])
                    cells.append("-" if a is None else f"{a:.1f}/{b:.1f}")
                    continue
                v = med(rows, cell, kind, key)
                s = fmt(v, mode)
                if ref and eng != args.ref and v is not None:
                    rv = med(ref, cell, kind, key)
                    if rv:
                        # ratio < 1 = we (ref) lose. tok/s: ours/theirs; seconds: theirs/ours
                        ratio = rv / v if mode == "t" else v / rv
                        if ratio < 0.95:
                            s += f" (we {ratio:.2f}x)"
                cells.append(s)
            print(f"| {eng} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
