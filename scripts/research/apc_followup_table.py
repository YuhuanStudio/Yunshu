"""Summarize apc_followup_ttft.py output: per arm the median turn TTFT, median recompute tokens, and cold TTFT per size.

python scripts/research/apc_followup_table.py out.jsonl [...]
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main(paths):
    for path in paths:
        lines = Path(path).read_text().splitlines()
        rows = [json.loads(x) for x in lines if '"arm"' in x]
        done = any(json.loads(x).get("complete") for x in lines)
        print(f"## {path}  (complete: {done})")
        arms = sorted(
            {r["arm"] for r in rows}, key=["base", "g2048", "g1024", "g512"].index
        )
        turns = defaultdict(list)
        rec = defaultdict(list)
        cold = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["kind"] == "turn":
                if r["step"] != "turn1":  # turn 1 is a cold prompt
                    turns[r["arm"]].append(r["secs"])
                    rec[r["arm"]].append(r["recompute"])
            else:
                cold[r["arm"]][r["step"]].append(r["secs"])
        sizes = sorted({s for a in arms for s in cold[a]}, key=lambda s: int(s[4:]))
        print(
            "arm | turn TTFT median s | turn recompute median tok | "
            + " | ".join(sizes)
        )
        for a in arms:
            print(
                f"{a} | {statistics.median(turns[a]):.3f} | {statistics.median(rec[a]):.0f} | "
                + " | ".join(
                    f"{statistics.median(cold[a][s]):.2f}" for s in sizes if cold[a][s]
                )
            )


if __name__ == "__main__":
    main(sys.argv[1:])
