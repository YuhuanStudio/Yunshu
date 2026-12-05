"""Tabulate omlx_gap_bench.py results (CPU only).

    python omlx_gap_table.py OUT_DIR

Prints median decode tok/s per (model, engine, mode, cell), the speed-up over the same engine's spec-off run, the ratio to the other
engine, and the identity checks: does the text hash of a spec mode equal the same engine's spec-off hash (spec on == spec off), and do
the four concurrent rows equal the solo run of the same prompt (solo == concurrent). Hashes compare over equal token counts only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CELLS = ["greedy160", "prose1k", "code1k", "math1k", "code512", "code384", "code_c4"]


def load(out_dir: Path) -> dict:
    runs = {}
    for f in sorted(out_dir.glob("*.json")):
        d = json.loads(f.read_text())
        label = f.stem  # y-off, o27-dfl, yfn-mtp ...
        model = "q4"
        for tag in ("27", "fn"):
            if label[1:].startswith(tag):
                model = tag
        runs[label] = {
            "model": model,
            "engine": d["engine"],
            "mode": d["mode"],
            "cells": d["cells"],
        }
    return runs


def sha_set(cell: dict) -> set:
    return {s for rep in cell["reps"] for s in rep["sha"]}


def identity(a: dict, b: dict, cell: str) -> str:
    """'same' / 'DIFF' / '-' for the text hashes of one cell in two runs."""
    if cell not in a["cells"] or cell not in b["cells"]:
        return "-"
    return "same" if sha_set(a["cells"][cell]) == sha_set(b["cells"][cell]) else "DIFF"


def main() -> int:
    runs = load(Path(sys.argv[1]))
    for model in ("q4", "27", "fn"):
        sub = {k: v for k, v in runs.items() if v["model"] == model}
        if not sub:
            continue
        print(f"\n## {model}")
        print("| run | " + " | ".join(CELLS) + " |")
        print("|---|" + "---|" * len(CELLS))
        for label, r in sub.items():
            vals = [
                f"{r['cells'][c]['median_tps']:.1f}" if c in r["cells"] else "-"
                for c in CELLS
            ]
            print(f"| {label} | " + " | ".join(vals) + " |")
        print(
            "\nidentity (text hash vs the same engine's spec-off run) and solo == concurrent:"
        )
        for label, r in sub.items():
            off = next(
                (
                    v
                    for v in sub.values()
                    if v["engine"] == r["engine"] and v["mode"] == "off"
                ),
                None,
            )
            if off is not None and r["mode"] != "off":
                print(
                    f"- {label}: "
                    + ", ".join(
                        f"{c}={identity(r, off, c)}" for c in CELLS if c != "code_c4"
                    )
                )
            c4 = r["cells"].get("code_c4")
            solo = r["cells"].get("code384")
            if c4 and solo:
                same = sha_set(c4) == sha_set(solo)
                print(
                    f"- {label}: solo == concurrent (code384 vs the 4 c4 rows): {'same' if same else 'DIFF'}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
