"""The optimization engagement matrix: every optimization of ``path_matrix.json`` on every serving path, with how verification proves it.

Proof levels, strongest first: ``served`` (a served cell covers ``feature:<name>@<path>``: it runs on the real path), ``unit`` (an
exclusion of kind unit-tested names a test: the logic, not the served path), ``gap`` (an unimplemented-gap exclusion: nothing
proves it engaged; a silent fallback or a removed optimization would pass), ``na`` (the matrix says it does not apply there).
Only rows the matrix marks engaged or partial count; ``gaps()`` lists the engaged ones without a served cell.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import REPO_ROOT

MATRIX = REPO_ROOT / "python" / "yunshu_engine" / "path_matrix.json"


def rows(items, rep, matrix: Path = MATRIX) -> list[dict]:
    pm = json.loads(matrix.read_text())
    out = []
    for name, f in pm["features"].items():
        for path, c in f["cells"].items():
            iid = f"feature:{name}@{path}"
            status = rep.status.get(iid)
            via = rep.via.get(iid)
            if c["s"] == "na":
                proof = "na"
            elif status == "mapped":
                proof = "served"
            elif via == "unit-tested":
                proof = "unit"
            else:
                proof = "gap"
            out.append(
                {
                    "feature": name,
                    "path": path,
                    "state": c["s"],
                    "proof": proof,
                    "cells": rep.cells.get(iid, []),
                    "what": f.get("what", ""),
                }
            )
    return out


def gaps(table: list[dict]) -> list[dict]:
    return [
        r for r in table if r["state"] in ("engaged", "partial") and r["proof"] == "gap"
    ]


def render(table: list[dict], *, only_gaps: bool = False) -> list[str]:
    lines = []
    shown = gaps(table) if only_gaps else [r for r in table if r["proof"] != "na"]
    width = max((len(r["feature"]) for r in shown), default=8)
    for r in shown:
        lines.append(
            f"{r['feature']:<{width}}  {r['path']:<8} {r['state']:<8} {r['proof']:<6} {','.join(r['cells'])}"
        )
    counts: dict[str, int] = {}
    for r in table:
        counts[r["proof"]] = counts.get(r["proof"], 0) + 1
    lines.append("")
    lines.append(
        "optimization x path: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    )
    return lines
