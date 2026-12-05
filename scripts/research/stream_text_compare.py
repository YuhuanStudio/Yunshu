"""Compare the streamed-text digests of two spec_round_decomp runs (spec on vs spec off): every stream of every kind must match.

stream_text_compare.py ON.json OFF.json     exits 1 on any mismatch or when no stream was compared
"""

from __future__ import annotations

import json
import sys


def compare(on: dict, off: dict) -> list[str]:
    problems = []
    compared = 0
    for kind, cell in on["kinds"].items():
        if not isinstance(cell, dict) or "streams" not in cell:
            continue
        other = off["kinds"].get(kind, {}).get("streams", [])
        if len(other) != len(cell["streams"]):
            problems.append(f"{kind}: {len(cell['streams'])} streams vs {len(other)}")
            continue
        for i, (a, b) in enumerate(zip(cell["streams"], other, strict=True)):
            compared += 1
            if not a.get("text_sha") or a.get("text_sha") != b.get("text_sha"):
                problems.append(
                    f"{kind}[{i}]: {a.get('text_sha')} != {b.get('text_sha')}"
                )
    if not compared:
        problems.append("nothing compared")
    return problems


def main(argv: list[str]) -> int:
    on, off = (json.load(open(p)) for p in argv[1:3])
    problems = compare(on, off)
    print("IDENTICAL" if not problems else "\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
