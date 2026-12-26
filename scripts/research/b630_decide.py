"""The B-630 deciding rule over three interleaved rounds of base, A (layer atoms) and B (small steps)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def pooled(rows: list[dict]) -> dict:
    ttft = sorted(t for r in rows for t in r["ttft_ms"])
    return {
        "n": len(ttft),
        "median": ttft[len(ttft) // 2],
        "p90": ttft[min(len(ttft) - 1, int(len(ttft) * 0.9))],
        "worst": ttft[-1],
        "turns": sum(r["background_turns"] for r in rows),
    }


def verdict(base: dict, a: dict, b: dict) -> str:
    if b["p90"] <= 0.75 * a["p90"] and b["turns"] >= 0.6 * base["turns"]:
        return "B"
    if a["p90"] <= 1.1 * base["p90"] and a["turns"] >= 0.85 * base["turns"]:
        return "A"
    return "neither"


def main() -> None:
    root = Path(sys.argv[1])
    arms = {
        arm: pooled(
            [
                json.loads((root / f"{arm}-{i}" / "result.json").read_text())
                for i in (1, 2, 3)
            ]
        )
        for arm in ("base", "A", "B")
    }
    for name, row in arms.items():
        print(name, row)
    print("verdict", verdict(arms["base"], arms["A"], arms["B"]))


if __name__ == "__main__":
    main()
