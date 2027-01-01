"""Expand and validate a gate.sh STAGE list against python/yunshu_verify/gate_stages.toml (the one stage table).

``python scripts/release/gate_stages.py "install,soak"`` prints the comma-separated stage names with aliases
expanded; an unknown name, or a stage only `yunshu-verify gate` runs, exits 2 with the valid names on stderr.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

TABLE = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_verify"
    / "gate_stages.toml"
)


def expand(spec: str, table: dict) -> list[str]:
    valid = {n for n, s in table["stage"].items() if s["runner"] in ("both", "sh")}
    out: list[str] = []
    for name in (p.strip() for p in spec.split(",")):
        if not name:
            continue
        names = table["alias"].get(name, [name])
        for n in names:
            if n not in valid:
                raise ValueError(
                    f"unknown gate stage '{n}'; valid: {sorted(valid | set(table['alias']))}"
                )
            if n not in out:
                out.append(n)
    return out


if __name__ == "__main__":
    with open(TABLE, "rb") as fh:
        data = tomllib.load(fh)
    try:
        print(",".join(expand(sys.argv[1] if len(sys.argv) > 1 else "", data)))
    except ValueError as exc:
        print(f"gate.sh: {exc}", file=sys.stderr)
        sys.exit(2)
