"""Two tfbench decode cells (arm ON, arm OFF) on one checkpoint, then identity plus speed receipt (RECOVER probes).

  recover_ab_receipt.py --model DIR --out-dir D [--on-env K=V ...] [--off-env K=V ...] [--ctx 1024 8192]

Runs `tfbench.py --part decode --phases cold,warm` once per arm (the harness fails closed when the requested speculative
mode did not engage), compares the text per cell with spec_identity_compare, and prints one RECOVER_AB_RECEIPT line
with identical / problems / mean decode tok/s and TTFT per arm. Exits nonzero on any identity problem.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec_identity_compare as sic  # noqa: E402


def decode_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if d.get("part") == "decode":
            rows.append(d)
    return rows


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def receipt(on_rows: list[dict], off_rows: list[dict], problems: list[str]) -> dict:
    """Pure summary of two arms' decode rows (CPU-testable)."""

    def arm(rows):
        return {
            "cells": len(rows),
            "dec_tps": mean([r.get("dec_tps") for r in rows]),
            "ttft_s": mean([r.get("ttft_s") for r in rows]),
            "turn2_cached": [
                r.get("cached") for r in rows if r.get("phase") == "turn2"
            ],
        }

    return {
        "identical": not problems,
        "problems": problems,
        "on": arm(on_rows),
        "off": arm(off_rows),
    }


def single_problems(rows: list[dict]) -> list[str]:
    """Single-arm mode: the arm must have produced decode rows, each with a decode speed (CPU-testable)."""
    if not rows:
        return ["no decode rows"]
    return [
        f"row without dec_tps: ctx={r.get('ctx')}" for r in rows if not r.get("dec_tps")
    ]


def tfbench_argv(
    model: str, out: Path, env: list[str], ctx: list[int], phases: str = "cold,warm"
) -> list[str]:
    argv = [
        sys.executable,
        str(HERE / "tfbench.py"),
        "--engine",
        "yunshu",
        "--part",
        "decode",
        "--phases",
        phases,
        "--model",
        model,
        "--out",
        str(out),
    ]
    for c in ctx:
        argv += ["--only-ctx", str(c)]
    for kv in env:
        argv += ["--env", kv]
    return argv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--on-env", action="append", default=[])
    ap.add_argument("--off-env", action="append", default=[])
    ap.add_argument(
        "--single", action="store_true", help="run only the ON arm (speed receipt)"
    )
    ap.add_argument("--phases", default="cold,warm")
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 8192])
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, env in (("on", a.on_env), ("off", a.off_env))[: 1 if a.single else 2]:
        paths[name] = out_dir / f"{name}.jsonl"
        paths[name].unlink(missing_ok=True)
        rc = subprocess.call(tfbench_argv(a.model, paths[name], env, a.ctx, a.phases))
        if rc != 0:
            print(f"RECOVER_AB_RECEIPT arm {name} failed rc={rc}", flush=True)
            return 1
    on_rows = decode_rows(paths["on"])
    if a.single:
        problems, off_rows = single_problems(on_rows), []
    else:
        problems = sic.compare(sic.cells(paths["on"]), sic.cells(paths["off"]))
        off_rows = decode_rows(paths["off"])
    r = receipt(on_rows, off_rows, problems)
    print("RECOVER_AB_RECEIPT " + json.dumps(r), flush=True)
    return 0 if r["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
