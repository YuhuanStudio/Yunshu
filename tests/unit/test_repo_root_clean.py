"""The repo root holds no stray dump: a tracked top-level file named only by digits, or ending .log / .jsonl / .out,
is a command's output committed by accident (an ollama /api/show dump named 18996 once was)."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRAY = re.compile(r"^\d+$|.*\.(log|jsonl|out)$")


def stray_names(names):
    return sorted(n for n in names if "/" not in n and STRAY.match(n))


def test_the_matcher_names_the_dumps():
    assert stray_names(
        [
            "18996",
            "run.log",
            "a.jsonl",
            "x.out",
            "README.md",
            "justfile",
            "v1",
            "src/1",
            "a/b.log",
        ]
    ) == [
        "18996",
        "a.jsonl",
        "run.log",
        "x.out",
    ]


def test_no_tracked_top_level_dump():
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    assert stray_names(out) == []
