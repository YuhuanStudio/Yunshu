"""A scripts/research file cited from python/ (docstrings, verify specs, path matrix) must exist: a cited probe that was
deleted leaves a reader chasing a path. python/yunshu_verify/deleted_tools.toml lists the deleted ones on purpose."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CITE = re.compile(r"scripts/research/[A-Za-z0-9_./-]+\.(?:py|sh|toml|json|mm)")


def test_cited_research_scripts_exist():
    files = subprocess.run(
        ["git", "ls-files", "python"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    missing = {}
    for f in files:
        if f.endswith("deleted_tools.toml") or not f.endswith(
            (".py", ".toml", ".json")
        ):
            continue
        for cite in set(CITE.findall((REPO / f).read_text(errors="ignore"))):
            if not (REPO / cite).exists():
                missing.setdefault(cite, []).append(f)
    assert not missing, missing
