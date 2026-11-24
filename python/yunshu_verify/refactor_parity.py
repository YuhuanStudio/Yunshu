"""``yunshu-verify refactor-parity``: every path a diff removes has a row in PARITY.tsv (master scope rule 2, fail closed).

PARITY.tsv is tab separated with the header ``path  mechanism  lives now in / why not needed  evidence``. A row's ``path`` cell holds one or
more patterns separated by spaces; a pattern is an exact path, a directory prefix ending in ``/``, or an fnmatch glob (``*`` crosses
directories). A path is covered by the first row whose pattern matches AND whose mechanism, destination and evidence cells are all
non-empty: a row with an empty cell does not count. A path that only moved (git sees a rename) keeps its function by construction and
needs no row; a path that is deleted does. Only code and tests are checked (python/, scripts/, tests/, frontend/src/).
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

HEADER = ["path", "mechanism", "lives now in / why not needed", "evidence"]
CHECKED = ("python/", "scripts/", "tests/", "frontend/src/")


class ParityError(Exception):
    pass


def load_rows(text: str) -> list[tuple[list[str], list[str]]]:
    """[(patterns, cells)] of a PARITY.tsv; a malformed header or row raises (fail closed)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0].split("\t")[:4] != HEADER:
        raise ParityError(f"PARITY.tsv header must be {' | '.join(HEADER)}")
    rows = []
    for n, ln in enumerate(lines[1:], 2):
        cells = ln.split("\t")
        if len(cells) < 4:
            raise ParityError(f"PARITY.tsv line {n}: {len(cells)} cells, want 4 (path, mechanism, destination, evidence)")
        rows.append((cells[0].split(), [c.strip() for c in cells[:4]]))
    return rows


def matches(pattern: str, path: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    return path == pattern or fnmatch.fnmatchcase(path, pattern)


def uncovered(removed: list[str], rows: list[tuple[list[str], list[str]]]) -> list[str]:
    complete = [(pats, cells) for pats, cells in rows if all(cells)]
    out = []
    for path in removed:
        if not path.startswith(CHECKED):
            continue
        if not any(matches(p, path) for pats, _ in complete for p in pats):
            out.append(path)
    return out


def removed_paths(base: str, cand: str, repo: Path) -> list[str]:
    """Paths deleted between two refs (renames are moves, not deletions)."""
    r = subprocess.run(
        ["git", "diff", "--name-status", "-M", "--diff-filter=D", f"{base}...{cand}"],
        cwd=repo, capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise ParityError(f"git diff {base}...{cand} failed: {r.stderr.strip()[:200]}")
    return [ln.split("\t", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("D\t")]


def check(base: str, cand: str, parity_file: Path, repo: Path) -> tuple[list[str], int]:
    if not parity_file.is_file():
        raise ParityError(f"parity file not found: {parity_file}")
    rows = load_rows(parity_file.read_text(encoding="utf-8"))
    removed = removed_paths(base, cand, repo)
    return uncovered(removed, rows), len(removed)
