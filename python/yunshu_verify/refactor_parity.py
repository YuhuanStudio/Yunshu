"""``yunshu-verify refactor-parity``: every path a diff removes has a row in PARITY.tsv (master scope rule 2, fail closed).

PARITY.tsv is tab separated with the header ``path  mechanism  lives now in / why not needed  evidence``. A row's ``path`` cell holds one or
more patterns separated by spaces; a pattern is an exact path, a directory prefix ending in ``/``, or an fnmatch glob (``*`` crosses
directories). A path is covered by the first row whose pattern matches AND whose mechanism, destination and evidence cells are all
non-empty: a row with an empty cell does not count. A path that only moved (git sees a rename) keeps its function by construction and
needs no row; a path that is deleted does. Only code and tests are checked (python/, scripts/, tests/, frontend/src/).

Symbol level (``symbols=True``): a function, class or method that disappears from a file that still exists is reported as
``path::qualname`` (``Class.method`` for methods; nested defs inside functions are not tracked). A row covers it with the exact
``path::qualname``, an fnmatch glob (``path::Class.*``, ``path::*``), or a plain row for the whole file. A symbol whose body
(arguments + statements, name ignored) shows up as a symbol anywhere in the files the diff changes only moved or was renamed and needs no row.
"""

from __future__ import annotations

import ast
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
            raise ParityError(
                f"PARITY.tsv line {n}: {len(cells)} cells, want 4 (path, mechanism, destination, evidence)"
            )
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
        # a whole-file row also covers the file's symbols
        file_part = path.split("::", 1)[0]
        if not any(
            matches(p, path) or matches(p, file_part)
            for pats, _ in complete
            for p in pats
        ):
            out.append(path)
    return out


def symbols(source: str) -> dict[str, str]:
    """{qualname: body fingerprint} of the top-level defs / classes and the methods of top-level classes."""
    tree = ast.parse(source)
    out: dict[str, str] = {}

    def fp(node) -> str:
        if isinstance(node, ast.ClassDef):
            return ast.dump(
                ast.Module(
                    body=[
                        n
                        for n in node.body
                        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ],
                    type_ignores=[],
                )
            )
        return (
            ast.dump(node.args)
            + "|"
            + "".join(ast.dump(n) for n in node.body)
            + "|"
            + "".join(ast.dump(d) for d in node.decorator_list)
        )

    def visit(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out[prefix + n.name] = fp(n)
                if isinstance(n, ast.ClassDef):
                    visit(n.body, prefix + n.name + ".")

    visit(tree.body, "")
    return out


def _show(repo: Path, ref: str, path: str) -> str | None:
    r = subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=repo, capture_output=True, text=True
    )
    return r.stdout if r.returncode == 0 else None


def removed_symbols(base: str, cand: str, repo: Path) -> list[str]:
    """``path::qualname`` of every symbol the diff removes from a python file that still exists (moved / renamed bodies excluded)."""
    mb = subprocess.run(
        ["git", "merge-base", base, cand], cwd=repo, capture_output=True, text=True
    )
    if mb.returncode != 0:
        raise ParityError(
            f"git merge-base {base} {cand} failed: {mb.stderr.strip()[:200]}"
        )
    root = mb.stdout.strip()
    r = subprocess.run(
        ["git", "diff", "--name-status", "-M", f"{root}", cand],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise ParityError(f"git diff {root} {cand} failed: {r.stderr.strip()[:200]}")
    pairs: list[
        tuple[str | None, str]
    ] = []  # (old path or None, new path) of changed python files that exist in cand
    for ln in r.stdout.splitlines():
        parts = ln.split("\t")
        st = parts[0][0]
        if st == "M" and parts[1].endswith(".py"):
            pairs.append((parts[1], parts[1]))
        elif st == "R" and parts[2].endswith(".py"):
            pairs.append((parts[1], parts[2]))
        elif st == "A" and parts[1].endswith(".py"):
            pairs.append((None, parts[1]))
    new_syms: dict[str, dict[str, str]] = {}
    for _, new in pairs:
        src = _show(repo, cand, new)
        if src is not None:
            try:
                new_syms[new] = symbols(src)
            except SyntaxError:
                new_syms[new] = {}
    live = {f for d in new_syms.values() for f in d.values()}
    out = []
    for old, new in pairs:
        if old is None or not new.startswith(CHECKED):
            continue
        src = _show(repo, root, old)
        if src is None:
            continue
        try:
            before = symbols(src)
        except SyntaxError:
            continue
        after = new_syms.get(new, {})
        for q, f in before.items():
            if q not in after and f not in live:
                out.append(f"{old}::{q}")
    return out


def removed_paths(base: str, cand: str, repo: Path) -> list[str]:
    """Paths deleted between two refs (renames are moves, not deletions)."""
    r = subprocess.run(
        ["git", "diff", "--name-status", "-M", "--diff-filter=D", f"{base}...{cand}"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise ParityError(f"git diff {base}...{cand} failed: {r.stderr.strip()[:200]}")
    return [
        ln.split("\t", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("D\t")
    ]


def check(
    base: str, cand: str, parity_file: Path, repo: Path, symbols: bool = False
) -> tuple[list[str], int]:
    if not parity_file.is_file():
        raise ParityError(f"parity file not found: {parity_file}")
    rows = load_rows(parity_file.read_text(encoding="utf-8"))
    removed = removed_paths(base, cand, repo)
    if symbols:
        removed = removed + removed_symbols(base, cand, repo)
    return uncovered(removed, rows), len(removed)
