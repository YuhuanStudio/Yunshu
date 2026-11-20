"""``yunshu-verify preflight``: do the changed Python modules have a unit test? (CPU only, runs nothing.)

The old harness ran this inside every A/B and then ran the related test files; the unit suites run on the helper Mac or the CPU
(``scripts/dev/m3run``), so only the mapping stays: changed files between two commits, the tests that touch them (changed test
files, tests named after the module stem, tests that import or mention its dotted path or stem), and the changed ``python/``
modules that no test maps to and the allowlist does not excuse. An allowlist entry without a path or a reason is an error.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from . import PACKAGE_DIR, REPO_ROOT

ALLOWLIST = PACKAGE_DIR / "preflight_allowlist.txt"


def git(*args: str, cwd: Path | str | None = None) -> str:
    r = subprocess.run(
        ["git", *args], cwd=str(cwd or REPO_ROOT), capture_output=True, text=True
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


def changed_files(
    base_commit: str, cand_commit: str, tree: Path, dirty: bool = False
) -> list[str]:
    if dirty:
        out = git("diff", "--name-only", base_commit, cwd=tree)
        extra = git("ls-files", "--others", "--exclude-standard", cwd=tree)
        return sorted({x for x in (out + "\n" + extra).splitlines() if x})
    if base_commit == cand_commit:
        return []
    return sorted(
        x
        for x in git(
            "diff", "--name-only", f"{base_commit}..{cand_commit}", cwd=tree
        ).splitlines()
        if x
    )


def related_tests(files: list[str], tree: Path) -> list[str]:
    """Map changed files to the unit tests that touch them: changed test files, tests named
    after the module stem, and tests that import / mention the dotted module path or its stem."""
    tests_dir = tree / "tests"
    all_tests = sorted(tests_dir.rglob("test_*.py")) if tests_dir.exists() else []
    texts: dict[Path, str] = {}

    def text(p: Path) -> str:
        if p not in texts:
            texts[p] = p.read_text(errors="replace")
        return texts[p]

    found: set[str] = set()
    for f in files:
        if not f.endswith(".py"):
            continue
        fp = Path(f)
        if fp.name.startswith("test_") and (tree / f).exists():
            # only the unit suite: agentbench task fixtures (scripts/research/agentic/tasks/
            # */hidden/test_*.py) run inside their task, not under pytest here
            if fp.parts[0] == "tests":
                found.add(f)
            continue
        if fp.parts[0] not in ("python", "scripts"):
            continue
        stem = fp.stem
        if stem in ("__init__", "__main__"):
            stem = fp.parent.name
        parts = list(fp.with_suffix("").parts)
        if parts[0] == "python":
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        dotted = ".".join(parts)
        pat = re.compile(r"\b" + re.escape(stem) + r"\b")
        for t in all_tests:
            rel = str(t.relative_to(tree))
            if t.stem.startswith("test_" + stem) or (dotted and dotted in text(t)):
                found.add(rel)
            elif pat.search(text(t)):
                # the stem is mentioned: only count real references (import lines
                # or path strings), not prose
                ref = (
                    rf"(from\s+[\w.]*\b{stem}\b|import\s+[\w., ]*\b{stem}\b"
                    rf"|[/\"']{stem}(\.py)?[/\"'])"
                )
                if re.search(ref, text(t)):
                    found.add(rel)
    return sorted(found)


# Changed python/ modules that may lack a unit test: "path  # reason" per line (row HARN 313).


def load_allowlist(tree: Path | None = None) -> dict[str, str]:
    """path -> reason. An entry without a path or a reason is an error (the gate fails closed)."""
    p = (tree / "python/yunshu_verify/preflight_allowlist.txt") if tree else ALLOWLIST
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    for n, raw in enumerate(p.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        path, _, reason = line.partition("#")
        path, reason = path.strip(), reason.strip()
        if not path or not reason:
            raise ValueError(f"{p.name}:{n}: entry needs a path and a '# reason'")
        out[path] = reason
    return out


def unmapped_python_files(
    files: list[str], tree: Path, allowlist: dict[str, str] | None = None
) -> list[str]:
    """Changed python/ modules that no unit test maps to and that are not allowlisted."""
    allow = allowlist or {}
    bad = []
    for f in files:
        if not (f.startswith("python/") and f.endswith(".py")):
            continue
        if f in allow or not (tree / f).exists() or Path(f).name == "__init__.py":
            continue  # a package marker has no logic to test
        if not related_tests([f], tree):
            bad.append(f)
    return sorted(bad)


def run(base: str, cand: str, tree: Path | None = None) -> tuple[int, list[str]]:
    """The report lines and the exit code (0 clean, 1 an unmapped module) of a base..candidate range, in ``tree`` (default: this checkout)."""
    tree = tree or REPO_ROOT
    b = git("rev-parse", "--verify", base + "^{commit}", cwd=tree)
    c = git("rev-parse", "--verify", cand + "^{commit}", cwd=tree)
    files = changed_files(b, c, tree)
    tests = related_tests(files, tree)
    bad = unmapped_python_files(
        files,
        tree,
        load_allowlist(
            tree
            if (tree / "python/yunshu_verify/preflight_allowlist.txt").exists()
            else None
        ),
    )
    lines = [f"{len(files)} changed files, {len(tests)} related test files"]
    lines += [f"  related: {t}" for t in tests]
    lines += [
        f"  UNMAPPED: {f} (no unit test maps to it; add one or an allowlist entry with a reason)"
        for f in bad
    ]
    return (1 if bad else 0), lines
