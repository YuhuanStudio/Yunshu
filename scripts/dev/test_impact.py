#!/usr/bin/env python3
"""Test-impact fast lane: the test files a change can affect, from a static import graph (the merge gate stays the full suite).

    python scripts/dev/test_impact.py [--base REF] [--files a b ...] [--list | --run]

A change is the committed diff against ``--base`` (default: the merge-base with main) plus uncommitted and untracked files, or ``--files``.
  * a changed ``.py`` file selects every test file whose transitive import closure contains it (imports anywhere in the file, lazy ones
    included; relative imports resolved);
  * a changed non-Python file under a package directory selects the tests that import any module of that package (the code loads its
    data: specs, catalogs); elsewhere, the tests whose source names the file (path or basename);
  * tests that scan the repository (``rglob`` / ``os.walk`` / ``glob.glob``: guards) run whenever a Python file changed;
  * a change to conftest / pyproject / lock files, or a file nothing refers to that is not documentation, selects the FULL suite (stated).
``--names`` is the short list to run before a merge: of those files, the ones that also use or FAKE a name the change touches (a changed,
added or removed definition, or an attribute / call the changed code starts or stops using: a stand-in for the old name is what breaks).
It is a first pass, not the gate: a test that reaches the change without naming anything in it is only in the full list.
The parsed imports are cached per file (mtime, size) under the git directory, so a second query parses only what changed.
Output is file paths relative to the repository root, one per line (``--list``), or a ready ``pytest -q -n 12 --dist worksteal`` command (``--run``)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIRS = ("python", "scripts", "tests")
TEST_DIR = "tests/unit"
FULL_TRIGGERS = (
    "tests/conftest.py",
    "tests/unit/conftest.py",
    "pyproject.toml",
    "uv.lock",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
)
DOC_SUFFIXES = (".md", ".txt", ".rst")
SCAN_RE = re.compile(r"\.rglob\(|os\.walk\(|glob\.glob\(|\.glob\(")
CACHE_NAME = "yunshu-test-impact"
PATH_RE = re.compile(
    r"[A-Za-z0-9_./-]+\.py\b"
)  # a source named by path in a string: importlib / subprocess / Path(...).read_text
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{7,}")
BARE_RE = re.compile(
    r"(?:[A-Za-z0-9_-]+/)+[A-Za-z0-9_-]+(?![A-Za-z0-9_./-])"
)  # a path without an extension
CACHE_VERSION = 3  # bump when the parsed fields change: an old cache entry must not hide a new dependency kind
PYTEST = (
    "python -m pytest -q " + "-n 12 --dist worksteal"
)  # the command m3run runs (the M5 never runs xdist: scripts/dev/m3run)


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout


def py_files(root: Path) -> list[str]:
    out: list[str] = []
    for d in SRC_DIRS:
        for dirpath, dirnames, files in os.walk(root / d):
            dirnames[:] = [
                x
                for x in dirnames
                if x not in ("__pycache__", ".venv", "node_modules")
                and not x.startswith(".")
            ]
            out += [
                os.path.relpath(os.path.join(dirpath, f), root)
                for f in files
                if f.endswith(".py")
            ]
    return sorted(out)


def module_names(rel: str) -> list[str]:
    """The dotted names a file can be imported as: from python/ (the package roots), from the repository root, from its own directory."""
    p = Path(rel)
    stem = p.with_suffix("")
    parts = list(stem.parts)
    names = []
    for strip in ("python", ""):
        if strip and parts[0] != strip:
            continue
        sub = parts[1:] if strip else parts
        if sub and sub[-1] == "__init__":
            sub = sub[:-1]
        if sub:
            names.append(".".join(sub))
    if p.name != "__init__.py":
        names.append(
            p.stem
        )  # `sys.path.insert(0, dir)` then `import foo` (scripts, sibling test helpers)
    return names


def raw_imports(path: Path, rel: str) -> list[str]:
    """Absolute dotted candidates imported anywhere in the file (a ``from a import b`` yields a and a.b)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    pkg = list(Path(rel).with_suffix("").parts)
    if pkg and pkg[0] == "python":
        pkg = pkg[1:]
    is_init = Path(rel).name == "__init__.py"
    pkg_parts = pkg if is_init else pkg[:-1]
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                up = (
                    pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    if node.level > 1
                    else pkg_parts
                )
                base = ".".join([*up, *(node.module.split(".") if node.module else [])])
            else:
                base = node.module or ""
            if base:
                out.append(base)
            out += [
                f"{base}.{a.name}" if base else a.name
                for a in node.names
                if a.name != "*"
            ]
    return out


class Graph:
    def __init__(self, root: Path, cache_path: Path | None = None):
        self.root = root
        self.files = py_files(root)
        self.by_module: dict[
            str, list[str]
        ] = {}  # a bare name (`import gpuq` after a sys.path insert) can name several files: all are dependencies
        for rel in self.files:
            for name in module_names(rel):
                self.by_module.setdefault(name, [])
                if rel not in self.by_module[name]:
                    self.by_module[name].append(rel)
        self.by_path: dict[str, str] = {}
        for rel in self.files:
            self.by_path.setdefault(rel, rel)
            parts = rel.split("/")
            for i in range(1, len(parts)):
                self.by_path.setdefault(
                    "/".join(parts[i:]), rel
                )  # `scripts/research/x.py`, `research/x.py`, `x.py` all name the file
        stems: dict[str, list[str]] = {}
        for rel in self.files:
            if not rel.startswith(TEST_DIR + "/"):
                stems.setdefault(Path(rel).stem, []).append(rel)
        self.by_stem = {
            k: v[0]
            for k, v in stems.items()
            if len(k) >= 8 and len(v) == 1 and k != "__init__"
        }  # unambiguous, long enough to mean the module
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path and cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except (OSError, ValueError):
                self.cache = {}
        self.parsed = 0
        self.deps: dict[str, set[str]] = {}
        dirty = False
        for rel in self.files:
            st = (root / rel).stat()
            key = [st.st_mtime_ns, st.st_size]
            ent = self.cache.get(rel)
            if not ent or ent["key"] != key or ent.get("v") != CACHE_VERSION:
                text = (root / rel).read_text(encoding="utf-8", errors="replace")
                ent = {
                    "key": key,
                    "v": CACHE_VERSION,
                    "imports": raw_imports(root / rel, rel),
                    "scan": bool(SCAN_RE.search(text)),
                    "paths": sorted(set(PATH_RE.findall(text)) - {Path(rel).name}),
                    "words": sorted(set(WORD_RE.findall(text)))
                    if rel.startswith(TEST_DIR + "/")
                    else [],
                    "bare": sorted(set(BARE_RE.findall(text)))
                    if rel.startswith(TEST_DIR + "/")
                    else [],
                }
                self.cache[rel] = ent
                self.parsed += 1
                dirty = True
            self.deps[rel] = {
                f for m in ent["imports"] for f in self.by_module.get(m, ())
            } - {rel}
            if rel.startswith(TEST_DIR + "/"):
                for tok in ent.get("paths", ()):
                    hit = self.by_path.get(tok)
                    if hit:
                        self.deps[rel].add(hit)
                for tok in ent.get(
                    "bare", ()
                ):  # `scripts/dev/gpuq` runs scripts/dev/gpuq.py: an extensionless script path names its .py
                    hit = self.by_path.get(tok + ".py")
                    if hit:
                        self.deps[rel].add(hit)
                for word in ent.get(
                    "words", ()
                ):  # a long module name used as a word (an importlib name, a string, a mock target)
                    hit = self.by_stem.get(word)
                    if hit:
                        self.deps[rel].add(hit)
        if cache_path and dirty:
            cache_path.write_text(
                json.dumps({k: v for k, v in self.cache.items() if k in self.deps})
            )

    def closure(self, rel: str) -> set[str]:
        seen, stack = {rel}, [rel]
        while stack:
            for d in self.deps.get(stack.pop(), ()):
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def tests(self) -> list[str]:
        return [
            f
            for f in self.files
            if f.startswith(TEST_DIR + "/") and Path(f).name.startswith("test_")
        ]

    def scans(self, rel: str) -> bool:
        return bool(self.cache.get(rel, {}).get("scan"))


def package_of(rel: str) -> str | None:
    """The top-level package directory of a file under python/ (``python/yunshu_verify``)."""
    parts = Path(rel).parts
    return "/".join(parts[:2]) if len(parts) > 2 and parts[0] == "python" else None


def impacted(graph: Graph, changed: list[str]) -> tuple[list[str] | None, str]:
    """(test files, reason); ``None`` means the full suite."""
    tests = graph.tests()
    closures = {t: graph.closure(t) for t in tests}
    chosen: set[str] = set()
    py_changed = False
    for f in changed:
        if f in FULL_TRIGGERS or Path(f).name == "conftest.py":
            return None, f"{f} changed (it can affect every test)"
        if f.endswith(".py"):
            py_changed = True
            if f not in graph.deps:
                continue  # deleted: the files that imported it changed too, or the full suite finds it
            chosen |= {t for t, c in closures.items() if f in c}
            continue
        pkg = package_of(f)
        hit: set[str] = set()
        if pkg:
            members = {m for m in graph.files if m.startswith(pkg + "/")}
            hit = {t for t, c in closures.items() if c & members}
        base = Path(f).name
        named = {
            t
            for t in tests
            if (f in (txt := (graph.root / t).read_text(errors="replace")))
            or (len(base) >= 6 and base in txt)
        }
        hit |= named
        if (
            not hit
            and not f.endswith(DOC_SUFFIXES)
            and not f.startswith(("docs/", "frontend/"))
        ):
            return None, f"{f} changed and nothing refers to it"
        chosen |= hit
    if py_changed:
        chosen |= {t for t in tests if graph.scans(t)}
    return sorted(chosen), ""


def changed_files(root: Path, base: str | None) -> list[str]:
    base = base or git(root, "merge-base", "HEAD", "main").strip()
    out = set(git(root, "diff", "--name-only", f"{base}...HEAD").split())
    out |= set(git(root, "diff", "--name-only", "HEAD").split())
    out |= set(git(root, "ls-files", "--others", "--exclude-standard").split())
    return sorted(out)


def retro(root: Path, n: int, ref: str = "main") -> dict:
    """Replay the last ``n`` commits that changed both source and tests: was each changed test file selected from the source changes alone?
    A commit whose test was not selected is a bug the fast lane would have let through (the commit's own test is the oracle)."""
    g = Graph(root, cache_file(root))
    shas = git(root, "log", "--no-merges", "--format=%h", f"-n{n * 6}", ref).split()
    rows, missed = [], []
    for sha in shas:
        files = git(
            root, "diff-tree", "--no-commit-id", "--name-only", "-r", sha
        ).split()
        tests = [
            f
            for f in files
            if f.startswith(TEST_DIR + "/")
            and Path(f).name.startswith("test_")
            and (root / f).exists()
        ]
        src = [
            f
            for f in files
            if f not in tests and (f.startswith(("python/", "scripts/")))
        ]
        if not tests or not src:
            continue
        sel, _ = impacted(g, src)
        hit = sel is None or all(t in sel for t in tests)
        rows.append(
            {"sha": sha, "tests": len(tests), "selected_all": hit, "full": sel is None}
        )
        if not hit:
            missed.append(
                {"sha": sha, "missing": [t for t in tests if t not in (sel or [])][:5]}
            )
        if len(rows) >= n:
            break
    return {
        "commits": len(rows),
        "selected": sum(r["selected_all"] for r in rows),
        "full_suite": sum(r["full"] for r in rows),
        "missed": missed,
    }


def definitions(source: str) -> dict[str, tuple[str, set[str]]]:
    """qualified name -> (dump of the definition without its nested ones, names it reads) for functions, classes and module globals."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out: dict[str, tuple[str, set[str]]] = {}

    def used(nodes) -> set[str]:
        found: set[str] = set()
        for root in nodes:
            for n in ast.walk(root):
                if isinstance(n, ast.Attribute):
                    found.add(n.attr)
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                    found.add(n.func.id)
                    if n.func.id in ("getattr", "hasattr") and len(n.args) > 1:
                        arg = n.args[1]
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            found.add(arg.value)
        return found

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + node.name] = (ast.dump(node), used([node]))
            elif isinstance(node, ast.ClassDef):
                own = [
                    n
                    for n in node.body
                    if not isinstance(
                        n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                ]
                head = [*node.bases, *node.decorator_list, *own]
                out[prefix + node.name] = (
                    "".join(ast.dump(n) for n in head),
                    used(head),
                )
                walk(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for t in targets:
                    if isinstance(t, ast.Name):
                        out[prefix + t.id] = (ast.dump(node), used([node]))
            elif isinstance(node, (ast.If, ast.Try)):
                walk(node.body, prefix)

    walk(tree.body, "")
    return out


def changed_names(old: str, new: str) -> set[str]:
    a, b = definitions(old), definitions(new)
    names: set[str] = set()
    for qual in a.keys() | b.keys():
        before, after = a.get(qual), b.get(qual)
        if before and after and before[0] == after[0]:
            continue
        parts = qual.split(".")
        # a changed __init__ / __call__ is reached through its class
        names.add(
            parts[-2] if len(parts) > 1 and parts[-1].startswith("__") else parts[-1]
        )
        if before and after:
            names |= before[1] ^ after[1]
    return {n for n in names if len(n) > 2 and not n.startswith("__")}


def names_in(source: str) -> set[str]:
    """Every name a test can use or stand in for: references, attributes, defs, keywords, and identifiers inside strings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
        elif isinstance(n, ast.alias):
            out.update(n.name.split("."))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            if len(n.value) < 200 and all(c.isidentifier() for c in n.value.split(".")):
                out.update(n.value.split("."))
    return out


def by_names(
    graph: Graph,
    selected: list[str] | None,
    changed: list[str],
    old_source,
    common: float = 0.08,
) -> dict[str, list[str]]:
    """test file -> the touched names it uses, among ``selected`` (None: every test). A name more than ``common`` of all test files
    use says nothing about one of them and is dropped. A changed test file is always listed."""
    names: set[str] = set()
    for f in changed:
        if not f.endswith(".py") or f.startswith("tests/"):
            continue
        path = graph.root / f
        new = path.read_text(errors="replace") if path.exists() else ""
        names |= changed_names(old_source(f), new)
    tests = graph.tests()
    uses = {
        t: names_in((graph.root / t).read_text(errors="replace")) & names for t in tests
    }
    limit = max(3, int(common * len(tests)))
    rare = {n for n in names if sum(n in u for u in uses.values()) <= limit}
    pool = set(tests if selected is None else selected)
    out = {t: sorted(uses[t] & rare) for t in pool if uses.get(t, set()) & rare}
    for f in changed:
        if f in uses:
            out.setdefault(f, ["(changed)"])
    return dict(sorted(out.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def source_at(root: Path, ref: str):
    def read(rel: str) -> str:
        r = subprocess.run(
            ["git", "-C", str(root), "show", f"{ref}:{rel}"],
            capture_output=True,
            text=True,
        )
        return r.stdout if r.returncode == 0 else ""

    return read


def cache_file(root: Path) -> Path:
    gd = Path(git(root, "rev-parse", "--git-common-dir").strip())
    return (
        (gd if gd.is_absolute() else root / gd)
        / f"{CACHE_NAME}-{hashlib.sha1(str(root.resolve()).encode()).hexdigest()[:8]}.json"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument(
        "--run",
        action="store_true",
        help="print the pytest command (full suite when the change cannot be bounded)",
    )
    ap.add_argument(
        "--names",
        action="store_true",
        help="list only the tests that use or fake a touched name (with the names)",
    )
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument(
        "--retro",
        type=int,
        metavar="N",
        help="replay the last N source+test commits and list the ones whose test was not selected",
    )
    a = ap.parse_args(argv)
    if a.retro:
        print(json.dumps(retro(a.root, a.retro), indent=1))
        return 0
    g = Graph(a.root, cache_file(a.root))
    changed = a.files if a.files is not None else changed_files(a.root, a.base)
    sel, why = impacted(g, changed)
    total = len(g.tests())
    if a.names:
        base = a.base or git(a.root, "merge-base", "HEAD", "main").strip()
        found = by_names(g, sel, changed, source_at(a.root, base))
        print(
            f"# {len(found)} of {total} test files use a touched name", file=sys.stderr
        )
        for test, names in found.items():
            print(f"{test}  # {' '.join(names[:8])}")
        return 0
    full = sel is None
    if sel is None:
        print(f"# full suite: {why}", file=sys.stderr)
        sel = []
    else:
        print(
            f"# {len(sel)} of {total} test files (parsed {g.parsed} of {len(g.files)} sources)",
            file=sys.stderr,
        )
    if a.run:
        if full:
            print(PYTEST + " tests/unit")
        elif sel:
            print(PYTEST + " " + " ".join(sel))
        else:
            print("# no test is affected")
    elif a.list or not a.run:
        print("\n".join(sel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
