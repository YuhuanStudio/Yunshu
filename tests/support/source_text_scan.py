"""Find unit tests that check the implementation's source text instead of running it.

A test counts when its body reads source (``inspect.getsource`` or ``read_text()`` of a path that points into the
package or the repo tree) AND asserts a substring / absence of a substring (``assert "x" in text``). Such a test passes while the
behaviour is broken and fails on a harmless rename. A repo-wide structure guard (no hard-coded paths, import
boundaries) is a legitimate source scan: mark it with a ``# source-scan: <reason>`` comment inside the function.
"""

from __future__ import annotations

import ast
from pathlib import Path

MARK = "# source-scan:"


def offenders(tests_dir: Path) -> set[str]:
    """``<file name>::<test name>`` of every source-text test under ``tests_dir`` (not the marked ones)."""
    found: set[str] = set()
    for f in sorted(tests_dir.glob("test_*.py")):
        text = f.read_text()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if not isinstance(
                fn, ast.FunctionDef | ast.AsyncFunctionDef
            ) or not fn.name.startswith("test_"):
                continue
            body = ast.get_source_segment(text, fn) or ""
            if MARK in body:
                continue
            reads = "inspect.getsource" in body or (
                "read_text()" in body
                and any(k in body for k in ("python/", "yunshu_", "parents["))
            )
            asserts_substring = any(
                isinstance(n, ast.Assert)
                and isinstance(n.test, ast.Compare)
                and any(isinstance(o, ast.In | ast.NotIn) for o in n.test.ops)
                for n in ast.walk(fn)
            )
            if reads and asserts_substring:
                found.add(f"{f.name}::{fn.name}")
    return found
