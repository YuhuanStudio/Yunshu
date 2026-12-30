"""Executed CPU test evidence for code no scored request can reach.

The candidate carries the exact function -> pytest node-id table. A passing
file that only mentions a function is insufficient: the selected test must
execute that function's changed lines. Evidence is never reused across trees.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import diffrun

TABLE = Path("python/yunshu_verify/quality_coverage.json")


def load(tree: Path) -> dict[str, list[str]]:
    from . import diffrun

    path = tree / TABLE
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise diffrun.WaiverError(f"{TABLE}: cannot read test registry: {exc}") from exc
    if not isinstance(doc, dict):
        raise diffrun.WaiverError(f"{TABLE}: expected a function-to-tests table")
    for key, tests in doc.items():
        file, sep, name = key.partition(":")
        if not sep or not name or any(c in key for c in "*?["):
            raise diffrun.WaiverError(
                f"{TABLE}: use exact package/file.py:qualified_function: {key}"
            )
        if (
            not (tree / "python" / file)
            .resolve()
            .is_relative_to((tree / "python").resolve())
        ):
            raise diffrun.WaiverError(f"{TABLE}: target outside candidate: {key}")
        source = tree / "python" / file
        if not source.is_file():
            raise diffrun.WaiverError(f"{TABLE}: target file is gone: {key}")
        module = diffrun.Module.parse(source.read_text(), file)
        if (
            name not in module.functions
            and name not in module.classes
            and name not in module.constants
        ):
            raise diffrun.WaiverError(f"{TABLE}: target is not defined: {key}")
        if not isinstance(tests, list) or not tests:
            raise diffrun.WaiverError(f"{TABLE}: no tests for {key}")
        for test in tests:
            if not isinstance(test, str):
                raise diffrun.WaiverError(
                    f"{TABLE}: test node-id is not a string: {key}"
                )
            f, sep, node = test.partition("::")
            if (
                not sep
                or not node
                or not f.startswith("tests/")
                or not (tree / f).is_file()
                or not (tree / f).resolve().is_relative_to((tree / "tests").resolve())
            ):
                raise diffrun.WaiverError(
                    f"{TABLE}: not a candidate test node-id: {test}"
                )
    return doc


def key_of(unit: diffrun.Unit) -> str:
    name = ", ".join(unit.names) if unit.what == "constant" else unit.where
    return f"{unit.file}:{name}"


def _reads_setting(
    tree: Path, names: tuple[str, ...], ran: dict[str, set[int]]
) -> bool:
    """An executed line of some file reads one of these settings by name (``settings.get("YUNSHU_X")``)."""
    for file, lines in ran.items():
        source = (tree / "python" / file).read_text()
        if not any(name in source for name in names):
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("get")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in names
                and lines.intersection(
                    range(node.lineno, (node.end_lineno or node.lineno) + 1)
                )
            ):
                return True
    return False


def _exercised(
    unit: diffrun.Unit,
    lines: set[int],
    tree: Path,
    ran: dict[str, set[int]] | None = None,
) -> bool:
    """``lines``: those of the unit's own file that ran; ``ran``: of every file, for a setting."""
    from . import diffrun

    if unit.what == "constant" and unit.file.endswith("/settings.py"):
        # a registered setting is a call, not a name: it is used where it is read
        return _reads_setting(tree, unit.names, ran or {})
    if unit.what == "constant":
        # An import executing the definition is not a test of its use.
        path = tree / "python" / unit.file
        return any(
            n.lineno in lines and n.id in unit.names and isinstance(n.ctx, ast.Load)
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Name)
        )
    if unit.traceable:
        return any(a <= n <= b for n in lines for a, b in unit.lines)
    # Reordering, signatures, imports, bases: the test must enter the affected
    # function/class, even though line coverage cannot decide its semantics.
    m = diffrun.Module.parse((tree / "python" / unit.file).read_text(), unit.file)
    nodes = [
        fn
        for name, fn in m.functions.items()
        if name == unit.where or name.startswith(unit.where + ".")
    ]
    return any(
        node.lineno < n <= (node.end_lineno or node.lineno)
        for node in nodes
        for n in lines
    )


def check(
    tree: Path, units: list[diffrun.Unit], *, python: str | None = None
) -> tuple[dict[str, str], dict]:
    table = load(tree)
    selected = {key_of(u): table[key_of(u)] for u in units if key_of(u) in table}
    if not selected:
        return {}, {"tests": {}, "covered": {}, "uncovered": []}
    tests = sorted({t for ts in selected.values() for t in ts})
    with tempfile.TemporaryDirectory(prefix="yunshu-quality-tests-") as tmp:
        home = Path(tmp) / "home"
        home.mkdir()
        out = Path(tmp) / "evidence.json"
        env = dict(os.environ, HOME=str(home), PYTHONPATH=str(tree / "python"))
        cmd = [
            str(tree / "scripts/dev/cputest"),
            python or sys.executable,
            str(Path(__file__).resolve()),
            str(out),
            *tests,
        ]
        try:
            p = subprocess.run(
                cmd,
                cwd=tree,
                env=env,
                capture_output=True,
                text=True,
                timeout=200 * len(tests) + 60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {}, {"error": str(exc), "tests": tests}
        if p.returncode or not out.is_file():
            return {}, {
                "error": f"CPU tests exited {p.returncode}",
                "output": (p.stdout + p.stderr)[-6000:],
                "tests": tests,
            }
        got = json.loads(out.read_text())
    covered, uncovered = {}, []
    for unit in units:
        key = key_of(unit)
        if key not in selected:
            continue
        passed = []
        for test in selected[key]:
            variants = [
                doc
                for name, doc in got.items()
                if name == test or name.startswith(test + "[")
            ]
            if variants and all(doc.get("passed") for doc in variants):
                ran: dict[str, set[int]] = {}
                for doc in variants:
                    for file, lines in doc.get("lines", {}).items():
                        ran.setdefault(file, set()).update(lines)
                if _exercised(unit, ran.get(unit.file, set()), tree, ran):
                    passed.append(test)
        if passed:
            covered[unit.label()] = ", ".join(passed)
        else:
            uncovered.append(unit.label())
    return covered, {"tests": got, "covered": covered, "uncovered": uncovered}


class TestEvidence:
    """pytest plugin: retain lines only from tests whose setup/call/teardown pass."""

    def __init__(self, tree: Path):
        self.root = str(tree.resolve() / "python") + "/"
        self.current = None
        self.results: dict = {}
        self.active: dict = {}

    def line(self, code, line):
        if self.current and code.co_filename.startswith(self.root):
            rel = code.co_filename[len(self.root) :]
            self.active.setdefault(rel, set()).add(line)
        return sys.monitoring.DISABLE

    def pytest_runtest_logstart(self, nodeid, location):
        self.current, self.active = nodeid, {}
        sys.monitoring.restart_events()
        self.results[nodeid] = {"passed": True, "called": False, "lines": {}}

    def pytest_runtest_logreport(self, report):
        got = self.results[report.nodeid]
        got["passed"] &= report.passed and not hasattr(report, "wasxfail")
        got["called"] |= report.when == "call" and report.passed

    def pytest_runtest_logfinish(self, nodeid, location):
        got = self.results[nodeid]
        got["passed"] &= got.pop("called")
        got["lines"] = {f: sorted(lines) for f, lines in self.active.items()}
        self.current = None


def main(argv: list[str]) -> int:
    import pytest

    plugin = TestEvidence(Path.cwd())
    m = sys.monitoring
    m.use_tool_id(m.COVERAGE_ID, "yunshu-quality-tests")
    m.register_callback(m.COVERAGE_ID, m.events.LINE, plugin.line)
    m.set_events(m.COVERAGE_ID, m.events.LINE)
    try:
        rc = pytest.main(
            ["-q", "-p", "no:cacheprovider", "--timeout", "200", *argv[1:]],
            plugins=[plugin],
        )
    finally:
        m.set_events(m.COVERAGE_ID, 0)
        m.free_tool_id(m.COVERAGE_ID)
    Path(argv[0]).write_text(json.dumps(plugin.results))
    return int(rc)


if __name__ == "__main__":
    # A script in yunshu_verify must not shadow stdlib queue with our queue.py.
    sys.path.pop(0)
    raise SystemExit(main(sys.argv[1:]))
