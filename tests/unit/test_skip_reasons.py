"""MS-153: the skip budget counts skips, this test says why each one exists: every static skip / skipif / xfail in the test tree names a reason."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def _is_pytest_skip_call(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in ("skip", "skipif", "xfail"):
        owner = f.value
        if (isinstance(owner, ast.Name) and owner.id == "pytest") or (isinstance(owner, ast.Attribute) and owner.attr == "mark"):
            return f.attr
    return None


def _has_reason(call: ast.Call, kind: str) -> bool:
    if any(k.arg == "reason" for k in call.keywords):
        return True
    owner = call.func.value  # type: ignore[attr-defined]
    function_form = isinstance(owner, ast.Name)  # pytest.skip("why") / pytest.xfail("why"): the reason is the first positional
    return function_form and bool(call.args)


def unreasoned(tree: ast.AST) -> list[int]:
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and (kind := _is_pytest_skip_call(n)) and not _has_reason(n, kind)
    ]


def test_the_scanner_sees_a_missing_reason():
    assert unreasoned(ast.parse("import pytest\npytest.skip()\n@pytest.mark.skipif(x)\ndef t(): ...")) == [2, 3]
    ok = "import pytest\npytest.skip('why')\n@pytest.mark.skipif(x, reason='y')\ndef t(): ...\npytest.xfail('z')"
    assert unreasoned(ast.parse(ok)) == []


def test_every_skip_in_the_test_tree_has_a_reason():
    bad = []
    for path in TESTS.rglob("*.py"):
        if path == Path(__file__).resolve():
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        bad += [f"{path.relative_to(TESTS.parent)}:{n}" for n in unreasoned(tree)]
    assert not bad, f"skip / skipif / xfail without a reason: {bad}"
