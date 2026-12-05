"""MS-153: the skip budget counts skips, this test says why each one exists: every static skip / skipif / xfail in the test tree names a reason."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def _is_pytest_skip_call(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in ("skip", "skipif", "xfail"):
        owner = f.value
        if (isinstance(owner, ast.Name) and owner.id == "pytest") or (
            isinstance(owner, ast.Attribute) and owner.attr == "mark"
        ):
            return f.attr
    return None


def _has_reason(call: ast.Call, kind: str) -> bool:
    if any(k.arg == "reason" for k in call.keywords):
        return True
    owner = call.func.value  # type: ignore[attr-defined]
    # pytest.skip("why") / pytest.xfail("why"): the reason is the first positional
    function_form = isinstance(owner, ast.Name)
    return function_form and bool(call.args)


GENERIC = {
    "",
    "skip",
    "skipped",
    "todo",
    "tbd",
    "fixme",
    "xxx",
    "wip",
    "later",
    "temp",
    "temporary",
    "none",
    "n/a",
}


def _reason_node(call: ast.Call, kind: str) -> ast.expr | None:
    for k in call.keywords:
        if k.arg == "reason":
            return k.value
    owner = call.func.value  # type: ignore[attr-defined]
    # pytest.skip("why"): the reason is the first positional
    if isinstance(owner, ast.Name) and call.args:
        return call.args[0]
    return None


def _has_reason(call: ast.Call, kind: str) -> bool:
    return _reason_node(call, kind) is not None


def unreasoned(tree: ast.AST) -> list[int]:
    """Lines of skip / skipif / xfail calls with no reason, or a reason that is a generic word ("skip", "todo")."""
    out = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and (kind := _is_pytest_skip_call(n))):
            continue
        node = _reason_node(n, kind)
        if node is None or (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.strip().lower() in GENERIC
        ):
            out.append(n.lineno)
    return out


def test_the_scanner_sees_a_missing_reason():
    assert unreasoned(
        ast.parse("import pytest\npytest.skip()\n@pytest.mark.skipif(x)\ndef t(): ...")
    ) == [2, 3]
    ok = "import pytest\npytest.skip('why')\n@pytest.mark.skipif(x, reason='y')\ndef t(): ...\npytest.xfail('z')"
    assert unreasoned(ast.parse(ok)) == []


def test_the_scanner_sees_a_generic_reason():
    bad = "import pytest\npytest.skip('skip')\n@pytest.mark.skipif(x, reason='TODO')\ndef t(): ...\npytest.xfail('')"
    assert unreasoned(ast.parse(bad)) == [2, 3, 5]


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
    assert not bad, f"skip / skipif / xfail without a real reason: {bad}"
