"""The engine package never imports the gateway (the dependency points one way: gateway -> engine)."""

import ast
import pathlib

ENGINE = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _imports_gateway(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else []
        else:
            continue
        if any(n == "yunshu_gateway" or n.startswith("yunshu_gateway.") for n in names):
            lines.append(node.lineno)
    return lines


def test_engine_does_not_import_the_gateway():
    bad = {
        str(p.relative_to(ENGINE)): hits
        for p in ENGINE.rglob("*.py")
        if (hits := _imports_gateway(ast.parse(p.read_text())))
    }
    assert bad == {}, bad


def test_guard_sees_a_gateway_import():
    assert _imports_gateway(
        ast.parse("def f():\n    from yunshu_gateway.x import y\n")
    ) == [2]
    assert _imports_gateway(ast.parse("import yunshu_gateway\n")) == [1]
    assert _imports_gateway(ast.parse("from yunshu_engine import settings\n")) == []
