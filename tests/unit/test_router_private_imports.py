"""A router never imports another router's private (``_``-prefixed) names: what two routers share
lives in a public module (``routers/_chat_shared.py``, ``routers/_api_common.py``, ``wire/``)."""

from __future__ import annotations

import ast
import pathlib

ROUTERS = (
    pathlib.Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_gateway"
    / "routers"
)
# Helper modules whose underscore is the module name, not a private symbol.
_SHARED = {"_api_common", "_chat_shared", "_limits"}


def _violations() -> list[str]:
    bad = []
    siblings = {p.stem for p in ROUTERS.glob("*.py")}
    for path in sorted(ROUTERS.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = None
            if node.level == 1 and node.module in siblings:
                target = node.module
            elif node.level == 0 and (node.module or "").startswith(
                "yunshu_gateway.routers."
            ):
                target = node.module.rsplit(".", 1)[1]
            if target is None or target in _SHARED or target == path.stem:
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    bad.append(
                        f"{path.name}:{node.lineno} imports {target}.{alias.name}"
                    )
    return bad


def test_no_router_imports_another_routers_private_names():
    assert _violations() == []


def _defined(path: pathlib.Path) -> set[str]:
    names: set[str] = set()
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names.update(t.id for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    return names


def test_nothing_imports_a_name_a_router_only_re_exports():
    """Request models live in ``wire/parsers`` and auth helpers in ``auth_guard``; a router module
    is imported only for what it defines (so ``from ...routers.chat import ChatCompletionRequest``
    cannot come back)."""
    root = ROUTERS.parents[2]
    defined = {p.stem: _defined(p) for p in ROUTERS.glob("*.py")}
    bad = []
    for base in (root / "python", root / "tests", root / "scripts"):
        for path in base.rglob("*.py"):
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                parts = node.module.split(".")
                if len(parts) >= 2 and parts[-2] == "routers" and parts[-1] in defined:
                    target = parts[-1]
                elif (
                    node.level == 1
                    and node.module in defined
                    and ROUTERS in path.parents
                ):
                    target = node.module
                else:
                    continue
                bad += [
                    f"{path.relative_to(root)}:{node.lineno} {target}.{a.name}"
                    for a in node.names
                    if a.name not in defined[target]
                ]
    assert bad == []
