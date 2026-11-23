"""A script that assigns an attribute the generic hooks module does not define changes nothing
(the assignment creates a fresh module attribute no one reads): the removed ENGAGE_* constants
became the YUNSHU_SPLIT_* settings, and the research scripts must set those."""

import ast
from pathlib import Path

from yunshu_engine.arch.generic import hooks

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _aliases(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "yunshu_engine.arch.generic"
        ):
            names |= {a.asname or a.name for a in node.names if a.name == "hooks"}
    return names


def test_scripts_assign_only_attributes_hooks_defines():
    bad = []
    for path in SCRIPTS.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        aliases = _aliases(tree)
        if not aliases:
            continue
        for node in ast.walk(tree):
            targets = node.targets if isinstance(node, ast.Assign) else []
            for t in targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id in aliases
                    and not hasattr(hooks, t.attr)
                ):
                    bad.append(
                        f"{path.relative_to(SCRIPTS.parent)}:{node.lineno} {t.attr}"
                    )
    assert not bad, bad
