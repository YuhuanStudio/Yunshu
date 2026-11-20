"""Extractors: each reads one authoritative source and returns Items. Nothing here is a hand-kept list.

Static readers (ast / json / regex) are preferred so the manifest builds without loading models; the route
table and the CLI tree are read from the live application objects because only they are authoritative.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, cast

from .. import REPO_ROOT


def read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def parse(rel: str) -> ast.Module:
    return ast.parse(read(rel), filename=rel)


def assigned_literal(tree: ast.Module, name: str):
    """The literal value assigned to a module-level `name` (a dict / tuple / list of constants)."""
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        for t in targets:
            if (
                isinstance(t, ast.Name)
                and t.id == name
                and cast("Any", node).value is not None
            ):
                return ast.literal_eval(cast("Any", node).value)
    raise KeyError(name)


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))
