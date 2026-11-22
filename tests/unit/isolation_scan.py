"""Static scan for class-level / module-level monkeypatches of shared objects in python/yunshu_engine.

A site is an assignment ``<base>.<attr> = ...`` (or ``setattr(<base>, "attr", ...)``) where ``<base>`` is not ``self``
and looks like a class or module of someone else's: ``cls``, ``*_cls``, ``*Class``, a CamelCase name, ``nn.X``,
``mx.fast``, or a module alias. Key: ``<path under yunshu_engine>::<enclosing function>::<base>.<attr>``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
_CAMEL = re.compile(r"^[A-Z][A-Za-z0-9_]*$")
_CLS = re.compile(
    r"(^|_)(cls|class|klass)$|^cls$|_cls$|^(model|pipeline|gdn|verifier|prefill|layer|lang)_?cls$",
    re.I,
)
_MODULE_ALIAS = {"q35", "q4_lang", "mx", "nn"}
_SKIP_BASES = {"self", "cls._instance", "os", "sys", "logging", "np"}


# setattr(mod, name, fn) on a module object found at run time (a model module, a speculative module) or an instance mark
_INSTANCE_OR_MODULE_NAMES = {"mod", "module", "m"}


def _imported_names(tree: ast.AST) -> set[str]:
    """Lower-case names bound by an import: modules whose attributes are shared by every family."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {(a.asname or a.name.split(".")[0]) for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {(a.asname or a.name) for a in node.names}
    return {n for n in names if n and n[0].islower() and n not in {"annotations", "np"}}


def _base_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        inner = _base_name(node.value)
        return f"{inner}.{node.attr}" if inner else None
    return None


def _shared(base: str) -> bool:
    head = base.split(".")[0]
    if head in _SKIP_BASES or base in _SKIP_BASES:
        return False
    if head in _MODULE_ALIAS:
        return True
    last = base.split(".")[-1]
    return bool(_CLS.search(last) or _CAMEL.match(last) or last.endswith("Class"))


class _Visitor(ast.NodeVisitor):
    def __init__(self, rel: str, imported: set[str]) -> None:
        self.rel, self.stack, self.sites, self.imported = rel, [], set(), imported

    def _fn(self, node) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _fn  # noqa: N815

    def _add(self, base: str | None, attr: str) -> None:
        if base and (
            _shared(base)
            or base.split(".")[0] in self.imported
            or base in _INSTANCE_OR_MODULE_NAMES
        ):
            self.sites.add(
                f"{self.rel}::{self.stack[0] if self.stack else '<module>'}::{base}.{attr}"
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Attribute):
                self._add(_base_name(target.value), target.attr)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            (
                (isinstance(node.func, ast.Name) and node.func.id == "setattr")
                or (  # PatchSet.setattr(obj, "attr", value): the scoped form of the same patch (kernels/patching.py)
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setattr"
                    and len(node.args) >= 3
                )
            )
            and len(node.args) >= 2
        ):
            attr = node.args[1]
            name = (
                attr.value
                if isinstance(attr, ast.Constant) and isinstance(attr.value, str)
                else "<dynamic>"
            )
            self._add(_base_name(node.args[0]), name)
        self.generic_visit(node)


def scan() -> set[str]:
    sites: set[str] = set()
    for path in sorted(PY.rglob("*.py")):
        rel = str(path.relative_to(PY))
        tree = ast.parse(path.read_text())
        visitor = _Visitor(rel, _imported_names(tree))
        visitor.visit(tree)
        sites |= visitor.sites
    return sites
