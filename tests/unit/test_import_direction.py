"""Import direction between the packages (AST only; nothing is imported, function-local imports count).

- ``yunshu_engine`` imports no front end (``yunshu_gateway`` / ``yunshu_cli`` / console): it reads the host through
  ``gateway_link``, so the engine is importable and testable alone.
- ``arch/`` (family code) reaches the round driver only through its contract modules, never ``driver`` itself and never a
  ``_``-prefixed name: the driver imports ``arch`` through its layer, so ``arch -> driver`` is a cycle.
- ``round_driver/`` does not import ``batch_runner`` (the runner hosts the driver, not the reverse).
"""

from __future__ import annotations

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python"
ENGINE = PY / "yunshu_engine"

FRONT_ENDS = ("yunshu_gateway", "yunshu_cli", "yunshu_console", "python.yunshu_gateway")
# round_driver modules family code may import: data / contract modules and the layer bindings it implements
ARCH_MAY_IMPORT = {
    "contracts",
    "layer",
    "batch",
    "decode_set",
    "allocate",
    "stage_profile",
    "ngram",
    # the shared emit/commit tail of one speculative round (MS-182): the family drafters feed it
    "spec_round",
    # an adapter binds the layer implementation it names
    "dense",
    "generic",
}


def _imports(path: Path, package: str):
    """(module, names) of every import in ``path``, relative ones resolved against ``package``."""
    tree = ast.parse(path.read_text())
    base = package.split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, []
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                up = base[: len(base) - (node.level - 1)]
                mod = ".".join([*up, *([mod] if mod else [])])
            yield mod, [a.name for a in node.names]


def _package_of(path: Path) -> str:
    rel = path.relative_to(PY).with_suffix("")
    return ".".join(rel.parts[:-1])


def test_the_engine_package_imports_no_front_end():
    bad = sorted(
        f"{p.relative_to(PY)}: {mod}"
        for p in ENGINE.rglob("*.py")
        for mod, _ in _imports(p, _package_of(p))
        if mod.split(".")[0] in FRONT_ENDS or mod.startswith("python.yunshu_gateway")
    )
    assert bad == []


def test_family_code_reaches_the_driver_only_through_its_contracts():
    bad = []
    for p in (ENGINE / "arch").rglob("*.py"):
        for mod, names in _imports(p, _package_of(p)):
            parts = mod.split(".")
            if "round_driver" not in parts:
                continue
            tail = parts[parts.index("round_driver") + 1 :]
            if tail and tail[0] not in ARCH_MAY_IMPORT:
                bad.append(f"{p.relative_to(PY)}: {mod}")
            private = [n for n in names if n.startswith("_")]
            if private:
                bad.append(f"{p.relative_to(PY)}: {mod} imports {private}")
    assert sorted(bad) == []


def test_the_round_driver_does_not_import_the_runner_that_hosts_it():
    bad = sorted(
        f"{p.relative_to(PY)}: {mod}"
        for p in (ENGINE / "round_driver").rglob("*.py")
        for mod, _ in _imports(p, _package_of(p))
        if mod.endswith("batch_runner")
    )
    assert bad == []
