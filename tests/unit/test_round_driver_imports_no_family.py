"""``round_driver`` does not import a model family (``yunshu_engine.arch.<family>``) except through a shrinking ALLOW.

The round driver is the shared serving path; family code is reached through the registry, the manifest, the
formats and the interfaces. ``registry``, ``manifest``, ``formats`` and ``interfaces`` are the only ``arch``
modules the driver may import. Every other ``yunshu_engine.arch.<name>`` import (module level or nested in a
function, absolute or relative) is a violation. The known sites are listed in ``ALLOW`` with a reason; the
allowlist may only shrink: a new import fails, and an entry whose import is gone fails too until it is deleted.
Design: docs/research/modv2/Q_DESIGN.md (Guard test). The scanner only reads source with ``ast``; nothing is imported.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROUND_DRIVER = (
    Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "round_driver"
)
PACKAGE = ["yunshu_engine", "round_driver"]
ARCH = "yunshu_engine.arch"
ALLOWED_ARCH_MODULES = frozenset({"registry", "manifest", "formats", "interfaces"})

# (file name in round_driver/, resolved module) -> (import count, reason). Counts and entries may only shrink.
ALLOW: dict[tuple[str, str], tuple[int, str]] = {
    ("batch.py", "yunshu_engine.arch.qwen35"): (
        1,
        "tree verify shape and helpers still imported from the 27B family",
    ),
    ("driver.py", "yunshu_engine.arch.qwen35.forward"): (
        1,
        "packed Segment type used by the row driver",
    ),
    ("driver.py", "yunshu_engine.arch.qwen35.kernels.omlx"): (
        1,
        "verify qmm kernel selected by the family (bf16)",
    ),
    ("driver.py", "yunshu_engine.arch.qwen35.kernels.omlx_q4"): (
        1,
        "verify qmm kernel selected by the family (q4)",
    ),
    ("driver.py", "yunshu_engine.arch.qwen35.mtp"): (
        1,
        "MTP head class constructed by the driver",
    ),
    ("driver.py", "yunshu_engine.arch.qwen35"): (
        3,
        "APC window module for DFlash prefix reuse (3 call sites)",
    ),
    ("probe.py", "yunshu_engine.arch.qwen35.forward"): (
        1,
        "probe builds packed Segment rows directly",
    ),
    ("verify.py", "yunshu_engine.arch.qwen35"): (
        1,
        "tree verify module imported by the verify helpers",
    ),
}


def _resolve(level: int, module: str | None) -> str:
    """Absolute dotted module for an import at ``level`` inside the round_driver package (level 0 is absolute)."""
    tail = module.split(".") if module else []
    if level == 0:
        return ".".join(tail)
    base = PACKAGE[: len(PACKAGE) - (level - 1)]
    return ".".join(base + tail)


def _family_module(module: str) -> bool:
    parts = module.split(".")
    return (
        len(parts) >= 3
        and ".".join(parts[:2]) == ARCH
        and parts[2] not in ALLOWED_ARCH_MODULES
    )


def scan(directory: Path = ROUND_DRIVER) -> dict[tuple[str, str], list[int]]:
    """Map ``(file name, module)`` to the line numbers of every import that reaches a family module."""
    found: dict[tuple[str, str], list[int]] = {}

    def add(path: Path, line: int, module: str) -> None:
        found.setdefault((path.name, module), []).append(line)

    for path in sorted(directory.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _family_module(alias.name):
                        add(path, node.lineno, alias.name)
            elif isinstance(node, ast.ImportFrom):
                target = _resolve(node.level, node.module)
                if target == ARCH:
                    # ``from ..arch import qwen35`` names a family as a submodule of the arch package.
                    for alias in node.names:
                        child = f"{ARCH}.{alias.name}"
                        if _family_module(child):
                            add(path, node.lineno, child)
                elif _family_module(target):
                    add(path, node.lineno, target)
    return found


def test_no_family_import_outside_allow() -> None:
    violations = scan()
    new = {
        key: lines
        for key, lines in violations.items()
        if len(lines) > ALLOW.get(key, (0, ""))[0]
    }
    assert not new, (
        "round_driver imports a model family (use the registry/manifest/formats/interfaces, or add a reason "
        f"to ALLOW only with owner review): {new}"
    )


def test_allow_entries_are_still_violations() -> None:
    violations = scan()
    stale = sorted(
        key for key, (n, _) in ALLOW.items() if len(violations.get(key, [])) < n
    )
    assert not stale, (
        f"ALLOW entries no longer imported (delete them so the list shrinks): {stale}"
    )


def test_every_allow_entry_has_a_reason() -> None:
    assert all(reason.strip() for _, reason in ALLOW.values())


def test_mutant_absolute_family_import_is_flagged(tmp_path: Path) -> None:
    pkg = tmp_path / "round_driver"
    pkg.mkdir()
    (pkg / "batch.py").write_text("from yunshu_engine.arch.qwen4 import flashnext\n")
    assert scan(pkg) == {("batch.py", "yunshu_engine.arch.qwen4"): [1]}


def test_mutant_relative_nested_family_import_is_flagged(tmp_path: Path) -> None:
    pkg = tmp_path / "round_driver"
    pkg.mkdir()
    (pkg / "textlm.py").write_text(
        "def build():\n    from ..arch.qwen4 import flashnext\n    return flashnext\n"
    )
    assert scan(pkg) == {("textlm.py", "yunshu_engine.arch.qwen4"): [2]}


def test_mutant_family_as_arch_submodule_is_flagged(tmp_path: Path) -> None:
    pkg = tmp_path / "round_driver"
    pkg.mkdir()
    (pkg / "layer.py").write_text("from ..arch import qwen4, registry\n")
    assert scan(pkg) == {("layer.py", "yunshu_engine.arch.qwen4"): [1]}


def test_safe_arch_modules_are_not_flagged(tmp_path: Path) -> None:
    pkg = tmp_path / "round_driver"
    pkg.mkdir()
    (pkg / "layer.py").write_text(
        "from ..arch import registry as r\n"
        "from ..arch.manifest import caps_view\n"
        "from ..arch import formats\n"
    )
    assert scan(pkg) == {}
