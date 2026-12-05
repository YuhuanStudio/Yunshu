"""arch <-> round_driver are two halves of one layering (family adapters / the generic round loop): neither reaches
the other through an underscore name (``from ..round_driver.x import _y`` / ``from ..arch.x import _y``). The
cross-imports that remain use the public names of the other package only (MS-014)."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
OTHER = {"arch": "round_driver", "round_driver": "arch"}


def _absolute(parts: list[str], node: ast.ImportFrom) -> list[str]:
    mod = node.module.split(".") if node.module else []
    if node.level:
        return parts[: len(parts) - node.level] + mod
    return mod[1:] if mod[:1] == ["yunshu_engine"] else mod


def test_no_private_name_crosses_the_arch_round_driver_boundary():
    offenders = []
    for side, other in OTHER.items():
        for path in (ENGINE / side).rglob("*.py"):
            parts = ["yunshu_engine", *path.relative_to(ENGINE).with_suffix("").parts]
            parts = parts[1:]
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.ImportFrom):
                    continue
                full = _absolute(parts, node)
                if full[:1] != [other]:
                    continue
                names = [*full[1:], *(a.name for a in node.names)]
                if any(n.startswith("_") for n in names):
                    offenders.append(
                        f"{path.relative_to(ENGINE)}:{node.lineno} -> {'.'.join(full)}"
                    )
    assert not offenders, offenders


def test_the_scan_sees_the_known_cross_imports():
    """A scan that finds nothing proves nothing: the adapters do import round_driver names."""
    seen = 0
    for path in (ENGINE / "arch").rglob("*.py"):
        parts = list(path.relative_to(ENGINE).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and _absolute(parts, node)[:1] == [
                "round_driver"
            ]:
                seen += 1
    assert seen > 10
