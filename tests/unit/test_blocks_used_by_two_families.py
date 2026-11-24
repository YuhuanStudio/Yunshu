"""A shared block counts as shared only when at least two arch families import it (EN-131).

``yunshu_engine/blocks`` modules are the shared kernels; a block that only one family imports is a family
implementation filed under the shared path. A family is an arch entry in ``yunshu_engine.arch.registry.ENTRIES`` (its package is
``yunshu_engine/arch/<name>``). The test walks each family's sources with ``ast`` (absolute and relative imports of a block module)
and computes, per block module, the set of families that reference it.

``SINGLE_FAMILY`` lists the blocks that exactly one family uses today (REF-EN-131). The allowlist may only shrink:
a new single-family block fails, and an entry that stops being single-family (or disappears) fails until it is
removed.
"""

from __future__ import annotations

import ast
from pathlib import Path

from yunshu_engine.arch import registry

PY = Path(__file__).resolve().parents[2] / "python"
ENGINE = PY / "yunshu_engine"
BLOCKS = ENGINE / "blocks"
ARCH = ENGINE / "arch"

# block module -> the single family that imports it. Shrink-only: remove an entry once a second family uses it.
SINGLE_FAMILY: dict[str, str] = {
    "kv": "qwen35",
    "window_store": "qwen35",
    # TEMPORARY (lead 11-24): shared infrastructure (kernels and blocks use it) that only qwen35 imports. EXPIRES: remove both
    # entries when the Flash-Next slice of path 1 lands (it owns its attention class through blocks/owned and blocks/decoder).
    "owned": "qwen35",  # remove when the Flash-Next slice lands
    "decoder": "qwen35",  # remove when the Flash-Next slice lands
    "gdn_window": "qwen4",  # qwen35 reaches its install through shared serving_kernels; shrinks when GDN is plan-bound (endgame G2)
}


def _families() -> list[str]:
    return sorted(e.name for e in registry.ENTRIES)


def _block_modules() -> set[str]:
    return {p.stem for p in BLOCKS.glob("*.py") if p.stem != "__init__"}


def _package_parts(path: Path) -> list[str]:
    """Dotted package parts of a module file under python/ (``yunshu_engine/arch/qwen35/x.py`` -> package)."""
    return list(path.relative_to(PY).with_suffix("").parts)[:-1]


def _blocks_imported(path: Path, blocks: set[str]) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[:2] == ["yunshu_engine", "blocks"] and len(parts) > 2:
                    found.add(parts[2])
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or "").split(".") if node.module else []
            if node.level:
                pkg = _package_parts(path)
                base = pkg[: len(pkg) - (node.level - 1)]
                parts = base + parts
            if parts[:2] != ["yunshu_engine", "blocks"]:
                continue
            if len(parts) > 2:
                found.add(parts[2])
            else:
                found.update(alias.name for alias in node.names)
    return found & blocks


def _family_use() -> dict[str, set[str]]:
    blocks = _block_modules()
    use: dict[str, set[str]] = {block: set() for block in blocks}
    for family in _families():
        for source in (ARCH / family).rglob("*.py"):
            for block in _blocks_imported(source, blocks):
                use[block].add(family)
    return use


def test_families_are_discovered_and_use_shared_blocks():
    families = _families()
    assert {"qwen35", "qwen4"} <= set(families), families
    use = _family_use()
    assert "qwen35" in use["attn_chain"] and "qwen4" in use["attn_chain"]


def test_no_new_single_family_block():
    use = _family_use()
    single = {block: next(iter(fams)) for block, fams in use.items() if len(fams) == 1}
    new = {block: fam for block, fam in single.items() if block not in SINGLE_FAMILY}
    assert not new, (
        f"single-family blocks (move to the family or share with a second family): {new}"
    )


def test_allowlist_only_shrinks():
    use = _family_use()
    for block, family in SINGLE_FAMILY.items():
        assert block in use, (
            f"allowlisted block {block!r} no longer exists: delete its entry"
        )
        assert use[block] == {family}, (
            f"allowlisted block {block!r} is now used by {sorted(use[block])}: delete its entry"
        )
