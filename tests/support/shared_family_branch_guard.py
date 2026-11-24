"""Shared helpers of test_family_branch_guard.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import ast
import functools
import importlib.util
import re
from collections import Counter
from pathlib import Path

STEMS = re.compile(
    r"(?<![a-z0-9])(is_flash_next|is_qwen4|qwen4|qwen35|qwen3_5|flashnext|flash_next|gemma|deepseek|llama|mistral|glm)",
    re.IGNORECASE,
)


@functools.cache
def _known_stems_cached() -> frozenset[str]:
    from yunshu_engine.arch import registry

    stems = {t.lower() for e in registry.ENTRIES for t in registry.types_of(e)}
    for mod in ("mlx_vlm.models", "mlx_lm.models"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        for d in spec.submodule_search_locations if spec else ():
            stems |= {
                p.name.lower()
                for p in Path(d).iterdir()
                if p.is_dir() and not p.name.startswith("_") and len(p.name) >= 6
            }
    return frozenset(stems)


def _known_stems() -> set[str]:
    """The stems, computed once per process (the registry and the model directories do not change inside a run)."""
    return set(_known_stems_cached())


@functools.cache
def _stem_rx(stems: frozenset[str]) -> re.Pattern[str] | None:
    """One alternation for ``any(re.search(rf"(?<![a-z0-9]){re.escape(s)}", low) for s in stems)``: the per-name loop
    over hundreds of stems recompiled through the re cache and was this module's cost."""
    if not stems:
        return None
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(s) for s in sorted(stems)) + ")"
    )


def _stem_hit(low: str, stems: set[str] | frozenset[str]) -> bool:
    rx = _stem_rx(frozenset(stems))
    return bool(rx and rx.search(low))


def _scan(path: Path, stems: set[str]) -> Counter[str]:
    return _scan_text(path.read_text(), frozenset(stems))


@functools.cache
def _scan_text(source: str, stems: frozenset[str]) -> Counter[str]:
    """Parsed once per (source, stems): four tests scan the same files. Callers only read the Counter."""
    tree = ast.parse(source)
    docs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
                docs.add(id(body[0].value))
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docs
            and " " not in node.value  # log text is not a branch
        ):
            names.append(node.value)
        for n in names:
            low = n.lower().replace("-", "_").replace(".", "_")
            if STEMS.search(n) or _stem_hit(low, stems):
                found[n] += 1
    return found
