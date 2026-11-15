"""Lazy architecture registry: config ``model_type`` (and ``architectures`` pair) -> arch package.

Entries name a package; it is imported only when asked for (``load``). ``resolve`` is a pure table lookup with
the alias rules: the exact ``model_type``, a ``(model_type, architecture)`` pair, a ``_text`` suffix. A model
type no entry claims resolves to ``None`` (the caller falls back to the structural probe / generic).
Not wired into the engine yet.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType

from ..qwen4_family import QWEN4_MODEL_TYPES


@dataclass(frozen=True)
class ArchEntry:
    name: str  # arch package name under yunshu_engine.arch
    model_types: tuple[str, ...] = ()  # config model_type strings this arch serves
    pairs: tuple[tuple[str, str], ...] = ()  # (model_type, architectures[0]) overrides


# Order matters only for pairs (checked first). generic is the fallback; it also serves the families it declares
# checkpoint aliases for (glm5_next), which it runs through its own upstream forward.
ENTRIES: tuple[ArchEntry, ...] = (
    ArchEntry("qwen35", ("qwen3_5", "qwen3_6", "qwen3_5_moe")),
    ArchEntry("qwen4", QWEN4_MODEL_TYPES),
    ArchEntry("generic", ("glm5_next",)),
    ArchEntry("dense"),  # chosen structurally (dense.supports), claims no model_type
)
FALLBACK = "generic"


def resolve(model_type: str | None, architecture: str | None = None) -> str | None:
    """Name of the arch package for a config, or None when no entry claims it."""
    mt = (model_type or "").lower()
    for e in ENTRIES:
        if (mt, architecture or "") in e.pairs:
            return e.name
    for cand in (mt, mt.removesuffix("_text")):
        for e in ENTRIES:
            if cand and cand in e.model_types:
                return e.name
    return None


def load(name: str) -> ModuleType:
    """Import one arch package (lazily; the registry itself imports none)."""
    if name not in {e.name for e in ENTRIES}:
        raise KeyError(f"unknown architecture {name!r}")
    return importlib.import_module(f"{__package__}.{name}")


def all_blocks() -> dict[str, dict]:
    """Every arch's block declarations (imports each arch package; for reports and tests)."""
    return {e.name: load(e.name).BLOCKS for e in ENTRIES}


def declaration(attr: str, model_type: str | None) -> object | None:
    """``<arch package>.<attr>[model_type]`` of the arch serving ``model_type`` (also tried without a ``_text``
    suffix, as ``resolve`` does); None when no arch claims it or it declares nothing."""
    name = resolve(model_type)
    mt = (model_type or "").lower()
    if name is None:
        return None
    table = getattr(load(name), attr, {})
    return table.get(mt) or table.get(mt.removesuffix("_text"))
