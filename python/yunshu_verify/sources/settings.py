"""`setting:NAME=value` from settings.REGISTRY: every option times the values worth exercising."""

from __future__ import annotations

import importlib.util
import sys

from .. import REPO_ROOT
from ..items import Item

SRC = "python/yunshu_engine/settings.py"


def _registry():
    # settings.py imports only the standard library; load it by path so the engine package is not imported.
    name = "_yunshu_verify_settings"
    if name in sys.modules:
        return sys.modules[name].REGISTRY
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.REGISTRY


def values_of(s) -> list[str]:
    """bool -> true/false; enum -> its choices; numeric -> default plus declared bounds; anything else -> default."""
    if s.type == "bool":
        return ["true", "false"]
    if s.type == "enum" and s.choices:
        return [str(c) for c in s.choices]
    vals = ["default"]
    if s.type in ("int", "float"):
        if s.minimum is not None:
            vals.append("min")
        if getattr(s, "maximum", None) is not None:
            vals.append("max")
    return vals


def extract() -> list[Item]:
    items = []
    for name, s in sorted(_registry().items()):
        detail = f"{s.category}/{s.stability}/{s.applies}/{s.type}"
        for v in values_of(s):
            facets = (
                ("category", s.category),
                ("stability", s.stability),
                ("applies", s.applies),
                ("type", s.type),
            )
            items.append(
                Item(f"setting:{name}={v}", "setting", SRC, detail, facets=facets)
            )
    return items
