"""Family-keyed data (chat / tool / reasoning formats, preprocessors, engine kinds): the data lives in arch/formats/<kind>.py, engine modules ask here."""

from __future__ import annotations

import importlib
import re
from typing import Any, cast


def _kind(kind: str):
    return importlib.import_module(f"{__name__}.{kind}")


def table(kind: str) -> dict[str, Any]:
    """family or model_type -> value, as declared by arch/formats/<kind>.py (TABLE)."""
    return cast(dict[str, Any], _kind(kind).TABLE)


def hints(kind: str) -> list[tuple[re.Pattern, str]]:
    """Ordered (pattern, key) pairs: the first pattern that matches a model name picks the key (HINTS)."""
    return cast(list[tuple[re.Pattern, str]], _kind(kind).HINTS)


def match(kind: str, name: str | None, default: str | None = None) -> str | None:
    """The key of the first hint matching ``name`` (case as the pattern says), else ``default``."""
    if name:
        for pattern, key in hints(kind):
            if pattern.search(name):
                return key
    return default
