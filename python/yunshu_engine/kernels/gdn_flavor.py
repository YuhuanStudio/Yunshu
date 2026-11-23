"""Registry of GDN model flavors filled by the arch packages.

Shared kernels ask this registry instead of naming an arch family class or importing an arch.
No mlx import and no ``yunshu_engine.arch`` import here.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class _Flavor:
    gdn_class: str
    verifier_classes: tuple[str, ...]
    module_names: Callable[[str], tuple[str, ...]]


_FLAVORS: dict[str, _Flavor] = {}


def register_flavor(
    name: str,
    *,
    gdn_class: str,
    verifier_classes: tuple[str, ...],
    module_names: Callable[[str], tuple[str, ...]],
) -> None:
    """Register (or re-register) a flavor; re-registration overwrites."""
    _FLAVORS[name] = _Flavor(
        gdn_class=gdn_class,
        verifier_classes=tuple(verifier_classes),
        module_names=module_names,
    )


def module_names(flavor: str, sub: str = "language") -> tuple[str, ...]:
    entry = _FLAVORS.get(flavor)
    if entry is None:
        return ()
    return tuple(entry.module_names(sub))


def is_flavor_module_name(flavor: str, module_name: str, sub: str = "language") -> bool:
    return module_name in module_names(flavor, sub)


def is_flavor_class(flavor: str, cls: Any) -> bool:
    entry = _FLAVORS.get(flavor)
    if entry is None:
        return False
    return cls.__name__ == entry.gdn_class and is_flavor_module_name(
        flavor, cls.__module__
    )


def loaded_modules(flavor: str, sub: str = "language") -> list[ModuleType]:
    """Modules of the flavor that are already imported. Never imports."""
    return [
        m for n in module_names(flavor, sub) if (m := sys.modules.get(n)) is not None
    ]


def gdn_class_name(flavor: str) -> str:
    entry = _FLAVORS.get(flavor)
    return entry.gdn_class if entry is not None else ""


def verifier_class_names(flavor: str) -> tuple[str, ...]:
    entry = _FLAVORS.get(flavor)
    return entry.verifier_classes if entry is not None else ()
