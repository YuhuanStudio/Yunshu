"""Owned modules (MODM post-release row 1): a model module whose class is swapped IN PLACE for a subclass that owns a call.

A wrapper (``blocks/native.BlockedAttention``) is a different object with a different class: name matchers, strict
``type(x) is Class`` gates, class registries and ``lin is q_proj`` identity all see something else. ``owned_class`` builds a
subclass with the SAME ``__name__`` and ``__module__`` (name matchers keep passing), inherits every class-level patch
through the MRO, and keeps the instance (identity, parameters). ``base_class`` maps an owned class back to the model's own
class: every strict class gate and class registry asks it first. ``disown`` puts the base class back (idempotent). The same
pattern already serves ``kernels/hc_tap`` and ``kernels/nax_gather``.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, cast

from ..kernels import install_registry

_CLASSES: dict[tuple[type, type], type] = {}
_base_attr = "_yunshu_owned_base"  # the attribute that names the model's own class on an owned subclass


class ClassSwaps:
    """The in-place class swaps one patching module made: ``swap`` records the module and the class it had, ``restore`` puts
    every class back (newest first, modules that are gone are skipped). One tracker per patching module, registered with
    ``kernels.install_registry`` so ``restore_all`` can undo class swaps like PatchSet patches."""

    def __init__(self) -> None:
        self._items: list[tuple[weakref.ref, type]] = []

    def swap(self, module: Any, cls: type) -> None:
        self._items.append((weakref.ref(module), type(module)))
        module.__class__ = cls

    def active(self) -> bool:
        return any(
            (m := ref()) is not None and type(m) is not original
            for ref, original in self._items
        )

    def restore(self, owner: str | None = None) -> int:
        """Put the classes back (all, or only the modules whose owned class names ``owner`` in ``OWNED_BY``); the number restored."""
        count = 0
        kept: list[tuple[weakref.ref, type]] = []
        for ref, original in reversed(self._items):
            module = ref()
            if module is None:
                continue
            if owner is not None and getattr(type(module), "OWNED_BY", None) != owner:
                kept.append((ref, original))
                continue
            if type(module) is not original:
                module.__class__ = original
                count += 1
        self._items[:] = reversed(kept)
        return count


_SWAPS = ClassSwaps()  # every module ``own`` swapped, for ``release_all``


def base_class(cls: type) -> type:
    """The model's own class: ``cls`` itself unless it is an owned subclass (``owned_class``)."""
    while _base_attr in cls.__dict__:
        cls = cls.__dict__[_base_attr]
    return cls


def is_owned(module: Any) -> bool:
    return _base_attr in type(module).__dict__


def owned_class(base: type, mixin: type) -> type:
    """The subclass of ``base`` (same ``__name__`` / ``__module__``) that adds ``mixin`` in front; cached per pair."""
    base = base_class(base)
    key = (base, mixin)
    cls = _CLASSES.get(key)
    if cls is None:
        cls = _CLASSES[key] = type(
            base.__name__,
            (mixin, base),
            {
                "__module__": base.__module__,
                "__qualname__": base.__qualname__,
                _base_attr: base,
            },
        )
    return cls


def own(module: Any, mixin: type) -> bool:
    """Swap ``module`` to its owned class in place; False when it already is owned by ``mixin`` (idempotent). A module
    owned by ANOTHER mixin raises: re-basing would drop that mixin's overrides silently (``disown`` first)."""
    cls = type(module)
    if is_owned(module):
        if issubclass(cls, mixin):
            return False
        raise ValueError(
            f"{base_class(cls).__name__} is already owned by {[m.__name__ for m in cls.__mro__[: cls.__mro__.index(base_class(cls))]]}; "
            f"disown it before owning it with {mixin.__name__}"
        )
    _SWAPS.swap(module, owned_class(cls, mixin))
    install_registry.touched("blocks.owned")
    return True


def disown(module: Any) -> bool:
    """Put the model's own class back; False when the module was not owned."""
    if not is_owned(module):
        return False
    module.__class__ = base_class(type(module))
    return True


def release_all() -> int:
    """Put the model's own class back on every module ``own`` swapped (engine teardown); the number restored."""
    return _SWAPS.restore()


def release(owner: str) -> int:
    """Put the model's own class back on the modules whose mixin declares ``OWNED_BY == owner`` (the uninstall of the
    patching module that owns with it); modules other patching modules own stay owned. The number restored."""
    return _SWAPS.restore(owner)


install_registry.register(
    "blocks.owned", cast(Callable[[], None], release_all), active=_SWAPS.active
)
