"""Owned modules (MODM post-release row 1): a model module whose class is swapped IN PLACE for a subclass that owns a call.

A wrapper (``blocks/native.BlockedAttention``) is a different object with a different class: name matchers, strict
``type(x) is Class`` gates, class registries and ``lin is q_proj`` identity all see something else. ``owned_class`` builds a
subclass with the SAME ``__name__`` and ``__module__`` (name matchers keep passing), inherits every class-level patch
through the MRO, and keeps the instance (identity, parameters). ``base_class`` maps an owned class back to the model's own
class: every strict class gate and class registry asks it first. ``disown`` puts the base class back (idempotent). The same
pattern already serves ``kernels/hc_tap`` and ``kernels/nax_gather``.
"""

from __future__ import annotations

from typing import Any

_CLASSES: dict[tuple[type, type], type] = {}
_base_attr = "_yunshu_owned_base"  # the attribute that names the model's own class on an owned subclass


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
            {"__module__": base.__module__, "__qualname__": base.__qualname__, _base_attr: base},
        )
    return cls


def own(module: Any, mixin: type) -> bool:
    """Swap ``module`` to its owned class in place; False when it already is owned by ``mixin`` (idempotent)."""
    cls = type(module)
    if is_owned(module) and issubclass(cls, mixin):
        return False
    module.__class__ = owned_class(cls, mixin)
    return True


def disown(module: Any) -> bool:
    """Put the model's own class back; False when the module was not owned."""
    if not is_owned(module):
        return False
    module.__class__ = base_class(type(module))
    return True
