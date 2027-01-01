"""Owned modules (MODM post-release row 1): a model module whose class is swapped IN PLACE for a subclass that owns a call.

A wrapper (``blocks/native.BlockedAttention``) is a different object with a different class: name matchers, strict
``type(x) is Class`` gates, class registries and ``lin is q_proj`` identity all see something else. ``owned_class`` builds a
subclass with the SAME ``__name__`` and ``__module__`` (name matchers keep passing), inherits every class-level patch
through the MRO, and keeps the instance (identity, parameters). ``base_class`` maps an owned class back to the model's own
class: every strict class gate and class registry asks it first. ``disown`` puts the base class back (idempotent). The same
pattern already serves ``kernels/hc_tap``.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, cast

from ..kernels import install_registry

_derived_attr = "_yunshu_derived"  # the subclasses made of a class, kept on it
_binding_attr = "_yunshu_binding_base"
_bridge_attr = "_yunshu_bridge"  # a class ``bind_globals`` made, for one module
_shared_attr = "_yunshu_shared"  # a binding class several modules have: read, never written for one of them
_made_attr = "_yunshu_shared_classes"  # those made of a class, kept on it
_base_attr = "_yunshu_owned_base"  # the attribute that names the model's own class on an owned subclass
_bound_attr = (
    "_yunshu_bound"  # the names ``bind_globals`` has bound on a class, and to what
)


class ClassSwaps:
    """The in-place class swaps one patching module made: ``swap`` records the module and the class it had, ``restore`` puts
    every class back (newest first, modules that are gone are skipped). One tracker per patching module, registered with
    ``kernels.install_registry`` so ``restore_all`` can undo class swaps like PatchSet patches."""

    def __init__(self) -> None:
        self._items: list[tuple[weakref.ref, weakref.ref[type]]] = []

    def swap(self, module: Any, cls: type) -> None:
        self._items.append((weakref.ref(module), weakref.ref(type(module))))
        module.__class__ = cls

    def active(self) -> bool:
        return any(
            (m := ref()) is not None and type(m) is not original()
            for ref, original in self._items
        )

    def restore(self, owner: str | None = None) -> int:
        """Put the classes back (all, or only the modules whose owned class names ``owner`` in ``OWNED_BY``); the number restored."""
        count = 0
        kept: list[tuple[weakref.ref, weakref.ref[type]]] = []
        for ref, original in reversed(self._items):
            module = ref()
            original_class = original()
            if module is None or original_class is None:
                continue
            if owner is not None and getattr(type(module), "OWNED_BY", None) != owner:
                kept.append((ref, original))
                continue
            if type(module) is not original_class:
                module.__class__ = original_class
                count += 1
        self._items[:] = reversed(kept)
        return count


_SWAPS = ClassSwaps()  # every module ``own`` swapped, for ``release_all``


def base_class(cls: type) -> type:
    """The model's own class: ``cls`` itself unless it is an owned subclass (``owned_class``)."""
    while _base_attr in cls.__dict__ or _binding_attr in cls.__dict__:
        cls = cls.__dict__.get(_base_attr, cls.__dict__.get(_binding_attr))
    return cls


def unbound_class(cls: type) -> type:
    """``cls`` without this file's per-instance method tables (an owned subclass stays): what an exact class gate asks."""
    while _binding_attr in cls.__dict__:
        cls = cls.__dict__[_binding_attr]
    return cls


def is_owned(module: Any) -> bool:
    return any(_base_attr in cls.__dict__ for cls in type(module).__mro__)


def derived_class(
    base: type, mixin: type, *, name: str | None = None, namespace: dict | None = None
) -> type:
    """The one subclass of ``base`` with ``mixin`` in front, under ``base``'s own name unless ``name`` says otherwise.

    It is remembered ON ``base``: a model's modules have private classes (``instance_class``), and a cache outside them
    would hold every one of them, with what its methods close over, long after the model is gone.
    """
    made = base.__dict__.get(_derived_attr)
    if made is None:
        made = {}
        setattr(base, _derived_attr, made)
    cls = made.get(mixin)
    if cls is None:
        cls = made[mixin] = type(
            name or base.__name__,
            (mixin, base),
            {
                "__module__": base.__module__,
                "__qualname__": name or base.__qualname__,
                **(namespace or {}),
            },
        )
    return cls


def owned_class(base: type, mixin: type) -> type:
    """``derived_class`` marked as owned: ``base_class`` maps it back to the model's own class."""
    return derived_class(base, mixin, namespace={_base_attr: base})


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
    cls = next(cls for cls in type(module).__mro__ if _base_attr in cls.__dict__)
    module.__class__ = cls.__dict__[_base_attr]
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


def instance_class(module: Any) -> type:
    """A private method table for this instance, preserving its MRO and parameter identity.

    Methods are installed directly, so dispatch adds no Python call. Never cache this
    class: installed closures may refer to this model, its dtype or its loader settings.
    PatchSet treats it as a weak target, so the table cannot keep unloaded weights alive.
    """
    cls = type(module)
    if _shared_attr in cls.__dict__:
        cls = module.__class__ = _private(cls)
    elif _binding_attr not in cls.__dict__:
        cls = type(
            cls.__name__,
            (cls,),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                _binding_attr: cls,
            },
        )
        module.__class__ = cls
    return cls


def function_globals(
    fn: Any, replacements: dict[str, Any], *, namespace: dict[str, Any] | None = None
) -> Any:
    """Copy a Python function's namespace at install time, keeping its call shape."""
    import types

    if namespace is None:
        namespace = {**fn.__globals__, **replacements}
    else:
        namespace.update(replacements)
    new = types.FunctionType(
        fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__
    )
    new.__kwdefaults__ = fn.__kwdefaults__
    new.__dict__.update(fn.__dict__)
    new.__module__, new.__qualname__, new.__doc__ = (
        fn.__module__,
        fn.__qualname__,
        fn.__doc__,
    )
    return new


def _private(cls: type) -> type:
    """A copy of a shared binding class for one module: classes of its own, the functions still the shared ones."""
    left = {"__dict__", "__weakref__", _shared_attr, _made_attr, _derived_attr}
    return type(
        cls.__name__,
        tuple(_private(b) if _shared_attr in b.__dict__ else b for b in cls.__bases__),
        {k: v for k, v in vars(cls).items() if k not in left},
    )


def shared_class(cls: type, namespace: dict[str, Any]) -> type:
    """A binding subclass of ``cls`` that many instances have, under ``cls``'s own name (see ``bind_globals``)."""
    return type(
        cls.__name__,
        (cls,),
        {
            "__module__": cls.__module__,
            "__qualname__": cls.__qualname__,
            _binding_attr: cls,
            _shared_attr: True,
            **namespace,
        },
    )


def bind_globals(
    module: Any, replacements: dict[str, Any], *, shared: bool = False
) -> None:
    """Bind Python methods to a private namespace without adding a forwarding call.

    ``shared``: the replacements belong to no model (they are the process's own), so the modules of one class
    get one class and one set of functions between them, kept on that class. Python specializes its bytecode for
    the types it sees: a class of its own for every module of every layer cost Gemma 4 E2B 7 % of its decode speed.

    Bridges keep the original classes in the MRO: an upstream zero-argument
    super() therefore reaches the private parent before the upstream parent.
    Only methods that read a replaced name are copied. No upstream dictionary
    or function's globals are mutated. Binding what is already bound does nothing:
    every driver built on a model binds again, and another layer of classes each
    time would grow the bridge walk exponentially.
    """
    import types

    bound = getattr(type(module), _bound_attr, {})
    if all(k in bound and bound[k] is v for k, v in replacements.items()):
        return

    def copied(fn):
        names = replacements.keys() & set(fn.__code__.co_names) & fn.__globals__.keys()
        if not names:
            return fn
        if all(fn.__globals__[name] is replacements[name] for name in names):
            return fn
        return function_globals(fn, {name: replacements[name] for name in names})

    def bridge(cls):
        parents = [
            parent for base in cls.__bases__ if (parent := bridge(base)) is not base
        ]
        methods = {}
        for name, value in vars(cls).items():
            if isinstance(value, types.FunctionType):
                replacement = copied(value)
                if replacement is not value:
                    methods[name] = replacement
        if not methods and not parents:
            return cls
        return type(
            cls.__name__,
            (cls, *parents),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                _binding_attr: cls,
                _bridge_attr: True,
                **({_shared_attr: True} if shared else {}),
                **methods,
            },
        )

    top = type(module)
    if _shared_attr in top.__dict__ and _bound_attr in top.__dict__:
        # one of many that have this class: the others stay as they are
        if shared:
            replacements = {**bound, **replacements}
            top = module.__class__ = top.__dict__[_binding_attr]
        else:
            top = module.__class__ = _private(top)
    shared = shared and _bound_attr not in top.__dict__
    made = top.__dict__.get(_made_attr, {}) if shared else {}
    key = tuple(sorted((k, id(v)) for k, v in replacements.items()))
    if key in made:
        _SWAPS.swap(module, made[key])
        install_registry.touched("blocks.owned")
        return
    if _bound_attr in top.__dict__:  # bound before, to something else: in place
        for cls in top.__mro__:
            if _bridge_attr in cls.__dict__:  # never a class made elsewhere
                for name, value in list(vars(cls).items()):
                    if isinstance(value, types.FunctionType):
                        setattr(cls, name, copied(value))
        seen: set[str] = set()
        for cls in top.__mro__:  # what resolves to an unbound class
            for name, value in list(vars(cls).items()):
                if name not in seen and isinstance(value, types.FunctionType):
                    if (new := copied(value)) is not value:
                        setattr(top, name, new)
                seen.add(name)
        setattr(top, _bound_attr, {**bound, **replacements})
        return
    cls = bridge(top)
    if cls is not top:
        setattr(cls, _bound_attr, {**bound, **replacements})
        if shared:
            setattr(top, _made_attr, {**made, key: cls})
        _SWAPS.swap(module, cls)
        install_registry.touched("blocks.owned")
