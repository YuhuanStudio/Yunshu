"""What is computed once for a module (a kernel plan, an eligibility verdict, a memo) is kept on the module itself.

A process-wide table keyed by ``id(module)`` outlives the module: a later one can be given the same address and is served
the old plan (wrong weights, or a crash on the wrong layout), unless somebody remembered to forget it. An attribute dies
with its object. It is stamped with the owner's id because ``__dict__`` can be copied onto another object
(``dflash_fast._copy_with``): a copy is a miss. A read is one dict lookup and one comparison, safe on the decode path.
"""

from __future__ import annotations

import uuid
from typing import Any

_TOKEN = "_yunshu_token"


def get(obj: Any, slot: str) -> Any:
    """What ``put`` stored in ``slot`` of this very object, else None."""
    entry = obj.__dict__.get(slot)
    return entry[1] if entry is not None and entry[0] == id(obj) else None


def put(obj: Any, slot: str, value: Any) -> Any:
    # object.__setattr__: an mlx module puts plain attributes into its parameter tree
    object.__setattr__(obj, slot, (id(obj), value))
    return value


def drop(model: Any, *slots: str) -> None:
    """Give the memory of ``slots`` back at once, on ``model`` and every module in it."""
    modules = [model]
    named = getattr(model, "modules", None)
    if callable(named):
        modules += named()
    for module in modules:
        for slot in slots:
            getattr(module, "__dict__", {}).pop(slot, None)


def token(obj: Any) -> str:
    """A name for this object that no later object gets, for keys of process-wide stores (never ``id()``)."""
    found = get(obj, _TOKEN)
    return str(found if found is not None else put(obj, _TOKEN, uuid.uuid4().hex))
