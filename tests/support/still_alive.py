"""What of a finished request is still in memory, by asking every object of the process what it refers to.

``assert soon_gone(lambda: alive_text(mark)) == []``. Three things make such a search blind, and a test on it pass for nothing:
- the engine freezes its long-lived objects (gc_policy), and the collector does not list frozen ones: both searches unfreeze;
- a holder may have the token ids and not the text: search for both;
- the search itself may be wrong: show with an ordinary request that it finds what is there.
Build the mark from two pieces, or the source of the test is found."""

from __future__ import annotations

import array
import gc
import time

import numpy as np


def alive_ids(ids: list[int]) -> list[str]:
    """What still holds these token ids in a row, as a list, tuple, array.array or numpy array (an mx.array is not looked into)."""
    first, n = ids[0], len(ids)

    def holds(o) -> bool:
        kind = type(o)
        if kind is np.ndarray:
            if o.ndim != 1 or o.dtype.kind not in "iu" or len(o) < n:
                return False
            starts = np.flatnonzero(o[: len(o) - n + 1] == first)
            return any(o[k : k + n].tolist() == ids for k in starts)
        if kind is array.array:
            if o.typecode in "fdu":
                return False
        elif kind not in (list, tuple):
            return False
        if len(o) < n or type(o[0]) is not int or type(o[-1]) is not int:
            return False
        k = -1
        try:
            while True:
                k = o.index(first, k + 1)
                if list(o[k : k + n]) == ids:
                    return True
        except ValueError:
            return False

    gc.unfreeze()  # as below
    gc.collect()
    found, seen = [], {id(ids)}
    for o in gc.get_objects():
        # numbers in an array or a plain tuple are not listed themselves: they are entered from what refers to them
        for x in (o, *(r for r in gc.get_referents(o) if not gc.is_tracked(r))):
            if id(x) not in seen and holds(x):
                seen.add(id(x))
                found.append(f"{type(o).__name__}: {type(x).__name__} of {len(x)}")
    return found


def alive_text(mark: str) -> list[str]:
    """What still holds a string or bytes with ``mark``. The collector does not list a dict that has only strings in it, so
    those are entered from what refers to them."""
    gc.unfreeze()  # the engine freezes its long-lived objects (gc_policy): the collector does not list those
    gc.collect()
    found, seen, todo = [], set(), [(o, "") for o in gc.get_objects()]
    while todo:
        o, by = todo.pop()
        if isinstance(o, (str, bytes, bytearray)):
            if (
                len(o) > len(mark)
                and (mark if isinstance(o, str) else mark.encode()) in o
            ):
                found.append(f"{by}: {type(o).__name__} of {len(o)}")
        elif id(o) not in seen:
            seen.add(id(o))
            todo += [
                (r, type(o).__name__)
                for r in gc.get_referents(o)
                if isinstance(r, (str, bytes, bytearray)) or not gc.is_tracked(r)
            ]
    return found


def soon_gone(search) -> list[str]:
    """The last step of a request may still be ending."""
    for _ in range(10):
        if not (left := search()):
            break
        time.sleep(0.2)
    return left
