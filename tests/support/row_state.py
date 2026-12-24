"""Everything a decoding row owns, hashed: to compare it before and after something that must not touch it."""

from __future__ import annotations

import hashlib
from typing import Any

import mlx.core as mx
import numpy as np

# not the row's own state, or where it is kept (that is what a hand-over changes)
SKIP = {"req", "apc", "adapter_bank", "tm", "slot", "hslot", "mtp_cache"}


def state(x: Any, path: str, out: dict, seen: set, depth: int = 8) -> None:
    """``out[path]``: a hash of each array and each number reachable from ``x``."""
    if isinstance(x, mx.array):
        raw = np.array(mx.view(mx.contiguous(x.reshape(-1)), mx.uint8))
        out[path] = (
            str(x.dtype),
            tuple(x.shape),
            hashlib.sha1(raw.tobytes()).hexdigest(),
        )
    elif x is None or isinstance(x, (bool, int, float, str)):
        out[path] = repr(x)
    elif depth and id(x) not in seen:
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in x.items():
                state(v, f"{path}.{k}", out, seen, depth - 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                state(v, f"{path}[{i}]", out, seen, depth - 1)
        elif type(x).__module__.startswith(("yunshu_engine", "mlx_vlm", "mlx_lm")):
            named = dict(getattr(x, "__dict__", {}))
            for cls in type(x).__mro__:
                for s in getattr(cls, "__slots__", ()) or ():
                    if isinstance(s, str) and hasattr(x, s):
                        named[s] = getattr(x, s)
            for k, v in named.items():
                state(v, f"{path}.{k}", out, seen, depth - 1)


def of_row(driver, row) -> dict[str, Any]:
    """Of a set whose rows keep their own caches."""
    out: dict[str, Any] = {}
    for k, v in vars(row).items():
        if k not in SKIP:
            state(v, k, out, set())
    if driver.head is not None:
        cache = (
            driver.head.caches.get(id(row)) if row.hslot is not None else row.mtp_cache
        )
        state(cache, "head", out, set())
    for name in type(driver.batch).ROW_STATE:
        state(getattr(driver.batch, name).get(id(row)), name, out, set())
    return out


def everything(*drivers) -> dict[int, tuple[Any, dict]]:
    return {id(r): (r, of_row(d, r)) for d in drivers for r in d.rows}


def differences(before: dict, after: dict) -> list[tuple[Any, list[str]]]:
    """The request handles whose rows are not as they were, each with the places."""
    out = []
    for key, (row, was) in before.items():
        now = after[key][1]
        bad = sorted(p for p in was.keys() | now.keys() if was.get(p) != now.get(p))
        if bad:
            out.append((row.req.handle, bad))
    return out
