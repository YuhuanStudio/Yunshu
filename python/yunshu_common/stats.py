"""Numeric helpers shared by the gateway sampler and the console poller / store."""

from __future__ import annotations

import math
from typing import Any

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated quantile ``q`` in [0, 1] of ``values``; None when empty."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def finite_number(v: Any) -> float | None:
    """``v`` as a float when it is a finite int / float (never a bool); else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)
