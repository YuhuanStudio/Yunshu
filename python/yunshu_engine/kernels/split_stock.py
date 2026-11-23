"""Split-invariant prefill for the generic layer: every projection of a prompt span computes a row exactly as a full chunk does.

MLX picks the matmul kernel (tile, split-K, vector or gemm) from the row count of a call, so one prompt row gets different
bits in a 64-row span than in a 2048-row chunk. For each distinct projection layout the stock kernel is measured at install
(``calibrate``): the full-chunk call is the reference, and the *floor* is the smallest row count from which every probed row
count gives the reference bits (below it the kernel differs). Inside a prefill scope a call of fewer rows than the floor is
zero padded up to the floor and sliced back (spans below ``MIN_ROWS`` rows are prompt tails and stay on the stock call), a call of more than ``CHUNK`` rows runs in ``CHUNK``-row blocks. Every row then
has the bits of the full-chunk stock call whatever span it was in (cut position, chunk size, cache hit or cold), and the
arithmetic is the stock kernel's own, so accuracy is the stock prefill's. Layouts without a floor are counted fallbacks and
split mode is not claimed for the model (``install`` returns the failures).
"""

from __future__ import annotations

import logging
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from .. import fallbacks
from . import nax_dense
from .gdn_prefill import split_projection

logger = logging.getLogger(__name__)

CHUNK = 2048  # the reference call: a full prompt chunk (memory_admission.PREFILL_STEP)
MIN_ROWS = 64  # shorter spans are prompt tails (the 64-aligned plan never reuses their rows across prompts): the stock call
FLOORS: dict[tuple, int | None] = {}
CALLS = {
    "padded": 0,
    "blocked": 0,
    "direct": 0,
    "nax_dense": 0,
}  # engagement counters (calls inside a prefill scope)


def _count(kind: str, rows: int) -> None:
    """Engagement: one log line at the first call of each kind, then every 20000th call with all the counters."""
    CALLS[kind] += 1
    total = sum(CALLS.values())
    if CALLS[kind] == 1:
        logger.info(
            "split prefill (stock floors) engaged: first %s call, %d rows", kind, rows
        )
    elif total % 20000 == 0:
        logger.info("split prefill (stock floors) counters: %s", dict(CALLS))


def sizes(chunk: int = CHUNK) -> list[int]:
    """The row counts a layout is probed at: single rows, small spans, off-grid sizes and every multiple of 64."""
    found = {1, 2, 3, 4, 5, 8, 16, 24, 32, 48, 63, 65, 100, 127, 129, 200, 205, 300}
    found.update({333, 777, 1025, 1500, 1999, 2047})
    found.update(range(64, chunk + 1, 64))
    return sorted(m for m in found if m <= chunk)


def floor_of(equal: dict[int, bool]) -> int | None:
    """The smallest M such that every probed M' >= M is equal; None when the largest M itself differs."""
    floor = None
    for m in sorted(equal, reverse=True):
        if not equal[m]:
            break
        floor = m
    return floor


def calibrate(call: Any, k: int, dtype: Any, chunk: int = CHUNK) -> int | None:
    """The floor of ``call`` (rows [m, k] -> [m, n]) against its own full-chunk output."""
    mx.random.seed(k * 7 + 1)
    x = (mx.random.normal((chunk, k)) * 0.5).astype(dtype)
    ref = call(x)
    mx.eval(ref)
    equal: dict[int, bool] = {}
    for m in sorted(sizes(chunk), reverse=True):
        y = call(x[:m])
        equal[m] = bool(mx.array_equal(y, ref[:m]).item())
        if not equal[m]:
            break
    return floor_of(equal)


def layout_key(module: Any, dtype: Any) -> tuple:
    """What the stock kernel choice depends on besides the row count: the module's layout and the activation dtype."""
    w = module.weight
    scales = module.get("scales")
    if scales is None:
        return ("dense", tuple(w.shape), str(w.dtype), str(dtype), "bias" in module)
    return (
        "quant",
        tuple(scales.shape),
        tuple(w.shape),
        getattr(module, "mode", "affine"),
        int(module.bits),
        int(module.group_size),
        module.get("biases") is not None,
        str(dtype),
        "bias" in module,
    )


def _pad_rows(x2: mx.array, rows: int) -> mx.array:
    return mx.concatenate(
        [x2, mx.zeros((rows - int(x2.shape[0]), int(x2.shape[1])), dtype=x2.dtype)],
        axis=0,
    )


def run_rows(stock: Any, x2: mx.array, floor: int, chunk: int = CHUNK) -> mx.array:
    """``stock`` (a [rows, k] -> [rows, n] call) on ``x2`` with every row computed at a row count in [floor, chunk]."""
    rows = int(x2.shape[0])
    if floor <= rows <= chunk:
        _count("direct", rows)
        return cast(mx.array, stock(x2))
    if rows < floor:
        _count("padded", rows)
        return cast(mx.array, stock(_pad_rows(x2, floor))[:rows])
    _count("blocked", rows)
    parts = []
    for lo in range(0, rows, chunk):
        part = x2[lo : lo + chunk]
        parts.append(run_rows(stock, part, floor, chunk))
    return mx.concatenate(parts, axis=0)


NAX_DENSE = {"on": True}  # off after a compile failure (counted fallback) or by a test


def _nax_dense_ok(module: Any, x: mx.array) -> bool:
    """Dense bf16 projections run the fixed-tile NAX matmul (any row count, no padding) where the device has NAX."""
    if not NAX_DENSE["on"]:
        return False
    try:
        return nax_dense.usable() and nax_dense.eligible(module, x.dtype)
    except Exception as exc:  # unreadable header / probe: stock floors
        NAX_DENSE["on"] = False
        fallbacks.record(
            "nax_dense_unusable", lambda why=repr(exc): f"{why}: stock floors"
        )
        return False


def _swapped(base: type) -> type:
    def __call__(self, x: mx.array) -> mx.array:  # noqa: N807
        if not (
            split_projection() and x.ndim >= 2
        ):  # decode, verify and every other call: the stock one
            return cast(mx.array, base.__call__(self, x))
        if base is nn.Linear and _nax_dense_ok(self, x):
            lead = x.shape[:-1]
            if int(x.size // x.shape[-1]) >= MIN_ROWS:
                try:
                    y = nax_dense.matmul(x.reshape(-1, int(x.shape[-1])), self.weight)
                except Exception as exc:  # compile / launch failure: counted, every later call uses the floors
                    NAX_DENSE["on"] = False
                    fallbacks.record(
                        "nax_dense_unusable",
                        lambda why=repr(exc): f"{why}: stock floors",
                    )
                    return cast(mx.array, base.__call__(self, x))
                _count("nax_dense", int(x.size // x.shape[-1]))
                if "bias" in self:
                    y = y + self.bias
                return y.reshape(*lead, int(y.shape[-1]))
            return cast(mx.array, base.__call__(self, x))
        key = layout_key(self, x.dtype)
        if key not in FLOORS:
            FLOORS[key] = calibrate(
                lambda r: base.__call__(self, r), int(x.shape[-1]), x.dtype
            )
        floor = FLOORS[key]
        if floor is None:
            fallbacks.record(
                "split_stock_no_floor",
                lambda: f"{key}: stock call, not split-invariant",
            )
            return cast(mx.array, base.__call__(self, x))
        lead = x.shape[:-1]
        if int(x.size // x.shape[-1]) < MIN_ROWS:
            return cast(mx.array, base.__call__(self, x))
        y = run_rows(
            lambda r: base.__call__(self, r),
            x.reshape(-1, int(x.shape[-1])),
            floor,
        )
        return y.reshape(*lead, int(y.shape[-1]))

    return type("Floor" + base.__name__, (base,), {"__call__": __call__})


FloorLinear = _swapped(nn.Linear)
FloorQuantizedLinear = _swapped(nn.QuantizedLinear)
EXCLUDED = (
    "lm_head",
)  # the head sees one row (logits_to_keep) in every request, cold or hit


def install(modules: Any, dtype: Any = mx.bfloat16, exclude: tuple = EXCLUDED) -> dict:
    """Swap every stock ``nn.Linear`` / ``nn.QuantizedLinear`` among ``modules`` (an iterable of (name, module)) and
    calibrate its layout. Returns ``{"modules": n, "layouts": distinct, "no_floor": [keys without a floor]}``."""
    swapped = 0
    keys: set[tuple] = set()
    for name, module in modules:
        if name.split(".")[-1] in exclude:
            continue
        base = type(module)
        if base is nn.Linear:
            module.__class__ = FloorLinear
        elif base is nn.QuantizedLinear:
            module.__class__ = FloorQuantizedLinear
        else:
            continue
        swapped += 1
        key = layout_key(module, dtype)
        if base is nn.Linear and _nax_dense_ok(module, mx.zeros((1,), dtype)):
            continue  # the NAX fixed tile needs no floor
        keys.add(key)
        if key not in FLOORS:
            stock = (nn.Linear if base is nn.Linear else nn.QuantizedLinear).__call__
            k = (
                int(module.scales.shape[1]) * int(module.group_size)
                if module.get("scales") is not None
                else int(module.weight.shape[1])
            )
            FLOORS[key] = calibrate(lambda r, m=module, s=stock: s(m, r), k, dtype)
    failed = sorted((k for k in keys if FLOORS.get(k) is None), key=str)
    logger.info(
        "split prefill (stock floors): %d projections, %d layouts, floors %s, %d without a floor",
        swapped,
        len(keys),
        sorted({int(FLOORS[k] or 0) for k in keys}),
        len(failed),
    )
    return {"modules": swapped, "layouts": len(keys), "no_floor": failed}
