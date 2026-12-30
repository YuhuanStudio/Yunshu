"""Research-only server entry for MODV2 G-10: `yunshu serve` plus an optional periodic mx.clear_cache in the round driver.

Every 64 steps the driver reads the number in $MEMG10_FLAG (a file); N > 0 clears MLX's buffer cache each time N more tokens were
emitted, 0 leaves the driver as it is. It is a research toggle (not a setting): the file lets one loaded server run both variants.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)
if __name__ == "__main__":
    _hermetic.scrub(in_place=True)

import os
import sys


def wrap_step(step, clear, read_every, counter: dict):
    """step() wrapped: count emitted tokens and call clear() every ``read_every()`` tokens (0 = never)."""

    def wrapped(self):
        evs = step(self)
        n = sum(1 for e in evs if getattr(e, "token", None) is not None)
        counter["tokens"] += n
        every = read_every()
        if every > 0 and counter["tokens"] - counter["last"] >= every:
            counter["last"] = counter["tokens"]
            clear()
            counter["clears"] += 1
        elif every <= 0:
            counter["last"] = counter["tokens"]
        return evs

    return wrapped


def flag_reader(path: str):
    state = {"n": 0, "val": 0}

    def read() -> int:
        state["n"] += 1
        if state["n"] % 64 == 1:
            try:
                state["val"] = int(open(path).read().strip() or 0)
            except (OSError, ValueError):
                state["val"] = 0
        return state["val"]

    return read


def install() -> dict:
    import mlx.core as mx

    from yunshu_engine.round_driver import driver

    counter = {"tokens": 0, "last": 0, "clears": 0}
    flag = os.environ.get("MEMG10_FLAG")
    if flag:
        driver.RoundDriver.step = wrap_step(
            driver.RoundDriver.step, mx.clear_cache, flag_reader(flag), counter
        )
    return counter


if __name__ == "__main__":
    install()
    sys.argv = ["yunshu", *sys.argv[1:]]
    from yunshu_cli import main

    main()
