"""Which Python call sites build the gather / copy dispatches of one packed decode step.

    python scripts/research/gather_census.py            (tiny Qwen3.5 target; run on the M3 helper through m3run)

Counts ``mx.take`` and ``array.__getitem__`` calls made while one DecodeBatch decode step is built, grouped by the repo call site
(file:line), so a per-step dispatch census (served_window --capture) can be tied to code.
"""

from __future__ import annotations

import collections
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def site(skip: int = 2) -> str:
    """The innermost frame inside python/yunshu_engine (or tests) above the wrapper, as ``file:line``."""
    for frame in reversed(traceback.extract_stack()[:-skip]):
        if "yunshu_engine" in frame.filename:
            return f"{Path(frame.filename).relative_to(ROOT / 'python')}:{frame.lineno}"
    return "outside"


def count_sites(build) -> collections.Counter:
    """Run ``build()`` with ``mx.take`` and ``array.__getitem__`` counted by call site; returns the counter."""
    import mlx.core as mx

    counts: collections.Counter = collections.Counter()
    take, getitem = mx.take, mx.array.__getitem__

    def counted_take(*a, **k):
        counts[("take", site())] += 1
        return take(*a, **k)

    def counted_getitem(self, idx):
        counts[("getitem", site())] += 1
        return getitem(self, idx)

    mx.take = counted_take
    mx.array.__getitem__ = counted_getitem
    try:
        build()
    finally:
        mx.take = take
        mx.array.__getitem__ = getitem
    return counts


def main() -> int:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "python"))
    import mlx.core as mx
    from scripts.research.phaseb_verify import tiny
    from tests.support.driver_layers import layer_for

    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm = tiny()[0]
    driver = RoundDriver(lm, layer=layer_for(lm), plain_verify=True, chunk=16)
    driver.add(Request(list(range(3, 24)), 40, handle=0))
    while not driver.batch.rows:
        driver.step()
    for _ in range(3):  # warm: compiled tails traced
        driver.step()
    counts = count_sites(lambda: mx.eval(driver.step() or 0))
    for (kind, where), n in counts.most_common(25):
        print(f"{n:4d} {kind:8s} {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
