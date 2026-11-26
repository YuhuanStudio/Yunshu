"""Shared helpers of test_refequiv_runner.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def dump(names):
    return "".join(f"{n}\t8,1,1\t32,1,1\tG\t1\t4\t0\n" for n in names)


LAYER = ["rms", "qmm", "rope", "sdpa", "qmm", "swiglu"]


def ready(extra=None, calls=None):
    names = LAYER * 3 + (extra or [])
    return {
        "decode_trace": dump(names),
        "prefill_trace": dump(LAYER),
        "decode_counts": calls or {"forward.py:layer": 3},
    }


class FakeWorker:
    def __init__(
        self,
        tree,
        model,
        mode,
        ctx,
        log,
        *,
        base_us=1000.0,
        extra=None,
        calls=None,
        noise=8.0,
        seed=0,
    ):
        self.ready = ready(extra, calls)
        self.base_us, self.noise, self.rng = base_us, noise, random.Random(seed)
        self.quit_called = False

    def timing(self, steps):
        v = [self.base_us + self.rng.gauss(0, self.noise) for _ in range(steps)]
        return {"host_us": v, "wall_us": v}

    def quit(self):
        self.quit_called = True
