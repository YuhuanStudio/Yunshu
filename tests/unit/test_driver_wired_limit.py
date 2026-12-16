"""The round driver holds the raised wired limit while models generate (parity row 74).

The old fast path wrapped generation in ``_wired_limit_ctx`` (model > half the working set); the stock
BatchGenerator that raised it for the driver is gone, so the runner's slice holds it (released by the idle
trim). Since SPEC-49 (measured 2026-12-16: a follow-up after ~1 s+ idle costs +0.33 s without the hold,
even well below half the working set) the hold is for every model, and the idle beat never raises it.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import idle_memory


@pytest.fixture
def wired(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": 100},
        raising=False,
    )
    monkeypatch.setattr(mx, "set_wired_limit", lambda v: calls.append(v) or 7)
    monkeypatch.setattr(idle_memory, "_WIRED_BEFORE", None)
    return calls


def test_a_large_model_holds_the_wired_limit_through_the_slice_and_idle_trim_gives_it_back(
    wired,
):
    from yunshu_engine.batch_runner import BatchRunner

    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))  # 576 B > half of 100
    runner = BatchRunner(model=model, processor=None)
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert (
        wired == [100]
    )  # raised once, held across slices (the idle beat never raises it; the trim gives it back)
    idle_memory._release_wired()
    assert wired == [100, 7]


def test_a_small_model_also_holds_the_limit(wired, monkeypatch):
    """SPEC-49 outcome 3 (measured 2026-12-16): the hold pays for itself below half the working set
    too — a small model no longer leaves the limit alone; the generation side raises it like every
    other model, and the idle trim gives it back."""
    from yunshu_engine.batch_runner import BatchRunner

    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": 10**12},
        raising=False,
    )
    runner = BatchRunner(model=nn.Linear(2, 2), processor=None)
    runner._drive_slice(resubmit=False)
    assert wired == [10**12]
    idle_memory._release_wired()
    assert wired == [10**12, 7]
