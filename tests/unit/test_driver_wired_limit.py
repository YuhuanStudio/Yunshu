"""The round driver holds the raised wired limit while a large model generates (parity row 74).

The old fast path wrapped generation in ``_wired_limit_ctx`` (model > half the working set); the stock
BatchGenerator that raised it for the driver is gone, so the runner's slice holds it (released by the idle trim).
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
    from yunshu_engine.vlm_batch_runner import VLMBatchRunner

    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))  # 576 B > half of 100
    runner = VLMBatchRunner(model=model, processor=None)
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert wired == [
        100
    ]  # raised once, held across slices (and the idle heartbeat reuses it)
    idle_memory._release_wired()
    assert wired == [100, 7]


def test_a_small_model_leaves_the_wired_limit_alone(wired, monkeypatch):
    from yunshu_engine.vlm_batch_runner import VLMBatchRunner

    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": 10**12},
        raising=False,
    )
    runner = VLMBatchRunner(model=nn.Linear(2, 2), processor=None)
    runner._drive_slice(resubmit=False)
    assert wired == []
