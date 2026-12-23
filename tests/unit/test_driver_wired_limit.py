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
        lambda device=None: {"max_recommended_working_set_size": 100},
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
        lambda device=None: {"max_recommended_working_set_size": 10**12},
        raising=False,
    )
    monkeypatch.setattr(
        idle_memory, "_wired_cap", lambda limit: limit
    )  # the clamp has its own tests below
    runner = BatchRunner(model=nn.Linear(2, 2), processor=None)
    runner._drive_slice(resubmit=False)
    assert wired == [10**12]
    idle_memory._release_wired()
    assert wired == [10**12, 7]


GIB = 2**30


def _raise_with(
    monkeypatch,
    *,
    avail,
    reserve_gb=None,
    active=25 * GIB,
    limit=96 * GIB,
    total=128 * GIB,
):
    """Patch the wired-raise seams at GiB scale and return the value that was set. The clamp is
    upstream mlx-serve a605f3a4's wiredCap (SPEC-46 L099): the raise never promises more than the
    resident active memory plus the live load room beyond the macOS reserve."""
    from yunshu_engine import memory_admission, settings

    calls: list[int] = []
    monkeypatch.setattr(mx, "get_active_memory", lambda: active)
    monkeypatch.setattr(mx, "set_wired_limit", lambda v: calls.append(v) or 7)
    monkeypatch.setattr(idle_memory, "recommended_wired_limit", lambda: limit)
    monkeypatch.setattr(idle_memory, "_WIRED_BEFORE", None)
    monkeypatch.setattr(memory_admission, "total_memory_bytes", lambda: total)
    monkeypatch.setattr(memory_admission, "host_room", lambda squeeze: avail)
    monkeypatch.setattr(
        settings,
        "get",
        lambda key: reserve_gb if key == "YUNSHU_MEMORY_RESERVE_GB" else None,
    )
    idle_memory.hold_wired_for_generation()
    assert len(calls) == 1
    return calls[0]


def test_the_raise_is_capped_to_the_live_load_room(monkeypatch):
    # 128 GiB machine: default reserve = int(0.05 * 128 GiB) = 6871947673; available 50 GiB ->
    # room 46815143527; active 25 GiB -> cap = min(96 GiB, 25 GiB + room) = 73658689127.
    got = _raise_with(monkeypatch, avail=50 * GIB)
    assert got == 73658689127
    assert got < 96 * GIB  # the clamp actually bit


def test_a_roomy_host_keeps_the_static_limit(monkeypatch):
    assert _raise_with(monkeypatch, avail=120 * GIB) == 96 * GIB


def test_a_failed_os_query_leaves_the_static_limit(monkeypatch):
    # the clamp is a guard against pressure, not a new dependency: no reading, no clamp
    assert _raise_with(monkeypatch, avail=None) == 96 * GIB


def test_the_reserve_setting_widens_the_clamp(monkeypatch):
    # reserve 20 GiB -> room 30 GiB -> cap = min(96 GiB, 25 GiB + 30 GiB) = 55 GiB
    assert _raise_with(monkeypatch, avail=50 * GIB, reserve_gb=20.0) == 55 * GIB
