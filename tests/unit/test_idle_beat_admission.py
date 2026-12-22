"""SPEC-49: the idle heartbeat never raises the wired limit, so a request arriving while the first
beat runs is admitted without waiting on ``set_wired_limit``.

On main the first beat after a trim ran ``mx.set_wired_limit`` on the serialized MLX thread
(100-260 ms measured 2026-12-16, S32 ABBA on a 131K SSD hit), and every request arriving inside
that call waited before admission. These tests model the beat on a fake ``mlx.core`` whose
``set_wired_limit`` is slow and whose kernel is instant, on a single-worker executor like the real
MLX one: tests 1 and 2 fail on main (the beat raises and the admission waits), test 3 guards the
generation side, which keeps holding the limit for the models that need it (parity row 74).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from yunshu_engine import idle_memory


class _FakeArray:
    def __matmul__(self, other: object) -> _FakeArray:
        return _FakeArray()


class _FakeMx:
    """A stand-in for ``mlx.core``: ``set_wired_limit`` is slow (the measured 100-260 ms scaled up),
    the beat kernel is instant and signals when it ran."""

    SLOW_S = 0.4

    def __init__(self) -> None:
        self.set_calls: list[int] = []
        self.raise_started = threading.Event()
        self.kernel_ran = threading.Event()

    gpu = object()  # the device the hold asks about

    def device_info(self, device=None) -> dict:
        return {"max_recommended_working_set_size": 100}

    def set_wired_limit(self, value: int) -> int:
        self.set_calls.append(int(value))
        self.raise_started.set()
        time.sleep(self.SLOW_S)
        return 7

    def ones(self, shape: tuple[int, ...]) -> _FakeArray:
        return _FakeArray()

    def eval(self, *arrays: object) -> None:
        self.kernel_ran.set()

    def synchronize(self) -> None:
        pass


@pytest.fixture
def fake_mx(monkeypatch: pytest.MonkeyPatch) -> _FakeMx:
    fake = _FakeMx()
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    # ``import mlx.core as mx`` binds through the parent package's attribute when it has one (a real
    # mlx imported earlier in the session would otherwise shadow the fake)
    parent = sys.modules.get("mlx")
    if parent is not None:
        monkeypatch.setattr(parent, "core", fake, raising=False)
    monkeypatch.setattr(idle_memory, "_WIRED_BEFORE", None)
    monkeypatch.setattr(idle_memory, "_BEAT_OPERAND", None)
    return fake


def _idle(ex: ThreadPoolExecutor) -> idle_memory.IdleMemory:
    # the stages never come due inside a test; only the heartbeat matters
    return idle_memory.IdleMemory(
        ex.submit,
        lambda: False,
        collect_after_s=3600.0,
        trim_after_s=3600.0,
        heartbeat_s=0.05,
    )


def _wait_for(any_of: list[threading.Event], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not any(e.is_set() for e in any_of):
        assert time.monotonic() < deadline, "the first beat never ran"
        time.sleep(0.005)


def test_a_request_arriving_during_the_first_beat_is_admitted_without_waiting_on_set_wired_limit(
    fake_mx: _FakeMx,
) -> None:
    """Fails on main: the beat's slow ``set_wired_limit`` holds the single MLX-thread slot, so the
    admission submitted inside it waits for the raise to finish."""
    ex = ThreadPoolExecutor(max_workers=1)
    idle = _idle(ex)
    try:
        idle.drained()
        # the beat is running when one of its two halves signals: on main the (slow) raise comes
        # first, with the fix the kernel does
        _wait_for([fake_mx.raise_started, fake_mx.kernel_ran])
        submitted = time.monotonic()
        started = threading.Event()
        start_at = [0.0]

        def admit() -> None:
            start_at[0] = time.monotonic()
            started.set()

        ex.submit(admit).result(timeout=10.0)
        wait_s = start_at[0] - submitted
        # the fake kernel is instant: admission may not wait on the beat's wired-limit raise (0.4 s)
        assert wait_s < 0.15, (
            f"admission waited {wait_s:.3f}s on the beat's wired-limit raise"
        )
        assert fake_mx.set_calls == [], "the idle beat raised the wired limit"
    finally:
        idle.close()
        ex.shutdown(wait=True)


def test_the_beat_does_not_log_a_generation_wired_limit_raise(
    fake_mx: _FakeMx, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails on main: the beat raised and logged "wired limit raised for generation (model above
    half the working set)" — a reason that was never asked of the beat (outcome 2: the log states
    the real reason). With the fix the beat raises nothing and logs nothing."""
    ex = ThreadPoolExecutor(max_workers=1)
    idle = _idle(ex)
    try:
        with caplog.at_level(logging.INFO, logger="yunshu_engine.idle_memory"):
            idle.drained()
            _wait_for([fake_mx.kernel_ran])
            time.sleep(0.05)  # let the beat finish
        assert "wired limit raised" not in caplog.text
    finally:
        idle.close()
        ex.shutdown(wait=True)


def test_a_slow_beat_does_not_block_the_stage_timer_or_the_arrival_path() -> None:
    """Addendum (lead 12-16): ``_run_beat`` held the scheduler lock around the beat's kernel —
    under GPU contention the eval held it for 2.3-2.6 s and ``_fire`` (and the drain/busy path)
    waited on the GPU. The lock is now taken only to read and flip state, and the beat re-checks
    ``_beats_open`` after itself. Fails on main."""
    beat_started = threading.Event()

    def slow_beat() -> None:
        beat_started.set()
        time.sleep(0.6)

    ex = ThreadPoolExecutor(max_workers=1)
    idle = idle_memory.IdleMemory(
        ex.submit,
        lambda: False,
        collect_after_s=3600.0,
        trim_after_s=3600.0,
        heartbeat_s=0.05,
        beat=slow_beat,
    )
    try:
        idle.drained()
        assert beat_started.wait(5.0), "the beat never ran"
        # every lock taker must return while the beat's kernel is still running
        for name, call in (
            ("_fire", lambda: idle._fire(0)),
            ("activity", idle.activity),
            ("drained", idle.drained),
        ):
            t0 = time.monotonic()
            call()
            waited = time.monotonic() - t0
            assert waited < 0.15, f"{name} waited {waited:.3f}s for the running beat"
    finally:
        idle.close()
        ex.shutdown(wait=True)


def test_generation_still_raises_the_limit_once_and_the_beat_adds_nothing(
    fake_mx: _FakeMx, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression guard (passes on main too): the generation side keeps holding the limit for the
    models that need it, the log states that reason, a later beat adds no raise, and the trim
    gives the limit back."""
    with caplog.at_level(logging.INFO, logger="yunshu_engine.idle_memory"):
        # the reason slice_host actually passes (SPEC-49: the hold is universal, so the log must
        # state the residency reason, not a model-size one)
        idle_memory.hold_wired_for_generation(
            "generation (weights resident between turns)"
        )
        assert fake_mx.set_calls == [100]
        assert (
            "wired limit raised for generation (weights resident between turns)"
            in caplog.text
        )
        idle_memory._beat()  # a beat after the generation hold: no second raise
        assert fake_mx.set_calls == [100]
        idle_memory._release_wired()
    assert fake_mx.set_calls == [100, 7]  # the trim gives it back
    assert idle_memory.wired_held() is False
