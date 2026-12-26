"""Return memory the batch runner no longer needs once it goes idle.

Two things stay behind after a request ends:

- arrays that only a reference cycle still holds (the finished request's generator,
  closures and caches) wait for Python's cyclic collector, which may not run for a long
  time on an idle server; one collection runs ``COLLECT_AFTER_S`` after the runner drains
  (long enough that back-to-back requests never pay for it);
- MLX's freed-buffer pool (bounded, kept on purpose so the next request's cache restore
  and prefill reuse buffers) is released after ``IDLE_TRIM_S`` without a request.

Until that trim, and after it for as long as the Mac has room (``MemoryLedger.weights_may_stay_wired``, asked by the
gateway's own tick), the weights also stay wired: the first chat after a rest had to wire them again, 0.3 to 0.6 s for the
34 GB of Qwen4-35B (12-25). Generation raises the wired limit for every model
(``hold_wired_for_generation``, parity row 74 — the stock mlx-lm BatchGenerator did this while it
lived) and the trim gives it back. The hold is not gated on the model's size: measured 2026-12-16
(S49 AB, Qwen4-35B-A3B-oQ4e-mtp), a follow-up after ~1 s+ idle costs 0.40 s TTFT without it and
0.066 s with it. After ~2 s without a command buffer Metal stops keeping the weights resident, so
the next request's generator re-pins all of them (~200 ms for the 27B, measured 2026-10-22: idle
follow-up TTFT 0.23 s within 2 s, 0.44-0.66 s from 4 s on); each heartbeat (every
``HEARTBEAT_S``) runs a tiny kernel that touches no model array to keep Metal keeping them, so
outputs are unchanged (~1 ms per second of idle). The beat never raises the limit itself:
``set_wired_limit`` on the MLX thread made every request arriving inside that call wait before
admission (100-260 ms measured on the first beat after a trim, 2026-12-16; 19 of 20 arrivals at
1.05 s waited ~0.45 s in the S49 AB).

Engines register their own idle service (``register_releaser``, through the ledger): the LLM runner its replay blocks /
restore spares / ANE program, the image engine its lazily built ControlNet; each runs inside the trim, before the pool is
cleared, with its own counters (``counters()``, served in ``/v1/yunshu/memory`` as ``idle``).

The timer thread only submits work; every MLX call runs on the serialized MLX executor,
and each stage re-checks that the runner is still idle. The beat's kernel runs outside the
state lock, so nothing waits on a contended GPU eval (2.3-2.6 s measured in production on
2026-12-16 while a heartbeat held the lock around it).
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import logging
import math
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from typing import Any, cast

from . import power

logger = logging.getLogger(__name__)

COLLECT_AFTER_S = 2.0
IDLE_TRIM_S = 30.0
HEARTBEAT_S = 1.0


class IdleMemory:
    def __init__(
        self,
        submit: Callable[[Callable[[], None]], object],
        busy: Callable[[], bool],
        *,
        collect_after_s: float = COLLECT_AFTER_S,
        trim_after_s: float = IDLE_TRIM_S,
        collect: Callable[[], None] | None = None,
        trim: Callable[[], None] | None = None,
        heartbeat_s: float = HEARTBEAT_S,
        beat: Callable[[], None] | None = None,
        release: Callable[[], None] | None = None,
        held: Callable[[], bool] | None = None,
        raise_limit: Callable[[], None] | None = None,
        has_weights: Callable[[], bool] | None = None,
    ) -> None:
        self._submit = submit
        self._busy = busy
        self._has_weights = has_weights or (lambda: True)
        self._awake = power.SleepGuard()
        # idle releasers of the engines (name -> fn returning the bytes it let go): run by the trim stage, before the
        # buffer pool is cleared, so what they drop is returned by the same trim
        self._releasers: dict[str, Callable[[], int | None]] = {}
        self.released: dict[str, dict[str, int]] = {}
        base_trim = trim or _trim

        def trim_stage() -> None:
            self._run_releasers()
            base_trim()

        self._stages: list[tuple[float, Callable[[], None], str]] = [
            (collect_after_s, collect or _collect, "collections"),
            (max(0.0, trim_after_s - collect_after_s), trim_stage, "trims"),
        ]
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        # monotonic time of the drain the schedule counts from: every stage is due at a fixed offset from it, so a
        # stage that ran late (the MLX thread was busy storing a checkpoint) does not push the later ones back
        self._t0 = time.monotonic()
        self._heartbeat_s = heartbeat_s
        # beats strictly before the trim, which ends the window
        self._beats_per_idle = (
            0 if heartbeat_s <= 0 else max(0, math.ceil(trim_after_s / heartbeat_s) - 1)
        )
        self._beat = beat or _beat
        self._release = release or _release_wired
        self._raise = raise_limit or (
            lambda: hold_wired_for_generation("a job beside the idle models")
        )
        # generation raises the limit for every model (hold_wired_for_generation, parity row 74 +
        # SPEC-49 outcome 3); the beat never does: the idle trim returns the limit at the window end
        # even when no beat ran
        self._held = held or wired_held
        # set when a beat ran: the trim still runs the release pass at the window end (a no-op unless held)
        self._holding = False
        # a beat queued before the trim must not run after the release
        self._beats_open = False
        self._beat_timer: threading.Timer | None = None
        self._closed = False
        # the weights stay wired past the idle trim (``protect``)
        self._protected = False
        self.collections = 0
        self.trims = 0
        self.beats = 0

    def register_releaser(self, name: str, release: Callable[[], int | None]) -> None:
        """An engine's idle service: ``release()`` (on the MLX thread, once per idle trim, only while nothing is busy) drops
        what the engine keeps for the next request only (lazily built weights, pools, replay blocks) and returns the bytes it
        let go. Counted per name in :attr:`released`. A bound method is held weakly: an engine dropped without its
        unregister is not kept (with its weights) alive by the registry, and its entry goes at the next trim."""
        if inspect.ismethod(release):
            method_ref = weakref.WeakMethod(release)

            def weak_release() -> int | None:
                method = method_ref()
                return method() if method is not None else None

            weak_release.alive = lambda: method_ref() is not None  # type: ignore[attr-defined]
            release = weak_release
        with self._lock:
            self._releasers[name] = release
            self.released.setdefault(name, {"count": 0, "bytes": 0, "failures": 0})

    def unregister_releaser(self, name: str) -> None:
        with self._lock:
            self._releasers.pop(name, None)

    def _run_releasers(self) -> None:
        with self._lock:
            for name in [
                n
                for n, r in self._releasers.items()
                if not getattr(r, "alive", lambda: True)()
            ]:
                # its engine was dropped without unregistering
                del self._releasers[name]
                self.released.pop(name, None)
            todo = list(self._releasers.items())
        for name, release in todo:
            try:
                freed = int(release() or 0)
            except Exception:  # noqa: BLE001
                logger.warning("idle releaser %s failed", name, exc_info=True)
                with self._lock:
                    self.released[name]["failures"] += 1
                continue
            with self._lock:
                self.released[name]["count"] += 1
                self.released[name]["bytes"] += max(0, freed)
            if freed:
                logger.info("idle memory: %s released %d bytes", name, freed)

    def counters(self) -> dict[str, Any]:
        with self._lock:
            return {
                "collections": self.collections,
                "trims": self.trims,
                "beats": self.beats,
                "releasers": {n: dict(v) for n, v in self.released.items()},
            }

    def close(self) -> None:
        """The runner is going away: cancel the pending timers (each holds the runner and, through it, the model) for good."""
        self._awake.release()
        with self._lock:
            self._closed = True
            self._beats_open = False
            for timer in (self._timer, self._beat_timer):
                if timer is not None:
                    timer.cancel()
            self._timer = self._beat_timer = None

    def protect(self, on: bool) -> None:
        """The weights of our idle models stay wired past the idle trim. While the Mac has room, so that the next chat finds
        them there; and while a job outside the server holds memory: macOS compresses what is not wired when that job, or
        any other program, needs more than was thought, and the next chat then waits for all of it to come back (16 s,
        12-23). The limit is raised once and the heartbeat, which does the wiring, goes on. ``False`` releases them at once,
        unless a request or its idle window still holds them."""
        with self._lock:
            if self._closed or on == self._protected:
                return
            self._protected = on
        logger.info("idle memory: weights %s", "stay wired" if on else "may idle again")
        try:
            self._submit(self._guard if on else self._unguard)
        except Exception:  # noqa: BLE001
            logger.debug("weights guard could not be scheduled", exc_info=True)

    def let_go(self) -> bool:
        """Something needs the room of weights that only ``protect`` keeps wired. True: they go now, or by themselves when a
        request waits already, for the heartbeat has stopped for it. False: none are held, or the idle window holds them."""
        with self._lock:
            held = self._protected and self._timer is None
        if held:
            self.protect(False)
        return held

    def _guard(self) -> None:
        if self._busy() or not self._protected:
            return  # a request holds the limit itself, and its drain starts the heartbeat
        if not self._has_weights():
            with self._lock:
                self._beats_open = True
            if self._heartbeat_s > 0:
                self._arm_beat(max(1, self._beats_per_idle))
            return
        self._raise()
        with self._lock:
            self._beats_open = self._holding = True
        self._arm_beat(max(1, self._beats_per_idle))

    def _unguard(self) -> None:
        with self._lock:
            # a schedule that still runs releases the limit at its end
            if self._protected or self._timer is not None or self._busy():
                return
            self._beats_open = False
            if self._beat_timer is not None:
                self._beat_timer.cancel()
                self._beat_timer = None
            self._holding = False
        if self._held():
            self._release()

    def drained(self) -> None:
        """The runner has no work left: start the idle schedule."""
        self._awake.release()
        with self._lock:
            if self._closed:
                return
            self._beats_open = True
            self._t0 = time.monotonic()
        self._arm(0)
        self._arm_beat(self._beats_per_idle)

    def keep_awake(self) -> None:
        """Work is running: hold the no-idle-sleep assertion (cheap when held)."""
        self._awake.hold()

    def activity(self) -> None:
        """A request arrived: cancel what is pending (the pool stays) and keep the Mac awake until drained."""
        self._awake.hold()
        with self._lock:
            self._beats_open = False
            for timer in (self._timer, self._beat_timer):
                if timer is not None:
                    timer.cancel()
            self._timer = self._beat_timer = None

    def _arm_beat(self, left: int) -> None:
        if left <= 0:
            return
        timer = threading.Timer(self._heartbeat_s, self._fire_beat, args=(left,))
        timer.daemon = True
        with self._lock:
            if self._closed:
                return
            if self._beat_timer is not None:
                self._beat_timer.cancel()
            self._beat_timer = timer
        timer.start()

    def _fire_beat(self, left: int) -> None:
        with self._lock:
            if self._beat_timer is not threading.current_thread():
                return
            self._beat_timer = None
        try:
            self._submit(lambda: self._run_beat(left))
        except Exception:  # noqa: BLE001
            logger.debug("idle heartbeat could not be scheduled", exc_info=True)

    def _run_beat(self, left: int) -> None:
        if self._busy():
            return
        with self._lock:
            if not self._beats_open:
                return
        if not self._has_weights():
            self._arm_beat(left)
            return
        with self._lock:
            need_raise = self._protected and not self._holding
            self._holding = True
        if need_raise:
            self._raise()
        try:
            # the kernel runs OUTSIDE the lock: a contended GPU made the eval take 2.3-2.6 s
            # (production stall_reporter, 2026-12-16) and holding the lock across it made
            # ``_fire`` and the drain/busy path wait on the GPU
            self._beat()
        except Exception:  # noqa: BLE001
            logger.debug("idle heartbeat failed", exc_info=True)
            if (
                self._protected
            ):  # a job may run for hours: one failed beat must not end the guard
                self._arm_beat(left)
            return
        with self._lock:
            # re-check: a request that arrived during the beat closed the window
            if not self._beats_open:
                return
            self.beats += 1
        self._arm_beat(left if self._protected else left - 1)

    def _arm(self, stage: int) -> None:
        if stage >= len(self._stages):
            return
        due = sum(d for d, _, _ in self._stages[: stage + 1])
        delay = max(0.0, due - (time.monotonic() - self._t0)) if stage else due
        timer = threading.Timer(delay, self._fire, args=(stage,))
        timer.daemon = True
        with self._lock:
            if self._closed:
                return
            if self._timer is not None:
                self._timer.cancel()
            self._timer = timer
        timer.start()

    def _fire(self, stage: int) -> None:
        with self._lock:
            if self._timer is not threading.current_thread():
                return
            self._timer = None
        try:
            self._submit(lambda: self._run(stage))
        except Exception:  # noqa: BLE001
            logger.debug("idle memory stage could not be scheduled", exc_info=True)

    def _run(self, stage: int) -> None:
        if self._busy():
            return
        _, action, counter = self._stages[stage]
        try:
            action()
            setattr(self, counter, getattr(self, counter) + 1)
        except Exception:  # noqa: BLE001
            logger.debug("idle memory stage %d failed", stage, exc_info=True)
        last = stage == len(self._stages) - 1
        if last and self._protected:
            return (
                self._guard()
            )  # the heartbeat of this window may have ended before the trim
        if last:
            with self._lock:
                self._beats_open = False
        if last and (self._holding or self._held()):
            with self._lock:
                if self._beat_timer is not None:
                    self._beat_timer.cancel()
                    self._beat_timer = None
            self._holding = False
            try:
                self._release()
            except Exception:  # noqa: BLE001
                logger.debug("idle wired-limit release failed", exc_info=True)
        self._arm(stage + 1)


def _gib() -> tuple[float, float]:
    import mlx.core as mx

    return mx.get_active_memory() / 2**30, mx.get_cache_memory() / 2**30


def recommended_wired_limit() -> int:
    """The system's max recommended working set: the wired limit that keeps weights resident."""
    import mlx.core as mx

    # The GPU's figure, whatever the default device is: a CPU default (the zero-adapt census runs on it) reports no working set.
    return int(mx.device_info(mx.gpu)["max_recommended_working_set_size"])


def _wired_cap(limit: int) -> int:
    """Clamp a raised wired limit to the live load room — upstream mlx-serve a605f3a4's wiredCap
    (SPEC-46 L099): never promise more than what is already resident (the active memory) plus what
    the OS can actually give right now (``HostMemory.room``, beyond the macOS reserve — the same reading
    YUNSHU_MEMORY_ADMISSION holds requests on, so the wired policy and the admission gate never disagree
    about the room). A failed OS query leaves ``limit``
    unchanged: the clamp is a guard against pressure, not a new dependency. One-shot at the raise,
    like the upstream apply-time policy."""
    import mlx.core as mx

    from . import memory_admission, settings

    try:
        total = memory_admission.total_memory_bytes()
        avail = memory_admission.host_room(squeeze=True)
        if not total or avail is None:
            return limit
        reserve_gb = settings.get("YUNSHU_MEMORY_RESERVE_GB")
        reserve = (
            int(reserve_gb * 2**30)
            if reserve_gb
            else memory_admission.default_reserve_bytes(total)
        )
        room = max(0, avail - reserve)
        return min(limit, mx.get_active_memory() + room)
    except Exception:  # noqa: BLE001
        logger.debug("wired cap clamp failed — using the static limit", exc_info=True)
        return limit


def wants_wired_limit(model_bytes: int, limit: int) -> bool:
    """Whether a model is above half the working set. Since SPEC-49 (measured 2026-12-16: the hold
    pays for itself below that line too) this sizes the hold rather than gating it."""
    return model_bytes > limit * 0.5


# how long the GPU keeps memory wired after a command that used it (gone after 5 s, held by a beat a second: measured
# 12-23 with ``scripts/research/idle_weights_probe.py``)
GPU_KEEPS_S = 2.0
_GPU_USED_AT = float("-inf")
_GPU_WORK = 0
_GPU_LOCK = threading.Lock()
_BEAT_OPERAND = None
_WIRED_BEFORE: int | None = None


def model_parameter_bytes(model) -> int:
    """Bytes of a model's parameters (the parameters() tree is nested: flatten it first)."""
    from mlx.utils import tree_flatten

    total: int = sum(
        p.nbytes
        for _, p in cast(list[tuple[str, Any]], tree_flatten(model.parameters()))
    )
    # Streamed experts live in arena arrays held by a StreamedSwitch, which is not a Module: parameters()
    # does not see them (Flash-Next sized 5.6 GiB beside 60+ GiB of arenas).
    for _, mod in model.named_modules():
        arena = getattr(getattr(mod, "switch_mlp", None), "arena", None)
        total += int(sum(a.nbytes for a in getattr(arena, "arrays", {}).values()))
    return total


def wired_wanted(model) -> bool:
    """Whether generating with ``model`` is above half the working set — informational sizing since
    SPEC-49 (the hold is universal: measured 2026-12-16, follow-up re-pins cost +0.33 s without it
    even for a model well below the line)."""
    try:
        size, limit = model_parameter_bytes(model), recommended_wired_limit()
        wanted = wants_wired_limit(size, limit)
        logger.info(
            "wired limit sizing: resident %.1f GiB, working set %.1f GiB, wanted %s",
            size / 2**30,
            limit / 2**30,
            wanted,
        )
        return wanted
    except Exception:  # noqa: BLE001
        logger.debug("wired limit sizing failed", exc_info=True)
        return False


@contextlib.contextmanager
def gpu_work() -> Iterator[None]:
    """GPU work of ours: a step, a beat, an image, a transcription, a model load."""
    global _GPU_USED_AT, _GPU_WORK
    with _GPU_LOCK:
        _GPU_WORK += 1
    try:
        yield
    finally:
        with _GPU_LOCK:
            _GPU_WORK -= 1
            _GPU_USED_AT = time.monotonic()


def gpu_rests() -> bool:
    """No GPU work of ours, and none for so long that our memory is not wired any more."""
    return _GPU_WORK == 0 and time.monotonic() - _GPU_USED_AT > GPU_KEEPS_S


def wired_held() -> bool:
    """Whether this process holds the raised wired limit."""
    return _WIRED_BEFORE is not None


def hold_wired_for_generation(
    reason: str = "generation (wired hold)",
) -> None:
    """Raise the wired limit to the recommended working set if it is not held yet, logging the caller's
    ``reason`` so the log states why the limit went up. The generation side holds it for every model
    (parity row 74 — the removed stock BatchGenerator did this per call; SPEC-49 outcome 3 measured
    the hold paying for itself below half the working set) and the idle trim gives it back, so the hold
    spans the idle window after generation. The idle beat does not raise it (SPEC-49): a
    ``set_wired_limit`` on the MLX thread blocks every request arriving inside that call."""
    import mlx.core as mx

    global _WIRED_BEFORE
    if _WIRED_BEFORE is None:
        target = _wired_cap(recommended_wired_limit())
        _WIRED_BEFORE = mx.set_wired_limit(target)
        logger.info(
            "wired limit raised for %s (capped to the live load room: %.1f GiB)",
            reason,
            target / 2**30,
        )


def _beat() -> None:
    """One idle heartbeat: a tiny kernel that touches no model array, so Metal keeps the weights resident
    and outputs are unchanged (~1 ms). It never raises the wired limit (SPEC-49): the first beat after a
    trim ran ``set_wired_limit`` on the MLX thread and every request arriving inside that 100-260 ms call
    waited before admission (measured 2026-12-16). The raised limit comes from the generation side
    for every model (parity row 74; SPEC-49 outcome 3 measured the hold worth 0.33 s of follow-up
    latency) until the trim gives it back."""
    import mlx.core as mx

    global _BEAT_OPERAND
    if _BEAT_OPERAND is None:
        _BEAT_OPERAND = mx.ones((256, 256))
    with gpu_work():
        mx.eval(_BEAT_OPERAND @ _BEAT_OPERAND)
        mx.synchronize()


def _release_wired() -> None:
    import mlx.core as mx

    global _WIRED_BEFORE
    if _WIRED_BEFORE is not None:
        mx.set_wired_limit(_WIRED_BEFORE)
        _WIRED_BEFORE = None
        logger.info("idle memory: released the wired limit")


def _collect() -> None:
    from .mlx_executor import synchronize_streams

    synchronize_streams()
    before = _gib()
    gc.collect()
    after = _gib()
    logger.info(
        "idle memory: collected cycle garbage, active %.2f -> %.2f GiB",
        before[0],
        after[0],
    )


def _trim() -> None:
    from . import engagement
    from .footprint_sampler import return_freed_heap
    from .mlx_executor import sync_and_clear_cache

    gc.collect()
    before = _gib()
    sync_and_clear_cache()
    logger.info(
        "idle memory: %.2f GiB of freed heap given back",
        return_freed_heap() / (1 << 30),
    )
    after = _gib()
    engagement.count("idle_memory_return")
    logger.info(
        "idle memory: released the allocator pool, cache %.2f -> %.2f GiB",
        before[1],
        after[1],
    )
