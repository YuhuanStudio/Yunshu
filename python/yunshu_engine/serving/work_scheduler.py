"""CPU-only ordering for canonical prefill atoms and bounded decode quanta.

Estimates affect dispatch only. Cache lookup, token spans and sampling stay with
those requests' existing generators. After one overtaking atom, an interactive
waiter retains FIFO protection until its prefill completes. A selected atom that
enters its final 2048-token window finishes that episode through first-token
delivery before FIFO protection resumes; new arrivals cannot repeat the bypass.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, TypeVar

AGING_S = 10.0
TURN_POLL_S = 0.05  # how soon paused work that is no row looks again
MAX_PREFILL_SKIPS = 1
# Decode-first (vLLM chunked prefill, SGLang mixed batches): every running row
# advances alongside each prefill chunk. Separate generators cannot share a
# forward pass here, so a prefill atom of t seconds earns decode time
# DECODE_SHARE * t (parity), capped. The work is conserved: a short request
# that finishes inside the window costs the long prefill only its own decode
# time, but its tokens no longer trickle out one per 2048-token atom.
DECODE_SHARE = 1.0
# Only rows within their first DECODE_EARLY_TOKENS tokens (a tool call, a JSON
# answer, the start of a reply) get the generous share. Once every decoding row
# is past that, a long reply earns YUNSHU_DECODE_TAIL_SHARE (0.5), which bounds how much a
# long cold prefill is slowed by someone else's long generation.
# Measured (27B, `scripts/research/conc_probe.py` stagger: a 1500-token reply is running, a ~10K-token
# prompt arrives; one run each, 2026-10-24; decode speed varies ~30% run to run):
#   share 0.05: running row 2.5 tok/s during the newcomer's prefill, newcomer TTFT 5.98 s
#   share 0.25: running row 6.0 tok/s,                               newcomer TTFT 6.79 s (+13%)
#   share 0.50: running row 13.0 tok/s,                              newcomer TTFT 7.58 s (+27%)
# 0.25 more than doubles the running row's speed for a 13% later first token. The prefill atoms run at
# the same ~1,130 tok/s in every case: an apparent prefill crawl is a request waiting for its turn.
DECODE_EARLY_TOKENS = 48
DECODE_QUANTUM_MAX_S = 4.0
# A row that has just received its first token gets one burst of decode before
# the next prefill atom, so a short tool call or answer completes inside a
# single window instead of waiting for a second long atom (~2-3 s each).
DECODE_FIRST_BURST_S = 1.0
PRIMARY_HANDOFF_S = 0.10
# A speculative-lane slice with a peer group keeps stepping the lane until one real round ran (a step
# longer than SPEC_ROUND_S) or SPEC_SLICE_STEPS steps: its tokens leave one per step, and the peer's
# step in between would otherwise cap the lane row at the peer's token rate.
SPEC_ROUND_S = 0.008
SPEC_SLICE_STEPS = 40
# After a slice, a request still between templating and submit gets this long
# (at most PREPARE_WAIT_MAX times per episode, 48 ms in all) to reach the queue
# before the next prefill atom starts.
PREPARE_WAIT_S = 0.004
PREPARE_WAIT_MAX = 12
PREFILL_TOKEN_S = 0.00121
FIXED_S = 0.236


def decode_quantum(atom_s: float, early: bool = True) -> float:
    """Decode time owed to running rows after a prefill atom that took ``atom_s``."""
    if early:
        share = DECODE_SHARE
    else:
        from .. import settings

        share = settings.get("YUNSHU_DECODE_TAIL_SHARE")
    # No absolute floor: the old 75 ms floor (two 27B-class decode steps) owed rows of a small model (~1 ms steps) dozens of decode steps
    # after a 40 ms prefill step: a new 4K request on Qwen3.5-2B took 1.07 s beside two streams instead of 0.62 s (measured 2026-11-28).
    return min(DECODE_QUANTUM_MAX_S, share * atom_s)


@dataclass(frozen=True)
class Work:
    arrived: float
    last_service: float
    uncached_tokens: int
    priority: int = 0
    restore_s: float = 0.0
    skips: int = 0

    def key(self, now: float) -> tuple[float, ...]:
        waited = max(0.0, now - self.last_service)
        if waited >= AGING_S or (
            self.priority >= 0 and self.skips >= MAX_PREFILL_SKIPS
        ):
            return (0.0, self.arrived)
        service = FIXED_S + PREFILL_TOKEN_S * max(1, self.uncached_tokens)
        service += max(0.0, self.restore_s)
        # HRRN until bounded overtaking promotes an interactive prefill to FIFO.
        # Background work yields until idle. Smaller remaining work breaks equal ratios.
        return (
            1.0,
            float(self.priority < 0),
            -(1 + waited / service),
            service,
            self.arrived,
        )


class _Queued(Protocol):
    subagent: bool
    queued: float


_J = TypeVar("_J", bound=_Queued)


class Policy:
    """The one place that says who may start and who is ahead. The gateway (the queue position it reports) and the
    batch runner's slice loop both ask these functions; nothing else spells the rule.

    Two request classes: interactive (priority 0 or more) and background (below zero: a key or a request marked
    background, batch lines, evals, a client's title request). Background rows get GPU time only while no
    interactive request is present in the process."""

    INTERACTIVE_PRIORITY = 0
    BACKGROUND_PRIORITY = -1
    CLASSES = ("interactive", "background")
    # opencode launches its title request before the agent turn it belongs to: this long a gateway-side wait
    # keeps the title out of the non-preemptible first prefill of an idle server.
    TITLE_GRACE_S = 0.5
    # A forward cannot be left once submitted, so a person who arrives waits for the one at work: a background
    # row's prefill steps are kept short (at 200K tokens a 2048-token step of the 9B took 2 to 4 s). Short steps
    # cost throughput (every step reads the whole KV), so they are this short only while somebody has been here
    # lately; with nobody there they are three times as long, the most a first chat after the break waits.
    BACKGROUND_SPAN_S = 0.1
    BACKGROUND_AWAY_SPAN_S = 0.3
    BACKGROUND_RECENT_S = 600.0
    # a turn that has waited this long starts in the next gap, however short: requests every few seconds would
    # otherwise keep it out for ever
    BACKGROUND_AGED_S = 180.0

    @classmethod
    def background_away(cls, quiet_s: float) -> bool:
        """Whether nobody has been served for so long that background rows may take longer steps."""
        return quiet_s >= cls.BACKGROUND_RECENT_S

    @staticmethod
    def is_background(priority: int) -> bool:
        return priority < 0

    @classmethod
    def class_of(cls, priority: int) -> str:
        return cls.CLASSES[priority < 0]

    @staticmethod
    def may_start(
        priority: int,
        interactive_present: bool,
        quiet_s: float,
        linger_s: float,
        waited_s: float = 0.0,
    ) -> bool:
        """Interactive work always starts. Background work waits while interactive work exists, and a new background
        turn does not begin until ``linger_s`` seconds have passed without any: the next request of an agent's tool
        loop or a person's follow-up finds the GPU free instead of inside an indivisible cache restore."""
        if priority >= 0:
            return True
        aged = waited_s >= Policy.BACKGROUND_AGED_S
        return not interactive_present and (quiet_s >= linger_s or aged)

    @staticmethod
    def blocks_later(priority: int, held_s: float) -> bool:
        """An interactive request held for memory for ``AGING_S`` is not overtaken: no later arrival is admitted
        until it is. A held auxiliary request blocks nobody."""
        return priority >= 0 and held_s >= AGING_S

    @staticmethod
    def admission_order(jobs: list[_J], now: float) -> list[_J]:
        """Arrival order, except that a client's subagent requests let its other waiting requests go first, for
        ``AGING_S`` at most. This is all that sets them apart: once admitted they run like any interactive row."""
        if not any(j.subagent for j in jobs):
            return list(jobs)
        return sorted(
            jobs, key=lambda j: (j.subagent and now - j.queued < AGING_S, j.queued)
        )

    @staticmethod
    def interactive_present(priorities: Iterable[int], preparing: bool = False) -> bool:
        """True when any interactive request is queued or running; a call still preparing (no row yet) counts
        as interactive until its metadata arrives."""
        return preparing or any(p >= 0 for p in priorities)

    @staticmethod
    def is_ahead(
        priority: int, arrived: float, other_priority: int, other_arrived: float
    ) -> bool:
        """True when a request of (``other_priority``, ``other_arrived``) is served before one of
        (``priority``, ``arrived``): higher priority first, then arrival order."""
        return other_priority > priority or (
            other_priority == priority and other_arrived <= arrived
        )


class _Runner(Protocol):
    def interactive_work(self) -> bool: ...
    def memory_wanted(self) -> bool: ...
    def holds_background(self) -> bool: ...


class _Count:
    """How many interactive requests are in one state now."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.n = 0

    def add(self, k: int) -> None:
        with self._lock:
            self.n += k


class _Held:
    """One request counted; ``leave`` may be called twice (a request found to be background)."""

    def __init__(self, count: _Count) -> None:
        self._count: _Count | None = count
        count.add(1)

    def leave(self) -> None:
        count, self._count = self._count, None
        if count is not None:
            count.add(-1)

    def __enter__(self) -> _Held:
        return self

    def __exit__(self, *exc: object) -> None:
        self.leave()


def event_priority(cancel_event: object, otherwise: int = 0) -> int:
    """The priority now of the request behind a cancel event (``RequestTracker.register`` puts its class there)."""
    work = getattr(cancel_event, "work", None)
    return work.priority if isinstance(work, WorkClass) else otherwise


def event_background(cancel_event: object) -> bool:
    return Policy.is_background(event_priority(cancel_event))


class _Place(Protocol):
    def wanted(self) -> bool: ...


class WorkClass:
    """Whether one request is interactive or background, now. Whatever serves the request holds this one object (its
    record, its cancel events, its context), so a change by the user is seen by all of them at once."""

    def __init__(self, priority: int = 0, reason: str | None = None) -> None:
        self._lock = threading.Lock()
        self.priority = priority
        # why it is background ("key", "header", "user", or the recognized client request); None: interactive
        self.reason = reason
        self._served = 0
        self._present: _Held | None = None
        self.places: list[_Place] = []  # what it holds that others may wait for
        self.waits = False  # paused, or not started, for an interactive request

    @property
    def background(self) -> bool:
        return Policy.is_background(self.priority)

    @property
    def name(self) -> str:
        return Policy.class_of(self.priority)

    def change(self, priority: int, reason: str | None = None) -> None:
        with self._lock:
            self.priority = priority
            self.reason = reason if self.background else None
            self._count()

    def lower(self, reason: str) -> None:
        self.change(Policy.BACKGROUND_PRIORITY, reason)

    @contextlib.contextmanager
    def served(self, talks: bool = False) -> Iterator[None]:
        """The request is being served: while it is interactive, background work waits for it. ``talks``: it is part
        of a conversation (a person reads its answer), so a new background turn lingers after it."""
        with self._lock:
            self._served += 1
            self._count()
        try:
            yield
        finally:
            with self._lock:
                self._served -= 1
                self._count()
            if talks and not self.background:
                PRESENCE.spoke()

    def _count(self) -> None:
        present = self._served > 0 and not self.background
        if present and self._present is None:
            self._present = PRESENCE.enter()
        elif not present and self._present is not None:
            self._present.leave()
            self._present = None

    def must_wait(self) -> bool:
        """It is background and an interactive request is served. Not while one waits for what only the end of this
        request gives back: a place it holds, or memory."""
        return (
            self.background
            and PRESENCE.interactive_present()
            and not any(place.wanted() for place in self.places)
            and not PRESENCE.memory_wanted()
        )

    async def turn(self, gone: Callable[[], bool] = lambda: False) -> None:
        """For work that is no row of a runner: before it starts and between two of its steps."""
        try:
            while self.must_wait() and not gone():
                self.waits = True
                await asyncio.sleep(TURN_POLL_S)
        finally:
            self.waits = False


# The class of the request the running code serves; None: nobody's request, interactive. Set by the gateway's class layer.
current_class: ContextVar[WorkClass | None] = ContextVar(
    "yunshu_current_class", default=None
)


def background_now() -> bool:
    """Whether the running code serves a background request."""
    work = current_class.get()
    return work is not None and work.background


class Presence:
    """What every runner of the process must know about interactive work it does not own: a request is being served
    (any model, any modality), or one is held for memory. Each loaded model has its own runner, and all of them share
    one GPU and one memory."""

    # A held request is judged on a host reading up to 0.5 s old: the next row is given up only after a reading
    # that shows what the last one gave back.
    YIELD_EVERY_S = 1.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._served, self._held = _Count(), _Count()
        self._yielded_at = float("-inf")
        self.spoke_at = float("-inf")
        # jobs outside the server hold memory: they are ended before any background row
        self.external_holds: Callable[[], bool] = lambda: False
        # told the moment an interactive request is counted, on the counting thread
        self.on_arrival: Callable[[], None] = lambda: None
        # runners also answer for rows no HTTP request stands behind (realtime, detached responses, embedding use)
        self._runners: weakref.WeakSet[_Runner] = weakref.WeakSet()

    def enter(self) -> _Held:
        """An interactive request is served from now until ``leave``."""
        held = _Held(self._served)
        self.on_arrival()
        return held

    def hold(self) -> _Held:
        """An interactive request that is no row of a runner waits for memory until ``leave``."""
        return _Held(self._held)

    def add_runner(self, runner: _Runner) -> None:
        with self._lock:
            self._runners.add(runner)

    def interactive_present(self) -> bool:
        if self._served.n > 0:
            return True
        with self._lock:
            runners = list(self._runners)
        return any(r.interactive_work() for r in runners)

    def spoke(self) -> None:
        """A person was here just now: a conversation's request ended, or a voice session heard or said something."""
        self.spoke_at = time.monotonic()

    def quiet_s(self) -> float:
        """Seconds since a person was last here (infinite before the first)."""
        return time.monotonic() - self.spoke_at

    def memory_wanted(self) -> bool:
        """An interactive request is held for memory somewhere: background rows give theirs up."""
        if self._held.n > 0:
            return True
        with self._lock:
            runners = list(self._runners)
        return any(r.memory_wanted() for r in runners)

    def background_holds_memory(self) -> bool:
        if self.external_holds():
            return True
        with self._lock:
            runners = list(self._runners)
        return any(r.holds_background() for r in runners)

    def take_yield(self) -> bool:
        """True for the one runner that may give up a background row now."""
        if self.external_holds():
            return False
        now = time.monotonic()
        with self._lock:
            if now - self._yielded_at < self.YIELD_EVERY_S:
                return False
            self._yielded_at = now
            return True


POLICY = Policy()
PRESENCE = Presence()
