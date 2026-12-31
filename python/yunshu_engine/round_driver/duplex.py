"""Persistent live rows, advanced only by RoundDriver.step on the MLX thread.

The socket side submits seconds and reads bounded output. Neither side starts a
second generation loop. Cache pressure terminates a row explicitly; it never
silently resets a live conversation.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from typing import Any

BACKLOG_PIECES = (
    8  # pieces of sound, about a second each, that may wait for a slow client
)
BACKLOG_STEPS = 32  # step reports that may wait
# a talk is ended for want of memory only when it is short for this long
SHORT_SECONDS = 5.0
STUCK = 1024  # events a client that reads nothing may leave before the session ends
INPUT_SECONDS = 2  # how far a client may run ahead of real time while its sound waits
WAITING_SECONDS = 30  # and how much may wait when it is the model that is late


def _kind(value):
    return value[0] if isinstance(value, tuple) and value else None


class DuplexClosedError(RuntimeError):
    pass


class DuplexRow:
    """One session's bounded mailbox and model continuation.

    ``make`` returns a backend on the MLX thread. ``backend.start/second`` are
    generators: each yield is one bounded forward or codec call. Ordinary chat
    rounds and other live rows run between advances.
    """

    def __init__(self, make, wake):
        self.make, self.wake = make, wake
        self.backend: Any = None
        self.work: Any = None
        self.inputs: deque = deque()
        self.results: deque = deque()
        self.output: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.closed: str | None = None
        self.interrupted = threading.Event()
        self.initialized = False
        self.arrived: deque = deque()  # when each waiting second came
        self.since: float | None = None  # where the client's sound began, in wall time
        self.seconds_in = 0
        self.queued_ms = 0.0
        self.epoch = 0
        self.admit = lambda: True
        self.short_since: float | None = None  # since when memory was refused
        self.advancing = False
        self.end_reason = None
        self.start_bytes = 512 << 20
        self.speak_threshold: float | None = None  # None: the model's own

    @property
    def ready(self):
        with self.lock:
            return self.closed is None and (
                not self.initialized
                or self.work is not None
                or bool(self.inputs)
                or self.interrupted.is_set()
            )

    def append(self, sound, picture=None):
        self.append_seconds([(sound, picture)])

    def append_seconds(self, seconds):
        """Accept a socket append atomically, including its optional next frame."""
        with self.lock:
            if self.closed:
                raise DuplexClosedError(self.closed)
            now = time.monotonic()
            if not self._fits(len(seconds), now):
                raise ValueError(
                    "Duplex input is more than two seconds ahead of real time; send at the pace of the microphone"
                )
            self.seconds_in += len(seconds)
            self.inputs.extend(seconds)
            self.arrived.extend([now] * len(seconds))
        self.wake()

    def fits(self, count) -> bool:
        """Whether ``count`` more seconds of sound are taken now."""
        with self.lock:
            return self._fits(count, time.monotonic())

    def _fits(self, count, now) -> bool:
        """A client that sends at the pace of its microphone is never refused because the model is late (another
        talk, a busy machine, the session still opening): only sound ahead of real time waits for room."""
        if not count:
            return True
        # ``since``: when this much sound would have started at real time. One second may already be there; a client
        # that paused earns no more than that to send faster later.
        started = now - self.seconds_in - 1
        if self.since is None or self.since < started:
            self.since = started
        ahead = self.seconds_in + count - (now - self.since)
        waiting = len(self.inputs) + count
        return bool(
            waiting <= WAITING_SECONDS
            and (waiting <= INPUT_SECONDS or ahead < INPUT_SECONDS - 0.5)
        )

    def tool_result(self, call_id, result):
        self._beside("tool_result", call_id, result)

    def type_text(self, text):
        self._beside("type_text", text)

    def app_event(self, kind, text):
        self._beside("app_event", kind, text)

    def _beside(self, method, *words):
        """What reaches the model beside the sound, with the next second of it."""
        with self.lock:
            if self.closed:
                raise DuplexClosedError(self.closed)
            if len(self.results) >= 32:
                raise ValueError(
                    "Too many duplex tool results, typed words and events are waiting"
                )
            self.results.append((method, words))

    def interrupt(self):
        # Set from the receive loop: the next advance sees it even during prefill,
        # speech codes, tools, or backpressure. Already queued audio is discarded.
        with self.lock:
            if self.closed:
                return
            self.epoch += 1
            self.interrupted.set()
            self._clear_output(keep_control=True)
        self.wake()

    @staticmethod
    def control(value):
        return (
            isinstance(value, tuple)
            and bool(value)
            and value[0] in {"tool", "usage", "ready", "step"}
        )

    def _clear_output(self, keep_control=False):
        kept = []
        while True:
            try:
                _, value = self.output.get_nowait()
                if keep_control and self.control(value):
                    kept.append(value)
            except queue.Empty:
                break
        for value in kept:
            self.output.put_nowait((self.epoch, value))

    def emit(self, value):
        if _kind(value) == "step" and isinstance(value[1], dict):
            value[1]["queued_ms"] = self.queued_ms  # waited before the model took it
        with self.lock:
            if self.closed or (self.interrupted.is_set() and not self.control(value)):
                return
            self.output.put_nowait((self.epoch, value))
            self._shed()
            stuck = self.output.qsize() > STUCK
        if stuck:
            self.end_reason = "Duplex output overflow: the client reads nothing"
            if not self.advancing:
                self.close(self.end_reason)

    def _shed(self):
        """A client slower than the talk loses the oldest sound first; turns, tool calls and usage are never
        dropped."""
        with self.output.mutex:
            waiting = self.output.queue
            sounds = [
                i
                for i, (_, v) in enumerate(waiting)
                if _kind(v) == "speech" and v[2] is not None and len(v[2])
            ]
            for i in sounds[: max(0, len(sounds) - BACKLOG_PIECES)]:
                epoch, (kind, step, sound) = waiting[i]
                waiting[i] = (epoch, (kind, step, sound[:0]))
            steps = [i for i, (_, v) in enumerate(waiting) if _kind(v) == "step"]
            for i in reversed(steps[: max(0, len(steps) - BACKLOG_STEPS)]):
                del waiting[i]

    def advance(self):
        """One yield, on the shared MLX thread; failures belong to this session."""
        if self.closed:
            return
        try:
            if not self.admit():
                # often another program's moment: the talk waits a little for it, as other requests do
                now = time.monotonic()
                self.short_since = self.short_since or now
                if now - self.short_since >= SHORT_SECONDS:
                    self.close(
                        "Duplex step refused: insufficient memory; start a new session"
                    )
                else:
                    time.sleep(0.02)  # asked again at once, it would only spin
                return
            self.short_since = None
            if self.backend is None:
                self.backend = self.make()
                self.make = None
                self.work = self.backend.start()
            if self.interrupted.is_set() and self.initialized:
                self.interrupted.clear()
                self.backend.interrupt()
            if self.work is None:
                with self.lock:
                    if not self.inputs:
                        return
                    sound, picture = self.inputs.popleft()
                    came = self.arrived.popleft() if self.arrived else None
                    self.queued_ms = (time.monotonic() - came) * 1000 if came else 0.0
                    results, self.results = self.results, deque()
                if self.speak_threshold is not None:
                    self.backend.set_speak_threshold(self.speak_threshold)
                for method, words in results:
                    getattr(self.backend, method)(*words)
                self.work = self.backend.second(sound, picture, self.emit)
            try:
                self.advancing = True
                try:
                    next(self.work)
                finally:
                    self.advancing = False
            except StopIteration:
                self.work = None
                starting = not self.initialized
                self.initialized = True
                if starting:
                    self.emit(("ready", None, None))
            if self.end_reason:
                self.close(self.end_reason)
        except Exception as exc:
            from .recovery import command_failed

            self.close(str(exc))
            if command_failed(exc):
                raise  # a failed device command also invalidates chat work beside it

    @property
    def nbytes(self):
        return self.backend.nbytes if self.backend is not None else 0

    def close(self, reason="Duplex session closed"):
        """On the MLX thread; all queued input, output and owned arrays leave now."""
        reason = reason or "Duplex session ended"
        with self.lock:
            if self.closed:
                return 0
            held = self.nbytes
            self.closed = reason
            self.inputs.clear()
            self.arrived.clear()
            self.results.clear()
        if self.work is not None:
            self.work.close()
            self.work = None
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.make = None
        self.wake = lambda: None
        self.admit = lambda: False
        self._clear_output()
        # A terminal has reserved room even when the client stopped reading.
        self.output.put_nowait((self.epoch, DuplexClosedError(reason)))
        return held

    async def receive(self):
        """No blocking worker thread per idle microphone; a wakeable bounded queue."""
        while True:
            try:
                epoch, value = self.output.get_nowait()
            except queue.Empty:
                if self.closed:
                    raise DuplexClosedError(self.closed) from None
                await asyncio.sleep(0.005)
                continue
            if isinstance(value, BaseException):
                raise value
            if epoch == self.epoch or self.control(value):
                return value


class DuplexRows:
    """Round-robin continuations beside the driver's ordinary token rows."""

    def __init__(self):
        self.rows: deque[DuplexRow] = deque()
        self.served = False

    @property
    def ready(self):
        return any(row.ready for row in self.rows)

    @property
    def nbytes(self):
        return sum(row.nbytes for row in self.rows)

    def add(self, row):
        self.rows.append(row)

    def step(self):
        for _ in range(len(self.rows)):
            row = self.rows.popleft()
            if row.closed:
                continue
            self.rows.append(row)
            if row.ready:
                row.advance()
                return

    def step_for(self, budget):
        """Advances of the live rows in turn until ``budget`` seconds have passed or none has work: an advance is a
        few milliseconds, and one for each turn of the chat left two talks behind real time."""
        until = time.perf_counter() + budget
        self.step()
        while time.perf_counter() < until and self.ready:
            self.step()

    def reclaim(self, want):
        freed = 0
        for row in list(self.rows):
            if freed >= want:
                break
            freed += row.close(
                "Duplex session ended under memory pressure; start a new session"
            )
        self.rows = deque(row for row in self.rows if not row.closed)
        return freed

    def close(self, reason):
        for row in self.rows:
            row.close(reason)
        self.rows.clear()
