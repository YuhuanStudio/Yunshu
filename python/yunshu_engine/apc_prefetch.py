"""Read the SSD-tier files of a prefix-cache hit into the OS page cache off the MLX thread.

A restore of a long checkpoint from the SSD tier reads its safetensors file (and its shared chunk files) on the MLX
thread, and every other row's decode waits for it (production 12-14: 102 of 105 ``_restore`` stalls of 2.3-2.5 s sat
under ``load_exact_cache``). Here the file bytes are read by a worker thread (file reads release the GIL) while the
other rows keep decoding; the lookup that runs once the job is admitted finds them in memory.

Nothing here touches MLX: a prefetch only reads bytes and drops them, so it cannot change what a restore returns.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import apc_chunks, stop_budget

logger = logging.getLogger(__name__)

READ_BLOCK = 4 << 20
READERS = 4
CLOSE_WAIT_S = 5.0
RATE_WINDOW_S = 2.5
PAUSE_MIN_S = 3.0
PAUSE_GAIN_SHARE = 0.2
PROGRESS_GAP_S = 0.25
#: a finished prefetch is trusted this long; after it the files may have left the page cache, so the next ask reads again
READY_TTL_S = 120.0


#: a 16 KiB read at a random offset of a file the page cache holds takes a few microseconds; from the SSD, 60 us or more
RESIDENT_LATENCY_S = 30e-6
PROBE_SAMPLES = 32
PROBE_BYTES = 16 << 10


def looks_resident(path: Path) -> bool:
    """True when small reads spread over ``path`` are served from the page cache: the median of PROBE_SAMPLES timed reads is
    under RESIDENT_LATENCY_S. (a mincore check came back non-resident for files the cache served at memory speed, so it is not used.)
    False when it cannot be told; the probe reads a few pages, which only warms them."""
    try:
        size = os.stat(path).st_size
        if size < PROBE_BYTES * PROBE_SAMPLES:
            return True  # a few pages: reading it costs nothing
        step = size // PROBE_SAMPLES
        times = []
        fd = os.open(path, os.O_RDONLY)
        try:
            for k in range(PROBE_SAMPLES):
                off = k * step + (k * 7919 % 64) * 4096
                t0 = time.perf_counter()
                os.pread(fd, PROBE_BYTES, min(off, size - PROBE_BYTES))
                times.append(time.perf_counter() - t0)
        finally:
            os.close(fd)
        times.sort()
        return times[len(times) // 2] < RESIDENT_LATENCY_S
    except OSError:
        return False


def warm_files(files: Sequence[Path], *, cancel=None, progress=None) -> int:
    """Warm files using one reusable buffer; cancellation is checked between bounded reads."""
    total = 0
    buf = bytearray(READ_BLOCK)
    view = memoryview(buf)
    for path in files:
        if cancel is not None and cancel.is_set():
            break
        try:
            size = path.stat().st_size
            if looks_resident(Path(path)):
                if progress is not None:
                    progress(size)
                continue
            with open(path, "rb", buffering=0) as f:
                while cancel is None or not cancel.is_set():
                    n = f.readinto(view)
                    if not n:
                        break
                    total += n
                    if progress is not None:
                        progress(n)
        except OSError:
            break
    return total


@dataclass
class ReadProgress:
    total: int
    started: float | None = None
    requested: float | None = None
    delivered: int = 0
    failed: bool = False
    last_delivery: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)
    users: set[int] = field(default_factory=set)

    samples: deque = field(default_factory=deque)

    def begin(self, now: float) -> None:
        """Called by the first reader, never by the coordinator's queue."""
        if self.requested is None:
            self.requested = now
        if self.started is None:
            self.started = now
            self.samples.append((now, self.delivered))

    def deliver(self, n: int, now: float) -> None:
        self.begin(now)
        # After a pause, measure the resumed disk anew rather than treating the
        # pause as the speed of the new reads. The pause has its own gain budget. A disk that had to wake up before its
        # first byte has paused too.
        if now - (self.last_delivery or self.started or now) > RATE_WINDOW_S:
            self.samples.clear()
            self.samples.append((now, self.delivered))
        self.delivered += n
        self.last_delivery = now
        if now - self.samples[-1][0] >= 0.05:
            self.samples.append((now, self.delivered))
        while len(self.samples) > 2 and self.samples[1][0] <= now - RATE_WINDOW_S:
            self.samples.popleft()

    def worth_waiting(
        self,
        now: float,
        compute_s: float,
        *,
        requested: float | None = None,
        queued_bytes: int = 0,
        disk_rate: float | None = None,
    ) -> bool:
        """Bound all waiting, including the queue, by saved prefill plus three seconds.

        The recent rate and pause budget govern disk time within that hard limit.
        Initial calibration shares the pause budget and never restarts per block.
        ``requested`` is per lease: joining a flight does not inherit another
        conversation's elapsed wait. Calls and updates hold the prefetcher's lock.
        """
        if self.delivered >= self.total:
            return True
        asked = self.requested if requested is None else requested
        if asked is not None and now - asked >= max(0.0, compute_s) + 3.0:
            return False
        if disk_rate is not None and queued_bytes:
            waited = max(0.0, now - asked) if asked is not None else 0.0
            if (
                waited + (queued_bytes + self.total - self.delivered) / disk_rate
                >= compute_s
            ):
                return False
        if self.started is None:
            return True
        gap = now - (self.last_delivery or self.started)
        if gap > PROGRESS_GAP_S:
            return gap <= max(PAUSE_MIN_S, PAUSE_GAIN_SHARE * compute_s)
        if not self.samples:
            return True
        stamp, count = self.samples[0]
        elapsed = now - stamp
        if now - self.started < max(PAUSE_MIN_S, PAUSE_GAIN_SHARE * compute_s):
            return True
        rate = (self.delivered - count) / max(elapsed, 1e-6)
        waited = max(0.0, now - asked) if asked is not None else 0.0
        return bool(rate and waited + (self.total - self.delivered) / rate < compute_s)


class _ReadPool:
    """Small daemon pool: a kernel read must not hold interpreter exit hostage.

    ThreadPoolExecutor registers even daemon workers for an unbounded atexit
    join. These workers deliberately have no such registration.
    """

    def __init__(self, workers: int, name: str) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self.threads = [
            threading.Thread(target=self._work, daemon=True, name=f"{name}_{i}")
            for i in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def submit(self, fn, *args) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("APC read pool closed")
            self._queue.put((future, fn, args))
        return future

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            future, fn, args = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            while True:
                try:
                    future, _, _ = self._queue.get_nowait()
                except queue.Empty:
                    break
                future.cancel()
                # Wake as_completed() in coordinators waiting for queued reads.
                future.set_running_or_notify_cancel()
            for _ in self.threads:
                self._queue.put(None)


class DiskPrefetcher:
    """Single flight per file list, with bounded concurrent reads and per-request leases."""

    def __init__(self, discard=None, ttl: float = READY_TTL_S) -> None:
        self._discard = discard
        self._pool = _ReadPool(READERS, "apc-prefetch")
        # Coordinators never occupy the readers they wait for.
        self._coordinators = _ReadPool(2, "apc-prefetch-group")
        self._lock = threading.Lock()
        self._jobs: dict[tuple, tuple[concurrent.futures.Future, float]] = {}
        self._progress: dict[tuple, ReadProgress] = {}
        self._disk_progress = ReadProgress(0)
        self._ttl = ttl
        self._closed = False
        self.started = 0
        self.finished = 0
        self.bytes_read = 0

    def ready(self, files: Sequence[Path], *, owner=None, compute_s=None) -> bool:
        """Start/join the read. A budget refusal sets ``owner['bypass']`` for RAM-only admission."""
        key = tuple(files)
        if not key:
            return True
        now = time.perf_counter()
        with self._lock:
            if self._closed:
                if owner is not None:
                    owner["bypass"] = True
                return True
            requested = (
                owner.setdefault("wait_started", now) if owner is not None else None
            )
            held = self._jobs.get(key)
            state = self._progress.get(key)
            if held is not None:
                assert state is not None
                fut, stamp = held
                if fut.done() and state.failed and now - stamp < self._ttl:
                    if owner is not None:
                        owner["bypass"] = True
                    return True
                if fut.done() and now - stamp < self._ttl and not state.cancel.is_set():
                    return True
                if not fut.done() and not state.cancel.is_set():
                    if owner is not None:
                        state.users.add(id(owner))
                    ahead = 0
                    for k, prior in self._progress.items():
                        if k == key:
                            break
                        if not prior.cancel.is_set() and not self._jobs[k][0].done():
                            ahead += max(0, prior.total - prior.delivered)
                    disk = self._disk_progress
                    rate = None
                    if (
                        compute_s is not None
                        and disk.started is not None
                        and disk.samples
                        and disk.last_delivery
                        and now - disk.last_delivery <= PROGRESS_GAP_S
                        and now - disk.started
                        >= max(PAUSE_MIN_S, PAUSE_GAIN_SHARE * compute_s)
                    ):
                        stamp, count = disk.samples[0]
                        measured = (disk.delivered - count) / max(now - stamp, 1e-6)
                        rate = measured if measured > 0 else None
                    if compute_s is not None and not state.worth_waiting(
                        now,
                        compute_s,
                        requested=requested,
                        queued_bytes=ahead,
                        disk_rate=rate,
                    ):
                        logger.info(
                            "APC prefetch bypass: %.0f/%.0f MiB delivered in %.1f s; "
                            "saved prefill budget %.1f s; admitting with RAM lookup only",
                            state.delivered / (1 << 20),
                            state.total / (1 << 20),
                            now - (state.started if state.started is not None else now),
                            compute_s,
                        )
                        if owner is not None:
                            owner["bypass"] = True
                            state.users.discard(id(owner))
                        if not state.users:
                            state.cancel.set()
                        return True
                    return False
                if not fut.done():
                    # Cancellation cannot interrupt a kernel read: never queue another behind it.
                    if owner is not None:
                        owner["bypass"] = True
                    return True
            try:
                size = sum(p.stat().st_size for p in key)
            except OSError:
                size = 0
            state = ReadProgress(size, requested=now)
            if owner is not None:
                state.users.add(id(owner))
            self._progress[key] = state
            fut = self._coordinators.submit(self._run, key, state)
            self._jobs[key] = (fut, now)
            self.started += 1
            for k in [
                k
                for k, (f, s) in self._jobs.items()
                if f.done() and now - s > 4 * self._ttl
            ]:
                del self._jobs[k]
                self._progress.pop(k, None)
        return False

    def release(self, owner: dict) -> None:
        key = tuple(owner.get("files", ()))
        with self._lock:
            state = self._progress.get(key)
            if state is not None and not self._jobs[key][0].done():
                state.users.discard(id(owner))
                if not state.users:
                    state.cancel.set()

    def _run(self, key: tuple, state: ReadProgress | None = None) -> int:
        t0 = time.perf_counter()

        def delivered(n):
            if state is not None:
                with self._lock:
                    now = time.perf_counter()
                    state.deliver(n, now)
                    self._disk_progress.deliver(n, now)

        def read(path):
            if state is not None and state.cancel.is_set():
                return 0
            if state is not None:
                with self._lock:
                    state.begin(time.perf_counter())
            size = Path(path).stat().st_size
            warmed = 0
            verified = 0

            def warm_progress(n):
                nonlocal warmed
                warmed += n
                delivered(n)

            def hash_progress(n):
                nonlocal verified
                verified += n
                delivered(n)

            # Hashing already reads the payload into the page cache. Only unverified files
            # need this pass; files proved earlier still need the residency/warming check.
            if self._discard is not None:
                seen = apc_chunks.damaged(
                    Path(path),
                    cancel=state.cancel if state else None,
                    progress=hash_progress,
                    strict=True,
                )
                if seen is not None:
                    self._discard(Path(path), seen)
                    delivered(max(0, size - verified))
                    return verified
            if state is not None and state.cancel.is_set():
                return verified
            if verified:
                delivered(max(0, size - verified))  # header, also read by verification
                return verified
            n = warm_files(
                [path], cancel=state.cancel if state else None, progress=warm_progress
            )
            if state is not None and not state.cancel.is_set() and warmed != size:
                raise OSError("incomplete APC prefetch")
            return n

        n = 0
        # Drain every sibling after a failure: a blocked kernel read may not be cancelled,
        # and must still belong to this flight even after its last request goes on.
        futures = []
        for path in key:
            if state is not None and state.cancel.is_set():
                break
            try:
                futures.append(self._pool.submit(read, path))
            except RuntimeError:
                if state is None or not state.cancel.is_set():
                    raise
                break
        for future in concurrent.futures.as_completed(futures):
            try:
                n += future.result()
            except concurrent.futures.CancelledError:
                continue  # shutdown cancelled a queued sibling, not a file failure
            except InterruptedError:
                # Cooperative cancellation is not evidence of a damaged file. The
                # next request may start a fresh flight as soon as this one drains.
                if state is not None and not state.cancel.is_set():
                    state.failed = True
                    state.cancel.set()
                    logger.warning(
                        "APC prefetch interrupted unexpectedly", exc_info=True
                    )
            except Exception:
                if state is not None:
                    state.failed = True
                    state.cancel.set()
                logger.warning("APC prefetch failed", exc_info=True)
        with self._lock:
            self.finished += 1
            self.bytes_read += n
            held = self._jobs.get(key)
            if held is not None and self._progress.get(key) is state:
                self._jobs[key] = (held[0], time.perf_counter())

        logger.info(
            "APC prefetch: %d file(s), %.0f MiB read in %.0f ms off the MLX thread",
            len(key),
            n / (1 << 20),
            (time.perf_counter() - t0) * 1000,
        )
        return n

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            for state in self._progress.values():
                state.cancel.set()
        deadline = time.monotonic() + stop_budget.limit(CLOSE_WAIT_S)
        # Let active coordinators finish submitting and drain first. One deadline
        # covers all joins, even if multiple kernel reads never return.
        self._coordinators.stop()
        for thread in self._coordinators.threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        self._pool.stop()
        for thread in self._pool.threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        remaining = [
            t.name
            for t in (*self._coordinators.threads, *self._pool.threads)
            if t.is_alive()
        ]
        if remaining:
            logger.warning(
                "APC prefetch shutdown deadline: leaving daemon threads %s",
                ", ".join(remaining),
            )
