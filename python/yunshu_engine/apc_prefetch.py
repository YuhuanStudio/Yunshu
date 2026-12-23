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
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from . import apc_chunks

logger = logging.getLogger(__name__)

READ_BLOCK = 16 << 20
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


def warm_files(files: Sequence[Path]) -> int:
    """Read every file that the page cache does not hold and return the bytes read: the later ``mx.load`` on the MLX
    thread then copies from memory instead of waiting for the SSD. A resident file costs nothing (reading it again would
    only add a host copy to the job's wait). A vanished file ends the read (the lookup treats it as a miss)."""
    total = 0
    buf = bytearray(READ_BLOCK)
    view = memoryview(buf)
    for path in files:
        if looks_resident(Path(path)):
            continue
        try:
            with open(path, "rb", buffering=0) as f:
                while True:
                    n = f.readinto(view)
                    if not n:
                        break
                    total += n
        except OSError:
            break
    return total


def drop_damaged_chunk(path: Path) -> None:
    """A chunk just read from the SSD is checked against the hash in its name before the restore takes it (the
    restore itself only checks shapes): a damaged one is removed, so the restore is a miss instead of wrong K/V,
    and the next store writes it again."""
    if apc_chunks.is_chunk(path) and apc_chunks.chunk_damaged(
        path, path.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
    ):
        logger.warning("APC prefetch: %s does not match its hash; removed", path.name)
        path.unlink(missing_ok=True)


class DiskPrefetcher:
    """One worker thread (the SSD is one device) and a table of prefetches keyed by their file list."""

    def __init__(self, ttl: float = READY_TTL_S) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="apc-prefetch"
        )
        self._lock = threading.Lock()
        self._jobs: dict[tuple, tuple[concurrent.futures.Future, float]] = {}
        self._ttl = ttl
        self.started = 0
        self.finished = 0
        self.bytes_read = 0

    def ready(self, files: Sequence[Path]) -> bool:
        """True when ``files`` were read recently; otherwise start (or keep waiting for) the read and return False.
        A failed read counts as ready: the lookup then loads the file itself, as it always did."""
        key = tuple(files)
        if not key:
            return True
        now = time.perf_counter()
        with self._lock:
            held = self._jobs.get(key)
            if held is not None:
                fut, stamp = held
                if not fut.done():
                    return False
                if now - stamp < self._ttl:
                    return True
            fut = self._pool.submit(self._run, key)
            self._jobs[key] = (fut, now)
            self.started += 1
            for k in [
                k
                for k, (f, s) in self._jobs.items()
                if f.done() and now - s > 4 * self._ttl
            ]:
                del self._jobs[k]
        return False

    def _run(self, key: tuple) -> int:
        t0 = time.perf_counter()
        try:
            n = 0
            for path in key:
                read = warm_files([path])
                n += read
                if read:
                    drop_damaged_chunk(Path(path))
        except Exception:
            logger.warning("APC prefetch failed", exc_info=True)
            return 0
        finally:
            with self._lock:
                self.finished += 1
        with self._lock:
            self.bytes_read += n
            # the stamp of a finished read is its finish time
            held = self._jobs.get(key)
            if held is not None:
                self._jobs[key] = (held[0], time.perf_counter())
        logger.info(
            "APC prefetch: %d file(s), %.0f MiB read in %.0f ms off the MLX thread",
            len(key),
            n / (1 << 20),
            (time.perf_counter() - t0) * 1000,
        )
        return n

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
