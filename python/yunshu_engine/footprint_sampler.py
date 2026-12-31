"""In-process process-footprint sampler: peak phys_footprint at a 20 ms cadence.

A harness that polls from outside (ps + proc_pid_rusage every 200 ms) misses short spikes
(prefill activations, a checkpoint copy) and is noisy between runs. This thread reads the
server's own ``phys_footprint`` through ``proc_pid_rusage`` (one syscall, no subprocess) and
keeps the peak since start; ``/metrics`` exports it as ``yunshu_process_footprint_bytes``.
Enabled by ``YUNSHU_FOOTPRINT_SAMPLE_MS`` (0 = off).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from collections.abc import Callable

from yunshu_common.background import FailedTicks

logger = logging.getLogger(__name__)


class _RusageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (n, ctypes.c_uint64)
        for n in [
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
        ]
    ]


def self_footprint_bytes() -> int:
    """phys_footprint of this process in bytes (0 when unavailable, e.g. not macOS)."""
    try:
        fn = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        info = _RusageV2()
        if fn(os.getpid(), 2, ctypes.byref(info)) != 0:
            return 0
        return int(info.phys_footprint)
    except (OSError, AttributeError):
        return 0


# macOS keeps the last 64 large heap blocks a process freed, with their pages, for the next allocation, and counts them for the
# process: 0.6 to 1 GiB after a load. No call returns them (``malloc_zone_pressure_relief`` gives 0 on macOS 27.2). Blocks that
# were never written to push them out of that list, and have no pages of their own.
_PUSH_OUT_BLOCKS, _PUSH_OUT_BYTES = 256, 4 << 20


def return_freed_heap() -> int:
    """Give the pages of large freed heap blocks back to macOS: at moments of rest, since the next allocation gets new pages (60 ms
    a GiB). The bytes the process holds less."""
    if sys.platform != "darwin":
        return 0
    before = self_footprint_bytes()
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
    libc.free.restype, libc.free.argtypes = None, [ctypes.c_void_p]
    blocks = [libc.malloc(_PUSH_OUT_BYTES) for _ in range(_PUSH_OUT_BLOCKS)]
    for block in blocks:
        libc.free(block)
    return max(0, before - self_footprint_bytes())


_TASK_VM_INFO = (
    22  # task_info flavor; byte offsets of task_vm_info_data_t (mach/task_info.h)
)
_VM_FIELDS = {"resident": 16, "internal": 48, "compressed": 120, "phys_footprint": 144}


def self_task_vm_info() -> dict[str, int]:
    """This process's TASK_VM_INFO: ``compressed`` (bytes of its pages held by the compressor, which the OS swaps out
    under pressure: the per-process swap a zero-swap gate reads), ``resident``, ``internal`` and ``phys_footprint``.
    Empty when unavailable (not macOS)."""
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib", use_errno=True)
        task = ctypes.c_uint.in_dll(lib, "mach_task_self_").value
        buf = (ctypes.c_uint8 * 512)()
        count = ctypes.c_uint(len(buf) // 4)
        fn = lib.task_info
        fn.argtypes = [
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
        ]
        fn.restype = ctypes.c_int
        if fn(task, _TASK_VM_INFO, ctypes.byref(buf), ctypes.byref(count)) != 0:
            return {}
        return {
            name: int.from_bytes(bytes(buf[off : off + 8]), "little")
            for name, off in _VM_FIELDS.items()
        }
    except (OSError, AttributeError, ValueError):
        return {}


class FootprintSampler:
    def __init__(
        self, interval_s: float = 0.02, read: Callable[[], int] = self_footprint_bytes
    ):
        self.interval_s = interval_s
        self._read = read
        self.peak = 0
        self.current = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> int:
        v = int(self._read())
        self.current = v
        self.samples += 1
        if v > self.peak:
            self.peak = v
        return v

    def _run(self) -> None:
        failed = FailedTicks(logger, "a footprint sample")
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:  # noqa: BLE001 - one bad reading does not end the peak watch
                failed()
            self._stop.wait(self.interval_s)

    def start(self) -> FootprintSampler:
        if self._thread is None:
            self.sample_once()
            self._thread = threading.Thread(
                target=self._run, name="footprint-sampler", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
            self._thread = None


_SAMPLER: FootprintSampler | None = None


def start_from_settings() -> FootprintSampler | None:
    """Start the process-wide sampler when YUNSHU_FOOTPRINT_SAMPLE_MS > 0 (idempotent)."""
    global _SAMPLER
    from . import settings

    ms = int(settings.get("YUNSHU_FOOTPRINT_SAMPLE_MS") or 0)
    if ms > 0 and _SAMPLER is None:
        _SAMPLER = FootprintSampler(ms / 1000.0).start()
    return _SAMPLER


def current() -> FootprintSampler | None:
    return _SAMPLER


def metric_lines() -> list[str]:
    s = _SAMPLER
    if s is None:
        return []
    return [
        "",
        "# HELP yunshu_process_footprint_bytes Process phys_footprint (in-process sampler)",
        "# TYPE yunshu_process_footprint_bytes gauge",
        f'yunshu_process_footprint_bytes{{type="current"}} {s.current}',
        f'yunshu_process_footprint_bytes{{type="peak"}} {s.peak}',
        f"yunshu_process_footprint_samples_total {s.samples}",
    ]
