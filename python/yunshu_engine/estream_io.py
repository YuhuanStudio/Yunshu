"""Batched expert reads through Metal fast resource loading (MTLIOCommandQueue), straight into CPU memory.

A small Objective-C++ library (``native/estream_io.mm``) is compiled on first use with the system clang into the engine's
cache dir and loaded with ctypes. ``available()`` is False when clang, Metal or the build is missing: the pread reader is the
fallback and nothing else changes. Measured (estream-mtlio2): with high queue priority it equals pread on the internal SSD
(12.7 GiB/s) and beats it on a TB5 SSD by about half (3.4-3.8 vs 2.0-2.6 GiB/s at 7.5 MiB reads).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_SRC = Path(__file__).with_name("native") / "estream_io.mm"
_lib: ctypes.CDLL | None = None
_tried = False
_lock = threading.Lock()


def _build() -> Path:
    from . import paths

    digest = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    out_dir = paths.home() / "cache" / "estream_io"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"libestream_io-{digest}.dylib"
    if not out.exists():
        tmp = out.with_name(out.name + ".tmp")
        subprocess.run(
            ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-shared", "-framework", "Foundation", "-framework", "Metal",
             str(_SRC), "-o", str(tmp)],
            check=True, capture_output=True, timeout=120,
        )
        tmp.replace(out)
    return out


def _load() -> ctypes.CDLL | None:
    global _lib, _tried
    with _lock:
        if _tried:
            return _lib
        _tried = True
        try:
            lib = ctypes.CDLL(str(_build()))
            lib.eio_available.restype = ctypes.c_int
            lib.eio_open.argtypes = [ctypes.c_char_p]
            lib.eio_open.restype = ctypes.c_int
            lib.eio_close.argtypes = [ctypes.c_int]
            lib.eio_read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.eio_read.restype = ctypes.c_int
            if lib.eio_available() != 1:
                raise RuntimeError("no Metal device for fast resource loading")
            _lib = lib
        except Exception as exc:  # noqa: BLE001 - an optional accelerator: the pread reader is the fallback
            logger.info("fast resource loading unavailable (%s); expert reads use pread", exc)
            _lib = None
        return _lib


def available() -> bool:
    return _load() is not None


def open_file(path: str) -> int:
    lib = _load()
    if lib is None:
        raise RuntimeError("fast resource loading is not available")
    h = lib.eio_open(path.encode())
    if h < 0:
        raise OSError(f"cannot open {path} for fast resource loading")
    return h


def read(handles: list[int], offsets: list[int], sizes: list[int], dests: list[int]) -> None:
    """Fill ``sizes[i]`` bytes at address ``dests[i]`` from file ``handles[i]`` at ``offsets[i]``; blocks until all are done
    (the GIL is released while ctypes waits). Raises on any failed load."""
    lib = _load()
    if lib is None:
        raise RuntimeError("fast resource loading is not available")
    n = len(handles)
    arr = ctypes.c_int * n
    arr64 = ctypes.c_uint64 * n
    ptrs = (ctypes.c_void_p * n)(*dests)
    rc = lib.eio_read(n, arr(*handles), arr64(*offsets), arr64(*sizes), ptrs)
    if rc != 0:
        raise OSError(f"fast resource loading failed (status {rc})")
