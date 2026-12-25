"""Write down who sends a signal to this process (macOS): a small C handler, compiled once with the system clang,
that records the sender's pid and program name and then runs the handler that was there before."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_name("signal_sender.c")


def _library(cache: Path) -> Path | None:
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:12]
    library = cache / f"signal-sender-{digest}.dylib"
    if library.exists():
        return library
    # without the command line tools /usr/bin/clang is a stub that opens an install window
    if subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True).returncode:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        built = Path(scratch) / library.name
        subprocess.run(
            ["/usr/bin/clang", "-dynamiclib", "-O1", "-o", str(built), str(_SOURCE)],
            check=True,
            capture_output=True,
            timeout=60,
        )
        os.replace(built, library)
    return library


def watch(
    log: Path, *, signum: int = signal.SIGTERM, cache: Path | None = None
) -> bool:
    """Record the sender of ``signum`` in ``log`` from now on. Call it after the program has installed its own
    handler for that signal (it is run afterwards as before). False where it cannot be done."""
    if sys.platform != "darwin":
        return False
    try:
        library = _library(cache or Path(tempfile.gettempdir()) / "yunshu-signal")
        if library is None:
            return False
        handle = ctypes.CDLL(str(library))
        handle.yunshu_watch_signal.argtypes = [ctypes.c_int, ctypes.c_char_p]
        log.parent.mkdir(parents=True, exist_ok=True)
        return bool(handle.yunshu_watch_signal(signum, os.fsencode(log)) == 0)
    except (OSError, subprocess.SubprocessError, AttributeError):
        logger.warning("cannot record who sends signals", exc_info=True)
        return False
