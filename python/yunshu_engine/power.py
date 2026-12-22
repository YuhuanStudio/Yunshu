"""Keep the Mac from idle-sleeping while there is work (R3 C13).

A MacBook or a default desktop sleeps when no user touches it, in the middle of a long turn asked for from
another device. An IOKit ``PreventUserIdleSystemSleep`` assertion holds that off (the display may still sleep);
it goes with the process if it dies. ``YUNSHU_PREVENT_SLEEP=0`` turns it off.
"""

from __future__ import annotations

import ctypes
import logging
import threading

from . import settings

logger = logging.getLogger(__name__)

_NAME = "PreventUserIdleSystemSleep"
_LEVEL_ON = 255
_UTF8 = 0x08000100


def _take() -> int | None:
    """The id of a new assertion, or None where IOKit cannot give one."""
    cf = ctypes.CDLL(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )
    iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    iokit.IOPMAssertionCreateWithName.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    kind = cf.CFStringCreateWithCString(None, _NAME.encode(), _UTF8)
    why = cf.CFStringCreateWithCString(None, b"Yunshu is generating", _UTF8)
    out = ctypes.c_uint32()
    try:
        code = iokit.IOPMAssertionCreateWithName(
            kind, _LEVEL_ON, why, ctypes.byref(out)
        )
    finally:
        cf.CFRelease(kind)
        cf.CFRelease(why)
    return out.value if code == 0 else None


def _give(assertion: int) -> None:
    iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]
    iokit.IOPMAssertionRelease(assertion)


class SleepGuard:
    """One assertion, held between ``hold`` and ``release``; both may be repeated."""

    def __init__(self, take=_take, give=_give) -> None:
        self._take, self._give = take, give
        self._lock = threading.Lock()
        self._held: int | None = None

    def hold(self) -> None:
        with self._lock:
            if self._held is not None or not settings.get("YUNSHU_PREVENT_SLEEP"):
                return
            try:
                self._held = self._take()
            except (OSError, AttributeError) as exc:  # not macOS
                logger.debug("sleep assertion unavailable: %s", exc)

    def release(self) -> None:
        with self._lock:
            held, self._held = self._held, None
            if held is not None:
                self._give(held)
