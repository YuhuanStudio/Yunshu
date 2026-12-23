# Patches upstream (Apache-2.0): transformers chat_template_utils._compile_jinja_template (tracked in vendor.json).
"""A time limit on chat-template rendering: templates come from the checkpoint, and one can loop for ever.

A render registers its thread and deadline (two dict operations, no thread or timer per render). One watchdog
thread raises ``TemplateTimeoutError`` in a thread past its deadline (``PyThreadState_SetAsyncExc``), which takes
effect between bytecodes: a looping template is stopped, a single enormous C operation is not.
"""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Any

_LIMIT_S = 30.0  # a normal render of a very long conversation takes well under a second
_CHECK_S = 0.5
_FLAG = "_yunshu_time_limit"


class TemplateTimeoutError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            f"The chat template did not finish rendering within {_LIMIT_S:g} s: the conversation has too many "
            "messages for this model's template (some grow with the square of the count), or the template loops. "
            "Send fewer messages or compact the conversation."
        )


_lock = threading.Lock()
_busy = threading.Event()
_deadlines: dict[int, float] = {}
_fired: set[int] = set()
_watchdog: threading.Thread | None = None


def _raise_in(thread_id: int, exc: type[BaseException] | None) -> None:
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id), None if exc is None else ctypes.py_object(exc)
    )


def _watch() -> None:
    while True:
        _busy.wait()
        time.sleep(_CHECK_S)
        with _lock:
            now = time.monotonic()
            for thread_id, deadline in _deadlines.items():
                if now > deadline and thread_id not in _fired:
                    _fired.add(thread_id)
                    _raise_in(thread_id, TemplateTimeoutError)
            if not _deadlines:
                _busy.clear()


def _finish(thread_id: int) -> None:
    # the watchdog's exception can land here, after the render: unregister anyway, or this thread's later
    # renders would have no limit
    while True:
        try:
            with _lock:
                _deadlines.pop(thread_id, None)
                if thread_id in _fired:
                    _fired.discard(thread_id)
                    _raise_in(thread_id, None)  # not delivered yet: the render is over
            return
        except TemplateTimeoutError:
            continue


def within_time(render: Any, *args: Any, **kwargs: Any) -> Any:
    """``render(*args, **kwargs)``, stopped with ``TemplateTimeoutError`` after ``_LIMIT_S``."""
    global _watchdog
    thread_id = threading.get_ident()
    with _lock:
        if thread_id in _deadlines:  # a render inside a render keeps the outer deadline
            nested = True
        else:
            nested = False
            _deadlines[thread_id] = time.monotonic() + _LIMIT_S
            _busy.set()
            if _watchdog is None or not _watchdog.is_alive():
                _watchdog = threading.Thread(
                    target=_watch, name="chat-template-watchdog", daemon=True
                )
                _watchdog.start()
    if nested:
        return render(*args, **kwargs)
    try:
        return render(*args, **kwargs)
    finally:
        _finish(thread_id)


class _DeadlineTemplate:
    def __init__(self, template: Any) -> None:
        self._template = template

    def __getattr__(self, name: str) -> Any:
        return getattr(self._template, name)

    def render(self, *args: Any, **kwargs: Any) -> Any:
        return within_time(self._template.render, *args, **kwargs)


def install() -> None:
    from transformers.utils import chat_template_utils as ctu

    original = ctu._compile_jinja_template
    if getattr(original, _FLAG, False):
        return

    def _compile_jinja_template(chat_template: str) -> Any:
        return _DeadlineTemplate(original(chat_template))

    setattr(_compile_jinja_template, _FLAG, True)
    setattr(ctu, "_compile_jinja_template", _compile_jinja_template)  # noqa: B010 - wraps upstream cache
