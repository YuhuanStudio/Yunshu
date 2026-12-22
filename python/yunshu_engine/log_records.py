"""Log records of this program carry text, never a live exception.

A record built with ``exc_info`` (or an exception as an argument) keeps the traceback, the traceback keeps its
frames and every caller's, and in the engine those frames hold the runner, the model and its weights. Any handler
that keeps records (a memory handler, a test's capture, an error reporter) then keeps a whole unloaded model. The
record factory below turns both into text as the record is made: the printed traceback stays the same.
"""

from __future__ import annotations

import logging
import traceback
from typing import Any


class _LoggedError(Exception):
    """What a record keeps instead of an exception: its ``str`` and ``repr``, nothing else."""

    def __init__(self, text: str, shown: str) -> None:
        super().__init__(text)
        self.shown = shown

    def __reduce__(self) -> tuple:
        return type(self), (str(self), self.shown)  # a kept record can be pickled

    def __repr__(self) -> str:
        return self.shown


def _stand_in(value: BaseException) -> _LoggedError:
    try:
        return _LoggedError(str(value), repr(value))
    except Exception:  # noqa: BLE001 - an exception that cannot print itself
        return _LoggedError(type(value).__name__, type(value).__name__)


def _args(args: Any) -> Any:
    if isinstance(args, tuple):
        if any(isinstance(a, BaseException) for a in args):
            return tuple(
                _stand_in(a) if isinstance(a, BaseException) else a for a in args
            )
        return args
    if isinstance(args, dict):
        return {
            k: _stand_in(v) if isinstance(v, BaseException) else v
            for k, v in args.items()
        }
    return args


def _textual(record: logging.LogRecord) -> None:
    if isinstance(record.msg, BaseException):
        record.msg = _stand_in(record.msg)
    record.args = _args(record.args)
    info = record.exc_info
    if (
        info
        and info[0] is not None
        and info[1] is not None
        and not isinstance(info[1], _LoggedError)  # made by an earlier wrapper: keep it
    ):
        # formatters print ``exc_text`` when it is set; ``exc_info`` stays truthy and still names the type
        record.exc_text = "".join(traceback.format_exception(*info)).rstrip("\n")
        record.exc_info = (info[0], _stand_in(info[1]), None)  # type: ignore[assignment]


def install() -> None:
    """Wrap the record factory once; only records of ``yunshu*`` loggers are changed."""
    previous = logging.getLogRecordFactory()
    if getattr(previous, "_yunshu_textual", False):
        return

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        if (record.name or "").startswith("yunshu"):  # makeLogRecord passes None
            _textual(record)
        return record

    factory._yunshu_textual = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(factory)
