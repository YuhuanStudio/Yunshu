"""Suppress protocol traces only while this task handles a private HTTP exchange.

HTTPX records full request URLs and HTTPCore records response headers. Both may contain credentials, including
values reflected by a remote server. Other tasks keep their usual logging; all filters are removed on exit.
"""

from __future__ import annotations

import contextlib
import logging
from contextvars import ContextVar

_private = ContextVar("private_http", default=False)
_LOGGERS = (
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


class _PrivateFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _private.get()


@contextlib.asynccontextmanager
async def private_http():
    token = _private.set(True)
    guard = _PrivateFilter()
    loggers = [logging.getLogger(name) for name in _LOGGERS]
    for logger in loggers:
        logger.addFilter(guard)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(guard)
        _private.reset(token)


@contextlib.asynccontextmanager
async def private_stream(stream):
    async with private_http(), stream as response:
        yield response
