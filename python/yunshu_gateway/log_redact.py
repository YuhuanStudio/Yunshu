"""Keep credentials that ride in a URL query (Gemini's ``?key=``, a WebSocket's ``?token=``) out of every log line.

uvicorn's access log writes the whole request target, query string included; ``install()`` puts a filter
on it that masks the value of ``key`` / ``api_key`` / ``access_token`` / ``token`` parameters.
"""

from __future__ import annotations

import logging
import re

_SECRET_PARAM = re.compile(r"([?&](?:key|api_key|access_token|token)=)[^&\s\"']*", re.I)


def redact(text: str) -> str:
    return _SECRET_PARAM.sub(lambda m: m.group(1) + "[redacted]", text)


class RedactQueryKeys(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                redact(a) if isinstance(a, str) else a for a in record.args
            )
        return True


_LOGGERS = ("uvicorn.access", "uvicorn.error", "uvicorn")


def install() -> None:
    """Idempotent: one filter per logger that can print a request target."""
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(f, RedactQueryKeys) for f in logger.filters):
            logger.addFilter(RedactQueryKeys())
