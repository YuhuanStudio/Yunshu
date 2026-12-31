"""What a loop that runs for the life of a process does with a failed tick: say it once, and go on."""

from __future__ import annotations

import logging
import sys
import traceback


class FailedTicks:
    """``except Exception: failed()`` around one tick. The traceback is logged the first time a failure of that kind
    from that line appears, not on every tick."""

    def __init__(self, logger: logging.Logger, what: str) -> None:
        self.logger = logger
        self.what = what
        self._seen: set[tuple] = set()

    def __call__(self) -> None:
        kind, _, tb = sys.exc_info()
        frames = traceback.extract_tb(tb)
        where = (kind, frames[-1].filename, frames[-1].lineno) if frames else (kind,)
        if where in self._seen:
            return
        self._seen.add(where)
        self.logger.warning(
            "%s failed; it goes on, and this is not logged again",
            self.what,
            exc_info=True,
        )
