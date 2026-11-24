"""One generation round, prepared and not yet consumed (what a server-tool loop drives).

``anthropic_round`` / ``responses_round`` (in their routers) do everything the route does before
generation — context management, sampling defaults, message conversion, native tools, thinking
budget, staging, tracker and cancel registration — and return a ``Round``: the pipeline events
and the protocol's encoder, or a ready ``response`` (an early error the caller returns as is).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .pipeline import OutputEvents


@dataclass
class RoundMeta:
    model: str
    message_id: str
    cancel_event: threading.Event | None = None


@dataclass
class Round:
    """``events`` / ``encoder`` are None when ``response`` is set (the request was refused or answered early).

    ``close()`` releases everything the round holds (LoRA adapter, tracker registration, staged
    files) and records metrics; it is idempotent, call it when the stream ends or is abandoned.
    """

    events: OutputEvents | None = None
    encoder: Any = None
    meta: RoundMeta | None = None
    response: Any = None
    _close: Callable[[], None] = field(default=lambda: None, repr=False)
    _complete: Callable[[], None] = field(default=lambda: None, repr=False)
    _closed: bool = field(default=False, repr=False)

    def complete(self) -> None:
        """After the encoder's ``finish``: store the response and record metrics (rounds that have nothing to do ignore it)."""
        self._complete()

    async def aclose(self) -> None:
        """``close()`` after closing the engine stream (an abandoned or cancelled stream stops its generation)."""
        try:
            if self.events is not None:
                await self.events.aclose()
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._close()
