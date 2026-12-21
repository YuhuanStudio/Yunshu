"""Client-disconnect detection that survives ``BaseHTTPMiddleware``.

Starlette's ``Request.is_disconnected()`` never sees the disconnect when the
request passes through ``BaseHTTPMiddleware`` (it polls the wrapped ``receive``
under an already-cancelled scope), so a client that hangs up while its request
is being prefilled or decoded would keep the GPU busy to ``max_tokens``. This
outermost pure-ASGI layer keeps reading the server's ``receive`` in a
background task and records the disconnect in ``scope["yunshu.client_gone"]``
(an ``asyncio.Event``); the app still gets every message through its own
``receive``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import cast

from yunshu_engine import settings

logger = logging.getLogger(__name__)

SCOPE_KEY = "yunshu.client_gone"


class DisconnectWatchMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        gone = asyncio.Event()
        scope[SCOPE_KEY] = gone
        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:
            while True:
                message = await receive()
                queue.put_nowait(message)
                if message["type"] == "http.disconnect":
                    gone.set()
                    return

        async def recv():
            if queue.empty() and gone.is_set():
                return {"type": "http.disconnect"}
            return await queue.get()

        send_failed = False

        def mark_gone() -> None:
            if not gone.is_set():
                gone.set()
                queue.put_nowait({"type": "http.disconnect"})

        async def guarded_send(message):
            # A send that fails means the socket is gone (uvicorn may raise OSError). Treat it
            # as a client disconnect, as a closed socket would be: the app's own disconnect
            # listener then cancels the response (closing the stream, ending the engine call)
            # instead of the stream being abandoned mid-iteration. Later sends are dropped.
            # A send that stays blocked past YUNSHU_STREAM_STALL_S is a client that holds its
            # socket open and reads nothing: the same disconnect, so its row is cancelled and
            # its KV released instead of decoding on to the undelivered-token cap.
            nonlocal send_failed
            if send_failed:
                return
            stall = settings.get_float("YUNSHU_STREAM_STALL_S") or 0.0
            started = time.perf_counter()
            try:
                if stall > 0:
                    async with asyncio.timeout(stall):
                        await send(message)
                else:
                    await send(message)
            except TimeoutError:
                send_failed = True
                logger.info(
                    "client stopped reading for %.0f s on %s %s; treating it as disconnected",
                    time.perf_counter() - started,
                    scope.get("method"),
                    scope.get("path"),
                )
                mark_gone()
            except OSError:
                send_failed = True
                mark_gone()

        task = asyncio.create_task(pump())
        try:
            await self.app(scope, recv, guarded_send)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def client_disconnected(http_request) -> bool:
    """True once the client of ``http_request`` has gone away."""
    gone = http_request.scope.get(SCOPE_KEY)
    if gone is not None and gone.is_set():
        return True
    return cast(bool, await http_request.is_disconnected())
