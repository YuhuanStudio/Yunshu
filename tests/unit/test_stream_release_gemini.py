"""A Gemini stream whose client is gone releases its round before the response call returns.

Starlette does not close a body iterator when ``send`` fails, so the route's ``finally`` (which stops the
generation and frees what the round holds) waited for the garbage collector.
"""

from __future__ import annotations

import asyncio

import pytest
from starlette.requests import ClientDisconnect

from yunshu_gateway.routers import gemini


class _Closable:
    def __init__(self):
        self.closed = False

    async def aclose(self):
        await asyncio.sleep(0)  # a real release awaits
        self.closed = True


class _Request:
    async def is_disconnected(self):
        return False


def test_a_failed_send_releases_the_round(monkeypatch):
    events, rnd = _Closable(), _Closable()

    async def encoded(*_args, **_kwargs):
        for i in range(100):
            yield {"i": i}

    monkeypatch.setattr(gemini.enc, "encode_stream", encoded)
    response = gemini._stream_response(
        events, "m", False, sse=True, rnd=rnd, request=_Request()
    )
    sent = []

    async def send(message):
        sent.append(message)
        if len(sent) > 2:
            raise OSError("socket closed")

    async def receive():
        await asyncio.sleep(3600)

    async def run():
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        # Starlette reports a failed send as ClientDisconnect
        with pytest.raises(ClientDisconnect):
            await response(scope, receive, send)
        # read inside the loop: its shutdown would close the abandoned generator later
        return events.closed, rnd.closed

    assert asyncio.run(run()) == (True, True)
