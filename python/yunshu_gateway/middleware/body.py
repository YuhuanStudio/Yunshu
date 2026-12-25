"""Read a request body once; later layers get the same bytes and a replaying ``receive``.

``read_body`` drains the ASGI receive stream on the first call and stores the bytes in
``scope["yunshu.body"]``; a later call (another middleware, the router) finds them there and
replays instead of reading again, so a 128K-token POST is buffered once however many layers inspect it.
A layer that rewrites the body sets ``scope["yunshu.body"]`` on the scope it hands on.
"""

from __future__ import annotations

from yunshu_common.big_text import Outline

BODY_KEY = "yunshu.body"
_OUTLINE_KEY = "yunshu.body.outline"


class ClientDisconnected(Exception):  # noqa: N818
    """The client went away before the body was complete."""


class BodyTooLarge(Exception):  # noqa: N818
    """The streamed body went over ``max_size``; ``size`` is the byte count when it did."""

    def __init__(self, size: int) -> None:
        super().__init__(size)
        self.size = size


def replay_receive(body: bytes, original_receive):
    """A ``receive`` that yields ``body`` once, then defers to the real receive.

    Later calls therefore see the client's ``http.disconnect`` (and wait for it)
    instead of the body being repeated forever.
    """
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await original_receive()

    return receive


def outline_of(scope, raw: bytes) -> Outline:
    """The body without its long strings, made once for all layers that look into it."""
    known: Outline | None = scope.get(_OUTLINE_KEY)
    if known is None or known.raw is not raw:
        known = scope[_OUTLINE_KEY] = Outline(raw)
    return known


async def read_body(scope, receive, max_size: int | None = None):
    """``(body, receive)``: the whole request body and a ``receive`` that replays it once."""
    body = scope.get(BODY_KEY)
    if body is None:
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                raise ClientDisconnected
            chunk = message.get("body", b"")
            total += len(chunk)
            if max_size is not None and total > max_size:
                raise BodyTooLarge(total)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        scope[BODY_KEY] = body
    return body, replay_receive(body, receive)
