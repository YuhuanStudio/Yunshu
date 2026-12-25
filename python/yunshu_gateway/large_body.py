"""The route class of endpoints that take pictures inline: ``request.json()`` without a stop for every other stream."""

from __future__ import annotations

import contextlib

from fastapi import Request
from fastapi.routing import APIRoute

from yunshu_common.big_text import BODY_MIN

from .middleware.body import BODY_KEY, outline_of


class LargeBodyRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def with_large_body(request: Request):
            raw = request.scope.get(BODY_KEY)  # a layer in front has read it
            if (
                raw is not None
                and len(raw) >= BODY_MIN
                and "json" in request.headers.get("content-type", "")
            ):
                # where ``Request.json`` keeps what it parsed; an error is left for it to raise
                with contextlib.suppress(ValueError, RecursionError):
                    request._json = outline_of(request.scope, raw).parse()
            return await handle(request)

        return with_large_body
