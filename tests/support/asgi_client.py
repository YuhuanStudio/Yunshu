"""An in-process ASGI client that sends one JSON request and then drops the connection."""

from __future__ import annotations

import asyncio
import contextlib
import json


async def post_then_drop(
    app, path, body, drop_after=0.3, raw=None, content_type=b"application/json"
):
    """``body`` is sent as JSON, or ``raw`` bytes with ``content_type`` (a multipart form) when given."""
    raw = json.dumps(body).encode() if raw is None else raw
    sent = False
    started = asyncio.get_running_loop().time()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}
        await asyncio.sleep(drop_after)
        return {"type": "http.disconnect"}

    async def send(_message):
        pass

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", content_type), (b"host", b"testserver")],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    # a disconnect may surface as an error response or a cancelled task; only the engine side matters
    with contextlib.suppress(Exception):
        await asyncio.wait_for(app(scope, receive, send), timeout=6)
    return asyncio.get_running_loop().time() - started
