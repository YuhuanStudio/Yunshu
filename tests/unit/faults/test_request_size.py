"""A request without Content-Length (chunked, HTTP/2) is byte-counted from the stream and refused over the cap."""

from __future__ import annotations

import asyncio

from .harness import FakeEngine, Script, running_app


def _scope(path):
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "scheme": "http",
        "root_path": "",
        "state": {},
    }


async def _post_chunked(app, chunks):
    sent = []
    pending = list(chunks)
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        if pending:
            body = pending.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(pending)}
        await asyncio.sleep(3600)

    async def send(message):
        sent.append(message)

    await asyncio.wait_for(app(_scope("/v1/chat/completions"), receive, send), 15)
    return sent[0]["status"], reads


async def test_over_cap_chunked_body_is_413_and_never_reaches_the_engine(
    make_app, monkeypatch
):
    monkeypatch.setenv("YUNSHU_MAX_REQUEST_SIZE", "1000")
    eng = FakeEngine(Script.ok("ok"))
    app = make_app(eng)
    async with running_app(app):
        status, _ = await _post_chunked(app, [b"x" * 400] * 10)
        under, _ = await _post_chunked(app, [b"{}"])
    assert status == 413
    assert eng.calls == []  # the engine never saw the over-cap request
    assert under != 413  # a small chunked body is not refused
