"""Our MCP server's media tools: a picture changed, audio transcribed and text read through the server's own routes, as
the caller."""

import asyncio
import base64

import pytest

from yunshu_gateway import mcp_media
from yunshu_gateway.routers import mcp

_B64 = base64.b64encode(b"bytes").decode()


def _call(name, args, registry=None):
    return asyncio.run(
        mcp._handle_tools_call(registry, {"name": name, "arguments": args}, 1)
    )


def test_the_tools_are_listed():
    listed = asyncio.run(mcp._handle_tools_list(None, 1))["result"]["tools"]
    names = {t["name"] for t in listed}
    assert {"edit_image", "transcribe_audio", "read_image_text"} <= names


@pytest.mark.parametrize(
    "name,args",
    [
        ("edit_image", {"prompt": "x"}),
        ("edit_image", {"image": _B64}),
        ("transcribe_audio", {"audio": "not base64!"}),
        ("transcribe_audio", {"audio": _B64, "format": "../x"}),
        ("read_image_text", {}),
    ],
)
def test_a_bad_argument_is_named(name, args):
    assert _call(name, args)["error"]["code"] == -32602


def test_transcription_is_asked_of_the_route_with_the_caller_s_key(monkeypatch):
    from fastapi import FastAPI, Request

    app, seen = FastAPI(), {}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        form = await request.form()
        seen.update(
            key=request.headers.get("authorization"),
            model=form["model"],
            name=form["file"].filename,
        )
        return {"text": "walnut"}

    monkeypatch.setattr(mcp_media, "model_of_kind", lambda registry, kind: "asr")

    async def run():
        mcp_media.CALLER.set((app, {"authorization": "Bearer k"}))
        return await mcp._handle_tools_call(
            None,
            {"name": "transcribe_audio", "arguments": {"audio": _B64, "format": "mp3"}},
            1,
        )

    result = asyncio.run(run())["result"]
    assert result["content"] == [{"type": "text", "text": "walnut"}]
    assert seen == {"key": "Bearer k", "model": "asr", "name": "audio.mp3"}
