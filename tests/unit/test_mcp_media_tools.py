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


@pytest.mark.parametrize(
    "tool,field,path",
    [
        ("transcribe_audio", "audio", "/v1/audio/transcriptions"),
        ("read_image_text", "image", "/v1/ocr"),
    ],
)
def test_a_media_tool_rides_its_outer_requests_quota_slot(
    tmp_path, monkeypatch, tool, field, path
):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yunshu_gateway.middleware.auth import AuthMiddleware
    from yunshu_gateway.security import key_store

    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.KeyStore(tmp_path / "keys.json")
    rec, secret = store.create(
        "mcp", ["infer"], quotas={"max_concurrent": 1, "requests_per_day": 1}
    )
    monkeypatch.setattr(key_store, "get_store", lambda: store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.state.registry = SimpleNamespace(model_manager=None)
    app.include_router(mcp.router, prefix="/v1")

    @app.post(path)
    async def media():
        return {"text": "walnut"}

    response = TestClient(app).post(
        "/v1/mcp",
        headers={"authorization": f"Bearer {secret}"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": {field: _B64, "model": "m"}},
        },
    )
    assert response.status_code == 200
    result = response.json()["result"]
    assert not result.get("isError"), result
    assert result["content"] == [{"type": "text", "text": "walnut"}]
    assert store.usage(rec.id)[0]["requests"] == 1
