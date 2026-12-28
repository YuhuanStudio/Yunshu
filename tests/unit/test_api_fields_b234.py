"""OpenAI fields that were dropped, refused or left hanging (B-234: A15, A16, A21, A22)."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_gateway.routers import mcp
from yunshu_gateway.routers.audio import TTSRequest, _transcript_events
from yunshu_gateway.routers.images import ImageGenerateRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest


def test_image_size_auto_and_unserved_fields():
    assert ImageGenerateRequest(prompt="a", size="auto").size == "1024x1024"
    # what these do is checked against the engine (test_openai_media_fields)
    ImageGenerateRequest(prompt="a", stream=True, output_format="webp")


def test_speech_and_transcription_stream_fields():
    assert TTSRequest(model="m", input="x", stream_format="sse").stream_format == "sse"
    with pytest.raises(ValueError):
        TTSRequest(model="m", input="x", stream_format="other")
    body = _transcript_events("你好").body.decode()
    assert '"transcript.text.delta", "delta": "你好"' in body
    assert body.index("delta") < body.index("transcript.text.done")


def test_a_system_only_prompt_is_answered():
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "system", "content": "Say hello."}]
    )
    assert [m.role for m in req.messages] == ["user"]


async def test_an_old_sse_client_gets_its_reply_on_the_stream(monkeypatch):
    class Request:
        query_params: dict = {}

        async def is_disconnected(self):
            return False

    monkeypatch.setattr("yunshu_gateway.auth_guard.check_permission", lambda *a: None)
    monkeypatch.setattr("yunshu_gateway.auth_guard.resolve_owner", lambda r: "me")

    async def answer(request, stream_to=None):
        return mcp.JSONResponse({"jsonrpc": "2.0", "id": 1, "result": {}})

    monkeypatch.setattr(mcp, "_mcp_message", answer)
    stream = (await mcp.mcp_sse_endpoint(Request())).body_iterator
    first = await anext(stream)
    session = first.split("session=")[1].strip()
    post = Request()
    post.query_params = {"session": session}
    reply = await mcp.mcp_endpoint(post)
    assert reply.status_code == 202
    event = await asyncio.wait_for(anext(stream), 2)
    assert event.startswith("event: message\ndata: {") and '"id":1' in event
    await stream.aclose()
    assert (await mcp.mcp_endpoint(post)).status_code == 404
