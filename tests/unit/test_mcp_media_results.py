"""MCP tool results: media is returned whole (cut base64 is not decodable), and a generation that
hit max_tokens says so."""

from __future__ import annotations

import base64

import pytest

from yunshu_gateway.routers import mcp

BIG = bytes(range(256)) * 4096  # 1 MiB: about 1.4 MB of base64


class _Image:
    async def generate_image(self, **kw):
        return BIG


class _Llm:
    def __init__(self, reason):
        self.reason = reason

    async def generate(self, **kw):
        return {"text": "partial", "finish_reason": self.reason}


@pytest.mark.asyncio
async def test_a_large_image_is_returned_whole(monkeypatch):
    from yunshu_engine import image_engine

    engine = _Image()
    monkeypatch.setattr(image_engine, "ImageGenEngine", _Image)
    entry = type("E", (), {"is_loaded": True, "engine": engine})()
    manager = type("M", (), {"list_entries": lambda self: [entry]})()
    registry = type("R", (), {"model_manager": manager})()
    r = await mcp._tool_generate_image(registry, {"prompt": "a cat"}, 1)
    data = r["result"]["content"][0]["data"]
    assert base64.b64decode(data, validate=True) == BIG


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,told", [("length", True), ("stop", False)])
async def test_generate_reports_a_cut(reason, told):
    engine = _Llm(reason)
    registry = type("R", (), {"get_engine": lambda self: engine})()
    r = await mcp._tool_generate(registry, {"messages": []}, 1)
    texts = [b["text"] for b in r["result"]["content"]]
    assert texts[0] == "partial"
    assert any("max_tokens" in t for t in texts[1:]) is told


@pytest.mark.asyncio
async def test_media_over_the_limit_is_an_error_not_a_cut(monkeypatch):
    from yunshu_engine import image_engine

    monkeypatch.setattr(mcp, "_MAX_MEDIA_BYTES", 1024)
    monkeypatch.setattr(image_engine, "ImageGenEngine", _Image)
    engine = _Image()
    entry = type("E", (), {"is_loaded": True, "engine": engine})()
    manager = type("M", (), {"list_entries": lambda self: [entry]})()
    registry = type("R", (), {"model_manager": manager})()
    r = await mcp._tool_generate_image(registry, {"prompt": "a cat"}, 1)
    result = r["result"]
    assert result["isError"] is True
    assert [b["type"] for b in result["content"]] == ["text"]
    assert "smaller" in result["content"][0]["text"]
