"""A part a message carries reaches the engine, or the request is refused. It used to be left out without a word:
``input_video`` in Responses, and any part type no API knows."""

import base64
import os
import tempfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _clip() -> str:
    """Two seconds of a real, tiny video: the route opens it to count its frames."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        out = cv2.VideoWriter(f.name, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (64, 64))
        for shade in (0, 80, 160, 240):
            out.write(np.full((64, 64, 3), shade, np.uint8))
        out.release()
        with open(f.name, "rb") as clip:
            return "data:video/mp4;base64," + base64.b64encode(clip.read()).decode()


_CLIP = _clip()


class _Tok:
    chat_template = "x"

    def apply_chat_template(self, *a, **k):
        return "x"


@pytest.fixture
def served(monkeypatch):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.gateway_registry import set_engine
    from yunshu_engine.engine import Engine
    from yunshu_engine.request import RequestOutput
    from yunshu_gateway.main import create_app

    engine = Engine("/models/Qwen3.8-27B")
    engine._model = object()
    engine._running = True
    engine._tokenizer = _Tok()
    seen: dict = {}

    async def _generate(prompt=None, **kw):
        seen["messages"] = kw.get("messages") or prompt
        return {"text": "ok", "finish_reason": "stop"}

    async def _stream(prompt=None, **kw):
        seen["messages"] = kw.get("messages") or prompt
        yield RequestOutput(
            request_id="r",
            new_text="ok",
            output_text="ok",
            finished=True,
            finish_reason="stop",
            prompt_tokens=3,
            completion_tokens=1,
        )

    monkeypatch.setattr(engine, "generate", _generate)
    monkeypatch.setattr(engine, "generate_stream", _stream)
    set_engine(engine)
    yield TestClient(create_app(), raise_server_exceptions=False), seen
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def _videos(messages) -> list:
    return [
        p["video_url"]["url"]
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "video_url"
    ]


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_video", "video_url": _CLIP},
        {"type": "input_video", "video_url": {"url": _CLIP}},
        {"type": "video_url", "video_url": {"url": _CLIP}},
    ],
)
def test_a_video_in_responses_reaches_the_engine(served, part):
    client, seen = served
    r = client.post(
        "/v1/responses",
        json={
            "model": "any",
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "what"}, part],
                }
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert _videos(seen["messages"]) == [_CLIP]


def test_a_video_in_chat_completions_in_the_other_spelling(served):
    client, seen = served
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "any",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_video", "video_url": _CLIP}],
                }
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert _videos(seen["messages"]) == [_CLIP]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_hologram"}]}]}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "input_hologram"}]}]}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_data"}]}]}),
        ("/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_video"}]}]}),
    ],
)  # fmt: skip
def test_a_part_nothing_reads_is_refused(served, path, body):
    client, seen = served
    r = client.post(path, json={"model": "any", **body})
    assert r.status_code == 400, r.text
    assert "messages" not in seen
