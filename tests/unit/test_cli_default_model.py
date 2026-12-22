"""The model `launch`, `chat` and the other clients use when none is named (B-036)."""

from __future__ import annotations

import httpx

from yunshu_cli._client import Gateway, pick_model


def _m(mid, kind="chat"):
    return {"id": mid, "yunshu": {"kind": kind}}


LISTED = [
    _m("Qwen3-Embedding", "embedding"),
    _m("Qwen3.8-27B", "vlm"),
    _m("Qwen4-35B", "chat"),
    _m("Transcribe", "asr"),
]


def _server(monkeypatch, status):
    def get(url, **kw):
        req = httpx.Request("GET", url)
        if url.endswith("/v1/models"):
            return httpx.Response(200, json={"data": LISTED}, request=req)
        return httpx.Response(status[0], json=status[1], request=req)

    monkeypatch.setattr(httpx, "get", get)


def test_the_loaded_chat_model_wins(monkeypatch):
    rows = [
        {"id": "Qwen3-Embedding", "loaded": True},
        {"id": "Qwen4-35B", "loaded": True},
    ]
    _server(monkeypatch, (200, {"models": rows}))
    assert Gateway("http://127.0.0.1:18999").default_model() == "Qwen4-35B"


def test_without_the_status_route_a_chat_model_is_still_chosen(monkeypatch):
    _server(monkeypatch, (403, {"detail": "no"}))
    assert Gateway("http://127.0.0.1:18999").default_model() == "Qwen3.8-27B"


def test_a_model_that_cannot_chat_is_never_picked():
    assert pick_model([_m("Qwen3-Embedding", "embedding")]) is None
    assert pick_model([{"id": "other-server-model"}]) == "other-server-model"
