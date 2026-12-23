"""An engine that writes no text reply answers 400 on every generation route (B-146)."""

from __future__ import annotations

import pytest

from tests.support.gateway_registry import registry
from tests.support.wire_harness import install
from yunshu_engine.ocr_engine import OCREngine


class _Ocr(OCREngine):
    is_loaded = True
    is_embedding_only = False

    def __init__(self):
        self._model_path = "/models/GLM-OCR"
        self._running = True


ASK = [{"role": "user", "content": "hi"}]
REQUESTS = [
    ("/v1/chat/completions", {"messages": ASK}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/responses", {"input": "hi"}),
    ("/v1/responses", {"input": "hi", "stream": True}),
    ("/v1/messages", {"messages": ASK, "max_tokens": 4}),
]


@pytest.mark.parametrize("path,body", REQUESTS)
def test_an_ocr_engine_refuses_with_400(monkeypatch, path, body):
    client, _ = install(monkeypatch)
    monkeypatch.setattr(registry(), "engine", _Ocr())
    r = client.post(path, json={"model": "GLM-OCR", **body})
    assert r.status_code == 400, (r.status_code, r.text)
    assert "no chat interface" in r.text
