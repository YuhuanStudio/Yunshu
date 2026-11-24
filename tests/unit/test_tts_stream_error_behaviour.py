"""A mid-synthesis failure of /v1/audio/speech/stream ends the SSE stream with an error event and [DONE]; it
used to end bare, indistinguishable from a successful short clip. Driven through the real route and the real
TTSEngine with a CPU stand-in model that fails after its first chunk."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.tts_engine import TTSEngine
from yunshu_gateway.main import create_app


class _Model:
    sample_rate = 24000

    def __init__(self, fail_after):
        self.fail_after = fail_after  # None: never fails; 0: fails before any audio

    def generate(self, text, verbose=False, **kw):
        for i in range(2):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("synthesis blew up")
            yield SimpleNamespace(audio=np.full(480, 0.1, dtype=np.float32), text=text)


def _client(monkeypatch, fail_after):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    eng = TTSEngine("/models/test-tts")
    eng._model = _Model(fail_after)
    eng._running = True
    entry = SimpleNamespace(model_id="test-tts", engine=eng, is_loaded=True)
    monkeypatch.setattr(
        registry(), "model_manager", SimpleNamespace(list_entries=lambda: [entry])
    )
    return TestClient(create_app())


def _events(resp):
    lines = [ln[6:] for ln in resp.text.splitlines() if ln.startswith("data: ")]
    return [ln if ln == "[DONE]" else json.loads(ln)["type"] for ln in lines]


def _post(client):
    return client.post(
        "/v1/audio/speech/stream",
        json={"model": "test-tts", "input": "hello", "voice": "alloy"},
    )


@pytest.mark.parametrize("fail_after", [0, 1])
def test_failed_synthesis_ends_with_error_event_and_done(monkeypatch, fail_after):
    r = _post(_client(monkeypatch, fail_after))
    assert r.status_code == 200, r.text
    ev = _events(r)
    assert ev[-2:] == ["error", "[DONE]"], ev
    assert "done" not in ev  # an errored stream never claims success
    assert ev.count("audio") == fail_after


def test_successful_synthesis_ends_with_done_and_done_marker(monkeypatch):
    ev = _events(_post(_client(monkeypatch, None)))
    assert ev[-2:] == ["done", "[DONE]"] and "error" not in ev
