"""A field the transcription route cannot act on is a 400 that names it, never a silent 200.

Whisper biasing keywords and a list of candidate languages are in the official shape. Nothing
here acts on either, so a client that sent them was told nothing and got a transcript it had
not asked for.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.asr_engine import ASREngine
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import audio as A  # noqa: N812


class _Spy(ASREngine):
    model_name = "asr"
    is_loaded = True

    def __init__(self):
        pass

    async def transcribe(self, **kw):
        return {"text": "hello", "language": "en"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(A, "_select_audio_engine", lambda _r, m, model, t: _Spy())
    return TestClient(create_app())


def _post(client, **data):
    return client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", **data},
        files={"file": ("a.wav", b"RIFF....", "audio/wav")},
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("keywords", "yunshu, mlx"),
        ("languages[]", "en"),
        ("languages", "en"),
        ("include", "logprobs"),
        ("chunking_strategy", "auto"),  # what always happens; allowed
        ("timestamp_granularities[]", "word"),  # served; allowed
    ],
)
def test_a_field_that_cannot_be_honoured_names_itself(client, field, value):
    r = _post(client, **{field: value})
    if field in ("chunking_strategy", "timestamp_granularities[]"):
        assert r.status_code == 200, r.text
        return
    assert r.status_code == 400, r.text
    assert field.split("[")[0] in r.text