"""Byte golden of the omni speech stream (text parts, audio parts, done, error), recorded on the
code before its text parts moved onto the wire pipeline. The omni engine is a fake that yields
fixed chunks. Regenerate only on an intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import omni

GOLDEN = Path(__file__).parent.parent / "fixtures" / "omni_golden.json"


def _chunks(name):
    audio = np.linspace(-0.25, 0.25, 48, dtype=np.float32)
    text = lambda t: SimpleNamespace(kind="text", data=t)  # noqa: E731
    return {
        "text_only": [
            text("Hel"),
            text("lo"),
            SimpleNamespace(kind="done", data={"text_tokens": 2}),
        ],
        "text_and_audio": [
            text("Hi"),
            SimpleNamespace(kind="audio", data=audio),
            text("!"),
            SimpleNamespace(kind="audio", data=audio),
            SimpleNamespace(kind="done", data={"text_tokens": 2, "audio_s": 0.1}),
        ],
        "empty": [SimpleNamespace(kind="done", data={})],
        "error": [text("par"), "boom"],
    }[name]


class _Fake:
    valid_speakers = {"ethan"}
    sample_rate = 24000

    def __init__(self, chunks):
        self.chunks = chunks

    def resolve_speaker(self, requested):
        return "Ethan"

    async def stream(self, *a, **k):
        for c in self.chunks:
            if isinstance(c, str):
                raise RuntimeError(c)
            yield c


@pytest.mark.parametrize("name", ["text_only", "text_and_audio", "empty", "error"])
def test_omni_stream_equals_golden(monkeypatch, name):
    monkeypatch.setattr(omni, "_get_omni_engine", lambda _r: _Fake(_chunks(name)))
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(omni.router)
    r = TestClient(app).post("/v1/omni/speech/stream", json={"text": "hi"})
    assert r.status_code == 200
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        print("GOLDEN-BEGIN", json.dumps({name: r.text}), "GOLDEN-END")
    assert r.text == json.loads(GOLDEN.read_text())[name]
