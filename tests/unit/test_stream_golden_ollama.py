"""Byte golden of the Ollama /api/chat and /api/generate NDJSON, driven by the recorded chat SSE.

The upstream is the chat router's own recorded stream (fixtures/stream_golden.json, chat/*), served in-process, so this pins what Ollama clients see for every chat scenario. Timestamps and timings are
normalised. Regenerate only on an intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.gateway_registry import registry

FIX = Path(__file__).parent.parent / "fixtures"
GOLDEN = FIX / "stream_golden_ollama.json"
CHAT = json.loads((FIX / "stream_golden.json").read_text())
SCENARIOS = sorted(k.split("/", 1)[1] for k in CHAT if k.startswith("chat/"))

_NORM = [
    (re.compile(r'"created_at": ?"[^"]+"'), '"created_at": "T"'),
    (
        re.compile(
            r'"(total_duration|load_duration|prompt_eval_duration|eval_duration)": ?\d+'
        ),
        r'"\1": 0',
    ),
]


class _Request:
    headers: dict = {}

    @property
    def app(self):
        return SimpleNamespace(state=SimpleNamespace(registry=registry()))

    class state:  # noqa: N801
        request_id = None


def _chat_route(frames: list[str]):
    """The chat route's recorded stream, as create_chat_completion answers a stream request."""
    from fastapi.responses import StreamingResponse

    body = "".join(f for f in frames if f.startswith("data:") or f.startswith("event:"))

    async def create_chat_completion(chat_req, request):
        assert chat_req.stream
        return StreamingResponse(iter([body]), media_type="text/event-stream")

    return create_chat_completion


def _run(scenario: str, generate: bool, monkeypatch) -> list[str]:
    from yunshu_gateway.routers import ollama

    frames = CHAT[f"chat/{scenario}"]
    monkeypatch.setattr(ollama, "create_chat_completion", _chat_route(frames))
    monkeypatch.setattr(ollama, "_native_model_id", lambda _r, m: m)
    body = {"model": "m", "stream": True}
    body.update(
        {"prompt": "q"}
        if generate
        else {"messages": [{"role": "user", "content": "q"}]}
    )

    async def go():
        resp = await ollama._run_chat(_Request(), body, generate=generate)
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        return out

    lines = []
    for chunk in asyncio.run(go()):
        for rx, rep in _NORM:
            chunk = rx.sub(rep, chunk)
        lines.append(chunk)
    return lines


@pytest.mark.parametrize("generate", [False, True], ids=["chat", "generate"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_ollama_ndjson_equals_golden(scenario, generate, monkeypatch):
    got = _run(scenario, generate, monkeypatch)
    key = f"{'generate' if generate else 'chat'}/{scenario}"
    gold = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        gold[key] = got
        GOLDEN.write_text(json.dumps(gold, indent=1, sort_keys=True) + "\n")
        return
    assert got == gold[key]
