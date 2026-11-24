"""an audio response must stream its transcript.

OpenAI's Realtime API always emits response.audio_transcript.delta/.done alongside the
audio so the client can render what's being spoken. The token loop only emitted
response.text.delta gated behind `"text" in modalities`; for an audio-only modality
response the client received audio but NO transcript at all (text delta gated off,
audio_transcript never emitted anywhere). Stream the transcript whenever audio is in the
negotiated modalities.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import realtime


class _Engine:
    """A scripted engine: two tokens, then done."""

    async def generate_stream(self, **kw):
        for piece in ("Hel", "lo"):
            yield SimpleNamespace(
                token_text=piece, error=None, finished=False, finish_reason=None
            )
        yield SimpleNamespace(
            token_text="", error=None, finished=True, finish_reason="stop"
        )


def _events(modalities):
    ws = MagicMock()
    ws.send_json = AsyncMock()
    session = realtime.RealtimeSession(ws, registry())
    session._build_messages = lambda **k: [{"role": "user", "content": "hi"}]
    session._resolve_engine = lambda: _Engine()
    session._synthesize_audio_response = AsyncMock()
    asyncio.run(session._generate_response("resp_1", "item_1", modalities, {}))
    return [c[0][0] for c in ws.send_json.call_args_list]


def test_audio_response_streams_its_transcript():
    events = _events(["audio"])
    kinds = [e["type"] for e in events]
    deltas = [
        e["delta"] for e in events if e["type"] == "response.audio_transcript.delta"
    ]
    assert "".join(deltas) == "Hello"
    assert kinds.count("response.audio_transcript.done") == 1
    assert "response.text.delta" not in kinds  # audio only: the text channel stays off
    assert kinds.index("response.audio_transcript.done") < kinds.index("response.done")


def test_text_only_response_streams_text_and_no_transcript():
    kinds = [e["type"] for e in _events(["text"])]
    assert (
        "".join(
            e["delta"] for e in _events(["text"]) if e["type"] == "response.text.delta"
        )
        == "Hello"
    )
    assert (
        "response.audio_transcript.delta" not in kinds
        and "response.audio_transcript.done" not in kinds
    )
