"""A GA Realtime client that names no modality gets speech when a voice model is there, and is told
why when none is. GA reference, ``session.output_modalities``: "It defaults to [\"audio\"],
indicating that the model will respond with audio plus a transcript."
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime.session import RealtimeSession


class _Tts:
    def synthesize(self, *a, **k): ...


def _registry(with_voice):
    entry = MagicMock(is_loaded=True, engine=_Tts() if with_voice else object())
    manager = MagicMock()
    manager.list_entries.return_value = [entry]
    reg = registry()
    reg.model_manager = manager
    return reg


def _session(reg, dialect="ga"):
    ws = MagicMock()
    ws.send_json = AsyncMock()
    return RealtimeSession(ws, reg, dialect=dialect)


def _voice_errors(s):
    return [
        e
        for e in (c.args[0] for c in s.ws.send_json.call_args_list)
        if e["type"] == "error" and e["error"].get("code") == "voice_unavailable"
    ]


def test_ga_speaks_by_default_when_a_voice_is_loaded():
    assert _session(_registry(True)).session.modalities == ["audio"]
    assert _session(_registry(False)).session.modalities == ["text"]
    assert _session(_registry(True), "beta").session.modalities == ["text"]


@pytest.mark.asyncio
async def test_ga_without_a_voice_says_why_with_its_first_reply_only():
    s = _session(_registry(False))

    async def generate(*a):
        return None

    s._generate_response = generate
    s._generate_response_omni = generate
    assert not _voice_errors(s)
    await s._handle_response_create({"type": "response.create"})
    await s._active_response
    await s._handle_response_create({"type": "response.create"})
    assert len(_voice_errors(s)) == 1


@pytest.mark.asyncio
async def test_a_client_that_chose_text_is_not_told():
    s = _session(_registry(False))
    await s._handle_session_update(
        {"type": "session.update", "session": {"modalities": ["text"]}}
    )
    s._generate_response = AsyncMock()
    await s._handle_response_create({"type": "response.create"})
    assert not _voice_errors(s)
