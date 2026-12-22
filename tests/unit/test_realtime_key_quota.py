"""Realtime counts each response to the stored key the session runs as (directly or
through a secret that key minted): quotas apply, the slot is released, tokens counted."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import client_secrets as rs
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.security import key_store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    s = key_store.configure(tmp_path / "keys.json")
    yield s
    key_store._store = None


def _session(key_id):
    ws = MagicMock()
    ws.send_json = AsyncMock()
    s = rt.RealtimeSession(ws, registry())
    s._key_id = key_id
    sent = []

    async def send_event(ev):
        sent.append(ev)

    s.send_event = send_event
    return s, sent


def test_response_is_refused_past_the_keys_daily_quota(store):
    rec, _ = store.create("rt", quotas={"requests_per_day": 1})
    s, sent = _session(rec.id)
    assert asyncio.run(s._admit_key())
    s._settle_key()
    assert not asyncio.run(s._admit_key())
    assert sent[-1]["error"]["code"] == "requests_per_day_exceeded"


def test_response_holds_a_slot_and_counts_its_tokens(store):
    rec, _ = store.create("rt", quotas={"max_concurrent": 1})
    s, sent = _session(rec.id)
    assert asyncio.run(s._admit_key())
    other, _ = _session(rec.id)
    assert not asyncio.run(other._admit_key())  # the key's one slot is taken
    s._last_usage = (30, 7)
    s._settle_key()
    st = store.ledger._state[rec.id]
    assert st.inflight == 0 and st.tok_sum == 37


def test_a_minted_secret_carries_the_minting_key(store):
    from yunshu_gateway.middleware.auth import AuthMiddleware
    from yunshu_gateway.routers import realtime_secrets

    rec, sec = store.create("minter")
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(realtime_secrets.router, prefix="/v1")
    r = TestClient(app).post(
        "/v1/realtime/client_secrets",
        json={"session": {"type": "realtime"}},
        headers={"Authorization": f"Bearer {sec}"},
    )
    assert r.status_code == 200, r.text
    assert rs.lookup(r.json()["value"]).key_id == rec.id


def test_response_create_past_the_quota_starts_no_generation(store):
    rec, _ = store.create("rt", quotas={"requests_per_day": 1})
    store.admit(store.principal_by_id(rec.id))  # the day's one request is spent
    s, sent = _session(rec.id)
    started = []
    s._generate_response = lambda *a, **k: started.append(a)
    asyncio.run(s._handle_response_create({"type": "response.create"}))
    assert not started and s._active_response is None
    assert sent and sent[-1]["error"]["code"] == "requests_per_day_exceeded"


def test_invalid_response_input_releases_the_keys_slot(store):
    rec, _ = store.create("rt", quotas={"max_concurrent": 1})
    s, sent = _session(rec.id)
    for _ in range(3):
        asyncio.run(
            s._handle_response_create(
                {"type": "response.create", "response": {"input": "not a list"}}
            )
        )
        assert sent[-1]["error"]["code"] == "invalid_type"
    assert store.ledger._state[rec.id].inflight == 0


def test_failed_response_created_send_releases_the_keys_slot(store):
    rec, _ = store.create("rt", quotas={"max_concurrent": 1})
    s, sent = _session(rec.id)

    async def boom(ev):
        raise ConnectionError("socket closed")

    s.send_event = boom
    with pytest.raises(ConnectionError):
        asyncio.run(s._handle_response_create({"type": "response.create"}))
    assert store.ledger._state[rec.id].inflight == 0


def test_failed_response_created_send_does_not_rebill_the_previous_usage(store):
    rec, _ = store.create("rt", quotas={"max_concurrent": 1})
    s, sent = _session(rec.id)
    s._last_usage = (1000, 500)  # the previous response, already settled

    async def boom(ev):
        raise ConnectionError("socket closed")

    s.send_event = boom
    with pytest.raises(ConnectionError):
        asyncio.run(s._handle_response_create({"type": "response.create"}))
    assert store.ledger._state[rec.id].tok_sum == 0


def _transcribing_session(key_id, kind="transcription"):
    s, sent = _session(key_id)
    calls = []

    async def transcribe(path, **kw):
        calls.append(path)
        return {"text": "x" * 40}

    entry = MagicMock(is_loaded=True, model_id="asr")
    entry.engine.transcribe = transcribe
    s.registry = MagicMock()
    s.registry.model_manager.list_entries.return_value = [entry]
    s._secret_kind = kind
    return s, sent, calls


def _commit(s):
    return asyncio.run(
        s._handle_input_audio_buffer_commit({"_snapshot": (b"\0\0" * 2400, "item_1")})
    )


def test_transcription_turns_are_admitted_and_counted(store):
    rec, _ = store.create("rt", quotas={"requests_per_day": 1, "max_concurrent": 1})
    s, sent, calls = _transcribing_session(rec.id)
    assert _commit(s)
    st = store.ledger._state[rec.id]
    assert (st.req_sum, st.tok_sum, st.inflight) == (1, 10, 0)
    assert not _commit(s)  # past the quota: no transcription
    assert len(calls) == 1
    assert sent[-1]["error"]["code"] == "requests_per_day_exceeded"


def test_a_disabled_keys_transcription_session_stops(store):
    rec, _ = store.create("rt")
    s, sent, calls = _transcribing_session(rec.id)
    store.update(rec.id, {"enabled": False})
    assert not _commit(s)
    assert not calls and sent[-1]["error"]["code"] == "invalid_api_key"


def test_a_voice_turns_transcript_counts_tokens_not_a_request(store):
    rec, _ = store.create("rt")
    s, _sent, _calls = _transcribing_session(rec.id, kind="realtime")
    assert _commit(s)
    st = store.ledger._state[rec.id]
    assert (st.req_sum, st.tok_sum) == (0, 10)


@pytest.mark.parametrize("how", ["disabled", "spent"])
def test_a_voice_turn_that_gets_no_response_still_needs_a_working_key(store, how):
    rec, _ = store.create("rt", quotas={"tokens_per_day": 10})
    s, sent, calls = _transcribing_session(rec.id, kind="realtime")
    assert _commit(s)  # spends the ten tokens without counting a request
    assert store.ledger._state[rec.id].req_sum == 0
    if how == "disabled":
        store.update(rec.id, {"enabled": False})
    assert not _commit(s)
    assert len(calls) == 1
    code = "invalid_api_key" if how == "disabled" else "tokens_per_day_exceeded"
    assert sent[-1]["error"]["code"] == code
