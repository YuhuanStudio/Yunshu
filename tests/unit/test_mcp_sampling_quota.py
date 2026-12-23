"""MCP `generate` spends the API key's daily tokens like a chat request (B-439)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.request_tracker import current_request_info
from yunshu_gateway import x_yunshu
from yunshu_gateway.routers.mcp import _tool_generate
from yunshu_gateway.security import key_store


class _Engine:
    calls = 0

    async def generate(self, prompt, **kwargs):
        _Engine.calls += 1
        return {"text": "ok", "prompt_tokens": 7, "completion_tokens": 5}


@pytest.fixture
def key(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    rec, _ = store.create("t", quotas={"tokens_per_day": 100})
    info = x_yunshu.RequestInfo("r", "POST", "/mcp")
    info.scope_state = {"api_key_id": rec.id}
    tokens = (
        current_request_info.set(info),
        x_yunshu._scope_state.set(info.scope_state),
    )
    yield store, rec, info
    x_yunshu._scope_state.reset(tokens[1])
    current_request_info.reset(tokens[0])
    key_store.configure(None)


async def _ask(n=1):
    args = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}
    with patch.object(registry(), "get_engine", _Engine):
        return await _tool_generate(registry(), args, n)


async def test_generate_holds_and_counts_the_tokens(key):
    store, rec, info = key
    await _ask()
    assert info.quota_reserved == 50
    assert (
        store.ledger.reserve(rec.id, rec.quotas, 1000, __import__("time").time()) < 90
    )


async def test_a_full_key_is_refused_before_the_model_runs(key):
    store, rec, _info = key
    store.account(rec.id, 100, 0)
    before = _Engine.calls
    result = await _ask(2)
    assert result["result"]["isError"] is True and _Engine.calls == before
