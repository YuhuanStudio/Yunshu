"""A dropped client abandons /v1/embeddings and the scoring routes (pooling, score, rerank, classify).

Their engine work is one blocking call on the MLX thread, so the guard cannot stop a call that is already
running, but it must free the request (and cancel the call while it is still queued behind other GPU work)
instead of finishing and answering nobody. The slow call below stands in for the engine: it must see a
cancel soon after the client drops."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.asgi_client import post_then_drop
from tests.support.wire_harness import install

BODIES = {
    "embeddings": ("/v1/embeddings", {"model": "m", "input": "hi"}),
    "ollama-embed": ("/api/embed", {"model": "m", "input": "hi"}),
    "ollama-embeddings": ("/api/embeddings", {"model": "m", "prompt": "hi"}),
    "pooling": ("/v1/pooling", {"model": "m", "input": "hi"}),
    "score": ("/v1/score", {"model": "m", "text_1": "a", "text_2": "b"}),
    "rerank": ("/v1/rerank", {"model": "m", "query": "a", "documents": ["b", "c"]}),
    "classify": ("/v1/classify", {"model": "m", "input": "a", "labels": ["x", "y"]}),
}


@pytest.mark.parametrize("name", sorted(BODIES))
def test_dropped_client_abandons_the_engine_call(monkeypatch, name):
    from yunshu_gateway.routers import embeddings, scoring

    path, body = BODIES[name]
    state = {"started": False, "cancelled": False}

    async def slow(*_a, **_k):
        state["started"] = True
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise
        return [[0.1, 0.2]]

    monkeypatch.setattr(embeddings, "_generate_embeddings", slow)
    monkeypatch.setattr(scoring, "_get_hidden_states", slow)
    monkeypatch.setattr(scoring, "get_embeddings", slow)
    client, _eng = install(monkeypatch)
    elapsed = asyncio.run(post_then_drop(client.app, path, body))
    assert state["started"], f"{name}: the engine call was never reached"
    assert state["cancelled"], f"{name}: the engine call kept running after the drop"
    assert elapsed < 5
