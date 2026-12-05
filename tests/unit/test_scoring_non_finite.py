"""Non-finite (NaN / Inf) values from a degenerate hidden state never break the scoring endpoints.

Runs the real /v1/pooling route and the real cross-encoder rerank path against a fake engine. Replaces
test_pooling_non_finite_sanitizer.py and test_rerank_nan.py, which grepped the router source or re-implemented the
sort inline instead of calling the code.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from yunshu_gateway.main import create_app
from yunshu_gateway.routers import scoring

NAN, INF = float("nan"), float("inf")


class _Engine:
    is_loaded = True
    _tokenizer = None

    def __init__(self, scores=None, vectors=None):
        self._scores, self._vectors = scores, vectors

    async def rerank(self, query, docs, **kw):
        return self._scores


def test_pooling_replaces_non_finite_components_and_answers_200(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    eng = _Engine()

    async def resolve(registry, model_id):
        return eng

    async def hidden(engine, texts, pooling_type):
        return [[NAN, INF, 1.0], [-INF, 2.0, 3.0]][: len(texts)]

    monkeypatch.setattr(scoring, "_resolve_engine", resolve)
    monkeypatch.setattr(scoring, "_get_hidden_states", hidden)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.post("/v1/pooling", json={"model": "m", "input": ["a", "b"]})
        assert r.status_code == 200, r.text
        assert [d["data"] for d in r.json()["data"]] == [
            [0.0, 0.0, 1.0],
            [0.0, 2.0, 3.0],
        ]
        json.loads(r.text)  # strict JSON: no bare NaN literal
        b64 = c.post(
            "/v1/pooling",
            json={"model": "m", "input": "a", "encoding_format": "base64"},
        )
        assert b64.status_code == 200, b64.text


async def _rerank(scores, top_n=None):
    req = scoring.RerankRequest(
        model="m", query="q", documents=["d0", "d1", "d2", "d3", "d4"], top_n=top_n
    )
    resp = await scoring._rerank_cross_encoder(
        req, _Engine(scores=scores), req.documents
    )
    return json.loads(resp.body)  # raises if a bare NaN was serialised


def test_rerank_sorts_real_scores_first_and_non_finite_last():
    import asyncio

    out = asyncio.run(_rerank([NAN, 0.9, 0.7, INF, 0.5]))
    got = [(r["index"], r["relevance_score"]) for r in out["results"]]
    assert got[:3] == [(1, 0.9), (2, 0.7), (4, 0.5)]
    assert {i for i, _ in got[3:]} == {0, 3} and all(s == 0.0 for _, s in got[3:])


def test_rerank_top_n_keeps_the_real_high_scorers():
    import asyncio

    out = asyncio.run(_rerank([NAN, 0.95, 0.6, 0.99, 0.1], top_n=2))
    assert [r["index"] for r in out["results"]] == [3, 1]
