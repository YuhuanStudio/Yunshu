"""a grounded rerank/scoring hunt found the subsystem CORRECT (dot/euclidean,
NaN-sort, fallback backbone, model-isolation all genuinely hold;
ranking sort/index/top_n correct). The one real issue was an honesty overclaim: the module
docstring advertised /v1/rerank as "cross-encoder reranking", but the implementation is a
BI-ENCODER (embeds query and each document separately, ranks by cosine) — there is no joint
(query, document) cross-encoder forward pass. Corrected the label so the code doesn't
misrepresent the method (the project's documented anti-overclaim discipline).
"""

from __future__ import annotations

import inspect

from yunshu_gateway.routers import scoring


def test_rerank_docstring_does_not_overclaim_cross_encoder():
    src = inspect.getsource(scoring)
    # the false "cross-encoder reranking" claim must be gone
    assert "cross-encoder reranking" not in src.lower()
    # and the honest method must be named
    assert "BI-ENCODER" in src or "bi-encoder" in src.lower()


def test_rerank_ranks_by_cosine_not_by_dot_product(monkeypatch):
    """The bi-encoder path must rank by cosine. The vectors are chosen so cosine and the raw dot product disagree: document 0 is long and
    points 45 degrees off the query (dot 10, cosine 0.707), document 1 is short and nearly parallel (dot 0.9, cosine 0.994)."""
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    query, docs = [1.0, 0.0], [[10.0, 10.0], [0.9, 0.1]]

    async def engine(_registry, _model):
        return (
            object()
        )  # neither a cross-encoder nor a VL embedding engine: the cosine path

    async def embeddings(_engine, texts):
        return [query] if texts == ["q"] else docs

    monkeypatch.setattr(scoring, "_resolve_engine", engine)
    monkeypatch.setattr(scoring, "get_embeddings", embeddings)
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    r = TestClient(create_app()).post(
        "/v1/rerank", json={"model": "m", "query": "q", "documents": ["far", "near"]}
    )
    assert r.status_code == 200, r.text
    got = [(x["index"], x["relevance_score"]) for x in r.json()["results"]]
    assert [i for i, _ in got] == [1, 0]
    assert got[0][1] == round(
        (0.9 / (0.9**2 + 0.1**2) ** 0.5 + 1) / 2, 6
    )  # (cosine + 1) / 2
