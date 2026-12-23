"""Tests for scoring endpoints (/v1/pooling, /v1/score, /v1/rerank, /v1/classify)."""

import math

import pytest

from yunshu_gateway.routers.scoring import _compute_similarity


class TestSimilarityComputation:
    def test_cosine_identical(self):
        v = [1.0, 2.0, 3.0]
        assert _compute_similarity(v, v, "cosine") == pytest.approx(1.0)

    def test_cosine_orthogonal(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert _compute_similarity(a, b, "cosine") == pytest.approx(0.0)

    def test_cosine_opposite(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert _compute_similarity(a, b, "cosine") == pytest.approx(-1.0)

    def test_dot_product(self):
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        assert _compute_similarity(a, b, "dot") == pytest.approx(32.0)

    def test_euclidean_distance(self):
        a = [1.0, 0.0]
        b = [4.0, 4.0]
        expected = -math.sqrt(9 + 16)
        assert _compute_similarity(a, b, "euclidean") == pytest.approx(expected)


class TestPoolingRequest:
    def test_pooling_request_model(self):
        from yunshu_gateway.routers.scoring import PoolingRequest

        req = PoolingRequest(model="test-model", input="hello")
        assert req.model == "test-model"
        assert req.pooling_type == "CLS"

    def test_pooling_request_mean(self):
        from yunshu_gateway.routers.scoring import PoolingRequest

        req = PoolingRequest(model="test", input=["a", "b"], pooling_type="MEAN")
        assert req.pooling_type == "MEAN"

    def test_pooling_request_last(self):
        from yunshu_gateway.routers.scoring import PoolingRequest

        req = PoolingRequest(model="test", input="hello", pooling_type="LAST")
        assert req.pooling_type == "LAST"


class TestScoreRequest:
    def test_score_request_basic(self):
        from yunshu_gateway.routers.scoring import ScoreRequest

        req = ScoreRequest(model="test", text_1="hello", text_2="world")
        assert req.scoring_type == "cosine"

    def test_score_request_broadcast(self):
        from yunshu_gateway.routers.scoring import ScoreRequest

        req = ScoreRequest(
            model="test",
            text_1=["hello"],
            text_2=["world", "foo"],
        )
        texts_a = req.text_1 if isinstance(req.text_1, list) else [req.text_1]
        texts_b = req.text_2 if isinstance(req.text_2, list) else [req.text_2]
        # Model validates but broadcast logic is in the endpoint
        assert len(texts_a) == 1
        assert len(texts_b) == 2


class TestRerankRequest:
    def test_rerank_request_basic(self):
        from yunshu_gateway.routers.scoring import RerankRequest

        req = RerankRequest(
            model="test",
            query="what is AI?",
            documents=["AI is intelligence", "The sky is blue"],
        )
        assert req.top_n is None
        assert req.return_documents is True

    def test_rerank_request_top_n(self):
        from yunshu_gateway.routers.scoring import RerankRequest

        req = RerankRequest(
            model="test",
            query="query",
            documents=["a", "b", "c"],
            top_n=2,
            return_documents=False,
        )
        assert req.top_n == 2
        assert req.return_documents is False


class TestClassifyRequest:
    def test_classify_request_basic(self):
        from yunshu_gateway.routers.scoring import ClassifyRequest

        req = ClassifyRequest(
            model="test",
            input="The stock market crashed",
            labels=["finance", "sports", "technology"],
        )
        assert req.model == "test"
        assert len(req.labels) == 3

    def test_classify_request_head_without_labels(self):
        from yunshu_gateway.routers.scoring import ClassifyRequest

        assert ClassifyRequest(model="test", input="hello").labels == []

    def test_classify_request_single_label_rejected(self):
        """Single label should be rejected (need at least 2)."""
        from pydantic import ValidationError

        from yunshu_gateway.routers.scoring import ClassifyRequest

        with pytest.raises(ValidationError):
            ClassifyRequest(model="test", input="hello", labels=["only_one"])


class TestRerankScoring:
    """Verify rerank relevance score computation."""

    def test_similarity_empty_vectors(self):
        """Empty vectors should return 0.0."""
        from yunshu_gateway.routers.scoring import _compute_similarity

        assert _compute_similarity([], [1.0, 2.0], "cosine") == 0.0
        assert _compute_similarity([1.0, 2.0], [], "cosine") == 0.0
        assert _compute_similarity([], [], "cosine") == 0.0


class TestValidationConstants:
    """Verify validation constants are correct."""

    def test_valid_pooling_types(self):
        from yunshu_gateway.routers.scoring import _VALID_POOLING_TYPES

        assert {"CLS", "MEAN", "LAST"} == _VALID_POOLING_TYPES

    def test_valid_scoring_types(self):
        from yunshu_gateway.routers.scoring import _VALID_SCORING_TYPES

        assert {"cosine", "dot", "euclidean"} == _VALID_SCORING_TYPES


class TestDimensionMismatch:
    """Verify that dimension mismatches are caught, not silently truncated."""

    def test_cosine_dimension_mismatch_raises(self):
        from yunshu_gateway.routers.scoring import _compute_similarity

        with pytest.raises(ValueError, match="dimension mismatch"):
            _compute_similarity([1.0, 2.0], [1.0, 2.0, 3.0], "cosine")

    def test_dot_dimension_mismatch_raises(self):
        from yunshu_gateway.routers.scoring import _compute_similarity

        with pytest.raises(ValueError, match="dimension mismatch"):
            _compute_similarity([1.0, 2.0], [1.0, 2.0, 3.0], "dot")

    def test_euclidean_dimension_mismatch_raises(self):
        from yunshu_gateway.routers.scoring import _compute_similarity

        with pytest.raises(ValueError, match="dimension mismatch"):
            _compute_similarity([1.0, 2.0], [1.0, 2.0, 3.0], "euclidean")

    def test_same_dimensions_works(self):
        from yunshu_gateway.routers.scoring import _compute_similarity

        # Should not raise
        result = _compute_similarity([1.0, 2.0], [3.0, 4.0], "cosine")
        assert isinstance(result, float)


class TestScoreRequestEmptyStrings:
    """Verify score endpoint handles edge cases with inputs."""

    def test_score_request_list_of_one(self):
        from yunshu_gateway.routers.scoring import ScoreRequest

        req = ScoreRequest(
            model="test",
            text_1=["hello"],
            text_2=["world", "foo", "bar"],
        )
        assert len(req.text_1) == 1
        assert len(req.text_2) == 3


@pytest.fixture
def classify(monkeypatch):
    """/v1/classify over an embedding stand-in: label "b" points the same way as the input."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tests.support.gateway_registry import registry
    from yunshu_gateway.routers import scoring

    vectors = {
        "in": [1.0, 0.0],
        "a": [0.0, 1.0],
        "b": [1.0, 0.1],
        "bad": [float("nan"), 0.0],
    }

    async def resolve(_registry, _model):
        return object()

    async def embed(_engine, texts, **kw):
        return [vectors[t] for t in texts]

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setattr(scoring, "_resolve_engine", resolve)
    monkeypatch.setattr(scoring, "get_embeddings", embed)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(scoring.router, prefix="/v1")
    client = TestClient(app)

    def post(**body):
        resp = client.post("/v1/classify", json={"model": "m", "input": "in", **body})
        assert resp.status_code == 200, resp.text
        return {r["label"]: r["score"] for r in resp.json()["results"]}

    return post


def test_classify_temperature_sharpens_the_distribution(classify):
    sharp = classify(labels=["a", "b"])
    flat = classify(labels=["a", "b"], temperature=10.0)
    assert sharp["b"] > 0.99 and flat["b"] < 0.6
    assert abs(sum(flat.values()) - 1.0) < 1e-5


def test_classify_one_non_finite_label_does_not_poison_the_others(classify):
    scores = classify(labels=["a", "b", "bad"])
    assert scores["bad"] == 0.0 and scores["b"] > 0.99
