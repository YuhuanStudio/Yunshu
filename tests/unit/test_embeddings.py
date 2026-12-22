"""Embeddings API endpoint tests.

Tests:
- Request schema validation (single/list input, encoding_format, dimensions)
- Input parsing (string vs list)
- Response format validation (OpenAI-compatible structure)
- Base64 encoding format
- Token counting (with and without tokenizer)
- Edge cases (empty input, too many inputs)
- Endpoint-level integration via FastAPI TestClient
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers.embeddings import (
    EmbeddingRequest,
    _generate_embeddings,
    _resolve_embedding_engine,
)

# ── Schema Tests ──


class TestEmbeddingRequest:
    def test_single_input(self):
        req = EmbeddingRequest(model="text-embedding", input="hello world")
        assert req.model == "text-embedding"
        assert req.input == "hello world"
        assert req.encoding_format == "float"
        assert req.dimensions is None

    def test_list_input(self):
        req = EmbeddingRequest(model="text-embedding", input=["hello", "world"])
        assert isinstance(req.input, list)
        assert len(req.input) == 2
        assert req.input[0] == "hello"
        assert req.input[1] == "world"

    def test_base64_format(self):
        req = EmbeddingRequest(
            model="text-embedding",
            input="hello",
            encoding_format="base64",
        )
        assert req.encoding_format == "base64"

    def test_with_dimensions(self):
        req = EmbeddingRequest(
            model="text-embedding",
            input="hello",
            dimensions=256,
        )
        assert req.dimensions == 256

    def test_default_encoding_format(self):
        req = EmbeddingRequest(model="test", input="test")
        assert req.encoding_format == "float"

    def test_empty_list_input(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="empty list"):
            EmbeddingRequest(model="test", input=[])

    def test_valid_encoding_formats(self):
        """encoding_format must be 'float' or 'base64'."""
        from yunshu_gateway.routers.embeddings import _VALID_ENCODING_FORMATS

        assert "float" in _VALID_ENCODING_FORMATS
        assert "base64" in _VALID_ENCODING_FORMATS
        assert len(_VALID_ENCODING_FORMATS) == 2

    def test_long_list_input(self):
        texts = [f"text_{i}" for i in range(100)]
        req = EmbeddingRequest(model="test", input=texts)
        assert len(req.input) == 100


# ── Input Parsing Tests ──


class TestInputParsing:
    """Test conversion of input field to list of texts."""

    def test_string_becomes_single_element_list(self):
        """Single string input should be treated as [input]."""
        req = EmbeddingRequest(model="test", input="hello")
        texts = req.input if isinstance(req.input, list) else [req.input]
        assert texts == ["hello"]
        assert len(texts) == 1

    def test_list_stays_as_list(self):
        """List input should remain as list."""
        req = EmbeddingRequest(model="test", input=["a", "b", "c"])
        texts = req.input if isinstance(req.input, list) else [req.input]
        assert texts == ["a", "b", "c"]
        assert len(texts) == 3

    def test_single_element_list(self):
        """Single-element list input."""
        req = EmbeddingRequest(model="test", input=["only one"])
        texts = req.input if isinstance(req.input, list) else [req.input]
        assert len(texts) == 1
        assert texts[0] == "only one"


# ── Response Format Tests ──


# ── Embedding Generation Tests ──


class TestEmbeddingGeneration:
    """Test the _generate_embeddings function with mock engines."""

    async def test_engine_with_embed_method(self):
        """Should use engine.embed() if available."""
        engine = MagicMock(spec=["embed"])
        # one vector per text; the call may be sliced (YUNSHU_AUX_SLICE_MS), so the mock answers per input
        engine.embed.side_effect = lambda texts: [[float(len(t)), 0.5] for t in texts]

        result = await _generate_embeddings(engine, ["hello", "worlds"])
        assert result == [[5.0, 0.5], [6.0, 0.5]]
        seen = [t for call in engine.embed.call_args_list for t in call.args[0]]
        assert seen == ["hello", "worlds"]

    async def test_engine_without_embed_no_model(self):
        """Should raise RuntimeError if engine has no embed() and no model/tokenizer."""
        engine = MagicMock(spec=[])  # No embed method
        with pytest.raises(RuntimeError, match="does not support embedding"):
            await _generate_embeddings(engine, ["hello"])

    async def test_empty_text_list(self):
        """Should handle empty input gracefully."""
        engine = MagicMock(spec=["embed"])
        engine.embed.return_value = []
        result = await _generate_embeddings(engine, [])
        assert result == []


# ── Engine Resolution Tests ──


class TestEmbeddingEngineResolution:
    """Test the _resolve_embedding_engine function."""

    async def test_no_engine_returns_none(self):
        """Should return None when no engine is available."""
        with patch.object(registry(), "model_manager", None):
            with patch.object(registry(), "engine", None):
                result = await _resolve_embedding_engine(registry(), "nonexistent")
                assert result is None

    async def test_single_engine_loaded(self):
        """Should return loaded single engine."""
        mock_engine = MagicMock()
        mock_engine.is_loaded = True
        with patch.object(registry(), "model_manager", None):
            with patch.object(registry(), "engine", mock_engine):
                result = await _resolve_embedding_engine(registry(), "any-model")
                assert result == mock_engine


# ── Endpoint-Level Integration Tests ──


@pytest.fixture
def _setup_engine():
    """Set up a mock engine for endpoint tests."""
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine

    engine = loaded_engine("test-embedding")
    set_engine(engine)
    yield engine
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


@pytest.fixture
def embedder(monkeypatch):
    """A stand-in embedding model behind the real route: 512 values per input."""
    from yunshu_gateway.routers import embeddings as routes

    seen: list = []

    async def resolve(_registry, model):
        return None if model == "nonexistent" else SimpleNamespace(_tokenizer=None)

    async def generate(engine, texts, **kw):
        seen.append(list(texts))
        return [[float(i + 1)] * 512 for i in range(len(texts))]

    monkeypatch.setattr(routes, "_resolve_embedding_engine", resolve)
    monkeypatch.setattr(routes, "_generate_embeddings", generate)
    return seen


def _client():
    from yunshu_gateway.main import create_app

    return TestClient(create_app(), raise_server_exceptions=False)


class TestEmbeddingsEndpoint:
    """Test the /v1/embeddings endpoint via FastAPI TestClient."""

    def test_embeddings_validates_required_fields(self, _setup_engine):
        """Should return 422 when required fields are missing."""
        client = _client()
        resp = client.post("/v1/embeddings", json={})
        assert resp.status_code in (400, 422)
        # Verify OpenAI error format
        body = resp.json()
        assert "error" in body

    def test_embeddings_validates_model_required(self, _setup_engine):
        """Should return 400 or 422 when model is missing."""
        client = _client()
        resp = client.post("/v1/embeddings", json={"input": "hello"})
        assert resp.status_code in (400, 422)

    def test_embeddings_validates_input_required(self, _setup_engine):
        """Should return 400 or 422 when input is missing."""
        client = _client()
        resp = client.post("/v1/embeddings", json={"model": "test"})
        assert resp.status_code in (400, 422)

    def test_embeddings_no_model_loaded(self, _setup_engine, embedder):
        resp = _client().post(
            "/v1/embeddings",
            json={"model": "nonexistent", "input": "hello world"},
        )
        assert resp.status_code == 404, resp.text

    def test_embeddings_accepts_string_input(self, _setup_engine, embedder):
        resp = _client().post(
            "/v1/embeddings",
            json={"model": "e", "input": "hello world"},
        )
        assert resp.status_code == 200, resp.text
        assert embedder == [["hello world"]]
        assert len(resp.json()["data"]) == 1

    def test_embeddings_accepts_list_input(self, _setup_engine, embedder):
        resp = _client().post(
            "/v1/embeddings",
            json={"model": "e", "input": ["hello", "world"]},
        )
        assert resp.status_code == 200, resp.text
        assert [d["index"] for d in resp.json()["data"]] == [0, 1]

    def test_embeddings_accepts_base64_format(self, _setup_engine, embedder):
        resp = _client().post(
            "/v1/embeddings",
            json={"model": "e", "input": "hello", "encoding_format": "base64"},
        )
        assert resp.status_code == 200, resp.text
        assert isinstance(resp.json()["data"][0]["embedding"], str)

    def test_embeddings_accepts_dimensions(self, _setup_engine, embedder):
        resp = _client().post(
            "/v1/embeddings",
            json={"model": "e", "input": "hello", "dimensions": 256},
        )
        assert resp.status_code == 200, resp.text
        vector = resp.json()["data"][0]["embedding"]
        assert len(vector) == 256
        assert abs(sum(v * v for v in vector) - 1.0) < 1e-5

    def test_embeddings_rejects_empty_input(self):
        """Should reject empty input list at model validation level."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="empty list"):
            EmbeddingRequest(model="test", input=[])


class TestPoolingOverrideW742:
    """/v1/embeddings pooling_type override (MEAN/CLS/LAST)."""

    def test_accepts_valid_pooling(self):
        from yunshu_gateway.routers.embeddings import EmbeddingRequest

        for pt in ("MEAN", "cls", "Last"):
            r = EmbeddingRequest(model="m", input="hi", pooling_type=pt)
            assert r.pooling_type == pt.upper()

    def test_rejects_invalid_pooling(self):
        import pytest
        from pydantic import ValidationError

        from yunshu_gateway.routers.embeddings import EmbeddingRequest

        with pytest.raises(ValidationError, match="pooling_type"):
            EmbeddingRequest(model="m", input="hi", pooling_type="SUM")

    def test_default_none(self):
        from yunshu_gateway.routers.embeddings import EmbeddingRequest

        assert EmbeddingRequest(model="m", input="hi").pooling_type is None


def test_dimensions_larger_than_the_model_are_refused(_setup_engine, embedder):
    resp = _client().post(
        "/v1/embeddings", json={"model": "e", "input": "hello", "dimensions": 4096}
    )
    assert resp.status_code == 400, resp.text
    assert "native embedding dimension 512" in resp.json()["error"]["message"]
