"""Tests for remaining gateway endpoints: models, images, audio, batches."""

import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _setup_engine():
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine

    engine = loaded_engine("test-model")
    set_engine(engine)
    yield engine
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def _client():
    from yunshu_gateway.main import create_app

    return TestClient(create_app())


@pytest.fixture
def chat_calls(_setup_engine, monkeypatch):
    """The served engine answers "ok"; the returned list holds what each generation was asked."""
    from tests.support.engine_stub import result

    calls: list = []

    async def generate(*args, **kwargs):
        calls.append(kwargs)
        return result(
            text="ok",
            new_text="ok",
            prompt_tokens=1,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(_setup_engine, "generate", generate)
    return calls


def _chat(**extra):
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        **extra,
    }
    return _client().post("/v1/chat/completions", json=body)


class TestModelsEndpoint:
    def test_list_models(self):
        client = _client()
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "data" in data
        assert isinstance(data["data"], list)

    def test_models_has_object_field(self):
        client = _client()
        resp = client.get("/v1/models")
        data = resp.json()
        for m in data["data"]:
            assert "id" in m
            assert "object" in m


class TestTokenizeEndpoint:
    def test_tokenize_no_model(self):
        client = _client()
        resp = client.post(
            "/v1/tokenize", json={"model": "nonexistent", "text": "hello"}
        )
        # Should fail with 404 since no real tokenizer
        assert resp.status_code == 404, resp.text

    def test_token_count_no_model(self):
        client = _client()
        resp = client.post(
            "/v1/token_count", json={"model": "nonexistent", "prompt": "hello"}
        )
        assert resp.status_code == 404, resp.text


class TestImagesEndpoint:
    def test_images_generations_no_engine(self):
        client = _client()
        resp = client.post(
            "/v1/images/generations",
            json={
                "model": "test",
                "prompt": "a cat",
                "n": 1,
                "size": "256x256",
            },
        )
        # Will fail since image engine not loaded
        assert resp.status_code == 404, resp.text


class TestAudioEndpoint:
    def test_tts_no_engine(self):
        client = _client()
        resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "test",
                "input": "Hello world",
                "voice": "default",
            },
        )
        assert resp.status_code == 404, resp.text

    def test_transcription_no_engine(self):
        client = _client()
        resp = client.post(
            "/v1/audio/transcriptions",
            json={
                "model": "test",
            },
        )
        # Might fail with missing file or no engine (400 for validation error from custom handler)
        assert resp.status_code in (400, 422), resp.text

    def test_list_voices_uses_engine_catalogue(self):
        client = _client()
        with patch(
            "yunshu_gateway.routers.audio._list_tts_voices",
            return_value=["voice_a", "voice_b"],
        ):
            resp = client.get("/v1/audio/voices")
        assert resp.status_code == 200
        assert resp.json()["data"] == [
            {"id": "voice_a", "object": "voice"},
            {"id": "voice_b", "object": "voice"},
        ]


class TestCancelEndpoint:
    def test_cancel_routes_are_mounted_once_under_v1(self):
        client = _client()
        resp = client.get("/v1/active-generations")
        assert resp.status_code == 200
        # response now uses OpenAI list envelope (object/data) +
        # preserves legacy fields (active/count) for backwards-compat.
        body = resp.json()
        assert body["active"] == []
        assert body["count"] == 0
        assert body["object"] == "list"
        assert body["data"] == []

        resp = client.post("/v1/cancel", json={"cancel_all": True})
        assert resp.status_code == 200
        assert resp.json()["status"] == "cancelled"

    def test_legacy_double_v1_cancel_routes_are_not_mounted(self):
        client = _client()
        assert client.get("/v1/v1/active-generations").status_code == 404
        assert (
            client.post("/v1/v1/cancel", json={"cancel_all": True}).status_code == 404
        )


class TestBatchEndpoint:
    def test_batch_status_no_batch(self):
        client = _client()
        resp = client.post(
            "/v1/batches",
            json={
                "input_file_id": "test",
                "endpoint": "/v1/chat/completions",
            },
        )
        assert resp.status_code in (400, 404), resp.text


class TestEmbeddingsEndpoint:
    def test_embeddings_no_model(self):
        client = _client()
        resp = client.post(
            "/v1/embeddings",
            json={
                "model": "nonexistent",
                "input": "hello world",
            },
        )
        # the served model cannot embed: a client error that says so, not a server error
        assert resp.status_code == 400, resp.text
        assert "cannot produce embeddings" in resp.text


class TestChatLogprobs:
    """Test logprobs and new parameters in chat completions schema."""

    def test_chat_request_accepts_logprobs(self, chat_calls):
        resp = _chat(logprobs=True, top_logprobs=5)
        assert resp.status_code == 200, resp.text
        assert chat_calls[0].get("logprobs") and chat_calls[0].get("top_logprobs") == 5

    def test_chat_request_accepts_n(self, chat_calls):
        resp = _chat(n=3)
        assert resp.status_code == 200, resp.text
        assert [c["index"] for c in resp.json()["choices"]] == [0, 1, 2]

    def test_chat_request_accepts_user(self, chat_calls):
        resp = _chat(user="user-123")
        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "ok"

    def test_chat_rejects_invalid_logprobs_type(self):
        client = _client()
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": "not_a_bool",
            },
        )
        assert resp.status_code in (400, 422)


class TestChatLoRAAdapter:
    """Test LoRA adapter passthrough in chat completions."""

    def test_chat_accepts_lora_adapter_field(self, chat_calls):
        resp = _chat(lora_adapter="my-lora-v1")
        assert resp.status_code == 200, resp.text
        assert chat_calls[0].get("lora_adapter") == "my-lora-v1"

    def test_chat_accepts_null_lora_adapter(self, chat_calls):
        resp = _chat(lora_adapter=None)
        assert resp.status_code == 200, resp.text
        assert not chat_calls[0].get("lora_adapter")

    def test_chat_without_lora_adapter_still_works(self, chat_calls):
        resp = _chat()
        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "ok"

    def test_chat_streaming_accepts_lora_adapter(self, chat_calls):
        resp = _chat(lora_adapter="test-adapter", stream=True)
        assert resp.status_code == 200, resp.text
        assert "data: [DONE]" in resp.text
        assert chat_calls[0].get("lora_adapter") == "test-adapter"
