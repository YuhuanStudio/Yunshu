"""Gemini API parity with the official reference (ai.google.dev/api): function-calling modes,
hosted tools, embeddings, models, logprobs and the fields that must fail closed."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.stream_scenarios import scripted_chat_round
from yunshu_gateway.routers import gemini
from yunshu_gateway.wire.parsers.gemini import GeminiRequestError, to_chat_body

U = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
FNS = {
    "functionDeclarations": [
        {"name": "a", "description": "A"},
        {"name": "b", "description": "B"},
        {"name": "c", "description": "C"},
    ]
}


def _body(**extra):
    return {**U, **extra}


def test_allowed_function_names_restrict_the_declared_tools():
    out, _ = to_chat_body(
        _body(
            tools=[FNS],
            toolConfig={
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["a", "c"],
                }
            },
        ),
        "m",
        stream=False,
    )
    assert [t["function"]["name"] for t in out["tools"]] == ["a", "c"]
    assert out["tool_choice"] == "required"


def test_allowed_function_names_apply_in_auto_mode_too():
    out, _ = to_chat_body(
        _body(
            tools=[FNS],
            toolConfig={
                "functionCallingConfig": {"mode": "AUTO", "allowedFunctionNames": ["b"]}
            },
        ),
        "m",
        stream=False,
    )
    assert [t["function"]["name"] for t in out["tools"]] == ["b"]
    assert out["tool_choice"] == "auto"


def test_unknown_allowed_function_name_is_a_400():
    with pytest.raises(GeminiRequestError):
        to_chat_body(
            _body(
                tools=[FNS],
                toolConfig={"functionCallingConfig": {"allowedFunctionNames": ["zz"]}},
            ),
            "m",
            stream=False,
        )


def test_validated_mode_allows_a_text_answer():
    out, _ = to_chat_body(
        _body(tools=[FNS], toolConfig={"functionCallingConfig": {"mode": "VALIDATED"}}),
        "m",
        stream=False,
    )
    assert out["tool_choice"] == "auto"


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"googleMaps": {}}]},
        {"tools": [{"fileSearch": {}}]},
        {"tools": [{"computerUse": {}}]},
        {"cachedContent": "cachedContents/x"},
        {"generationConfig": {"responseModalities": ["AUDIO"]}},
        {"generationConfig": {"speechConfig": {"languageCode": "en-US"}}},
        {"generationConfig": {"responseMimeType": "text/csv"}},
        {"generationConfig": {"responseMimeType": "text/x.enum"}},
        {"safetySettings": "BLOCK_NONE"},
    ],
)
def test_unsupported_fields_fail_closed(extra):
    with pytest.raises(GeminiRequestError):
        to_chat_body(_body(**extra), "m", stream=False)


def test_safety_settings_and_text_modality_are_accepted():
    out, _ = to_chat_body(
        _body(
            safetySettings=[
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
            ],
            generationConfig={"responseModalities": ["TEXT"]},
        ),
        "m",
        stream=False,
    )
    assert out["messages"]


def test_enum_mime_type_constrains_to_the_choices():
    out, _ = to_chat_body(
        _body(
            generationConfig={
                "responseMimeType": "text/x.enum",
                "responseSchema": {"type": "STRING", "enum": ["yes", "no"]},
            }
        ),
        "m",
        stream=False,
    )
    assert out["guided_choice"] == ["yes", "no"] and "response_format" not in out


@pytest.fixture(name="client")
def _client(monkeypatch):
    from yunshu_gateway.routers import chat

    monkeypatch.setattr(chat, "_record_metrics", lambda *a, **k: None)
    monkeypatch.setattr(
        gemini, "chat_round", scripted_chat_round(lambda req: req.model)
    )
    app = FastAPI()
    app.include_router(gemini.router)
    return TestClient(app)


def test_logprobs_reach_logprobs_result_and_avg(client):
    r = client.post(
        "/v1beta/models/logprobs:generateContent",
        json=_body(generationConfig={"responseLogprobs": True, "logprobs": 2}),
    )
    cand = r.json()["candidates"][0]
    chosen = cand["logprobsResult"]["chosenCandidates"]
    assert [c["token"] for c in chosen][:2] == ["t1", "t2"]
    assert all("logProbability" in c for c in chosen)
    assert cand["logprobsResult"]["topCandidates"][0]["candidates"]
    assert cand["avgLogprobs"] == pytest.approx(
        sum(c["logProbability"] for c in chosen) / len(chosen)
    )


def test_stream_chunks_carry_logprobs_and_usage_details(client):
    r = client.post(
        "/v1beta/models/logprobs:streamGenerateContent?alt=sse",
        json=_body(generationConfig={"responseLogprobs": True}),
    )
    assert r.text.count("logprobsResult") >= 2
    assert '"promptTokensDetails"' in r.text and '"avgLogprobs"' in r.text


def test_embed_content_and_batch(client, monkeypatch):
    seen = []

    async def fake(registry, req):
        seen.append(req)
        return {
            "data": [
                {"embedding": [float(i), 0.5], "index": i}
                for i, _ in enumerate(req.input)
            ]
        }

    monkeypatch.setattr("yunshu_gateway.routers.embeddings.embed_and_format", fake)
    monkeypatch.setattr("yunshu_gateway.auth_guard.check_permission", lambda *a: None)
    client.app.state.registry = object()
    one = client.post(
        "/v1beta/models/emb:embedContent",
        json={
            "model": "models/emb",
            "content": {"parts": [{"text": "hello"}]},
            "taskType": "RETRIEVAL_DOCUMENT",
            "title": "t",
            "outputDimensionality": 8,
        },
    )
    assert one.status_code == 200, one.text
    assert one.json() == {"embedding": {"values": [0.0, 0.5]}}
    assert seen[0].input == ["hello"] and seen[0].dimensions == 8
    many = client.post(
        "/v1beta/models/emb:batchEmbedContents",
        json={
            "requests": [
                {"model": "models/emb", "content": {"parts": [{"text": "a"}]}},
                {"model": "models/emb", "content": {"parts": [{"text": "b"}]}},
            ]
        },
    )
    assert many.json() == {
        "embeddings": [{"values": [0.0, 0.5]}, {"values": [1.0, 0.5]}]
    }


@pytest.mark.parametrize(
    "path,body",
    [
        ("emb:embedContent", {"content": {"parts": [{"inlineData": {"data": "x"}}]}}),
        ("emb:embedContent", {"content": {}}),
        ("emb:batchEmbedContents", {"requests": []}),
        (
            "emb:embedContent",
            {"model": "models/other", "content": {"parts": [{"text": "x"}]}},
        ),
    ],
)
def test_embed_errors_are_google_400s(client, monkeypatch, path, body):
    monkeypatch.setattr("yunshu_gateway.auth_guard.check_permission", lambda *a: None)
    r = client.post(f"/v1beta/models/{path}", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["status"] == "INVALID_ARGUMENT"


def test_models_embedding_methods_limits_and_paging(client, monkeypatch):
    async def list_models(request):
        return {
            "data": [
                {
                    "id": "chat-1",
                    "context_length": 4096,
                    "max_tokens": 1024,
                    "default_parameters": {"temperature": 0.7, "top_p": 0.9},
                },
                {"id": "emb-1", "yunshu": {"kind": "embedding"}, "context_length": 512},
                {"id": "chat-2"},
            ]
        }

    monkeypatch.setattr("yunshu_gateway.routers.models.list_models", list_models)
    first = client.get("/v1beta/models?pageSize=2").json()
    assert first["nextPageToken"] == "2"
    chat, emb = first["models"]
    assert chat["outputTokenLimit"] == 1024 and chat["temperature"] == 0.7
    assert chat["topP"] == 0.9
    assert emb["supportedGenerationMethods"] == ["embedContent", "batchEmbedContents"]
    rest = client.get("/v1beta/models?pageSize=2&pageToken=2").json()
    assert [m["name"] for m in rest["models"]] == ["models/chat-2"]
    assert "nextPageToken" not in rest
    assert client.get("/v1beta/models?pageSize=x").status_code == 400


@pytest.mark.parametrize("declared", [{"description": "no name"}, {"name": 3}, "a"])
def test_a_function_without_a_name_is_a_client_error(declared):
    with pytest.raises(GeminiRequestError, match="needs a name"):
        to_chat_body(
            _body(tools=[{"functionDeclarations": [declared]}]), "m", stream=False
        )
