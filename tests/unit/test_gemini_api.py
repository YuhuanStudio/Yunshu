"""Gemini API (/v1beta): request mapping, byte goldens of every stream scenario, the non-stream
fold, errors and model listing.

The chat route is replaced by the recorded chat SSE (fixtures/stream_golden.json, chat/*), so the
goldens pin what a Gemini client sees for every chat scenario. Regenerate only on an intended wire
change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.stream_scenarios import scripted_chat_round
from yunshu_gateway.routers import gemini
from yunshu_gateway.wire.parsers.gemini import GeminiRequestError, to_chat_body

FIX = Path(__file__).parent.parent / "fixtures"
GOLDEN = FIX / "stream_golden_gemini.json"
CHAT = json.loads((FIX / "stream_golden.json").read_text())
_NAMES = {k.split("/", 1)[1] for k in CHAT if k.startswith("chat/")}


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    from yunshu_gateway.routers import chat

    monkeypatch.setattr(chat, "_record_metrics", lambda *a, **k: None)


SCENARIOS = sorted(k.split("/", 1)[1] for k in CHAT if k.startswith("chat/"))
_ID = re.compile(r'"responseId": ?"[0-9a-f]{22}"')
_CALL = re.compile(r'"id": ?"call_[0-9a-f]{20}([0-9a-f]+)"')

BODY = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


@pytest.fixture(name="client")
def _client(monkeypatch):
    seen: list = []

    def pick(req):
        seen.append(req)
        return req.model if req.model in _NAMES else "text"

    monkeypatch.setattr(gemini, "chat_round", scripted_chat_round(pick))
    app = FastAPI()
    app.include_router(gemini.router)
    c = TestClient(app)
    c.seen = seen  # type: ignore[attr-defined]
    return c


def _sse(text: str) -> list[dict]:
    return [
        json.loads(block[5:])
        for block in text.split("\r\n\r\n")
        if block.startswith("data:")
    ]


def test_request_mapping_sampling_tools_and_media():
    body = {
        "systemInstruction": {"parts": [{"text": "be brief"}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "what is this?"},
                    {"inlineData": {"mimeType": "image/png", "data": "QUJD"}},
                ],
            },
            {
                "role": "model",
                "parts": [{"functionCall": {"name": "look", "args": {"a": 1}}}],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "look", "response": {"ok": True}}}
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "look",
                        "description": "d",
                        "parameters": {"type": "object"},
                    }
                ]
            }
        ],
        "toolConfig": {
            "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["look"]}
        },
        "generationConfig": {
            "temperature": 0.2,
            "topP": 0.9,
            "topK": 5,
            "maxOutputTokens": 33,
            "stopSequences": ["x"],
            "seed": 4,
            "responseMimeType": "application/json",
            "responseSchema": {"type": "object"},
            "thinkingConfig": {"includeThoughts": True, "thinkingBudget": 0},
        },
    }
    out, opts = to_chat_body(body, "m", stream=True)
    assert out["messages"][0] == {"role": "system", "content": "be brief"}
    img = out["messages"][1]["content"][1]
    assert img["image_url"]["url"] == "data:image/png;base64,QUJD"
    call = out["messages"][2]["tool_calls"][0]
    assert call["function"]["name"] == "look" and json.loads(
        call["function"]["arguments"]
    ) == {"a": 1}
    tool = out["messages"][3]
    assert tool["role"] == "tool" and tool["tool_call_id"] == call["id"]
    assert out["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert out["tool_choice"] == {"type": "function", "function": {"name": "look"}}
    assert (out["temperature"], out["top_p"], out["top_k"]) == (0.2, 0.9, 5)
    assert out["max_tokens"] == 33 and out["stop"] == ["x"] and out["seed"] == 4
    assert out["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert out["enable_thinking"] is False and opts.include_thoughts is True
    assert out["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"contents": []},
        {"contents": [{"role": "user"}]},
        {"contents": [{"role": "user", "parts": [{"nope": 1}]}]},
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "application/zip", "data": "x"}}
                    ],
                }
            ]
        },
    ],
)
def test_bad_requests_are_rejected(bad):
    with pytest.raises(GeminiRequestError):
        to_chat_body(bad, "m", stream=False)


def _golden() -> dict:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_gemini_sse_equals_golden(client, scenario):
    r = client.post(
        f"/v1beta/models/{scenario}:streamGenerateContent?alt=sse", json=BODY
    )
    assert r.status_code == 200
    got = _CALL.sub(r'"id": "call_\1"', _ID.sub('"responseId": "ID"', r.text))
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        g = _golden()
        g[scenario] = got
        GOLDEN.write_text(
            json.dumps(g, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        )
    assert got == _golden()[scenario]


def test_stream_scenarios_are_well_formed(client):
    r = client.post("/v1beta/models/text:streamGenerateContent?alt=sse", json=BODY)
    chunks = _sse(r.text)
    assert r.headers["content-type"].startswith("text/event-stream")
    last = chunks[-1]["candidates"][0]
    assert last["finishReason"] == "STOP" and "usageMetadata" in chunks[-1]
    assert all("finishReason" not in c["candidates"][0] for c in chunks[:-1])


def test_non_stream_is_the_fold_of_the_stream(client):
    for scenario in ("text", "reasoning_text", "tool_call", "text_length"):
        s = _sse(
            client.post(
                f"/v1beta/models/{scenario}:streamGenerateContent?alt=sse",
                json={
                    **BODY,
                    "generationConfig": {"thinkingConfig": {"includeThoughts": True}},
                },
            ).text
        )
        n = client.post(
            f"/v1beta/models/{scenario}:generateContent",
            json={
                **BODY,
                "generationConfig": {"thinkingConfig": {"includeThoughts": True}},
            },
        ).json()
        text = "".join(
            p["text"]
            for c in s
            for p in c["candidates"][0]["content"]["parts"]
            if "text" in p and not p.get("thought")
        )
        body_text = "".join(
            p["text"]
            for p in n["candidates"][0]["content"]["parts"]
            if "text" in p and not p.get("thought")
        )
        assert body_text == text, scenario
        calls = [
            p
            for c in s
            for p in c["candidates"][0]["content"]["parts"]
            if "functionCall" in p
        ]

        # ids are minted per request
        def _no_id(parts):
            return [
                {
                    "functionCall": {
                        k: v for k, v in p["functionCall"].items() if k != "id"
                    }
                }
                for p in parts
            ]

        assert _no_id(
            [p for p in n["candidates"][0]["content"]["parts"] if "functionCall" in p]
        ) == _no_id(calls)
        assert (
            n["candidates"][0]["finishReason"] == s[-1]["candidates"][0]["finishReason"]
        )
        assert n["usageMetadata"] == s[-1]["usageMetadata"]


def test_json_array_framing_without_alt_sse(client):
    r = client.post("/v1beta/models/text:streamGenerateContent", json=BODY)
    arr = json.loads(r.text)
    assert isinstance(arr, list) and arr[-1]["candidates"][0]["finishReason"] == "STOP"


def test_thoughts_only_when_asked(client):
    plain = client.post(
        "/v1beta/models/reasoning_text:generateContent", json=BODY
    ).json()
    assert not any(p.get("thought") for p in plain["candidates"][0]["content"]["parts"])
    cfg = {"generationConfig": {"thinkingConfig": {"includeThoughts": True}}}
    asked = client.post(
        "/v1beta/models/reasoning_text:generateContent", json={**BODY, **cfg}
    ).json()
    assert any(p.get("thought") for p in asked["candidates"][0]["content"]["parts"])
    assert asked["usageMetadata"].get("thoughtsTokenCount", 0) >= 0


def test_errors_use_google_envelope(client):
    r = client.post("/v1beta/models/m:generateContent", content=b"{")
    assert r.status_code == 400 and r.json()["error"]["status"] == "INVALID_ARGUMENT"
    r = client.post("/v1beta/models/m:generateContent", json={})
    assert r.status_code == 400 and "contents" in r.json()["error"]["message"]
    r = client.post("/v1beta/models/m:explode", json=BODY)
    assert r.status_code == 404 and r.json()["error"]["status"] == "NOT_FOUND"
    r = client.post(
        "/v1beta/models/m:generateContent",
        json={**BODY, "generationConfig": {"candidateCount": 2}},
    )
    assert r.status_code == 400


def test_engine_error_mid_stream_is_an_error_object(client):
    r = client.post(
        "/v1beta/models/engine_error:streamGenerateContent?alt=sse", json=BODY
    )
    assert r.status_code == 200
    last = _sse(r.text)[-1]
    assert last["error"]["code"] == 500 and last["error"]["status"] == "INTERNAL"
    r = client.post("/v1beta/models/engine_error:generateContent", json=BODY)
    assert r.status_code == 500 and r.json()["error"]["status"] == "INTERNAL"


def test_refusal_from_the_chat_round_is_mapped(client, monkeypatch):
    from fastapi import HTTPException

    async def refuse(req, request):
        raise HTTPException(429, "slow down")

    monkeypatch.setattr(gemini, "chat_round", refuse)
    r = client.post("/v1beta/models/m:generateContent", json=BODY)
    assert r.status_code == 429 and r.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    assert r.headers["retry-after"] == "1"


def test_models_list_get_and_count_tokens(client, monkeypatch):
    async def list_models(request):
        return {"data": [{"id": "demo-4bit", "context_length": 4096}]}

    monkeypatch.setattr("yunshu_gateway.routers.models.list_models", list_models)
    listed = client.get("/v1beta/models").json()["models"]
    assert (
        listed[0]["name"] == "models/demo-4bit" and listed[0]["inputTokenLimit"] == 4096
    )
    assert "generateContent" in listed[0]["supportedGenerationMethods"]
    assert (
        client.get("/v1beta/models/models/demo-4bit").json()["baseModelId"]
        == "demo-4bit"
    )
    assert client.get("/v1beta/models/nope").status_code == 404

    async def tokenize(req, request):
        assert req.messages[0]["content"] == "hi"
        return {"count": 7}

    monkeypatch.setattr("yunshu_gateway.routers.tokenize.tokenize", tokenize)
    r = client.post("/v1beta/models/demo-4bit:countTokens", json=BODY)
    assert r.json() == {
        "totalTokens": 7,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 7}],
    }


def test_gemini_schema_becomes_json_schema():
    """The SDKs send Gemini's OpenAPI-style Schema (upper-case types, nullable, string bounds)."""
    from yunshu_gateway.wire.parsers.gemini import json_schema

    got = json_schema(
        {
            "type": "OBJECT",
            "propertyOrdering": ["a", "b"],
            "properties": {
                "a": {"type": "STRING", "nullable": True},
                "b": {"type": "ARRAY", "items": {"type": "INTEGER"}, "minItems": "1"},
                "type": {"type": "STRING"},
            },
            "required": ["a"],
        }
    )
    assert got == {
        "type": "object",
        "properties": {
            "a": {"type": ["string", "null"]},
            "b": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            "type": {"type": "string"},
        },
        "required": ["a"],
    }
    plain = {"type": "object", "properties": {"x": {"type": ["string", "null"]}}}
    assert json_schema(plain) == plain
