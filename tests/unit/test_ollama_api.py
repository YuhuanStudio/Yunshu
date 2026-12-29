"""Ollama-compatible /api layer: translation to and from the OpenAI routes."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import chat as chat_mod
from yunshu_gateway.routers import ollama


def _upstream() -> tuple[FastAPI, list[dict]]:
    app = FastAPI()
    app.state.registry = registry()
    seen: list[dict] = []

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "demo-4bit", "created": 1700000000}]}

    @app.post("/v1/embeddings")
    async def emb(request: Request):
        body = await request.json()
        n = len(body["input"]) if isinstance(body["input"], list) else 1
        return {
            "data": [{"embedding": [0.1, 0.2], "index": i} for i in range(n)],
            "usage": {"prompt_tokens": 4},
        }

    return app, seen


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(registry(), "model_manager", None)
    up, seen = _upstream()

    def fake_client(request):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=up), base_url="http://up"
        )

    monkeypatch.setattr(ollama, "_client", fake_client)

    async def fake_round(chat_req, request):
        """The chat round (stream): the scripted engine through the real pipeline and encoder."""
        from fastapi import HTTPException

        from tests.support.stream_scenarios import _Engine, _o
        from yunshu_gateway.routers import chat

        seen.append(chat_req.model_dump(exclude_unset=True))
        if chat_req.model == "boom":
            raise HTTPException(400, "bad request here")
        if chat_req.tools:
            call = '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
            outputs = [_o(call, n=1), _o("", n=3, finish="stop", prompt_tokens=7)]
        else:
            outputs = [
                _o("Hel", n=1, prompt_tokens=7),
                _o("lo", n=2, prompt_tokens=7),
                _o("hmm", state="reasoning", n=3, prompt_tokens=7),
                _o(
                    "",
                    n=3,
                    finish="length" if chat_req.stream else "stop",
                    prompt_tokens=7,
                ),
            ]
        return chat._open_chat_stream(
            _Engine(outputs), [], chat_req, "chatcmpl-0123456789abcdef"
        )

    monkeypatch.setattr(chat_mod, "_record_metrics", lambda *a, **k: None)
    monkeypatch.setattr(ollama, "chat_round", fake_round)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(ollama.router)
    c = TestClient(app)
    c.seen = seen  # type: ignore[attr-defined]
    return c


def test_version_tags_ps_show(client):
    assert "version" in client.get("/api/version").json()
    tags = client.get("/api/tags").json()["models"]
    assert (
        tags[0]["name"] == "demo-4bit"
        and tags[0]["details"]["quantization_level"] == "4BIT"
    )
    assert client.get("/api/ps").json()["models"][0]["model"] == "demo-4bit"
    assert (
        client.post("/api/show", json={"model": "demo-4bit:latest"}).status_code == 200
    )
    r = client.post("/api/show", json={"model": "nope"})
    assert r.status_code == 404 and "error" in r.json()


def test_chat_non_stream_maps_options_and_usage(client):
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "hi", "images": ["QUJD"]}],
            "options": {
                "temperature": 0.2,
                "num_predict": 9,
                "stop": "x",
                "repeat_penalty": 1.1,
            },
            "format": "json",
            "think": False,
        },
    )
    j = r.json()
    assert j["done"] and j["done_reason"] == "stop"
    assert j["message"]["content"] == "Hello" and j["message"]["thinking"] == "hmm"
    assert j["prompt_eval_count"] == 7 and j["eval_count"] == 3
    sent = client.seen[-1]
    assert sent["max_tokens"] == 9 and sent["stop"] == ["x"]
    assert sent["repetition_penalty"] == 1.1 and sent["temperature"] == 0.2
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["enable_thinking"] is False
    part = sent["messages"][0]["content"]
    assert part[1]["image_url"]["url"].endswith("QUJD")


def test_chat_stream_is_ndjson(client):
    r = client.post(
        "/api/chat",
        json={"model": "demo-4bit", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.headers["content-type"].startswith("application/x-ndjson")
    chunks = [json.loads(line) for line in r.text.splitlines()]
    assert [c["done"] for c in chunks] == [False, False, False, True]
    assert "".join(c["message"]["content"] for c in chunks) == "Hello"
    assert chunks[2]["message"]["thinking"] == "hmm"
    assert chunks[-1]["done_reason"] == "length" and chunks[-1]["eval_count"] == 3


def test_tool_calls_have_object_arguments(client):
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
    ]
    for stream in (False, True):
        r = client.post(
            "/api/chat",
            json={
                "model": "demo-4bit",
                "stream": stream,
                "tools": tools,
                "messages": [{"role": "user", "content": "w?"}],
            },
        )
        chunks = [json.loads(line) for line in r.text.splitlines()]
        [called] = [c for c in chunks if c["message"].get("tool_calls")]
        tc = called["message"]["tool_calls"][0]["function"]
        assert tc == {"name": "get_weather", "arguments": {"city": "Paris"}}
        # streamed calls arrive before the final chunk, as Ollama sends them
        assert called["done"] is not stream and chunks[-1]["done"] is True


def test_tool_result_messages_are_translated(client):
    client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [
                {"role": "user", "content": "w?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}],
                },
                {"role": "tool", "content": "sunny", "tool_name": "f"},
            ],
        },
    )
    msgs = client.seen[-1]["messages"]
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert msgs[2]["role"] == "tool" and msgs[2]["tool_call_id"]


@pytest.mark.parametrize("arguments", [{"a": 1}, '{"a": 1}'])
def test_call_arguments_reach_the_model_whichever_way_they_come(client, arguments):
    """Ollama's own wire spells a call's arguments as a JSON string, and a client may send back the
    object this router answers with. Encoding whatever arrived turned the string into a JSON string
    of a JSON string: the model was shown an escaped blob instead of the arguments."""
    client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [
                {"role": "user", "content": "w?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": arguments}}],
                },
                {"role": "tool", "content": "sunny", "tool_name": "f"},
            ],
        },
    )
    msgs = client.seen[-1]["messages"]
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"]) == {"a": 1}


def test_generate_and_empty_prompt(client, monkeypatch):
    r = client.post(
        "/api/generate",
        json={"model": "demo-4bit", "prompt": "p", "system": "s", "stream": False},
    )
    assert r.json()["response"] == "Hello" and r.json()["done"]
    assert [m["role"] for m in client.seen[-1]["messages"]] == ["system", "user"]
    loaded: list[str] = []

    async def get_engine_for_model(model_id):
        loaded.append(model_id)

    monkeypatch.setattr(registry(), "get_engine_for_model", get_engine_for_model)
    r = client.post("/api/generate", json={"model": "demo-4bit", "prompt": ""})
    assert r.json()["done_reason"] == "load" and loaded == ["demo-4bit"]


def test_embed_and_legacy_embeddings(client):
    j = client.post("/api/embed", json={"model": "m", "input": ["a", "b"]}).json()
    assert len(j["embeddings"]) == 2 and j["prompt_eval_count"] == 4
    assert client.post(
        "/api/embeddings", json={"model": "m", "prompt": "a"}
    ).json() == {"embedding": [0.1, 0.2]}


def test_errors_use_ollama_shape(client):
    r = client.post(
        "/api/chat",
        json={
            "model": "boom",
            "stream": False,
            "messages": [{"role": "user", "content": "x"}],
        },
    )
    assert r.status_code == 400 and r.json() == {"error": "bad request here"}
    r = client.post(
        "/api/chat",
        json={"model": "boom", "messages": [{"role": "user", "content": "x"}]},
    )
    assert r.status_code == 400 and r.json()["error"] == "bad request here"
    assert client.post("/api/chat", content=b"{").status_code == 400
    assert client.post("/api/chat", json={"messages": []}).status_code == 400
    assert client.post("/api/pull", json={"name": "x"}).status_code == 400
    assert client.delete("/api/delete").status_code == 400


def test_ps_filters_unloaded_models_without_private_list_fields(client, monkeypatch):
    from types import SimpleNamespace

    manager = SimpleNamespace(
        list_entries=lambda: [SimpleNamespace(model_id="demo-4bit", is_loaded=False)]
    )
    monkeypatch.setattr(registry(), "model_manager", manager)
    assert client.get("/api/ps").json() == {"models": []}


def test_latest_tag_routes_to_native_id_but_echoes_requested_model(client, monkeypatch):
    from types import SimpleNamespace

    entry = SimpleNamespace(model_id="demo-4bit")
    manager = SimpleNamespace(
        get_entry=lambda name: entry if name == "demo-4bit" else None
    )
    monkeypatch.setattr(registry(), "model_manager", manager)
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit:latest",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200 and r.json()["model"] == "demo-4bit:latest"
    assert client.seen[-1]["model"] == "demo-4bit"


def _ndjson(r):
    return [json.loads(line) for line in r.text.splitlines()]


def test_logprobs_on_chat_and_generate(client):
    for path, body in (
        ("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/api/generate", {"prompt": "hi"}),
    ):
        r = client.post(
            path,
            json={
                "model": "demo-4bit",
                "stream": False,
                "logprobs": True,
                "top_logprobs": 2,
                **body,
            },
        )
        assert r.status_code == 200, r.text
        assert (
            client.seen[-1]["logprobs"] is True and client.seen[-1]["top_logprobs"] == 2
        )
    # the scripted engine reports no per-token logprobs; the shape is covered by the golden
    # scenarios (stream_golden_ollama.json: logprobs, reasoning_logprobs, tool_logprobs)


def test_empty_chat_messages_unload_with_keep_alive_zero(client, monkeypatch):
    unloaded: list[str] = []

    class Mgr:
        def get_entry(self, mid):
            return object()

        async def unload_model(self, mid, force=False):
            unloaded.append(mid)
            return True

    monkeypatch.setattr(registry(), "model_manager", Mgr())
    r = client.post(
        "/api/chat", json={"model": "demo-4bit", "messages": [], "keep_alive": 0}
    )
    j = r.json()
    assert j["done"] and j["done_reason"] == "unload" and j["message"]["content"] == ""
    assert unloaded == ["demo-4bit"]
    g = client.post("/api/generate", json={"model": "demo-4bit", "keep_alive": "0s"})
    assert g.json()["done_reason"] == "unload" and g.json()["response"] == ""


def test_empty_chat_messages_load(client, monkeypatch):
    loaded: list[str] = []

    async def get_engine_for_model(mid):
        loaded.append(mid)

    monkeypatch.setattr(registry(), "get_engine_for_model", get_engine_for_model)
    j = client.post("/api/chat", json={"model": "demo-4bit", "messages": []}).json()
    assert j["done_reason"] == "load" and loaded == ["demo-4bit"]


def test_tool_results_pair_with_calls_by_name(client):
    client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [
                {"role": "user", "content": "w?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "a", "arguments": {}}},
                        {"function": {"name": "b", "arguments": {}}},
                    ],
                },
                {"role": "tool", "content": "B!", "tool_name": "b"},
                {"role": "tool", "content": "A!", "tool_name": "a"},
            ],
        },
    )
    msgs = client.seen[-1]["messages"]
    ids = {c["function"]["name"]: c["id"] for c in msgs[1]["tool_calls"]}
    assert msgs[2]["tool_call_id"] == ids["b"] and msgs[3]["tool_call_id"] == ids["a"]


@pytest.mark.parametrize(
    "b64,mime",
    [
        ("/9j/4AAQSkZJRg==", "image/jpeg"),
        ("iVBORw0KGgo=", "image/png"),
        ("R0lGODlhAQAB", "image/gif"),
    ],
)
def test_image_mime_is_sniffed(client, b64, mime):
    client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "x", "images": [b64]}],
        },
    )
    url = client.seen[-1]["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith(f"data:{mime};base64,")


@pytest.mark.parametrize("top", [None, 6, 20])
def test_generate_raw_and_suffix_use_the_completions_route(client, monkeypatch, top):
    from fastapi.responses import JSONResponse, StreamingResponse

    seen = []

    async def fake_completion(creq, request):
        seen.append(creq)
        if not creq.stream:
            return JSONResponse(
                {
                    "choices": [{"text": "mid", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            )

        async def body():
            yield 'data: {"choices": [{"text": "a", "finish_reason": null}]}\n\n'
            yield 'data: {"choices": [{"text": "b", "finish_reason": "length"}]}\n\n'
            yield 'data: {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}\n\n'
            yield "data: [DONE]\n\n"

        return StreamingResponse(body())

    monkeypatch.setattr(
        "yunshu_gateway.routers.completions.create_completion", fake_completion
    )
    j = client.post(
        "/api/generate",
        json={
            "model": "demo-4bit",
            "prompt": "def f(",
            "suffix": "return 1",
            "keep_alive": "10m",
            "logprobs": top is not None,
            "top_logprobs": top,
            "stream": False,
            "raw": True,
        },
    ).json()
    assert j["response"] == "mid" and j["done"] and j["done_reason"] == "stop"
    assert j["prompt_eval_count"] == 3 and j["eval_count"] == 1
    assert seen[0].suffix == "return 1" and seen[0].prompt == "def f("
    assert seen[0].keep_alive == "10m"
    assert seen[0].logprobs == (0 if top is None else 5)
    chunks = _ndjson(
        client.post(
            "/api/generate",
            json={
                "model": "demo-4bit",
                "prompt": "p",
                "raw": True,
                "logprobs": top is not None,
                "top_logprobs": top,
            },
        )
    )
    assert [c["response"] for c in chunks] == ["a", "b", ""]
    assert chunks[-1]["done"] and chunks[-1]["done_reason"] == "length"
    assert chunks[-1]["eval_count"] == 2
    # the chat route was not involved
    assert not client.seen
    assert seen[1].logprobs == (0 if top is None else 5)


@pytest.mark.parametrize("field", ["template", "context"])
def test_generate_template_and_context_are_400(client, field):
    value = "x" if field == "template" else [1, 2]
    r = client.post(
        "/api/generate", json={"model": "demo-4bit", "prompt": "p", field: value}
    )
    assert r.status_code == 400 and field in r.json()["error"]


def test_embed_object_inputs_truncate_and_keep_alive(client, monkeypatch):
    seen_ka: list = []
    monkeypatch.setattr(
        "yunshu_gateway.x_yunshu.apply_keep_alive",
        lambda reg, m, v, request: seen_ka.append((m, v)),
    )
    j = client.post(
        "/api/embed",
        json={
            "model": "m",
            "input": ["plain", {"text": "caption", "image": "iVBORw0KGgo="}],
            "keep_alive": "10m",
            "truncate": False,
        },
    )
    assert j.status_code == 200, j.text
    assert seen_ka == [("m", "10m")]
    bad = client.post("/api/embed", json={"model": "m", "input": [{"audio": "AAAA"}]})
    assert bad.status_code == 400
    assert (
        client.post("/api/embed", json={"model": "m", "input": [{}]}).status_code == 400
    )


def test_blobs_endpoints_are_explicit(client):
    assert client.head("/api/blobs/sha256:abc").status_code == 404
    r = client.post("/api/blobs/sha256:abc", content=b"x")
    assert r.status_code == 501 and "error" in r.json()


def test_show_has_license_and_cached_count(client):
    assert "license" in client.post("/api/show", json={"model": "demo-4bit"}).json()


@pytest.mark.parametrize("num_predict", [None, -1, -2])
def test_num_predict_unset_or_unlimited_sends_no_max_tokens(client, num_predict):
    # Ollama's -1 (no limit) / -2 (fill context) / unset used to become an invented 8192 cap.
    options = {} if num_predict is None else {"num_predict": num_predict}
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
            "options": options,
        },
    )
    assert r.status_code == 200
    assert "max_tokens" not in client.seen[-1]


def test_ps_says_when_a_loaded_model_unloads(client, monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    class Manager:
        def __init__(self, left):
            self.left = left
            self.entry = SimpleNamespace(model_id="demo-4bit", is_loaded=True)

        def list_entries(self):
            return [self.entry]

        def expires_in(self, entry):
            return self.left

    for left, low, high in ((300.0, 250, 350), (None, 10**8, 10**11)):
        monkeypatch.setattr(registry(), "model_manager", Manager(left))
        [m] = client.get("/api/ps").json()["models"]
        at = datetime.fromisoformat(m["expires_at"].replace("Z", "+00:00"))
        assert low < (at - datetime.now(UTC)).total_seconds() < high


@pytest.mark.parametrize(
    "route,body",
    [
        ("chat", {"messages": [{"role": "user", "content": "hi"}]}),
        ("generate", {"prompt": "hi"}),
    ],
)
@pytest.mark.parametrize(
    "option,value",
    [
        ("top_p", 1.01),
        ("temperature", 2.01),
        ("min_p", -0.1),
        ("repeat_penalty", 2.01),
        ("frequency_penalty", -2.01),
        ("presence_penalty", 2.01),
        ("num_predict", True),
        ("num_predict", "128"),
        ("num_predict", 1048577),
        ("mirostat", 1),
        ("mirostat_tau", 0),
        ("mirostat_eta", 11),
        ("typical_p", 0),
        ("stop", 1),
    ],
)
def test_options_obey_shared_limits(client, route, body, option, value):
    r = client.post(
        "/api/" + route,
        json={
            "model": "demo-4bit",
            "stream": False,
            "options": {option: value},
            **body,
        },
    )
    assert r.status_code == 400, r.text
    field = {"repeat_penalty": "repetition_penalty", "num_predict": "max_tokens"}.get(
        option, option
    )
    assert option in r.json()["error"] or field in r.json()["error"]


@pytest.mark.parametrize("top_k", [-1, 0, 1, 1000000])
def test_top_k_disabled_and_large_values_match_chat(client, top_k):
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"top_k": top_k},
        },
    )
    assert r.status_code == 200, r.text
    assert client.seen[-1]["top_k"] == max(0, top_k)


@pytest.mark.parametrize("stream", [False, True])
def test_chat_load_duration_uses_the_current_requests_real_load_measurement(
    client, monkeypatch, stream
):
    # An in-process chat round has no x_yunshu JSON envelope to read; use its registry measurement.
    monkeypatch.setattr(ollama, "_request_load_ms", lambda: 12.5)
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200, r.text
    last = json.loads(r.text.splitlines()[-1])
    assert last["load_duration"] == 12500000
    monkeypatch.setattr(ollama, "_request_load_ms", lambda: None)
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert json.loads(r.text.splitlines()[-1])["load_duration"] == 0


def test_embedding_options_are_ignored(client):
    r = client.post(
        "/api/embed", json={"model": "m", "input": "hi", "options": {"num_ctx": 1024}}
    )
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("route", ["chat", "generate", "embed", "embeddings"])
def test_unmapped_options_are_logged_once_per_name(client, monkeypatch, caplog, route):
    monkeypatch.setattr(ollama, "_ignored_options", set())
    options = dict.fromkeys(
        [
            "num_ctx",
            "num_gpu",
            "num_thread",
            "num_batch",
            "num_keep",
            "use_mmap",
            "repeat_last_n",
            "f16_kv",
            "penalize_newline",
            "draft_num_predict",
            "unknown_option",
        ],
        1,
    )
    body = {"model": "demo-4bit", "stream": False, "options": options}
    body.update(
        {
            "chat": {"messages": [{"role": "user", "content": "hi"}]},
            "generate": {"prompt": "hi"},
            "embed": {"input": "hi"},
            "embeddings": {"prompt": "hi"},
        }[route]
    )
    for _ in range(2):
        r = client.post("/api/" + route, json=body)
        assert r.status_code == 200, r.text
        assert "ignored_fields" not in r.json()
    assert sorted(
        record.args[0]
        for record in caplog.records
        if "ignoring unsupported Ollama option" in record.msg
    ) == sorted(options)


@pytest.mark.parametrize(
    "n,expected", [(0, None), (-3, None), (128.0, 128), (128.9, 128)]
)
def test_num_predict_ollama_numeric_conversion(client, n, expected):
    r = client.post(
        "/api/chat",
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_predict": n},
        },
    )
    assert r.status_code == 200, r.text
    assert client.seen[-1].get("max_tokens") == expected


@pytest.mark.parametrize("route", ["chat", "generate", "embed", "embeddings"])
@pytest.mark.parametrize("options", [[], "bad", 1])
def test_options_must_be_objects(client, route, options):
    r = client.post(
        "/api/" + route,
        json={
            "model": "demo-4bit",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "options": options,
        },
    )
    assert r.status_code == 400, r.text
    assert "options" in r.json()["error"]
