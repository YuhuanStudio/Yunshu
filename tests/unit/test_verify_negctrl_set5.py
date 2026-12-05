"""Negative controls for four executor kinds (settings_contract, speed, tool_parse, ws_case): each cell carries a known-bad
input through the real executor (runner.run_cell), with fakes only (an httpx mock transport, no server, no GPU), and the
verdict must be FAIL with a reason that names the bad input."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_engine import settings  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.items import Item  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


def _cell(kind: str, **params):
    return parse_cell(
        "neg",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": kind,
            "target": ["server"],
            "est_s": 5,
            **params,
        },
        "neg.toml",
    )


def _sse(events: list[dict]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def test_settings_contract_fails_a_bool_parser_that_accepts_anything(monkeypatch):
    # known-bad input: the parser maps "true" to the text "true", not to True
    monkeypatch.setattr(settings, "_parse", lambda s, text: text)
    cell = _cell(kind="settings_contract")
    ctx = Ctx(
        items=lambda c: [Item("setting:YUNSHU_HF_CACHE_MODELS=true", "setting", "s")]
    )
    out, _ = runner.run_cell(cell, ctx)
    assert out.status == "FAIL" and "'true' does not parse to True" in " ".join(
        out.reasons
    ), out.reasons


def test_speed_fails_a_decode_that_stops_before_the_floor():
    # known-bad input: the stand-in model stops after 3 tokens, below the 120-token floor
    def handle(req: httpx.Request) -> httpx.Response:
        events = [
            {
                "choices": [
                    {
                        "delta": {"content": "a"},
                        "logprobs": {"content": [{"token": "a"}]},
                    }
                ]
            }
        ] * 3
        return httpx.Response(
            200, content=_sse(events), headers={"content-type": "text/event-stream"}
        )

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://mock")
    cell = _cell(kind="speed", mode="decode", timing=True)
    out, _ = runner.run_cell(cell, Ctx(client=client, vars={"model": "mock"}))
    assert (
        out.status == "INFRA"
        and "too few tokens" in " ".join(out.reasons)
        and "stopped after 3 tokens" in " ".join(out.reasons)
    ), out.reasons


def test_speed_fails_a_token_count_endpoint_that_errors():
    # known-bad input: the server answers the sizing request (count_tokens) with a 500: a FAIL of the server under test (a model that stops early is INFRA instead)
    def handle(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://mock")
    cell = _cell(kind="speed", mode="ttft", timing=True, tokens=[256])
    out, _ = runner.run_cell(cell, Ctx(client=client, vars={"model": "mock"}))
    assert out.status == "FAIL" and "-> 500" in " ".join(out.reasons), out.reasons


def test_tool_parse_fails_a_call_missing_a_required_argument():
    # known-bad input: the call is a declared tool but its arguments omit the required "city"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    card = {"id": "mock", "yunshu": {"tools": {"supported": True}}}
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
    }

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=card)
        body = json.loads(req.content) if req.content else {}
        if body.get("stream"):
            events = [
                {"choices": [{"delta": {"tool_calls": [call]}}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
            return httpx.Response(
                200, content=_sse(events), headers={"content-type": "text/event-stream"}
            )
        msg = {"role": "assistant", "content": "", "tool_calls": [call]}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                "usage": {},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://mock")
    cell = _cell(
        kind="tool_parse",
        tools=tools,
        case=[
            {
                "name": "one",
                "prompt": "What is the weather in Paris?",
                "expect_calls": 1,
            }
        ],
    )
    out, _ = runner.run_cell(cell, Ctx(client=client, vars={"model": "mock"}))
    assert out.status == "FAIL" and "lacks required argument 'city'" in " ".join(
        out.reasons
    ), out.reasons


def test_ws_case_fails_a_step_whose_http_status_is_not_expected():
    # known-bad input: the route answers 404 where the step expects 200
    def handle(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "not found"}})

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://mock")
    cell = _cell(
        kind="ws_case",
        step=[
            {
                "http": {"method": "GET", "path": "/v1/missing"},
                "expect": [{"status": 200}],
            }
        ],
    )
    out, _ = runner.run_cell(cell, Ctx(client=client, vars={}))
    assert out.status == "FAIL" and "404" in " ".join(out.reasons), out.reasons
