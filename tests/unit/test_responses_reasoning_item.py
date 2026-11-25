"""Responses reasoning is now a SEPARATE output item (OpenAI spec: type=
reasoning, rs_ id, output_index 0) PRECEDING the message (output_index 1 when reasoning
present) — across non-stream, the VLM path, AND the main streaming path — instead of a
reasoning content part nested in the message. Stream and non-stream stay consistent
(the invariant): the message's output_item.added is emitted lazily so a leading
reasoning item can take output_index 0."""

from __future__ import annotations

import asyncio
import contextlib
import json
import types

import pytest

from yunshu_gateway.routers.responses import _vlm_to_responses
from yunshu_gateway.wire.parsers.responses import ResponsesRequest


def _fake_request():
    st = types.SimpleNamespace(role="", rbac_key=None, _forced_response_id=None)
    return types.SimpleNamespace(state=st)


def _patch_vlm(monkeypatch, content, reasoning):
    from fastapi.responses import JSONResponse

    async def _fake(chat_req, messages, request, json_schema=None):
        return JSONResponse(
            {
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            }
        )

    from yunshu_gateway.routers import chat as chat_mod

    monkeypatch.setattr(chat_mod, "_handle_vlm_chat", _fake)


def _collect_sse(monkeypatch, content="the answer", reasoning="thinking..."):
    _patch_vlm(monkeypatch, content, reasoning)
    req = ResponsesRequest(model="vlm", input="x", store=False, stream=True)
    msgs = [{"role": "user", "content": "x"}]

    async def _run():
        resp = await _vlm_to_responses(req, msgs, _fake_request(), None, msgs)
        out = []
        async for c in resp.body_iterator:
            out.append(c if isinstance(c, str) else c.decode())
        return "".join(out)

    return asyncio.run(_run())


def _events(sse):
    evs = []
    for line in sse.splitlines():
        if line.startswith("data: ") and line[6:].strip() not in ("[DONE]", ""):
            with contextlib.suppress(Exception):
                evs.append(json.loads(line[6:]))
    return evs


def test_streaming_reasoning_item_precedes_message(monkeypatch):
    evs = _events(_collect_sse(monkeypatch))
    added = [e for e in evs if e.get("type") == "response.output_item.added"]
    # first added item is the reasoning item at output_index 0; second is the message at 1
    assert added[0]["item"]["type"] == "reasoning"
    assert added[0]["output_index"] == 0
    assert added[1]["item"]["type"] == "message"
    assert added[1]["output_index"] == 1
    # reasoning summary events carry the rs_ id, not the message id
    rs_id = added[0]["item"]["id"]
    assert rs_id.startswith("rs-")
    summary = [
        e for e in evs if e.get("type", "").startswith("response.reasoning_summary")
    ]
    assert summary and all(e["item_id"] == rs_id for e in summary)


def test_streaming_completed_output_is_reasoning_then_message(monkeypatch):
    evs = _events(_collect_sse(monkeypatch))
    completed = [e for e in evs if e.get("type") == "response.completed"][-1]
    out = completed["response"]["output"]
    assert [o["type"] for o in out] == ["reasoning", "message"]


def test_no_reasoning_message_at_index_0(monkeypatch):
    evs = _events(_collect_sse(monkeypatch, reasoning=None))
    added = [e for e in evs if e.get("type") == "response.output_item.added"]
    assert added[0]["item"]["type"] == "message"
    assert added[0]["output_index"] == 0


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    from yunshu_gateway.routers import responses

    monkeypatch.setattr(
        responses, "_record_metrics", lambda *a, **k: None
    )  # a bare assignment leaked to later tests (11-24 metrics flake)


def _stream_events(outputs, *, tools=False):
    import asyncio
    import json

    from yunshu_engine.request import RequestOutput
    from yunshu_gateway.routers import responses

    class _Engine:
        _tokenizer = None
        tokenizer = None

        async def generate_stream(self, **kwargs):
            for kw in outputs:
                yield RequestOutput(request_id="t", prompt_tokens=3, **kw)

    req = ResponsesRequest(
        model="m",
        input="q",
        stream=True,
        tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}]
        if tools
        else None,
    )

    async def collect():
        return [
            c.decode() if isinstance(c, bytes) else c
            async for c in responses._stream_response(
                _Engine(), req, [], "resp-x", None
            )
        ]

    events = []
    for chunk in asyncio.run(collect()):
        for block in chunk.split("\n\n"):
            if block.startswith("event: "):
                head, data = block.split("\ndata: ", 1)
                events.append((head[7:], json.loads(data)))
    return events


def test_main_streaming_path_uses_lazy_reasoning_item():
    """Reasoning is its own output item at index 0; the message opens lazily at index 1."""
    events = _stream_events(
        [
            dict(new_text="hm", current_state="reasoning", completion_tokens=1),
            dict(new_text="ok", completion_tokens=2),
            dict(finish_reason="stop", finished=True, completion_tokens=2),
        ]
    )
    added = [
        (e["output_index"], e["item"]["type"])
        for k, e in events
        if k == "response.output_item.added"
    ]
    assert added == [(0, "reasoning"), (1, "message")]
