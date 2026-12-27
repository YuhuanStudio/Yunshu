"""Claude Code's tool-calling shapes through the real /v1/messages route (fake engine, official
anthropic SDK): malformed Qwen tool calls become tool_use blocks, no markup leaks, and the
Anthropic-specific shapes Claude Code relies on hold (stop_reason, block ordering, parallel
tool_use, tool_result with is_error / images, cache_control)."""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

anthropic = pytest.importorskip("anthropic")
pytest.importorskip("mlx_vlm")

from tests.support.engine_stub import chunk, loaded_engine, result
from yunshu_engine.tool_format import (  # noqa: E402
    INJECTED_JSON,
    JSON_MESSAGE,
    _upstream,
)

TOOLS = [
    {
        "name": "Read",
        "description": "Read a file",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Bash",
        "description": "Run a command",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]

WELL_FORMED = (
    "<tool_call>\n<function=Read>\n<parameter=file_path>\n/a.py\n</parameter>\n"
    "<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>"
)
NO_FUNCTION_CLOSE = "<tool_call>\n<function=Read>\n<parameter=file_path>\n/b.py\n</parameter>\n</tool_call>"
SLIP = '<tool_call>\n{"function": "Bash": "arguments": {"command": "ls"}}\n</tool_call>'

SHAPES = {
    "well_formed": (WELL_FORMED, [("Read", {"file_path": "/a.py", "limit": 50})]),
    "no_function_close": (NO_FUNCTION_CLOSE, [("Read", {"file_path": "/b.py"})]),
    "key_value_slip": (SLIP, [("Bash", {"command": "ls"})]),
    "parallel": (
        WELL_FORMED + "\n" + NO_FUNCTION_CLOSE + "\n" + SLIP,
        [
            ("Read", {"file_path": "/a.py", "limit": 50}),
            ("Read", {"file_path": "/b.py"}),
            ("Bash", {"command": "ls"}),
        ],
    ),
}


@pytest.fixture
def engine():
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.gateway_registry import set_engine

    eng = loaded_engine("claude-test")
    eng._yunshu_tool_formats = (_upstream("qwen3_coder"), INJECTED_JSON, JSON_MESSAGE)
    set_engine(eng)
    yield eng
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def _sdk() -> anthropic.Anthropic:
    from yunshu_gateway.main import create_app

    http = TestClient(create_app(), raise_server_exceptions=False)
    return anthropic.Anthropic(
        base_url="http://testserver", api_key="k", http_client=http
    )


def _tokens(text: str, n: int):
    """Fixture token stream: ``text`` cut every ``n`` characters (n=1 splits every marker)."""
    pieces = [text[i : i + n] for i in range(0, len(text), n)]

    async def gen(*_a, **_k):
        done = ""
        for i, p in enumerate(pieces):
            done += p
            yield chunk(
                text=done,
                new_text=p,
                prompt_tokens=5,
                completion_tokens=i + 1,
                finished=False,
            )
        yield chunk(
            text=done,
            new_text="",
            prompt_tokens=5,
            completion_tokens=len(pieces),
            finished=True,
            finish_reason="stop",
        )

    return gen


async def _whole(text: str):
    async def fn(*_a, **_k):
        return result(
            text=text,
            new_text=text,
            prompt_tokens=5,
            completion_tokens=9,
            finished=True,
            finish_reason="stop",
        )

    return fn


def _check(message, expected):
    tool_blocks = [b for b in message.content if b.type == "tool_use"]
    assert [(b.name, b.input) for b in tool_blocks] == expected
    assert all(b.id.startswith("toolu_") for b in tool_blocks)
    assert len({b.id for b in tool_blocks}) == len(tool_blocks)
    for b in message.content:
        if b.type == "text":
            assert "tool_call" not in b.text and "<function" not in b.text, b.text
    assert message.stop_reason == "tool_use"


@pytest.mark.parametrize("n", [1, 4, 10_000])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_streaming_shapes_become_tool_use(engine, shape, n):
    text, expected = SHAPES[shape]
    with patch.object(
        engine, "generate_stream", new=_tokens("Let me look.\n" + text, n)
    ):
        with _sdk().messages.stream(
            model="claude-test",
            max_tokens=256,
            tools=TOOLS,
            messages=[{"role": "user", "content": "go"}],
        ) as stream:
            final = stream.get_final_message()
    _check(final, expected)
    assert (
        final.content[0].type == "text"
        and final.content[0].text.strip() == "Let me look."
    )


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_non_streaming_shapes_become_tool_use(engine, shape):
    text, expected = SHAPES[shape]

    async def chat(*_a, **_k):
        return result(
            text="Let me look.\n" + text,
            new_text="Let me look.\n" + text,
            prompt_tokens=5,
            completion_tokens=9,
            finished=True,
            finish_reason="stop",
        )

    with (
        patch.object(engine, "generate", chat),
    ):
        msg = _sdk().messages.create(
            model="claude-test",
            max_tokens=256,
            tools=TOOLS,
            messages=[{"role": "user", "content": "go"}],
        )
    _check(msg, expected)


def test_unreadable_call_is_text_for_the_sdk(engine):
    text = 'Sure.\n<tool_call>\n{"broken": [1,\n</tool_call>\nDone.'
    with patch.object(engine, "generate_stream", new=_tokens(text, 3)):
        with _sdk().messages.stream(
            model="claude-test",
            max_tokens=64,
            tools=TOOLS,
            messages=[{"role": "user", "content": "go"}],
        ) as stream:
            msg = stream.get_final_message()
    assert msg.stop_reason == "end_turn"
    assert "".join(b.text for b in msg.content if b.type == "text") == text
    events = _raw_events(engine, text)
    assert not any(kind == "error" for kind, _ in events)
    assert [
        data["index"] for kind, data in events if kind == "content_block_start"
    ] == [data["index"] for kind, data in events if kind == "content_block_stop"]


def _raw_events(engine, text, n=3, **extra):
    """SSE events as (event name, data) from a raw streaming request."""
    from yunshu_gateway.main import create_app

    client = TestClient(create_app(), raise_server_exceptions=False)
    with patch.object(engine, "generate_stream", new=_tokens(text, n)):
        r = client.post(
            "/v1/messages",
            json={
                "model": "claude-test",
                "max_tokens": 256,
                "stream": True,
                "tools": TOOLS,
                "messages": [{"role": "user", "content": "go"}],
                **extra,
            },
        )
    assert r.status_code == 200, r.text
    events = []
    for block in r.text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if not ln.startswith(":")]
        if len(lines) >= 2 and lines[0].startswith("event: "):
            events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


def test_block_ordering_and_input_json_delta(engine):
    events = _raw_events(engine, "Ok.\n" + WELL_FORMED + "\n" + SLIP)
    names = [e for e, _ in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    assert names[-2] == "message_delta"
    open_blocks: dict[int, str] = {}
    next_index = 0
    tool_json: dict[int, str] = {}
    for name, data in events:
        if name == "content_block_start":
            assert data["index"] == next_index  # dense, in order
            assert not open_blocks  # one block open at a time
            open_blocks[data["index"]] = data["content_block"]["type"]
            if data["content_block"]["type"] == "tool_use":
                assert data["content_block"]["input"] == {}
                tool_json[data["index"]] = ""
        elif name == "content_block_delta":
            kind = open_blocks[data["index"]]
            if kind == "tool_use":
                assert data["delta"]["type"] == "input_json_delta"
                tool_json[data["index"]] += data["delta"]["partial_json"]
            else:
                assert data["delta"]["type"] in ("text_delta", "thinking_delta")
        elif name == "content_block_stop":
            del open_blocks[data["index"]]
            next_index += 1
    assert not open_blocks
    assert [json.loads(v) for v in tool_json.values()] == [
        {"file_path": "/a.py", "limit": 50},
        {"command": "ls"},
    ]
    delta = next(d for n, d in events if n == "message_delta")
    assert delta["delta"]["stop_reason"] == "tool_use"


def test_disable_parallel_tool_use_keeps_one_call(engine):
    events = _raw_events(
        engine,
        WELL_FORMED + "\n" + SLIP,
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
    )
    starts = [d for n, d in events if n == "content_block_start"]
    assert [
        s["content_block"]["name"]
        for s in starts
        if s["content_block"]["type"] == "tool_use"
    ] == ["Read"]
    assert not any(
        "tool_call" in d.get("delta", {}).get("text", "")
        for n, d in events
        if n == "content_block_delta"
    )


def test_tool_result_is_error_and_image_reach_the_model(engine, monkeypatch):
    from yunshu_gateway import model_guards as router

    monkeypatch.setattr(router, "reject_images_for_text_model", lambda *_a, **_k: None)
    seen = {}

    async def chat(*_a, **kwargs):
        seen["messages"] = kwargs.get("messages") or kwargs.get("prompt")
        return result(
            text="ok",
            new_text="ok",
            prompt_tokens=3,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    with (
        patch.object(engine, "generate", chat),
    ):
        _sdk().messages.create(
            model="claude-test",
            max_tokens=32,
            tools=TOOLS,
            messages=[
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Read",
                            "input": {"file_path": "/x"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "Read",
                            "input": {"file_path": "/y"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": True,
                            "content": "ENOENT: no such file",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "content": [
                                {"type": "text", "text": "screenshot"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png,
                                    },
                                },
                            ],
                        },
                    ],
                },
            ],
        )
    blob = json.dumps(seen["messages"], default=str)
    assert "ENOENT: no such file" in blob
    assert "screenshot" in blob
    assert "toolu_1" in blob or "tool_call_id" in blob


def test_cache_control_is_accepted_everywhere_claude_code_sends_it(engine):
    async def chat(*_a, **_k):
        return result(
            text="ok",
            new_text="ok",
            prompt_tokens=3,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    cc = {"type": "ephemeral"}
    tools = [dict(t) for t in TOOLS]
    tools[-1]["cache_control"] = cc
    with (
        patch.object(engine, "generate", chat),
    ):
        msg = _sdk().messages.create(
            model="claude-test",
            max_tokens=32,
            system=[
                {"type": "text", "text": "You are Claude Code.", "cache_control": cc}
            ],
            tools=tools,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hi", "cache_control": cc}],
                }
            ],
        )
    assert msg.content[0].text == "ok"


def test_engine_error_after_stream_start_is_an_error_event_not_an_empty_message(engine):
    """A template / engine failure used to end the stream as a normal empty `end_turn` message."""
    from yunshu_gateway.main import create_app

    async def failing(*_a, **_k):
        yield chunk(
            text="",
            new_text="",
            finished=True,
            finish_reason="error",
            error="System message must be at the beginning.",
        )

    client = TestClient(create_app(), raise_server_exceptions=False)
    with patch.object(engine, "generate_stream", new=failing):
        r = client.post(
            "/v1/messages",
            json={
                "model": "claude-test",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "go"}],
            },
        )
    assert "event: error" in r.text
    assert "System message must be at the beginning" in r.text


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_engine_error_reaches_openai_streams(engine, path):
    from yunshu_gateway.main import create_app

    async def failing(*_a, **_k):
        yield chunk(
            text="",
            new_text="",
            finished=True,
            finish_reason="error",
            error="template exploded",
        )

    body = {"model": "m", "stream": True, "max_tokens": 16}
    body["input" if "responses" in path else "messages"] = (
        "go" if "responses" in path else [{"role": "user", "content": "go"}]
    )
    client = TestClient(create_app(), raise_server_exceptions=False)
    with patch.object(engine, "generate_stream", new=failing):
        r = client.post(path, json=body)
    assert "template exploded" in r.text


def test_large_tool_input_streams_as_it_is_written(engine):
    """A 60 KB Write body goes out in order while it is written, no frame empty."""
    body = "x" * 60_000
    call = (
        "<tool_call>\n<function=Bash>\n<parameter=command>\n"
        + body
        + "\n</parameter>\n</function>\n</tool_call>"
    )
    events = _raw_events(engine, call)
    parts = [
        d["delta"]["partial_json"]
        for n, d in events
        if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
    ]
    assert json.loads("".join(parts)) == {"command": body}
    assert all(parts) and len(parts) > 2  # not held until the end
    names = [n for n, _ in events]
    assert names.index("content_block_start") < names.index("content_block_delta")
    assert names[-3:] == ["content_block_stop", "message_delta", "message_stop"]


def test_sdk_keeps_repeated_parameters_on_the_opened_call(engine):
    bad = WELL_FORMED.replace("/a.py", "private-file-contents-" * 100).replace(
        "</function>", "<parameter=file_path>other</parameter></function>"
    )
    good = '<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>'
    with patch.object(engine, "generate_stream", new=_tokens(bad + good, 7)):
        with _sdk().messages.stream(
            model="claude-test",
            max_tokens=4096,
            tools=TOOLS,
            messages=[{"role": "user", "content": "go"}],
        ) as stream:
            msg = stream.get_final_message()
    assert msg.stop_reason == "tool_use"
    assert bad not in "".join(b.text for b in msg.content if b.type == "text")
    reads = [b for b in msg.content if b.type == "tool_use" and b.name == "Read"]
    assert len(reads) == 1
    assert reads[0].input == {"file_path": "other", "limit": 50}
    assert any(
        b.type == "tool_use" and b.name == "Bash" and b.input == {"command": "ls"}
        for b in msg.content
    )


@pytest.mark.parametrize("step", [1, 7])
def test_sdk_keeps_the_known_header_and_actual_later_parameters(engine, step):
    bad = "<tool_call><function=Read><parameter=file_path>x</parameter><parameter=file_path>y</parameter></function></tool_call>"
    good = '<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>'
    with patch.object(engine, "generate_stream", new=_tokens(bad + good, step)):
        with _sdk().messages.stream(
            model="claude-test",
            max_tokens=4096,
            tools=TOOLS,
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            messages=[{"role": "user", "content": "go"}],
        ) as stream:
            msg = stream.get_final_message()
    assert msg.stop_reason == "tool_use"
    calls = [b for b in msg.content if b.type == "tool_use"]
    assert len(calls) == 1
    assert calls[0].name == "Read"
    assert calls[0].input == {"file_path": "y"}
    assert bad not in "".join(b.text for b in msg.content if b.type == "text")
