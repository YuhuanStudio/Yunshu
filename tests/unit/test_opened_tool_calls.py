"""An irreversible streamed call keeps its identity and its written arguments."""

import json

import pytest

from tests.unit.faults.conftest import make_app  # noqa: F401
from tests.unit.faults.harness import (
    FakeEngine,
    Script,
    asgi_call,
    request_for,
    running_app,
)
from tests.unit.test_cut_tool_calls import (
    SECOND,
    TOOLS,
    _bad_parameter,
    _closed_blocks,
    _content,
    _delivered,
    _events,
    _format,
)
from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer


@pytest.mark.parametrize("step", [1, 7, 10000])
@pytest.mark.parametrize(
    "body",
    [
        '{"name":"Read","arguments":42}',
        '{"name"::"Read","arguments":{"path":"x"}}',
    ],
)
def test_an_already_invalid_header_never_opens_a_call(step, body):
    text = "<tool_call>" + body + "</tool_call>"
    st = ToolCallStreamer(
        (tf.HERMES,), tools=TOOLS, incremental=True, recover_text=True
    )
    out = [
        e
        for at in range(0, len(text), step)
        for e in st.process_token(text[at : at + step])
    ]
    out.extend(st.flush())
    assert not any(e.tool_call_start or e.tool_call for e in out)
    assert "".join(e.text for e in out) == text


@pytest.mark.parametrize(
    "family", ["upstream:qwen3_coder", "glm47", "deepseek_v32", "deepseek_v4"]
)
@pytest.mark.parametrize("step", [1, 7])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_repeated_parameters_finish_on_the_original_call(
    make_app, family, step, parallel, dialect
):
    fmt, case = _format(family)
    bad = _bad_parameter(family, case).replace("/w/a.py", "a" * 2048)
    text = case.head + bad + case.sep + case.block(*SECOND) + case.tail
    eng = FakeEngine(
        Script(*[("text", text[i : i + step]) for i in range(0, len(text), step)])
    )
    eng._yunshu_tool_formats = (fmt, *tf.fallback_formats())
    path, body = request_for(dialect, True)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    if dialect == "anthropic":
        body["tool_choice"] = {
            "type": "auto",
            "disable_parallel_tool_use": not parallel,
        }
    else:
        body["parallel_tool_calls"] = parallel
    if dialect == "responses":
        body["store"] = False
    app = make_app(eng)
    async with running_app(app):
        response = await asgi_call(app, "POST", path, body)
    assert response.status == 200, response.text
    calls, ending = _delivered(dialect, True, response)
    assert calls == [("Read", {"path": "other"})] + ([SECOND] if parallel else [])
    assert (
        ending
        == {"openai": "tool_calls", "anthropic": "tool_use", "responses": "completed"}[
            dialect
        ]
    )
    assert bad not in _content(dialect, True, response)
    _closed_blocks(dialect, True, response)
    if dialect == "anthropic":
        opened = [
            e["content_block"]
            for e in _events(response)
            if e["type"] == "content_block_start"
        ]
        assert sum(b["type"] == "tool_use" for b in opened) == (2 if parallel else 1)


@pytest.mark.parametrize("step", [1, 7])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("family", ["hermes", "kimi_k2", "harmony", "gemma4"])
async def test_late_json_damage_keeps_the_written_argument_bytes(
    make_app, step, dialect, family
):
    value = "literal `code` 中文 😀 \\ slash" * 80
    args = json.dumps({"path": value}, ensure_ascii=False)[:-1] + ', "broken":}'
    text = '<tool_call>{"name":"Read","arguments":' + args + "}</tool_call>"
    if family == "kimi_k2":
        text = (
            tf.KIMI.start
            + "<|tool_call_begin|>functions.Read:0<|tool_call_argument_begin|>"
            + args
            + "<|tool_call_end|>"
            + tf.KIMI.end
        )
    elif family == "harmony":
        text = (
            tf.HARMONY.start
            + " to=Read<|channel|>commentary<|message|>"
            + args
            + tf.HARMONY.end
        )
    elif family == "gemma4":
        text = '<|tool_call>call:Read{path:<|"|>' + value + '<|"|>,broken:}<tool_call|>'
        args = args.replace('"broken":}', '"broken": }')
    fmt = (
        tf.HERMES
        if family == "hermes"
        else _format(family if family != "gemma4" else "upstream:gemma4")[0]
    )
    eng = FakeEngine(
        Script(*[("text", text[i : i + step]) for i in range(0, len(text), step)])
    )
    eng._yunshu_tool_formats = (fmt,)
    path, body = request_for(dialect, True)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    if dialect == "responses":
        body["store"] = False
    app = make_app(eng)
    async with running_app(app):
        response = await asgi_call(app, "POST", path, body)
    assert response.status == 200, response.text
    events = _events(response)
    if dialect == "openai":
        calls = [
            c
            for e in events
            for ch in e.get("choices", [])
            for c in ch["delta"].get("tool_calls", [])
        ]
        assert {c["index"] for c in calls} == {0}
        received = "".join(c["function"].get("arguments", "") for c in calls)
    elif dialect == "anthropic":
        starts = [
            e
            for e in events
            if e["type"] == "content_block_start"
            and e["content_block"]["type"] == "tool_use"
        ]
        assert len(starts) == 1
        received = "".join(
            e["delta"].get("partial_json", "")
            for e in events
            if e["type"] == "content_block_delta"
        )
    else:
        received = "".join(
            e["delta"]
            for e in events
            if e["type"] == "response.function_call_arguments.delta"
        )
    assert received == args
    with pytest.raises(ValueError):
        json.loads(received)
    _closed_blocks(dialect, True, response)


def test_deep_late_json_does_not_crash_the_opened_call():
    st = ToolCallStreamer(
        (tf.HERMES,), tools=TOOLS, incremental=True, recover_text=True
    )
    head = '<tool_call>{"name":"Read","arguments":{"path":"a long value'
    assert any(e.tool_call_start for e in st.process_token(head))
    tail = '","data":' + "[" * 2000 + "0" + "]" * 2000 + "}}</tool_call>"
    out = st.process_token(tail) + st.flush()
    assert len([e for e in out if e.tool_call]) == 1
    assert not any(e.tool_call_end for e in out)


def test_raw_json_prefix_survives_later_schema_coercion():
    tools = [
        {
            "name": "Read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "count": {"type": "integer"},
                },
            },
        }
    ]
    wire = (
        '<tool_call>{"name":"Read","arguments":{"path":"'
        + "x" * 2000
        + '","count":"12"}}</tool_call>'
    )
    st = ToolCallStreamer(
        (tf.HERMES,), tools=tools, incremental=True, recover_text=True
    )
    out = [
        e for at in range(0, len(wire), 7) for e in st.process_token(wire[at : at + 7])
    ]
    out.extend(st.flush())
    calls = [e.tool_call for e in out if e.tool_call]
    assert len(calls) == 1
    assert json.loads(calls[0].arguments) == {"path": "x" * 2000, "count": 12}
    assert "".join(e.tool_call_args_delta for e in out) == calls[0].arguments
    assert not any(e.tool_call_end for e in out)


@pytest.mark.parametrize("fmt", [tf.KIMI, tf.HARMONY])
def test_verbatim_formats_keep_values_that_were_already_sent(fmt):
    args = '{"count":"12","path":"' + "x" * 2000 + '"}'
    if fmt == tf.KIMI:
        text = (
            fmt.start
            + "<|tool_call_begin|>functions.Read:0<|tool_call_argument_begin|>"
            + args
            + "<|tool_call_end|>"
            + fmt.end
        )
    else:
        text = fmt.start + " to=Read<|channel|>commentary<|message|>" + args + fmt.end
    tools = [
        {
            "name": "Read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "count": {"type": "integer"},
                },
            },
        }
    ]
    st = ToolCallStreamer((fmt,), tools=tools, incremental=True, recover_text=True)
    out = [
        e for at in range(0, len(text), 7) for e in st.process_token(text[at : at + 7])
    ]
    out.extend(st.flush())
    calls = [e.tool_call for e in out if e.tool_call]
    assert len(calls) == 1
    assert calls[0].arguments == args
    assert "".join(e.tool_call_args_delta for e in out) == args
    assert not any(e.tool_call_end for e in out)
