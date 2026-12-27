"""Literal Markdown inside native whole-message arguments stays part of the call.

SPEC-152: replayed against integration and fix/codex-128. These are valid
Llama JSON/Pythonic calls; the argument value must survive byte for byte.
"""

from __future__ import annotations

import inspect
import json
import random

import pytest

from tests.support.tool_scaling_cases import ALL_FAMILIES
from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
            },
        },
    }
]


@pytest.mark.parametrize("family", ["json", "pythonic"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "code",
    [
        "`x`",
        "let t = `你好😀 ${1 + 2}`;",
        '```xml\n<node>{"items": [1, 2]}</node>\n```',
        "`one` and ``two ` ticks``",
    ],
)
def test_backticks_inside_whole_message_arguments(family, stream, code):
    args = {"code": code}
    if family == "json":
        fmt = tf.LLAMA_JSON
        wire = json.dumps({"name": "Read", "arguments": args}, ensure_ascii=False)
    else:
        fmt = tf.PYTHONIC
        wire = f"[Read(code={code!r})]"
    # Exercise recovery when available, as the three HTTP routes do. Integration
    # has the legacy constructor; the same valid input is its comparison arm.
    options = {}
    if "recover_text" in inspect.signature(ToolCallStreamer).parameters:
        options["recover_text"] = True
    st = ToolCallStreamer((fmt,), tools=TOOLS, incremental=stream, **options)
    pieces = [wire]
    if stream:
        rng = random.Random(152)
        pieces = []
        at = 0
        while at < len(wire):
            size = rng.randint(1, 20)
            pieces.append(wire[at : at + size])
            at += size
    outputs = [output for piece in pieces for output in st.process_token(piece)]
    outputs.extend(st.flush())
    calls = [output.tool_call for output in outputs if output.tool_call]
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [
        ("Read", args)
    ]
    assert "".join(output.text for output in outputs) == ""


def _native_call(family):
    if family == "glm47":
        return tf.GLM, (
            "<tool_call>Read<arg_key>code</arg_key><arg_value>x</arg_value></tool_call>"
        )
    if family == "gemma4":
        return tf._upstream(family), (
            '<|tool_call>call:Read{code:<|"|>x<|"|>}<tool_call|>'
        )
    tag = "function_calls" if family == "deepseek_v32" else "tool_calls"
    fmt = tf.DSML if family == "deepseek_v32" else tf.DSML_V4
    return fmt, (
        f'<｜DSML｜{tag}><｜DSML｜invoke name="Read">'
        '<｜DSML｜parameter name="code" string="true">x</｜DSML｜parameter>'
        f"</｜DSML｜invoke></｜DSML｜{tag}>"
    )


@pytest.mark.parametrize("family", ["glm47", "deepseek_v32", "deepseek_v4", "gemma4"])
def test_prose_after_a_complete_native_call_keeps_streaming(family):
    fmt, wire = _native_call(family)
    options = {}
    if "recover_text" in inspect.signature(ToolCallStreamer).parameters:
        options["recover_text"] = True
    st = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True, **options)
    text = wire + "\n" + "word" * 3000
    previous = 0
    gaps = []
    outputs = []
    for token, at in enumerate(range(0, len(text), 4), 1):
        part = st.process_token(text[at : at + 4])
        outputs.extend(part)
        if any(
            item.text or item.tool_call_args_delta or item.tool_call for item in part
        ):
            gaps.append(token - previous)
            previous = token
    outputs.extend(st.flush())
    gaps.append(token + 1 - previous)
    assert "".join(item.text for item in outputs) == text[len(wire) :]
    assert max(gaps) <= 14, f"{max(gaps)} four-character tokens without output"


@pytest.mark.parametrize("family", ["glm47", "deepseek_v32", "deepseek_v4", "gemma4"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("before", ["Before.\n", ""])
async def test_native_call_preserves_newlines_in_responses(family, stream, before):
    from tests.unit.faults.harness import FakeEngine, Script, asgi_call, request_for
    from yunshu_gateway.main import create_app

    fmt, wire = _native_call(family)
    eng = FakeEngine(Script.ok(before + wire + "\nAfter."))
    eng._yunshu_tool_formats = (fmt, *tf.fallback_formats())
    app = create_app()
    app.state.registry.set_engine(eng)
    path, body = request_for("responses", stream)
    body["store"] = False
    body["tools"] = [{"type": "function", **TOOLS[0]["function"]}]
    async with app.router.lifespan_context(app):
        response = await asgi_call(app, "POST", path, body)
    assert response.status == 200, response.text
    if stream:
        from tests.unit.faults.harness import parse_sse

        output = next(
            e["response"]["output"]
            for _, raw in parse_sse(response.text)
            if (e := json.loads(raw)).get("type") == "response.completed"
        )
    else:
        output = response.json()["output"]
    text = "".join(
        part["text"]
        for item in output
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )
    assert text == before + "\nAfter."


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("step", [1, 7, 100000])
def test_markdown_in_every_native_argument_is_data(family, step):
    from scripts.dev.tool_parser_scaling import TOOLS as SCALING_TOOLS

    from tests.support.tool_scaling_cases import scaling_format, scaling_wire

    code = "`x` and ``two ` ticks``"
    wire = scaling_wire(family).replace("SENTINEL", code)
    st = ToolCallStreamer(
        (scaling_format(family), *tf.fallback_formats()),
        tools=SCALING_TOOLS,
        recover_text=True,
        incremental=True,
    )
    out = [
        e
        for at in range(0, len(wire), step)
        for e in st.process_token(wire[at : at + step])
    ]
    out.extend(st.flush())
    calls = [e.tool_call for e in out if e.tool_call]
    assert len(calls) == 1
    assert json.loads(calls[0].arguments)["city"] == code
    assert code not in "".join(e.text for e in out)
