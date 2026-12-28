"""Readable siblings survive damaged members of a single native envelope."""

import pytest

from tests.unit.faults.conftest import make_app  # noqa: F401
from tests.unit.faults.harness import FakeEngine, asgi_call, request_for, running_app
from tests.unit.test_cut_tool_calls import (
    FIRST,
    TOOLS,
    _content,
    _delivered,
    _format,
    _script,
)
from yunshu_engine import tool_format as tf

SHARED = [
    "upstream:qwen3_coder",
    "llama3_json",
    "mistral",
    "kimi_k2",
    "deepseek",
    "deepseek_v32",
    "deepseek_v4",
    "llama3_pythonic",
    "pythonic",
]


def damaged_envelope(family):
    fmt, case = _format(family)
    first = case.block(*FIRST)
    bad = case.block("Bash", {"command": "damaged"})
    if family == "upstream:qwen3_coder":
        bad = bad.replace(
            "</function>", "<parameter=command>duplicate</parameter></function>"
        )
    elif family.startswith("deepseek_v"):
        bad = bad.replace(
            "</｜DSML｜invoke>",
            '<｜DSML｜parameter name="command" string="true">duplicate</｜DSML｜parameter></｜DSML｜invoke>',
        )
    elif "pythonic" in family:
        bad = bad.replace(")", ",broken=)")
    else:
        bad = bad.replace('"damaged"', '"damaged", "broken":')
    if family == "upstream:qwen3_coder":
        # The ordinary fixture puts each function in a separate tool_call.
        head, tail = "<tool_call>", "</tool_call>"
        first = first.removeprefix(head).removesuffix(tail)
        bad = bad.removeprefix(head).removesuffix(tail)
        text = head + first + bad + first + tail
    else:
        text = case.head + case.sep.join([first, bad, first]) + case.tail
    return fmt, text, bad


@pytest.mark.parametrize("family", SHARED)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_bad_shared_member_keeps_both_good_siblings(
    make_app, family, stream, dialect
):
    fmt, text, bad = damaged_envelope(family)
    eng = FakeEngine(_script(text, "stop"))
    eng._yunshu_tool_formats = (fmt, *tf.fallback_formats())
    path, body = request_for(dialect, stream)
    if dialect == "responses":
        body["store"] = False
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    app = make_app(eng)
    async with running_app(app):
        response = await asgi_call(app, "POST", path, body)
    assert response.status == 200, response.text
    calls, ending = _delivered(dialect, stream, response)
    assert calls == [FIRST, FIRST]
    assert bad.strip() in _content(dialect, stream, response)
    assert (
        ending
        == {"openai": "tool_calls", "anthropic": "tool_use", "responses": "completed"}[
            dialect
        ]
    )


@pytest.mark.parametrize(
    "family", ["llama3_json", "mistral", "llama3_pythonic", "pythonic"]
)
def test_recovery_never_promotes_nested_or_quoted_calls(family):
    fmt, case = _format(family)
    first = case.block(*FIRST)
    # A bracket-shaped quoted value or a nested list is not an outer member.
    quoted = case.block("Read", {"path": first})
    bad = case.block("Bash", {"command": "damaged"})
    bad = (
        bad.replace(")", ",broken=)")
        if "pythonic" in family
        else bad.replace('"damaged"', '"damaged","broken":')
    )
    wire = case.head + case.sep.join([quoted, bad, first]) + case.tail
    import json

    from yunshu_engine.tool_call_streamer import ToolCallStreamer

    st = ToolCallStreamer((fmt,), tools=TOOLS, recover_text=True)
    events = st.process_token(wire) + st.flush()
    calls = [
        (e.tool_call.name, json.loads(e.tool_call.arguments))
        for e in events
        if e.tool_call
    ]
    assert calls == [("Read", {"path": first}), FIRST]
