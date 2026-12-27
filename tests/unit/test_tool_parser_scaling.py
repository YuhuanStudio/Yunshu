"""Damaged tool output cannot crash or repeatedly rescan an ever-growing call."""

import json
import random

import pytest
from scripts.dev.tool_parser_scaling import TOOLS, wire

from tests.support.tool_scaling_cases import ALL_FAMILIES, scaling_format, scaling_wire
from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize(
    "pattern",
    ["braces", "quotes", "native_quotes", "markers", "half_markers", "arrays"],
)
def test_large_damaged_native_calls_match_streamed_result(family, pattern):
    text = wire(family, pattern, 96 * 1024)
    fmt = scaling_format(family)
    calls, _ = tf.parse_tool_output(text, (fmt,), TOOLS, record=False)
    stream = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True)
    rng = random.Random(128)
    events = []
    at = 0
    while at < len(text):
        step = rng.randint(1, 20)
        events.extend(stream.process_token(text[at : at + step]))
        at += step
    events.extend(stream.flush())
    expected = [(c["name"], json.loads(c["arguments"])) for c in calls]
    actual = [
        (e.tool_call.name, json.loads(e.tool_call.arguments))
        for e in events
        if e.tool_call
    ]
    assert actual == expected


@pytest.mark.parametrize("family", ["gemma4", "function_gemma"])
def test_deep_unfinished_native_object_never_retries_nested_openings(
    family, monkeypatch
):
    fmt = scaling_format(family)
    upstream = tf._load_module(family)

    def forbidden(*args, **kwargs):
        pytest.fail("the unbounded upstream native-object parser was called")

    monkeypatch.setattr(upstream, "parse_tool_call", forbidden)
    for n in (24 * 1024, 96 * 1024, 400 * 1024):
        text = fmt.start + "call:weather" + "{" * n + fmt.end
        assert tf.parse_tool_output(text, (fmt,), TOOLS, record=False)[0] == []


@pytest.mark.parametrize("family", ["hermes", "gemma4", "mistral", "llama3_json"])
@pytest.mark.parametrize("pattern", ["quotes", "markers"])
def test_held_buffer_copy_and_progress_work_is_linear(family, pattern, monkeypatch):
    work = []
    for size in (24 * 1024, 96 * 1024, 400 * 1024):
        stream = ToolCallStreamer(
            (scaling_format(family),), tools=TOOLS, incremental=True
        )
        materialize = stream._materialize
        copied = 0

        def count():
            nonlocal copied
            if stream._pending:
                copied += len(stream._buf) + stream._pending_size
            materialize()

        monkeypatch.setattr(stream, "_materialize", count)
        text = wire(family, pattern, size)
        for char in text:
            stream.process_token(char)
        stream.flush()
        # Frequent argument deltas use 1/1024 checkpoints, retaining a bounded
        # linear amount of prefix work while avoiding long streaming silences.
        assert copied < len(text) * 1100
        work.append(copied)
    assert work[1] <= work[0] * 5
    assert work[2] <= work[1] * 5


@pytest.mark.parametrize("split", range(len("</tool_call>") + 1))
def test_long_call_completes_as_soon_as_split_end_marker_arrives(split):
    text = scaling_wire("hermes").replace("SENTINEL", "a" * 1000)
    head, end = text[: -len("</tool_call>")], "</tool_call>"
    stream = ToolCallStreamer((tf.HERMES,), tools=TOOLS, incremental=True)
    stream.process_token(head + end[:split])
    events = stream.process_token(end[split:])
    if split < len(end):
        assert len([e for e in events if e.tool_call]) == 1
    assert not stream.flush()


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_scaling_probe_starts_from_a_real_native_call(family):
    fmt = scaling_format(family)
    text = scaling_wire(family)
    calls, rest = tf.parse_tool_output(text, (fmt,), TOOLS, record=False)
    assert len(calls) == 1, (family, text, rest)
    assert calls[0]["name"] == "weather"
    assert json.loads(calls[0]["arguments"])["city"] == "SENTINEL"


@pytest.mark.parametrize("step", range(1, 21))
def test_json_envelope_scan_keeps_escaped_quotes_and_inner_brackets(step):
    args = {"city": "x" * 300 + ' } [TOOL_CALLS] \\"quoted\\" { [ ] ', "days": 1}
    text = "[TOOL_CALLS]" + json.dumps([{"name": "weather", "arguments": args}])
    stream = ToolCallStreamer((tf.MISTRAL,), tools=TOOLS, incremental=True)
    events = []
    for at in range(0, len(text), step):
        events.extend(stream.process_token(text[at : at + step]))
    assert [json.loads(e.tool_call.arguments) for e in events if e.tool_call] == [args]
    assert not stream.flush()
