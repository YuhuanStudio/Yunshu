"""Arguments sent while a call is written: the pieces of a delivered call are its final arguments,
byte for byte, at every cut; the pieces of a call that is not delivered never parse."""

from __future__ import annotations

import json
import logging
import random

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine import tool_partial as tp
from yunshu_engine.tool_call_streamer import ToolCallStreamer

from . import test_cut_tool_calls as cut_cases
from . import test_value_marker_property as prop

TOOLS = [
    {
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {n: {"type": "string"} for n in prop.NAMES},
        },
    },
    *cut_cases.TOOLS,
]
LONG = 'line one\n\t"quoted" \\ back\\slash {brace} é 漢 \U0001f600\n' * 3


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _run(formats, text, *, cut=False, step=1):
    """({call id: joined pieces}, {call id: delivered arguments})."""
    st = ToolCallStreamer(formats, tools=TOOLS, incremental=True)
    outs = []
    for i in range(0, len(text), step):
        outs += st.process_token(text[i : i + step])
    outs += st.flush(cut=cut)
    pieces: dict[str, str] = {}
    done: dict[str, str] = {}
    current = ""
    for o in outs:
        if o.tool_call_start:
            current = o.tool_call_start.id
            pieces[current] = ""
        elif o.tool_call_args_delta:
            pieces[current] += o.tool_call_args_delta
        elif o.tool_call:
            done[o.tool_call.id] = o.tool_call.arguments
    plain = ToolCallStreamer(formats, tools=TOOLS)
    want = [o for c in text for o in plain.process_token(c)] + plain.flush(cut=cut)
    whole = [o.tool_call.arguments for o in want if o.tool_call]
    assert list(done.values()) == whole, (text, cut, step, pieces, done, whole)
    return st, pieces, done


def _check(formats, text, *, cut=False, step=1):
    st, pieces, done = _run(formats, text, cut=cut, step=step)
    for call_id, sent in pieces.items():
        if call_id in done:
            # a call without pieces is sent whole by its encoder
            assert sent in ("", done[call_id]), (text, sent, done[call_id])
        else:
            assert st.broken_call, text
            with pytest.raises(ValueError):
                json.loads(sent or "{")
    return pieces


@pytest.mark.parametrize("name", cut_cases.ALL)
def test_pieces_at_every_cut(name):
    fmt, case = cut_cases._format(name)
    calls = [("Read", {"path": LONG}), ("Bash", {"command": "ls -l"})]
    text = case.head + case.sep.join(case.block(*c) for c in calls) + case.tail
    formats = (fmt, *tf.fallback_formats())
    for end in range(1, len(text) + 1):
        for cut in (True, False) if end % 7 == 0 else (True,):
            _check(formats, text[:end], cut=cut, step=3)
    _check(formats, text)


@pytest.mark.parametrize("name", list(prop.FORMATS))
def test_pieces_of_values_that_quote_markers(name):
    fmt = prop._format(name)
    render = prop.FORMATS[name][0]
    rng = random.Random(f"{name}-pieces")
    for _kind, value in prop._values(name, rng, 8):
        for position in ("first", "last"):
            text = render(prop._arguments(value, position))
            _check((fmt,), text)
            _check((fmt,), text, step=17)
            for _ in range(15):
                end = rng.randrange(1, len(text))
                _check((fmt,), text[:end], cut=rng.random() < 0.7)


# the formats that must send a long file argument before the call ends
STREAMS = [
    "hermes",
    "yunshu_json",
    "glm47",
    "deepseek_v32",
    "deepseek_v4",
    "kimi_k2",
    "harmony",
    "mistral_args",
    "upstream:qwen3_coder",
    "upstream:json_tools",
    "upstream:minimax_m2",
    "upstream:atem",
    "upstream:gemma4",
    "upstream:function_gemma",
    "upstream:glm47",
    "upstream:longcat",
    "upstream:kimi_k3",
]


@pytest.mark.parametrize("name", STREAMS)
def test_a_long_argument_is_sent_before_the_call_ends(name):
    fmt, case = cut_cases._format(name)
    value = "some ordinary line of a file\n" * 40
    text = case.head + case.block("Read", {"path": value}) + case.tail
    st = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True)
    early = "".join(
        o.tool_call_args_delta or ""
        for c in text[: len(text) * 3 // 4]
        for o in st.process_token(c)
    )
    assert len(early) > len(value) // 2, (name, early)


@pytest.mark.parametrize("name", [*cut_cases.ALL])
@pytest.mark.parametrize(
    "value",
    ['"""A docstring."""\nimport os\n', '"quoted"', "null", '{"a": 1}', "12"],
)
def test_a_value_that_looks_like_json_is_still_delivered(name, value):
    fmt, case = cut_cases._format(name)
    text = case.head + case.block("Read", {"path": value}) + case.tail
    _check((fmt,), text)


def test_every_format_either_streams_or_says_why_not():
    named = {f.name for f in vars(tf).values() if isinstance(f, tf.ToolFormat)}
    for n in cut_cases.UPSTREAM:
        fmt = tf._upstream(n)
        if fmt is not None:
            named.add(fmt.name)
    streaming = {*tp.TAG_FORMATS, *tp.RAW_JSON_FORMATS}
    streaming |= {"hermes", "yunshu_json", "json_tools"}
    assert not streaming & set(tp.WHOLE)
    assert not named - streaming - set(tp.WHOLE)


@pytest.mark.parametrize("call", ['{"name": "Nope", "arguments": {"path": "x"}}', "{}"])
def test_a_refused_call_sends_no_piece(call):
    _st, pieces, done = _run((tf.HERMES,), f"<tool_call>{call}</tool_call>")
    assert not pieces and not done


@pytest.mark.parametrize("name", ["kimi_k2", "mistral_args"])
def test_a_name_is_not_sent_before_its_arguments_start(name):
    """A call cut right after its header would read as a call of {} (H38 A)."""
    fmt, case = cut_cases._format(name)
    text = case.head + case.block("Read", {"path": "x"}) + case.tail
    st = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True)
    outs = [o for c in text[: text.index("{")] for o in st.process_token(c)]
    outs += st.flush(cut=True)
    assert not any(o.tool_call_start or o.tool_call for o in outs)


@pytest.mark.parametrize("name", cut_cases.ALL)
def test_a_cut_inside_the_start_of_a_second_call_keeps_the_first(name):
    """(H38 E)"""
    fmt, case = cut_cases._format(name)
    first = case.head + case.block(*cut_cases.FIRST) + case.sep
    formats = (fmt, *tf.fallback_formats())
    want = [
        c["arguments"]
        for c in tf.parse_tool_output(first, formats, TOOLS, cut=True)[0] or []
    ]
    for end in range(1, 14):
        text = first + case.block(*cut_cases.SECOND)[:end]
        whole = tf.parse_tool_output(text, formats, TOOLS, cut=True)[0] or []
        if [c["arguments"] for c in whole] != want:
            continue
        _st, _pieces, done = _run(formats, text, cut=True)
        assert list(done.values()) == want, (end, text)


@pytest.mark.parametrize("name", STREAMS)
def test_long_call_argument_updates_have_short_token_gaps(name):
    fmt, case = cut_cases._format(name)
    value = "ordinary file contents " * 1000
    text = case.head + case.block("Read", {"path": value}) + case.tail
    st = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True, recover_text=True)
    updates = []
    for token, at in enumerate(range(0, len(text), 4)):
        events = st.process_token(text[at : at + 4])
        if any(e.tool_call_args_delta for e in events):
            updates.append(token)
    if any(e.tool_call_args_delta for e in st.flush()):
        updates.append(token + 1)
    assert len(updates) > 100
    data_end = text.index(value) + len(value)
    body_updates = [t for t in updates if t * 4 < data_end]
    assert (
        max(b - a for a, b in zip(body_updates, body_updates[1:], strict=False)) <= 12
    )
    # Count the final flush too. Native parameter / invocation / envelope closers
    # take a fixed number of synthetic tokens after the last value character.
    native_tail = (len(text) - data_end + 3) // 4
    assert (
        max(b - a for a, b in zip(updates, updates[1:], strict=False))
        <= native_tail + 12
    )
