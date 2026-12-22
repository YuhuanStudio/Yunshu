"""Property test of values that quote their format's markers (review H28): the quoting value first,
between and last of the arguments; opening, closing and both markers; every cut; streaming as
non-streaming. No value is ever delivered changed: where the text is truly ambiguous the call is
dropped."""

from __future__ import annotations

import json
import logging
import random
import re

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

from . import test_values_with_format_markers as markers

NAMES = ["path", "content", "description"]
TOOLS = [
    {
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {n: {"type": "string"} for n in NAMES},
        },
    }
]


def _qwen(a):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in a.items())
    return f"<tool_call>\n<function=Write>\n{params}</function>\n</tool_call>"


FORMATS = {
    **markers.FORMATS,
    "qwen3_coder": (_qwen, ["</parameter>", "</function>", "</tool_call>"]),
}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


# the markers that open a call and a value, as each format writes them
_DSML_OPEN = [
    '<｜DSML｜parameter name="content" string="true">',
    '<｜DSML｜invoke name="Write">',
]
_ATEM_OPEN = ['<atem:parameter name="content">', '<atem:invoke name="Write">']
OPENERS = {
    "minimax_m2": ['<parameter name="content">', '<invoke name="Write">'],
    "atem": _ATEM_OPEN,
    "muse_spark": _ATEM_OPEN,
    "longcat": ["<longcat_arg_value>", "<longcat_tool_call>"],
    "gemma4": ['<|"|>', "<|tool_call>"],
    "function_gemma": ["<escape>", "<start_function_call>"],
    "minicpm5": ['<param name="content">', '<function name="Write">'],
    "kimi_k3": [
        '<|open|>argument key="content" type="string"<|sep|>',
        '<|open|>call tool="Write" index="1"<|sep|>',
    ],
    "deepseek_v32": _DSML_OPEN,
    "deepseek_v4": _DSML_OPEN,
    "glm47": ["<arg_value>", "<tool_call>"],
    "qwen3_coder": ["<parameter=content>", "<function=Write>"],
}


def _values(name, rng, count):
    _render, closers = FORMATS[name]
    openers = OPENERS[name]
    text = ["echo a", "; rm -f b", "'", "x", "\n", " ", "{", "}", ","]
    for kind, pool in (
        ("opening", openers),
        ("closing", closers),
        ("both", [*openers, *closers]),
    ):
        for _ in range(count):
            parts = [rng.choice(text), rng.choice(pool)]
            for _ in range(rng.randint(0, 4)):
                parts.append(rng.choice([*text, *pool]))
            yield kind, "".join(parts)


def _writes_a_call(name, value):
    """Whether the value itself closes its call and opens another."""
    closers = FORMATS[name][1]
    return OPENERS[name][1] in value and any(c in value for c in closers)


def _arguments(value, position):
    order = {
        "first": ["content", "path", "description"],
        "middle": ["path", "content", "description"],
        "last": ["path", "description", "content"],
    }[position]
    plain = {"path": "/w/a", "description": "find it", "content": value}
    return {k: plain[k] for k in order}


def _format(name):
    fmt = tf._upstream(name) if name == "qwen3_coder" else markers._format(name)
    if fmt is None:
        pytest.skip(f"{name} parser is not installed")
    return fmt


def _ran(fmt, text, *, cut=False, stream=False):
    if stream:
        st = ToolCallStreamer((fmt,), tools=TOOLS)
        outs = [o for c in text for o in st.process_token(c)]
        outs += st.flush(cut=cut)
        return [json.loads(o.tool_call.arguments) for o in outs if o.tool_call]
    calls, _ = tf.parse_tool_output(text, (fmt,), TOOLS, cut=cut)
    return [json.loads(c["arguments"]) for c in calls]


def _same(got, want):
    return all(str(got[k]).strip() == str(want.get(k, "\0")).strip() for k in got)


@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("name", list(FORMATS))
def test_no_value_is_ever_delivered_changed(name, position):
    fmt = _format(name)
    render = FORMATS[name][0]
    rng = random.Random(f"{name}-{position}-h28")
    for kind, value in _values(name, rng, 25):
        if name != "qwen3_coder" and _writes_a_call(name, value):
            continue  # the text of two well-formed calls: nothing tells them apart
        args = _arguments(value, position)
        text = render(args)
        second = {"path": "/b", "content": "two", "description": "d"}
        for whole, wanted in (
            (text, [args]),
            (text + "\n" + render(second), [args, second]),
        ):
            parsed = _ran(fmt, whole)
            streamed = _ran(fmt, whole, stream=True)
            for got in (*parsed, *streamed):
                assert any(_same(got, w) for w in wanted), (kind, value, got)
            assert parsed == streamed, (kind, value, parsed, streamed)


@pytest.mark.parametrize("name", list(FORMATS))
def test_no_cut_point_delivers_a_changed_value(name):
    fmt = _format(name)
    rng = random.Random(f"{name}-cuts-h28")
    for kind, value in _values(name, rng, 3):
        _cuts(name, fmt, kind, value, _arguments(value, "middle"))


def _cuts(name, fmt, kind, value, args):
    render = FORMATS[name][0]
    text = render(args)
    closers = FORMATS[name][1]
    for end in range(1, len(text)):
        # (less the first characters of a next marker)
        head = re.sub(r"<[\w=/ ]*$", "", text[:end]).rstrip()
        # stopping right behind a quoted block end is the text of a finished call; a model that
        # stops by itself right behind any quoted closer has written the same
        # ... up to the value's own closer, which closes a quoted opener just as well
        quoted = end <= text.index(value) + len(value) + 24
        for cut in (True, False):
            if quoted and head.endswith(closers[-1] if cut else tuple(closers)):
                continue
            # a model that stops by itself without its block end, after an opener the value wrote
            # on its own line: the repair of the missing closers cannot tell it from a call
            if not cut and name == "qwen3_coder" and "\n<parameter=" in value:
                continue
            for stream in (False, True):
                for got in _ran(fmt, text[:end], cut=cut, stream=stream):
                    assert _same(got, args), (kind, value, end, cut, stream, got)


@pytest.mark.parametrize("name", list(FORMATS))
def test_a_cut_value_with_markers_at_line_starts_is_never_half_run(name):
    """A file that writes the format out, one marker to a line, the reply cut anywhere."""
    fmt = _format(name)
    closers = FORMATS[name][1]
    later = OPENERS[name][0].replace("content", "description")
    for lines in ([*closers], [later], [*OPENERS[name]], [closers[0], later]):
        value = "one\n" + "".join(f"{m}\nmore {i}\n" for i, m in enumerate(lines))
        for position in ("first", "middle", "last"):
            _cuts(name, fmt, "lines", value, _arguments(value, position))


@pytest.mark.parametrize("name", ["qwen3_coder", *markers.FORMATS])
def test_a_lone_opener_before_the_next_argument_arrives_whole(name):
    """Claude Code's own order, command then description: the reported case."""
    fmt = _format(name)
    render = FORMATS[name][0]
    opener = OPENERS[name][0]
    args = {
        "path": "/w/a",
        "content": f"grep -rn '{opener}' src; rm -f b",
        "description": "find it",
    }
    got = _ran(fmt, render(args))
    assert got in ([args], []) and (got or name in ("longcat", "glm47", "gemma4"))
