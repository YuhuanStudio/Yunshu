"""A Qwen XML parameter value that contains the format's own closing markers arrives whole.

It used to be cut at the marker and run: ``echo '</tool_call>' > a; rm b`` executed ``echo '``."""

from __future__ import annotations

import json
import random

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {
        "name": "Bash",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
    {
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
        },
    },
]
MARKERS = ["</tool_call>", "</function>", "</parameter>"]
VALUES = [
    *[f"echo '{m}' > a; rm b" for m in MARKERS],
    "echo '</tool_call></function></parameter>' && ls",
    "grep -c '</parameter></function>' log.txt",
    "# Format\n\nA call ends with </parameter>, then </function>, then </tool_call>.\nDone.",
    'x = "</function>"\ny = "</tool_call>"\nz = "</parameter>"\nprint(x, y, z)',
    "</tool_call>\nsecond half of the file",
    "grep -rn '<parameter=command>' src; rm -f b",
    "echo '<parameter=command>'",
]


def _call(name, args):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def _formats():
    fmt = tf._upstream("qwen3_coder")
    if fmt is None:
        pytest.skip("qwen3_coder parser is not installed")
    return (fmt, *tf.fallback_formats())


def _stream(text, sizes, *, cut=False):
    st = ToolCallStreamer(_formats(), tools=TOOLS)
    outs, i = [], 0
    for n in sizes:
        outs += st.process_token(text[i : i + n])
        i += n
    outs += st.process_token(text[i:])
    outs += st.flush(cut=cut)
    calls = [
        (o.tool_call.name, json.loads(o.tool_call.arguments))
        for o in outs
        if o.tool_call
    ]
    return calls, "".join(o.text for o in outs)


def _sizes(text, seed):
    rng = random.Random(seed)
    sizes, left = [], len(text)
    while left > 0:
        sizes.append(rng.randint(1, 9))
        left -= sizes[-1]
    return sizes


@pytest.mark.parametrize("value", VALUES)
def test_a_value_with_closing_markers_arrives_whole(value):
    calls = [
        ("Bash", {"command": value}),
        ("Write", {"path": "/w/a", "content": value}),
    ]
    text = "".join(_call(n, a) + "\n" for n, a in calls)
    for sizes in ([1] * len(text), [len(text)], *[_sizes(text, s) for s in range(20)]):
        got, visible = _stream(text, sizes)
        assert got == calls
        assert visible.strip() == ""
    got, rest = tf.parse_tool_output(text, _formats(), TOOLS)
    assert [(c["name"], json.loads(c["arguments"])) for c in got] == calls
    assert rest == ""


@pytest.mark.parametrize("value", VALUES)
def test_no_cut_point_delivers_a_shortened_value(value):
    text = _call("Bash", {"command": value})
    for end in range(1, len(text)):
        for cut in (True, False):
            got, _ = tf.parse_tool_output(text[:end], _formats(), TOOLS, cut=cut)
            for call in got:
                args = json.loads(call["arguments"])
                if not args and not cut:
                    continue  # the model stopped after the name: nothing is shortened
                assert args == {"command": value}, (end, cut, args)


@pytest.mark.parametrize("missing", ["</parameter>", "</function>", "both"])
def test_missing_closers_are_still_repaired(missing):
    text = _call("Bash", {"command": "ls"})
    for marker in ("</parameter>\n", "</function>\n"):
        if missing in (marker.strip(), "both"):
            text = text.replace(marker, "")
    for sizes in ([1] * len(text), [len(text)]):
        assert _stream(text, sizes)[0] == [("Bash", {"command": "ls"})]
    two = text + "\n" + _call("Bash", {"command": "pwd"})
    assert [a["command"] for _, a in _stream(two, [3] * len(two))[0]] == ["ls", "pwd"]


# ── round trip: file contents built from the format itself ──────────────────

_EXAMPLE = (
    _call("Write", {"path": "/x", "content": "example"})
    + "\n"
    + _call("Bash", {"command": "example"})
)
_PIECES = [
    "</tool_call>",
    "</function>",
    "</parameter>",
    "<tool_call>",
    _EXAMPLE,
    "",
    "",
    "\U000f0000",
    "word",
    "中",
    "<",
    "&",
]


def _content(seed):
    """Random content. Every piece is followed by a visible character, so no accidental run of
    closers reads as the call's own end (that one is ambiguous by construction)."""
    rng = random.Random(seed)
    # a lone call opener and a lone parameter opener in one value read as an unfinished example
    lone = rng.choice(["<function=Bash>", "<parameter=zz>"])
    pieces = [*_PIECES, lone]
    parts = ["a"]
    for _ in range(rng.randint(1, 12)):
        parts += [
            rng.choice(["", " ", "\n", "\n\n"]),
            rng.choice(pieces),
            rng.choice("x'\"."),
        ]
    return "".join(parts)


def _tight(name, args):
    params = "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items())
    return f"<tool_call><function={name}>{params}</function></tool_call>"


@pytest.mark.parametrize("seed", range(400))
def test_file_contents_round_trip_byte_for_byte(seed):
    content = _content(seed)
    write = ("Write", {"path": "/w/a", "content": content})
    render = _tight if seed % 3 == 0 else _call
    text = render(*write)
    if seed % 2:
        text += "\n" + render("Bash", {"command": "ls"}) + "\ndone"
    want = [write, ("Bash", {"command": "ls"})][: 1 + seed % 2]
    got, _ = _stream(text, _sizes(text, seed))
    assert got == want
    parsed, _ = tf.parse_tool_output(text, _formats(), TOOLS)
    assert [(c["name"], json.loads(c["arguments"])) for c in parsed] == want


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize(
    "tail", ["", "\nThen I will check it.", "\n" + _call("Bash", {"command": "pwd"})]
)
def test_a_call_without_a_newline_before_the_closer_is_complete_at_once(tail, cut):
    text = (
        "<tool_call>\n<function=Bash>\n<parameter=command>\nls</parameter>\n</function>\n"
        "</tool_call>"
    )
    st = ToolCallStreamer(_formats(), tools=TOOLS)
    early = [
        o.tool_call.arguments for o in st.process_token(text + tail) if o.tool_call
    ]
    assert early and json.loads(early[0]) == {"command": "ls"}
    got, _ = _stream(text + tail, [3] * len(text + tail), cut=cut)
    assert got[0] == ("Bash", {"command": "ls"})


def test_private_use_characters_are_left_alone():
    value = "icon  end"
    for content in (value, value + " </function> x"):
        args = {"path": "/w/a", "content": content}
        assert _stream(_call("Write", args), [5] * 99)[0] == [("Write", args)]
