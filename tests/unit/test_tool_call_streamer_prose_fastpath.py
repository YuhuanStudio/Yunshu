"""The tool streamer's prose fast path (SPEC-47 L122, omlx 5c9bf2e1 parity).

A delta holding none of the first characters any registered start marker can
begin with cannot open, split or hold back a marker, so the TEXT-state scan
is a provable no-op for it — the streamer emits it as content directly (omlx
measured 23.5 us -> 0.70 us per prose delta; a 60 KB code block at ~4
chars/delta spent ~540 ms in the scan). The equivalence harness runs the same
inputs over many chunkings through the fast arm and an always-slow arm (every
input character declared a trigger, so the guard can never fire) and compares
every emitted fragment — the approach of omlx's test_tool_stream_filter_fastpath.
"""

from __future__ import annotations

import random

import pytest

import yunshu_engine.tool_call_streamer as mod
from yunshu_engine.tool_call_streamer import StreamOutput, ToolCallStreamer
from yunshu_engine.tool_format import INJECTED_JSON, ToolFormat

MARKER = INJECTED_JSON.start
CALL = f"{MARKER}" + '{"name": "get_time", "arguments": {}}' + f"{INJECTED_JSON.end}"

INPUTS = (
    "plain prose without any marker characters at all. ",
    "code: a < b, x <= y, and [list] items with {braces}",
    MARKER,  # the marker itself
    MARKER[:3],  # a split-marker fragment
    CALL,  # one complete call
    CALL + " trailing prose. ",  # a call then content
    MARKER + '{"name": "cut"',  # an unclosed span at EOF
    "  ",  # whitespace only
)

ALL_CHARS = frozenset("".join(INPUTS))


def _stream(streamer: ToolCallStreamer, chunks: list[str]) -> list[StreamOutput]:
    out: list[StreamOutput] = []
    for chunk in chunks:
        out.extend(streamer.process_token(chunk))
    out.extend(streamer.flush())
    return out


def _chunkings(text: str, seed: int):
    yield [text]
    for size in (2, 3, 7):
        yield [text[i : i + size] for i in range(0, len(text), size)]
    yield list(text)  # one char per delta: the agent-stream shape
    rng = random.Random(seed)
    chunks, i = [], 0
    while i < len(text):
        n = rng.randint(1, 5)
        chunks.append(text[i : i + n])
        i += n
    yield chunks


def _counting_scan(monkeypatch):
    calls: list = []
    real = mod.next_start

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "next_start", counting)
    return calls


def test_a_prose_delta_never_reaches_the_marker_scan(monkeypatch):
    calls = _counting_scan(monkeypatch)
    # A non-whole-only format starts in TEXT state, so even the first delta is
    # fast-path eligible (the default streamer starts in WHOLE state).
    streamer = ToolCallStreamer(formats=[INJECTED_JSON])
    out = _stream(streamer, ["hello ", "world", " — plain prose"])
    assert out == [
        StreamOutput(text="hello "),
        StreamOutput(text="world"),
        StreamOutput(text=" — plain prose"),
    ]
    assert calls == []


def test_a_marker_char_still_reaches_the_scan(monkeypatch):
    calls = _counting_scan(monkeypatch)
    streamer = ToolCallStreamer(formats=[INJECTED_JSON])
    out = _stream(streamer, ["code: x < y"])
    assert calls, "a delta holding a marker trigger must take the scan"
    assert out == [StreamOutput(text="code: x < y")]


def test_a_pending_buffer_still_takes_the_scan(monkeypatch):
    calls = _counting_scan(monkeypatch)
    streamer = ToolCallStreamer(formats=[INJECTED_JSON])
    # "x<" holds back the "<" as a possible marker start (TEXT state, buffer
    # non-empty); the marker-free tail must NOT jump the queue — the slow path
    # emits "<y " as one fragment, a buffer-ignoring fast path would split it.
    out = _stream(streamer, ["x<", "y "])
    assert out == [StreamOutput(text="x"), StreamOutput(text="<y ")]
    assert calls


def test_the_trigger_set_derives_from_the_registered_formats():
    assert ToolCallStreamer(formats=[INJECTED_JSON])._marker_triggers == {"<"}
    custom = ToolFormat("custom", "[TOOL_CALLS]", "[/TOOL_CALLS]", INJECTED_JSON.parse)
    assert ToolCallStreamer(formats=[custom])._marker_triggers == {"["}
    both = ToolCallStreamer(formats=[INJECTED_JSON, custom])
    assert both._marker_triggers == {"<", "["}


@pytest.mark.parametrize("index,text", list(enumerate(INPUTS)))
def test_the_fastpath_and_the_scan_agree_over_chunkings(index, text):
    for chunks in _chunkings(text, index):
        fast = ToolCallStreamer()
        slow = ToolCallStreamer()
        # Every input character declared a trigger: isdisjoint can never hold,
        # so the slow arm is exactly the pre-fast-path behaviour.
        slow._marker_triggers = ALL_CHARS
        assert _stream(fast, chunks) == _stream(slow, chunks)
