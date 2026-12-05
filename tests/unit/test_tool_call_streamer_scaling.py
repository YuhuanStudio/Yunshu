"""While a tool call is open the streamer no longer rescans the whole held call per token. When the arguments
quote the end marker (a write_file of a file that mentions ``</tool_call>``), each later token used to re-run the
string scan over the whole prefix: O(L^2). The scan work over a whole call is linear (n / 4n / 16n tokens), and the
span end equals a from-scratch scan at every prefix."""

import numpy as np
import pytest

from yunshu_engine import tool_format
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import SpanRule, ToolFormat, fallback_formats

HEAD = '<tool_call>{"name": "write_file", "arguments": {"content": "'
PIECE = "line </tool_call> and more text, "
TAIL = '"}}</tool_call>'


def _stream_scan_chars(n, monkeypatch):
    scanned = [0]
    inner = tool_format._scan_string if hasattr(tool_format, "_scan_string") else None
    old_inside = tool_format._inside_string

    def scan(text, i, quote, stop, **kw):
        scanned[0] += max(0, stop - i)
        return inner(text, i, quote, stop, **kw)

    def inside(text, **kw):
        scanned[0] += len(text)
        return old_inside(text, **kw)

    if inner is not None:
        monkeypatch.setattr(tool_format, "_scan_string", scan)
    else:
        monkeypatch.setattr(tool_format, "_inside_string", inside)
    s = ToolCallStreamer(fallback_formats())
    out = s.process_token(HEAD)
    for _ in range(n):
        out += s.process_token(PIECE)
    out += s.process_token(TAIL)
    out += s.flush()
    calls = [o for o in out if o.tool_call is not None]
    return scanned[0], out, calls


def test_scan_work_is_linear_in_the_call_length(monkeypatch):
    work = {n: _stream_scan_chars(n, monkeypatch)[0] for n in (20, 80, 320)}
    assert work[80] <= work[20] * 5 and work[320] <= work[80] * 5, work


def test_the_quoted_markers_do_not_end_the_call(monkeypatch):
    _, out, calls = _stream_scan_chars(30, monkeypatch)
    text = "".join(o.text or "" for o in out)
    assert "line" not in text  # nothing leaked as content
    assert len(calls) == 1  # one call, not dropped as unparsable
    args = calls[0].tool_call.arguments
    assert args.count("</tool_call>") == 30 and args.startswith("{")


def _reference_span_end(text, fmt, body_start):
    """The from-scratch scan of every prefix (what ``_span_end`` did before it kept state)."""
    ends = []
    for marker in (fmt.end, *fmt.alternate_ends):
        idx = text.find(marker, body_start)
        while idx >= 0:
            quoted = False
            if fmt.span.quote:
                quoted = tool_format._inside_string(
                    text[body_start:idx], pythonic=fmt.span.quote == "pythonic"
                )
            if not quoted:
                ends.append((idx, marker))
                break
            idx = text.find(marker, idx + len(marker))
    if not ends:
        return None
    idx, marker = min(ends)
    return idx, idx + len(marker)


@pytest.mark.parametrize("quote", ["string", "pythonic"])
@pytest.mark.parametrize("seed", range(20))
def test_incremental_span_end_equals_a_scan_from_scratch(seed, quote):
    rng = np.random.default_rng(seed)
    fmt = ToolFormat(
        name="t",
        start="<c>",
        end="</c>",
        alternate_ends=("<end>",) if seed % 2 else (),
        parse=lambda body, tools: [],
    )
    object.__setattr__(fmt, "span", SpanRule(quote=quote))
    pieces = [
        "</c>",
        "<end>",
        '"',
        "'",
        "'''",
        "\\",
        "\\\\",
        "a",
        " ",
        '\\"',
        "x</",
        "c>",
        "<",
        "e",
        "nd>",
    ]
    text = "<c>"
    memo: dict = {}
    for _ in range(120):
        text += "".join(rng.choice(pieces, size=int(rng.integers(1, 4))))
        got = tool_format._span_end(text, fmt, 3, memo)
        assert got == _reference_span_end(text, fmt, 3), (text, got)
        if got is not None:  # the streamer consumes the block here
            text, memo = "<c>", {}
