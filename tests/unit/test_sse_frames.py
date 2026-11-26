"""The one SSE frame decoder (yunshu_engine/sse_frames.py) and the guard that nothing else splits SSE bytes."""

import asyncio
import pathlib
import re

from yunshu_engine.sse_frames import SSEFramer, iter_json_events

ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway"


def test_framer_partial_crlf_comment_and_raw():
    f = SSEFramer()
    assert f.feed(b"event: a\r\ndata: 1") == []
    out = f.feed(b"\r\n\r\n: yunshu-x 1\n\ndata: [DONE]\n\n")
    assert [(x.event, x.data, x.comments) for x in out] == [
        ("a", "1", []),
        (None, "", ["yunshu-x 1"]),
        (None, "[DONE]", []),
    ]
    assert out[0].raw == b"event: a\ndata: 1\n\n"
    f.feed(b"data: tail")
    assert f.finish().raw == b"data: tail" and f.finish() is None


def test_iter_json_events_names_comments_and_filters():
    async def body():
        for c in (
            b'data: {"type": "x.y"}\n\n: hb\n\nda',
            b"ta: [1]\n\ndata: [DONE]\n\n",
        ):
            yield c

    async def run(**kw):
        return [e async for e in iter_json_events(body(), **kw)]

    assert asyncio.run(run()) == [
        ("x.y", {"type": "x.y"}),
        ("__comment__", ": hb"),
        ("", [1]),
    ]
    assert asyncio.run(run(dicts_only=True)) == [
        ("x.y", {"type": "x.y"}),
        ("__comment__", ": hb"),
    ]


def test_nothing_else_splits_sse_frames():
    """Only sse_frames.py splits on a blank line / reads ``data:`` lines off wire bytes."""
    pat = re.compile(r'split\(\s*b?"\\n\\n"|\b(?:ln|line)\.startswith\(\s*b?"data:')
    hits = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*.py")
        if p.name != "sse_frames.py" and pat.search(p.read_text())
    ]
    assert hits == [], hits
