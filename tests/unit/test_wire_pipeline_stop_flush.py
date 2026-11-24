"""revmerge2 #4: Anthropic's gateway-side stop scan also sees the text a tool streamer releases at
the end of the stream (it held it back until it knew it was not a call)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from yunshu_gateway.wire.pipeline import OutputEvents


class _HoldingStreamer:
    """Swallows every token and gives the text back on flush."""

    def __init__(self):
        self.buf = ""

    def process_token(self, text):
        self.buf += text
        return []

    def flush(self):
        return [SimpleNamespace(text=self.buf, tool_call_start=None)]


def _out(text, n, finish=None):
    return SimpleNamespace(
        token_text=text,
        finish_reason=finish,
        error=None,
        prompt_tokens=3,
        completion_tokens=n,
        reasoning_tokens=0,
        cached_tokens=0,
        current_state=None,
        logprobs=None,
    )


def test_flushed_text_is_cut_at_a_stop_sequence():
    async def stream():
        yield _out("one ", 1)
        yield _out("STOP two", 2, "stop")

    async def run():
        ev = OutputEvents(
            stream(), tool_streamer=_HoldingStreamer(), scan_stop=["STOP"]
        )
        return [e async for e in ev], ev.state

    events, state = asyncio.run(run())
    text = "".join(e.text for e in events if e.kind == "text")
    assert text == "one "
    assert state.matched_stop == "STOP"
