"""F18: the stop string and the exact completion count come from the engine (RequestOutput.matched_stop /
completion_tokens, which already excludes the stop string); the pipeline only carries them."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from yunshu_gateway.wire.pipeline import OutputEvents


def _out(text, n, finish=None, matched=None):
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
        stopped_by_stop_sequence=matched is not None,
        matched_stop=matched,
    )


def test_matched_stop_and_count_come_from_the_engine():
    async def stream():
        yield _out("one ", 1)
        yield _out("", 1, "stop", matched="STOP")

    async def run():
        ev = OutputEvents(stream())
        return [e async for e in ev], ev.state

    events, state = asyncio.run(run())
    assert "".join(e.text for e in events if e.kind == "text") == "one "
    assert state.matched_stop == "STOP"
    assert state.completion_tokens == 1 and state.finish_reason == "stop"
