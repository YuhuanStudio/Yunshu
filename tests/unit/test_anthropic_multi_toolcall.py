"""The Anthropic streaming tool path drained the tool-call streamer's outputs
for each token with `for _tc_out in _tool_streamer.process_token(...)`, but the
`elif _tc_out.tool_call:` branch ended with a `break`. A single token can carry MORE than
one complete tool call (forced-grammar / one-shot output of
<tool_call>…</tool_call><tool_call>…</tool_call>) — the streamer emits one tool_call output
per call, so breaking after the first DROPPED every subsequent call (and trailing text) in
that token. Anthropic supports parallel tool_use blocks and the OpenAI chat path has no such
break. Fix: remove the break so the loop drains all of the token's outputs.
"""

from __future__ import annotations

from yunshu_engine.tool_call_streamer import ToolCallStreamer


def test_one_token_emits_multiple_tool_calls_premise():
    """The data the loop must not drop: one token → two complete tool_call outputs."""
    s = ToolCallStreamer()
    one_token = (
        '<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>'
        '<tool_call>{"name":"b","arguments":{"y":2}}</tool_call>'
    )
    names = [o.tool_call.name for o in s.process_token(one_token) if o.tool_call]
    assert names == ["a", "b"], f"streamer should emit both calls, got {names}"
