"""realtime tool-call/think history, completions suffix, Anthropic tool_choice.

(HIGH): realtime stored raw full_text (with <tool_call> markup) as the assistant message
  on a tool-calling turn → markup leaked into the next turn's prompt + duplicate assistant
  turn. Store the markup-stripped text (empty → _build_messages skips the message).
(HIGH): completions appended req.suffix to choices[].text — but `suffix` is FIM context,
  never returned. Stop appending (no FIM engine support).
Anthropic forced tool_choice {"type":"tool","name":X} was never enforced post-generation
  (parity gap with chat's _enforce_tool_choice). Drop wrong-named/surplus calls.
realtime streaming never separated reasoning → <think> leaked into stored history.
  Strip it.
"""

from __future__ import annotations

import inspect


def test_completions_no_suffix_append():
    from yunshu_gateway.routers import completions

    src = inspect.getsource(completions)
    # the wrong appends are gone
    assert "text = text + req.suffix" not in src
    assert "text=req.suffix," not in src


def test_anthropic_streamer_threads_forced_name_and_none_cleanup():
    from yunshu_gateway.routers import anthropic

    src = inspect.getsource(anthropic)
    assert "forced_tool_name=_forced_name" in src
    assert "allow_parallel=_allow_parallel" in src
    # none-cleanup: under suppression the streamer still strips the markup and drops the calls
    assert "drop_tool_calls=suppress" in src
    # forced name / parallel cap are the streamer's (tests/unit/test_tool_streamer_tool_choice.py)
