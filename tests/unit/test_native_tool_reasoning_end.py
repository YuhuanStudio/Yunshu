"""Native tool starts end reasoning just like Qwen's <tool_call>.

vLLM's kimi_k2 and gemma4 reasoning parsers use these implicit boundaries.
The request must declare tools; a marker mentioned in thought stays thought.
"""

from types import SimpleNamespace

import pytest

from tests.support.reasoning_engine import runner_events, split_events
from yunshu_engine.engine import Engine
from yunshu_engine.tool_format import KIMI, ToolFormat

GEMMA4 = ToolFormat("gemma4", "<|tool_call>", "<tool_call|>", lambda *args: [])


@pytest.mark.parametrize("fmt", [KIMI, GEMMA4])
def test_native_marker_is_resolved_before_a_generic_token(fmt):
    engine = Engine.__new__(Engine)
    vocab = {fmt.start: 12, "<tool_call>": 13}
    engine._tokenizer = SimpleNamespace(encode=lambda text, **kw: [vocab[text]])
    engine._yunshu_tool_formats = (fmt,)
    assert engine._tool_call_marker_id() == 12
    assert engine._tool_call_marker_id() == 12


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("fmt", [KIMI, GEMMA4])
def test_the_implicit_boundary_is_request_scoped(tools, fmt):
    events = runner_events(
        ["<think>", "plan", fmt.start, "call body"],
        model="Kimi-K2.6",
        opening="<think>",
        closing="</think>",
        channel=False,
        tools=tools,
        tool_marker=fmt.start,
    )
    expected = (
        ("plan", fmt.start + "call body")
        if tools
        else ("plan" + fmt.start + "call body", "")
    )
    assert split_events(events) == expected
