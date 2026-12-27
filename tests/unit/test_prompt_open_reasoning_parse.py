"""An output cut before its prompt-opened thought closes is never an answer.

The caller supplies actual rendered-prompt state; model names cannot decide
this, because the same checkpoint also supports thinking off.
"""

import pytest

from yunshu_engine.reasoning_parser import get_reasoning_parser
from yunshu_gateway.streaming import extract_thinking


@pytest.mark.parametrize(
    "model",
    [
        "Qwen3.8-27B",
        "DeepSeek-R1",
        "GLM-5.3",
        "gemma-4-e4b-it",
        "Mistral-Small",
        "MiniMax-M2",
        "Kimi-K2.6",
        "gpt-oss-20b",
        "unknown",
    ],
)
def test_a_missing_close_obeys_prompt_state_on_every_byte_cut(model):
    text = "思考😀 still thinking"
    raw = text.encode()
    for cut in range(len(raw) + 1):
        # Terminal cuts inside a UTF-8 character have not emitted that character.
        prefix = raw[:cut].decode("utf-8", errors="ignore").strip()
        parsed = get_reasoning_parser(model).parse(prefix, prompt_opens_think=True)
        assert (parsed.reasoning or "", parsed.content) == (prefix, "")
        assert extract_thinking(prefix, model, prompt_opens_think=True) == (prefix, "")
    assert extract_thinking(text, model, prompt_opens_think=False) == ("", text)
