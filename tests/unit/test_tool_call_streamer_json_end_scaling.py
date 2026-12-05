"""A JSON-ended tool call (Mistral [TOOL_CALLS]) is re-parsed only when a closing bracket arrives."""

import json

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
]


def _run(n, monkeypatch):
    calls = [0]
    real = json.JSONDecoder.raw_decode

    def counting(self, s, idx=0):
        calls[0] += 1
        return real(self, s, idx)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", counting)
    s = ToolCallStreamer((tf._upstream("mistral"),), tools=TOOLS)
    text = '[TOOL_CALLS][{"name":"f","arguments":{"x":"' + "ab" * n + '"}}]'
    out = []
    for i in range(0, len(text), 2):  # one token per two characters
        out += s.process_token(text[i : i + 2])
    out += s.flush()
    monkeypatch.undo()
    done = [o.tool_call for o in out if o.tool_call]
    return calls[0], done


@pytest.mark.parametrize("n", [200, 800, 3200])  # n / 4n / 16n argument tokens
def test_parse_attempts_do_not_grow_with_the_arguments(monkeypatch, n):
    attempts, done = _run(n, monkeypatch)
    assert len(done) == 1 and json.loads(done[0].arguments) == {"x": "ab" * n}
    assert attempts <= 8  # old: one failed raw_decode of the growing body per token
