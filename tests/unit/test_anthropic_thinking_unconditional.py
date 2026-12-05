"""(HIGH): anthropic.py gated thinking handling on a falsy `enable_thinking` that
the engine no longer respects — native-thinking models (Qwen3/DeepSeek-R1/GLM-Z1) emit CoT
by DEFAULT regardless of the request's thinking config. Result: NON-stream leaked
the raw <think>…</think> + entire CoT into the visible text block; streaming dropped the
reasoning tokens entirely (hit neither branch). chat.py/responses.py route reasoning
unconditionally — Anthropic was the lone outlier. Now both Anthropic paths separate/route
reasoning unconditionally (extract_thinking is a no-op without think tags).
"""

from __future__ import annotations

from yunshu_gateway.streaming import extract_thinking


def test_extract_thinking_separates_cot_premise():
    # the helper the non-stream path relies on: <think> CoT is split out of visible text
    thinking, visible = extract_thinking("<think>reasoning</think>the answer", "qwen3")
    assert "reasoning" in thinking
    assert "<think>" not in visible and visible.strip() == "the answer"


def test_nonstream_reasoning_split_not_gated_on_enable_thinking(monkeypatch):
    # the non-stream body is the fold of the stream: reasoning is routed by the engine's state,
    # never by the request's thinking switch
    from tests.support.wire_harness import Script, install

    client, _ = install(
        monkeypatch, Script(pieces=[("why", "reasoning"), ("answer", "normal")])
    )
    r = client.post(
        "/v1/messages",
        json={
            "model": "m",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    blocks = r.json()["content"]
    assert [b["type"] for b in blocks] == ["thinking", "text"], blocks
