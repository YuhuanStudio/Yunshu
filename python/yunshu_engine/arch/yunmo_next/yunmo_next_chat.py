"""The Yunmo-Next chat protocol as the family's chat encoder.

The release ships no chat template (``tokenizer_config.json`` has none); README §Prompt format and
``code/yunmo_next/chat.py`` define the protocol:

    <|bos|><|start|>system<|channel|>analysis<|message|>{effort}<|end|>
    <|start|>user<|channel|>analysis<|message|>{question}<|end|>
    <|start|>assistant<|channel|>final<|message|>{answer}<|return|>

With reasoning the assistant first writes ``<|start|>assistant<|channel|>analysis<|message|>{thinking}<|end|>``. Without an
encoder the engine fell back to a generic "User:/Assistant:" template and the model ran off protocol (12-15 probe: invented
turns, ``<|return|>`` printed as text, wrong arithmetic). ``<|return|>`` and ``<|call|>`` are stop tokens.

Effort line: the release's default is ``推理強度：無`` (no reasoning). ``reasoning_effort`` / ``enable_thinking`` pick
``推理強度：低 / 中 / 高`` and open the analysis channel. A caller's own system message follows the effort line in the same
system block.
"""

from __future__ import annotations

EFFORT = {
    "none": "無",
    "off": "無",
    "minimal": "低",
    "low": "低",
    "medium": "中",
    "high": "高",
    "xhigh": "高",
    "max": "高",
}
TEMPLATE_MARKERS = (
    "{{ reasoning_effort }} "
    "<|start|>system<|channel|>analysis<|message|>推理強度：{effort}<|end|>"
)
CARD_TEMPLATE = TEMPLATE_MARKERS
# <|return|> ends a final answer, <|call|> a tool call; <|end|> also closes the reasoning message, so it is not a stop
STOP_TOKENS = ("<|return|>", "<|call|>")


def message_frame():
    """The output frame: Harmony-style channel headers, ``analysis`` is reasoning and ``final`` the answer (the engine resolves the tokens)."""
    from yunshu_engine.chat_profile import MessageFrame

    return MessageFrame(
        header="<|start|>",
        kinds={},
        close="<|end|>",
        channel="<|channel|>",
        message="<|message|>",
        labels={"analysis": "reasoning_content", "final": "content"},
    )


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        p.get("text", "")
        for p in content
        if isinstance(p, dict) and p.get("type") in ("text", "input_text")
    )


def _block(role: str, channel: str, text: str, end: str = "<|end|>") -> str:
    return f"<|start|>{role}<|channel|>{channel}<|message|>{text}{end}"


def render(
    messages,
    *,
    enable_thinking=None,
    add_generation_prompt=False,
    continue_final_message=False,
    tools=None,
    reasoning_effort=None,
    **kwargs,
):
    """The prompt text of ``messages`` (OpenAI-shaped) under the Yunmo-Next protocol."""
    if add_generation_prompt and continue_final_message:
        raise ValueError("Conflicting generation/continuation controls")
    if reasoning_effort is not None and reasoning_effort not in EFFORT:
        raise ValueError(
            f"unsupported reasoning_effort {reasoning_effort!r}; expected one of {sorted(EFFORT)}"
        )
    level = EFFORT.get(reasoning_effort or "")
    if level is None:
        level = "中" if enable_thinking is True else "無"
    # the tokenizer wrapper fills an absent enable_thinking with False for a template that has no think tag, so a False
    # beside an explicit effort is that default: the effort decides ("none" / "minimal" arrive as enable_thinking=False alone)
    if enable_thinking is False and reasoning_effort is None:
        level = "無"
    system_extra = [
        _text(m.get("content"))
        for m in messages
        if m.get("role") in ("system", "developer")
    ]
    system = f"推理強度：{level}" + "".join(f"\n{s}" for s in system_extra if s)
    out = ["<|bos|>", _block("system", "analysis", system)]
    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            continue
        text = _text(m.get("content"))
        if role == "user":
            out.append(_block("user", "analysis", text))
        elif role == "tool":
            out.append(_block("tool", "analysis", text))
        elif role == "assistant":
            thinking = m.get("reasoning_content") or m.get("reasoning")
            if thinking:
                out.append(_block("assistant", "analysis", _text(thinking)))
            out.append(_block("assistant", "final", text, "<|return|>"))
    if continue_final_message:
        if (
            not messages
            or messages[-1].get("role") != "assistant"
            or not out[-1].endswith("<|return|>")
        ):
            raise ValueError(
                "continue_final_message needs the conversation to end with an assistant message"
            )
        out[-1] = out[-1][: -len("<|return|>")]
    elif add_generation_prompt:
        channel = "final" if level == "無" else "analysis"
        out.append(f"<|start|>assistant<|channel|>{channel}<|message|>")
    return "".join(out)


def install(tokenizer, processor=None):
    """Make ``render`` the tokenizer's chat template (the release ships none); the engine adds ``STOP_TOKENS`` to its stop set."""
    tokenizer._chat_template = render
    tokenizer._thinking_kwarg = "enable_thinking"
    tokenizer.has_chat_template = True
    tokenizer._yunshu_message_frame = message_frame()
    tokenizer.chat_template = TEMPLATE_MARKERS
    return True
