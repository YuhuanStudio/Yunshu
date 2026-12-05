# Upstream (derived): Qwen/Qwen4-35B-A3B (Apache-2.0) encoding_qwen4.py, qwen4_detector.py (vendored encoder in _vendor/qwen4; see vendor.json)
"""The official Qwen4 chat protocol as the family's chat encoder.

The release ships no Jinja template the model was trained with (the ``tokenizer-compat/chat_template.jinja`` is documented
by its authors as a compatibility approximation: no tool-result reordering of media runs, no anti-injection, dict-only tool
arguments). Its own renderer is Python (``encoding_qwen4.Qwen4ChatEncoder``, vendored unchanged in ``_vendor/qwen4``): this module
renders a request's messages with it as a string, so the engine's normal tokenization, prefix cache and templates probes see
one prompt text. ``install`` puts it on the tokenizer in place of any shipped template (the official compat one included).

Thinking controls follow the encoder's table: ``enable_thinking`` false is effort ``off`` (the empty think block is pre-filled);
otherwise the effort is the request's ``reasoning_effort`` mapped onto the four rungs the protocol states (``off`` ``low``
``high`` ``xhigh``), default ``high``; the generation prompt ends with the open ``<think>`` so the model chooses to reason.
"""

from __future__ import annotations

import copy

from ..._vendor.qwen4 import encoding as ref

# the OpenAI rungs and aliases onto the protocol's four
EFFORT = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
# Metadata for Yunshu's template / format detection (model card, chat profile); rendering uses the callable.
# (the tool block is the one the protocol teaches: mlx-vlm picks the qwen3_coder parser from "<tool_call>\n<function=")
TEMPLATE_MARKERS = (
    "{{ tools }} {% if reasoning_effort not in ('xhigh', 'high', 'low') %} tool_calls "
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call> "
    "<think> enable_thinking is undefined or enable_thinking is true"
)
CARD_TEMPLATE = TEMPLATE_MARKERS

_ENCODER: ref.Qwen4ChatEncoder | None = None


class _NoTokenizer:
    """The encoder renders strings without a tokenizer; the token-level entry points are never used here."""

    def tokenize_segment(self, text, *, allow_special=False):
        raise NotImplementedError("the engine tokenizes the rendered text")

    def decode(self, token_ids, **kwargs):
        raise NotImplementedError("the engine decodes with its own tokenizer")


def _encoder() -> ref.Qwen4ChatEncoder:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = ref.Qwen4ChatEncoder(_NoTokenizer())
    return _ENCODER


def render(
    messages,
    *,
    enable_thinking=None,
    add_generation_prompt=False,
    continue_final_message=False,
    tools=None,
    reasoning_effort=None,
    preserve_thinking=None,
    **kwargs,
):
    """The prompt text of ``messages`` (OpenAI-shaped, ``tools`` optional) under the official protocol."""
    if add_generation_prompt and continue_final_message:
        raise ValueError("Conflicting generation/continuation controls")
    effort = None
    if reasoning_effort is not None:
        if reasoning_effort not in EFFORT:
            raise ValueError(
                f"unsupported reasoning_effort {reasoning_effort!r}; expected one of {sorted(EFFORT)}"
            )
        effort = EFFORT[reasoning_effort]
    thinking = enable_thinking
    if thinking is False:
        # off, whatever the effort field says (the encoder refuses the pair)
        effort = None
    elif effort is not None:
        thinking = None  # the effort alone decides
    text = _encoder().render_string(
        copy.deepcopy(list(messages)),
        tools or None,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=thinking,
        reasoning_effort=effort,
        preserve_thinking=preserve_thinking,
    )
    if continue_final_message:
        tail = ref.IM_END + "\n"
        if (
            not messages
            or messages[-1].get("role") != "assistant"
            or not text.endswith(tail)
        ):
            raise ValueError(
                "continue_final_message needs the conversation to end with an assistant message"
            )
        return text[: -len(tail)]
    return text


def install(tokenizer, processor=None):
    """Make ``render`` the tokenizer's chat template (the family's own encoder replaces a shipped compatibility template)."""
    tokenizer._chat_template = render
    tokenizer._thinking_kwarg = "enable_thinking"
    tokenizer.has_chat_template = True
    tokenizer.chat_template = TEMPLATE_MARKERS
    # the processor keeps its own (callable) Hugging Face tokenizer: the engine renders the prompt text with the tokenizer's
    # template and hands the processor only the text and the media
    return True
