"""A request that answers without thinking but keeps the prompt prefix of a thinking conversation.

Some templates (Qwen3.8) change their system message with ``enable_thinking``, so rendering a whole conversation
with thinking off shares no prefix with the thinking-on turns the cache already holds. ``answer_now`` renders the
conversation exactly as the default mode does and swaps only the generation prompt for the thinking-off one.

Under the thinking-on system message the model still reasons in prose after an empty think block (27B on a 23K-token
summary: 2048 tokens of reasoning, no answer), so the flag may carry ``prefill``: text that opens the answer and ends the
prompt, which the reply then continues."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

KEY = "yunshu_answer_now"


def split(extra: dict | None) -> tuple[dict | None, dict | None]:
    """``(template extra without the flag, the flag's value)``."""
    if not extra or KEY not in extra:
        return extra, None
    rest = {k: v for k, v in extra.items() if k != KEY}
    return rest or None, extra[KEY] or None


def resolve(
    extra: dict | None, thinking: bool | None, default_thinking: bool | None = None
) -> tuple[dict | None, bool | None]:
    """At request time: the prefix is rendered with the mode the conversation's own turns used (the flag's
    ``prefix_thinking`` when the caller knows it, else the engine default, ``default_thinking``), and generation
    then runs thinking off."""
    if not extra or not extra.get(KEY):
        return extra, thinking
    flag = extra[KEY] if isinstance(extra[KEY], dict) else {}
    return {**extra, KEY: {"prefix_thinking": default_thinking, **flag}}, False


def render(render_fn: Callable[..., str], kwargs: dict, flag: dict) -> str:
    """``render_fn(**kw)`` renders the template; ``kwargs`` is the thinking-off call."""
    base = {
        k: v
        for k, v in kwargs.items()
        if k not in ("enable_thinking", "add_generation_prompt")
    }
    off = render_fn(**base, enable_thinking=False, add_generation_prompt=True)
    off_base = render_fn(**base, enable_thinking=False, add_generation_prompt=False)
    prefix_thinking: Any = flag.get("prefix_thinking")
    pre_kw = dict(base)
    if prefix_thinking is not None:
        pre_kw["enable_thinking"] = prefix_thinking
    if not off.startswith(off_base):
        return off
    tail = off[len(off_base) :] + str(flag.get("prefill") or "")
    return render_fn(**pre_kw, add_generation_prompt=False) + tail
