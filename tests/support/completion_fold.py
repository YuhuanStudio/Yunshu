"""Fold a completion's logprobs through the real encoder + body (what the non-stream body is)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from yunshu_gateway.wire.encoders.completions import CompletionBody, CompletionsEncoder
from yunshu_gateway.wire.events import Event


def fold_logprobs(
    state: dict,
    tokenizer: Any,
    top_logprobs: int | None = None,
    echo: bool = False,
    prompt: str = "",
) -> dict | None:
    """The ``logprobs`` object of a choice the engine answered with ``state`` (``logprobs`` and
    ``prompt_logprobs`` keys): one start event carrying the prompt logprobs, one text event carrying
    the completion's."""
    enc = CompletionsEncoder(
        completion_id="cmpl-test",
        model="m",
        prompt=prompt,
        echo=echo,
        logprobs=1,
        top_logprobs=top_logprobs,
        echo_prompt_logprobs=echo,
        tokenizer=tokenizer,
    )
    body = CompletionBody(prompt_len=len(prompt) if echo else 0)
    out = SimpleNamespace(prompt_logprobs=state.get("prompt_logprobs"))
    for ev in (
        Event("start", output=out),
        Event("text", "x", state.get("logprobs"), output=out),
    ):
        for chunk in enc.feed(ev):
            body.add(chunk)
    return body.logprobs
