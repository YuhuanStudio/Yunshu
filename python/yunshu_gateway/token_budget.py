"""One token budget for a request: context window = prompt + thinking + answer.

``validate_context_window`` rejects a prompt that leaves no room for an answer at all. A prompt that
fits but leaves less room than ``max_tokens`` asks for (an agent sending ``max_tokens=32000`` with a
240K-token transcript on a 262K window) used to be handed to the engine as is, and the decode ran
past the window. :func:`plan` grants what fits instead: ``max_tokens`` is clamped to the room the
prompt leaves, ``thinking_budget`` (a part of the answer's tokens) to what was granted, and the
clamp is reported in ``x_yunshu.budget`` so the client can tell why the answer is shorter than it
asked. A request that fits is untouched and reports nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

from yunshu_engine.tokens import TokenCountCache, count_message_tokens

from .memory_ledger import register_host_structure

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenBudget:
    context_window: int
    prompt_tokens: int
    max_tokens_requested: int
    max_tokens_granted: int
    thinking_budget_requested: int | None = None
    thinking_budget_granted: int | None = None
    # where max_tokens_requested came from: "request", "model_limit", "operator_cap",
    # "api_spec_default" (yunshu_engine.output_limits)
    source: str = "request"
    # how prompt_tokens was obtained: "exact" (tokenizer count) or "upper_bound" (a cheap bound
    # that over-states the prompt; the grant is then a lower bound of what an exact count grants)
    prompt_tokens_basis: str = "exact"

    @property
    def clamped(self) -> bool:
        return (
            self.max_tokens_granted < self.max_tokens_requested
            or self.thinking_budget_granted != self.thinking_budget_requested
        )

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "context_window": self.context_window,
            "prompt_tokens": self.prompt_tokens,
            "max_tokens_requested": self.max_tokens_requested,
            "max_tokens_granted": self.max_tokens_granted,
            "max_tokens_source": self.source,
        }
        if self.prompt_tokens_basis != "exact":
            out["prompt_tokens_basis"] = self.prompt_tokens_basis
        if self.max_tokens_granted < self.max_tokens_requested:
            out["clamped_by"] = "context_window"
        if self.thinking_budget_requested is not None:
            out["thinking_budget_requested"] = self.thinking_budget_requested
            out["thinking_budget_granted"] = self.thinking_budget_granted
        return out

    def publish(self) -> None:
        """Attach the report to the request being served: when the cap was clamped, or when
        it was not the client's own (so the effective max output and its source are visible).
        A no-op outside a request."""
        if not self.clamped and self.source == "request":
            return
        if self.clamped:
            logger.info("token budget clamped: %s", self.report())
        from yunshu_engine.request_tracker import current_request_info

        info: Any = current_request_info.get()
        if info is not None:
            try:
                info.budget = self.report()
            except Exception:
                logger.debug("budget report not attached", exc_info=True)


# Per-text exact counts shared by the gateway's prompt guards: an agent's history repeats
# every earlier turn, so a new request re-encodes only what it adds.
_PROMPT_COUNTS = TokenCountCache()


def _prompt_counts_probe() -> dict[str, Any]:
    return {
        "entries": len(_PROMPT_COUNTS._counts),
        "max_entries": _PROMPT_COUNTS._max_entries,
        "bytes": _PROMPT_COUNTS._text_bytes,
        "max_bytes": _PROMPT_COUNTS._max_text_bytes,
    }


register_host_structure("prompt_token_counts", _prompt_counts_probe)


def count_prompt_tokens(messages: list, tokenizer: Any, **kwargs: Any) -> int:
    """Exact prompt tokens for the context guards (same count as ``count_message_tokens``)."""
    return count_message_tokens(
        messages, tokenizer, text_counter=_PROMPT_COUNTS.count, **kwargs
    )


async def count_prompt_tokens_async(
    messages: list, tokenizer: Any, **kwargs: Any
) -> int:
    """``count_prompt_tokens`` on a worker thread: an encode of a long prompt must not stall
    the event loop, which serves every other stream."""
    return await asyncio.to_thread(count_prompt_tokens, messages, tokenizer, **kwargs)


def estimate_tools_tokens(tools: Any) -> int:
    """Cheap token estimate (about 4 characters per token, no encode) for tool definitions the
    chat template renders itself (native tools): they sit outside ``messages``, so a guard that
    counts only messages overstates the room an agent with 15-25K tokens of schemas has."""
    if not tools:
        return 0
    try:
        items = [
            t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else t
            for t in tools
        ]
        return len(json.dumps(items, ensure_ascii=False, default=str)) // 4
    except Exception:
        logger.debug("tool size estimate failed", exc_info=True)
        return 0


def no_room_message(prompt_tokens: int, context_window: int) -> str:
    """The refusal for a prompt that fills the window: one sentence the planner raises as a
    ``ValueError`` and ``streaming.validate_context_window`` raises as a 400, so the two guards
    cannot drift apart in what they refuse or in how they say it."""
    return (
        f"prompt is too long: {prompt_tokens} tokens leave no room for output; "
        f"the prompt exceeds max context window of {context_window} tokens"
    )


def plan(
    context_window: int | None,
    prompt_tokens: int,
    max_tokens: int,
    thinking_budget: int | None = None,
    source: str = "request",
    basis: str = "exact",
) -> TokenBudget | None:
    """The budget for one request; None when the window is unknown (nothing to enforce).

    Raises ``ValueError`` when the prompt leaves no room for even one token (the caller turns
    that into the same 400 as an over-long prompt)."""
    if not context_window or context_window <= 0:
        return None
    room = context_window - prompt_tokens
    if room < 1:
        raise ValueError(no_room_message(prompt_tokens, context_window))
    granted = min(max_tokens, room)
    thinking = thinking_budget
    if thinking is not None:
        thinking = min(thinking, granted)
    return TokenBudget(
        context_window=context_window,
        prompt_tokens=prompt_tokens,
        max_tokens_requested=max_tokens,
        max_tokens_granted=granted,
        thinking_budget_requested=thinking_budget,
        thinking_budget_granted=thinking,
        source=source,
        prompt_tokens_basis=basis,
    )


def plan_for_engine(
    prompt_tokens: int,
    max_tokens: int,
    thinking_budget: int | None,
    model_id: str | None,
    engine: Any,
    source: str = "request",
    basis: str = "exact",
) -> TokenBudget | None:
    """:func:`plan` with the window looked up the way ``validate_context_window`` does; an
    exhausted window is the same 400 as an over-long prompt."""
    from fastapi import HTTPException

    from .streaming import get_max_context_window

    try:
        budget = plan(
            get_max_context_window(model_id, engine, trusted_only=True),
            prompt_tokens,
            max_tokens,
            thinking_budget,
            source,
            basis,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if budget is not None:
        budget.publish()
    return budget
