"""Context budget: the refusals and reports of a prompt that does not fit.

Serving rejects a prompt that fills the window (``reject_overlong_prompt``) and a prompt that renders to
zero tokens (``require_non_empty_prompt``); the gateway raises both as client errors. ``publish_report`` /
``removal_report`` carry the context-policy report of the Responses API ``truncation: "auto"`` to the request.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)


class ContextBudgetError(ValueError):
    """The protected messages plus the latest user turn exceed the budget."""


class EmptyPromptError(ValueError):
    """The request renders to zero prompt tokens (nothing to condition generation on)."""


class TemplateRefusalError(ValueError):
    """The chat template rejected the messages (its own ``raise_exception``): a client error that carries its words."""

    # opens the message, so that an engine error event, which carries the text alone, is still known as a refusal
    prefix = "The model's chat template refused the request: "


def require_non_empty_prompt(prompt_tokens) -> None:
    """Refuse a zero-token prompt before any generation state is built (every serving path)."""
    if not prompt_tokens:
        from . import engagement

        engagement.count("empty_prompt_refusal")
        raise EmptyPromptError("empty prompt: the request renders to zero tokens")


def reject_overlong_prompt(prompt_tokens: int, max_ctx: int) -> None:
    """Refuse a prompt that fills the model's context window.

    Cutting the token stream from the left would silently drop the system
    prompt and tool structure; the request fails with the same error as an
    over-budget message list instead.
    """
    if max_ctx > 0 and prompt_tokens >= max_ctx:
        raise ContextBudgetError(
            f"Prompt is {prompt_tokens} tokens but the context window is "
            f"{max_ctx}; it cannot be shortened without dropping the system "
            f"prompt or tool structure"
        )


def publish_report(report: dict) -> None:
    """Attach a context-policy report to the request being served (a no-op outside one)."""
    logger.info("context policy applied: %s", report)
    from .request_tracker import current_request_info

    info: Any = current_request_info.get()
    if info is not None:
        try:
            info.context_policy = report
        except Exception:
            logger.debug("context policy report not attached", exc_info=True)


def removal_report(
    policy: str,
    before: list[dict],
    after: list[dict],
    tokens_before: int,
    tokens_after: int,
    budget_tokens: int,
) -> dict:
    """The report of the Responses API's ``truncation: "auto"`` policy."""
    roles_before = Counter(str(m.get("role")) for m in before)
    roles_after = Counter(str(m.get("role")) for m in after)
    return {
        "policy": policy,
        "budget_tokens": budget_tokens,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_removed": tokens_before - tokens_after,
        "messages_before": len(before),
        "messages_after": len(after),
        "messages_removed": len(before) - len(after),
        "messages_summarized": 0,
        "removed_roles": {
            r: n - roles_after.get(r, 0)
            for r, n in roles_before.items()
            if n > roles_after.get(r, 0)
        },
        "cannot_fit": tokens_after > budget_tokens,
    }
