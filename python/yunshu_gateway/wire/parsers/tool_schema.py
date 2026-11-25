"""One rule for tools combined with structured output, shared by every protocol's request parser."""

from __future__ import annotations

from typing import Any


def conflict_message() -> str:
    return "tool calls and response_format / grammar cannot be combined yet"


def _choice_kind(tool_choice: Any) -> str:
    """``none`` / ``forced`` / ``auto`` for the OpenAI, Responses and Anthropic spellings of tool_choice."""
    if tool_choice == "none":
        return "none"
    if tool_choice in ("required", "any"):
        return "forced"
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind == "none":
            return "none"
        if kind in ("any", "tool", "function") and (
            kind != "function" or tool_choice.get("name") or tool_choice.get("function")
        ):
            return "forced"
        if tool_choice.get("name"):
            return "forced"
    return "auto"


def tools_conflict_with_schema(
    tools: Any, tool_choice: Any, json_schema: dict | str | None
) -> bool:
    """Whether the tool and output-format contracts cannot both hold: a whole-response schema mask makes
    a tool call impossible even when the model would choose one (lazy structural tags excepted unless forced)."""
    if json_schema is None or not tools:
        return False
    kind = _choice_kind(tool_choice)
    if kind == "none":
        return False
    from yunshu_engine.structural_tag import is_lazy_constraint

    if is_lazy_constraint(json_schema):
        return kind == "forced"
    return True
