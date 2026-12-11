"""One rule for tools combined with structured output, shared by every protocol's request parser."""

from __future__ import annotations

from typing import Any


def conflict_message(
    tools: Any = None, tool_choice: Any = None, json_schema: Any = None
) -> str:
    reason = conflict_reason(tools, tool_choice, json_schema)
    return f"tool calls and response_format / grammar cannot be combined: {reason}"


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
    """Whether the engine cannot hold the tool and output-format contracts together.

    Both are allowed (OpenAI and Anthropic references): a forced tool_choice makes the reply a tool call
    and the format does not apply to it; ``auto`` makes the reply a tool call OR a schema reply, one
    grammar (``yunshu_engine.tool_schema_union``). What is left: a forced choice next to a lazy
    structural tag, and ``auto`` with a format the union cannot express (a regex / choice / cfg grammar,
    or the in-house JSON schema engine); see :func:`conflict_reason`.
    """
    return conflict_reason(tools, tool_choice, json_schema) is not None


def conflict_reason(
    tools: Any, tool_choice: Any, json_schema: dict | str | None
) -> str | None:
    if json_schema is None or not tools:
        return None
    kind = _choice_kind(tool_choice)
    if kind == "none":
        return None
    from yunshu_engine.structural_tag import is_lazy_constraint

    if is_lazy_constraint(json_schema):
        return (
            "structural_tag cannot be combined with forced tool_choice"
            if kind == "forced"
            else None
        )
    if kind == "forced":
        return None  # the reply is the tool call; the format does not apply to it
    from yunshu_engine.tool_schema_union import unsupported_reason

    return unsupported_reason(json_schema)
