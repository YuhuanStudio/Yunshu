"""Chat Completions dialect rules that need no router state: structured-output validation of a finished
reply, the forced-tool prefill, and the 422 / SSE error shapes for an invalid structured output."""

from __future__ import annotations

import json
import logging
from typing import Any

from .parsers.openai_chat import ChatCompletionRequest
from .parsers.openai_messages import ToolChoiceFunction
from .parsers.tool_schema import tools_conflict_with_schema

logger = logging.getLogger(__name__)


def json_output_error_logged(content: str, schema: dict | str | None) -> str | None:
    """Reject a completed VLM JSON response that did not meet its contract.

    The decoder masks make a violation impossible for an exact grammar; if one still
    happens it is logged and returned (the caller answers 422 with
    ``x_yunshu.validation``), never passed through silently.
    """
    error = json_output_error(content, schema)
    if error:
        logger.warning("structured output failed final validation: %s", error[:300])
    return error


def validation_extension(error: str) -> dict:
    return {"validation": {"valid": False, "error": error}}


def json_output_error(content: str, schema: dict | str | None) -> str | None:
    if schema is None or (
        isinstance(schema, dict) and schema.get("type") in ("regex", "choice", "cfg")
    ):
        return None
    try:
        value = json.loads(content)
    except (TypeError, ValueError) as exc:
        return f"Generated content is not valid JSON: {exc}"
    if schema == "json_object":
        return (
            None
            if isinstance(value, dict)
            else "Generated content is not a JSON object"
        )
    if isinstance(schema, dict):
        from jsonschema import Draft202012Validator

        try:
            Draft202012Validator(schema).validate(value)
        except Exception as exc:
            return f"Generated JSON does not match response_format schema: {exc.message if hasattr(exc, 'message') else exc}"
    return None


def tool_schema_conflict(
    req: ChatCompletionRequest, json_schema: dict | str | None
) -> bool:
    """Whether VLM cannot preserve both the tool and output-format contracts."""
    return tools_conflict_with_schema(req.tools, req.tool_choice, json_schema)












def tool_choice_prefill(tool_choice: str | ToolChoiceFunction | None) -> str:
    """Return the assistant-turn PREFILL that structurally commits the model to a
    tool call for a forced tool_choice, or "" when no prefill applies.

    `inject_tool_system_prompt` only ADVISES the model ("You MUST call the tool…"),
    which it can ignore by emitting plain text — and "required"/named-forced then can't
    be honored post-hoc (we can't fabricate tool arguments). Prefilling the opening
    tool-call marker onto the assistant turn (via continue_final_message in the engine's
    chat template) makes the model CONTINUE a tool call at generation time instead.
    Uses the documented `<tool_call>{"name": …, "arguments": …}</tool_call>` format that
    `inject_tool_system_prompt` already instructs the model to emit.

    - "required"               → '<tool_call>\\n'  (model completes name + arguments)
    - {"name": "X"} (forced)   → '<tool_call>\\n{"name": "X", "arguments": {'  (args only)
    - "auto" / "none" / None    → ""  (no prefill — unchanged behavior)
    """
    if isinstance(tool_choice, ToolChoiceFunction):
        # json.dumps the name so an exotic tool name can't break the JSON shape.
        return (
            '<tool_call>\n{"name": '
            + json.dumps(tool_choice.function.name)
            + ', "arguments": {'
        )
    if tool_choice == "required":
        return "<tool_call>\n"
    return ""


def append_tool_prefill(
    messages: list[dict], prefill: str, engine: Any = None
) -> list[dict]:
    """Append the tool-call PREFILL onto a trailing assistant turn so the engine's
    chat template keeps the assistant turn OPEN (continue_final_message) and the model
    generates a continuation of the tool-call markup. No-op when prefill is empty.

    If the last message is already an assistant string turn (e.g. a client-supplied
    prefill), the marker is appended to it; otherwise a fresh assistant turn is added.
    Returns a new list — the input is not mutated."""
    if not prefill:
        return messages
    if engine is not None:
        from ..usage_shapes import note_prefill

        note_prefill(getattr(engine, "_tokenizer", None), prefill)
    messages = list(messages)
    last = messages[-1] if messages else None
    if (
        last is not None
        and last.get("role") == "assistant"
        and isinstance(last.get("content"), str)
    ):
        last = dict(last)
        last["content"] = last["content"] + prefill
        messages[-1] = last
    else:
        messages.append({"role": "assistant", "content": prefill})
    return messages


class InvalidStructuredOutputError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def invalid_output_sse(validation_error: str) -> str:
    return (
        "data: "
        + json.dumps(
            {
                "error": {
                    "message": validation_error,
                    "type": "invalid_structured_output",
                },
                "x_yunshu": validation_extension(validation_error),
            }
        )
        + "\n\n"
    )
