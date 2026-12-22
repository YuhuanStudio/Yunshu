"""Chat Completions dialect rules that need no router state: structured-output validation of a finished
reply, the forced-tool prefill, and the 422 / SSE error shapes for an invalid structured output."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from .parsers.openai_chat import ChatCompletionRequest
from .parsers.openai_messages import ToolChoiceFunction, ToolDefinition
from .parsers.tool_schema import tools_conflict_with_schema

if TYPE_CHECKING:
    from yunshu_engine.engine_protocols import GatewayEngine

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


# The cheap prompt-size bound may clamp a default max_tokens only while it still leaves this much
# room for the answer; a smaller window/larger prompt pays the exact encode instead.
_BOUND_CLAMP_MIN_ROOM = 32768


def bound_clamp_room(req: ChatCompletionRequest) -> int:
    """Room the answer needs for the cheap prompt-size bound to be trusted: the requested max_tokens, capped."""
    return min(req.effective_max_tokens() or 0, _BOUND_CLAMP_MIN_ROOM)


def apply_token_budget(
    req: ChatCompletionRequest, prompt_tokens: int, engine, basis: str = "exact"
) -> None:
    """Clamp ``max_tokens`` / ``thinking_budget`` to the room the prompt leaves in the context
    window (reported in ``x_yunshu.budget``, with ``prompt_tokens_basis`` when ``prompt_tokens``
    is an upper bound rather than a tokenizer count); a request that fits is untouched."""
    from ..token_budget import plan_for_engine

    budget = plan_for_engine(
        prompt_tokens,
        req.effective_max_tokens(),
        req.thinking_budget,
        req.model,
        engine,
        source=req.max_tokens_source(),
        basis=basis,
    )
    if budget is None or not budget.clamped:
        return
    if req.max_completion_tokens is not None:
        req.max_completion_tokens = budget.max_tokens_granted
    else:
        req.max_tokens = budget.max_tokens_granted
    req.thinking_budget = budget.thinking_budget_granted


async def try_execute_mcp_tools(
    tool_calls: list[dict],
    mcp_mgr: Any,
) -> list[dict]:
    """Execute MCP tool calls and return results list.

    For each extracted tool call, checks if it matches an MCP tool
    (via the MCPClientManager). If so, executes the tool call and
    appends the result. Non-MCP tools are skipped.

    Returns a list of {"tool_call_id": str, "output": str} dicts
    for each executed MCP tool call.
    """
    results: list[dict] = []
    if mcp_mgr is None or not tool_calls:
        return results

    for tc in tool_calls:
        name = tc.get("name", "")
        arguments = tc.get("arguments", {})
        if isinstance(arguments, str):
            try:
                import json as _json

                arguments = _json.loads(arguments)
            except Exception:
                logger.debug("operation failed", exc_info=True)
                arguments = {}

        try:
            result = await mcp_mgr.call_tool(name, arguments)
            results.append(
                {
                    "tool_call_id": tc.get("id", ""),
                    "output": json.dumps(result)
                    if not isinstance(result, str)
                    else result,
                }
            )
            logger.info("MCP tool executed: %s", name)
        except KeyError:
            # Not an MCP tool — skip (client-side tool)
            pass
        except Exception as e:
            logger.warning("MCP tool execution failed for %s: %s", name, e)
            results.append(
                {
                    "tool_call_id": tc.get("id", ""),
                    "output": json.dumps({"error": str(e)}),
                }
            )

    return results


def vlm_tool_plan(req, engine: GatewayEngine, messages: list[dict]):
    """Return ``(messages, native_tools)`` for a VLM request with tools.

    Native (definitions passed to the engine's chat template, messages
    untouched) when the template renders tools and tool_choice is auto/None, or
    a forced choice (the tool-call grammar always enforces it);
    otherwise the generic injected tool system prompt, as before."""
    if not req.tools:
        return messages, None
    forced_by_grammar = req.tool_choice not in (None, "auto", "none")
    if (req.tool_choice in (None, "auto") or forced_by_grammar) and vlm_renders_tools(
        engine
    ):
        return messages, [t.model_dump() for t in req.tools]
    return (
        inject_tool_system_prompt(
            messages, req.tools, req.tool_choice, req.parallel_tool_calls
        ),
        None,
    )


def _leading_system_index(messages: list) -> int | None:
    """The system message the prompt starts with; a later one is a note and stays as it is."""
    return 0 if messages and messages[0].get("role") == "system" else None


def inject_tool_system_prompt(
    messages: list[dict],
    tools: list[ToolDefinition],
    tool_choice: str | ToolChoiceFunction | None = None,
    parallel_tool_calls: bool = True,
    engine=None,
) -> list[dict]:
    """Inject tool definitions into the system prompt.

    For models without native tool calling, we inject tool descriptions
    into the system message so the model can generate tool calls.

    Supports tool_choice:
    - "auto" (default): model decides whether to call tools
    - "none": tools provided but model must NOT call them
    - {"type": "function", "function": {"name": "..."}}: force specific tool
    """
    if not tools:
        return messages

    # tool_choice="none": inject minimal info so model knows tools exist
    # but is instructed NOT to call them
    if tool_choice == "none":
        tool_prompt = (
            "You have access to tools, but you must NOT call any tools in this response. "
            "Respond to the user directly using your own knowledge.\n"
        )
        messages = list(messages)
        system_idx = _leading_system_index(messages)
        if system_idx is not None:
            existing = messages[system_idx].get("content", "")
            messages[system_idx]["content"] = f"{existing}\n\n{tool_prompt}"
        else:
            messages.insert(0, {"role": "system", "content": tool_prompt})
        return messages

    tool_descriptions = []
    for tool in tools:
        func = tool.function
        desc: dict[str, Any] = {
            "name": func.name,
            "description": func.description or "",
        }
        if func.parameters:
            desc["parameters"] = func.parameters
        tool_descriptions.append(desc)

    tool_prompt = (
        "You have access to the following tools. When you need to call a tool, "
        "output a tool call in the following format:\n"
        '<tool_call>{"name": "function_name", "arguments": {...}}</tool_call>\n\n'
    )
    if not parallel_tool_calls:
        tool_prompt += "You MUST make only ONE tool call per response.\n\n"
    tool_prompt += "Available tools:\n"
    for td in tool_descriptions:
        tool_prompt += f"- {td['name']}: {td['description']}\n"
        if "parameters" in td:
            tool_prompt += f"  Parameters: {td['parameters']}\n"

    # tool_choice = specific function: instruct model to call that tool
    # The explicit `<tool_call>{...}</tool_call>` shape is the ``yunshu_json``
    # tool format (yunshu_engine.tool_format), which every model's parse tries.
    _tool_format_example = '\nFormat: <tool_call>{"name": "<tool_name>", "arguments": {<args_json>}}</tool_call>'
    if isinstance(tool_choice, ToolChoiceFunction):
        forced_name = tool_choice.function.name
        tool_prompt += (
            f"\nYou MUST call the tool '{forced_name}'. "
            f"Do not respond with text — only output a tool call."
            f"{_tool_format_example}\n"
        )
    elif tool_choice == "auto" or tool_choice is None:
        tool_prompt += (
            "\nDecide whether to call a tool based on the user's request. "
            "If you can answer directly, do so. If you need a tool, use it."
            f"{_tool_format_example}\n"
        )
    elif tool_choice == "required":
        tool_prompt += (
            "\nYou MUST call at least one of the provided tools. "
            "Do NOT respond with only text — use a tool."
            f"{_tool_format_example}\n"
        )

    messages = list(messages)  # copy

    # Find existing system message and append
    system_idx = _leading_system_index(messages)

    if system_idx is not None:
        existing = messages[system_idx].get("content", "")
        messages[system_idx]["content"] = f"{existing}\n\n{tool_prompt}"
    else:
        messages.insert(0, {"role": "system", "content": tool_prompt})

    return messages


def vlm_renders_tools(engine: GatewayEngine) -> bool:
    """True when ``engine`` accepts ``tools=`` and its chat template renders
    them natively (Engine.supports_native_tools)."""
    check = getattr(engine, "supports_native_tools", None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        logger.debug("native tool support check failed", exc_info=True)
        return False
