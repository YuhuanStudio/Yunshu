"""Explicit JSON ``null`` on an optional request parameter means "not set".

The OpenAI and Anthropic SDK types declare almost every parameter ``Optional[...]``, and LangChain, LiteLLM,
the Vercel AI SDK, Continue and Zed send ``"temperature": null`` / ``"max_tokens": null`` / ``"stream": null``
for parameters the caller left unset. The request models declare those fields with a concrete type and a
default, so pydantic answered 400 "Input should be a valid number". Dropping the key lets the default apply,
which is what the real APIs do.
"""

from __future__ import annotations

import types
import typing
from typing import Any


def _allows_none(annotation: Any) -> bool:
    if annotation is Any or annotation is None or annotation is type(None):
        return True
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return any(a is type(None) or _allows_none(a) for a in args)
    return False


def clean_request(model_cls: Any, data: Any) -> Any:
    """Return `data` without keys that are None where `model_cls` does not accept None; a negative
    ``top_k`` (the vLLM / llama.cpp spelling of "disabled", sent by LiteLLM and Cline) becomes 0."""
    if not isinstance(data, dict):
        return data
    if "structured_outputs" in data and "grammar" in model_cls.model_fields:
        from .structured_outputs import fold_structured_outputs

        data = fold_structured_outputs(data)
    if isinstance(data.get("top_k"), int) and data["top_k"] < 0:
        data = {**data, "top_k": 0}
    if None not in data.values():
        return data
    fields = model_cls.model_fields
    return {
        k: v
        for k, v in data.items()
        if v is not None or k not in fields or _allows_none(fields[k].annotation)
    }


def fold_allowed_tools(data: Any) -> Any:
    """Chat ``tool_choice={"type": "allowed_tools", "allowed_tools": {"mode", "tools"}}`` (the newer OpenAI spelling) ->
    ``tools`` restricted (Responses spells it flat, with ``name`` instead of ``function.name``) to the allowed ones plus ``tool_choice`` = the mode (``auto`` / ``required``)."""
    if not isinstance(data, dict):
        return data
    tc = data.get("tool_choice")
    if not (isinstance(tc, dict) and tc.get("type") == "allowed_tools"):
        return data
    spec = (
        tc.get("allowed_tools") or tc
    )  # chat nests it; Responses puts mode / tools beside type
    allowed = [t for t in spec.get("tools") or [] if isinstance(t, dict)]
    out = {
        **data,
        "tool_choice": spec.get("mode")
        if spec.get("mode") in ("auto", "required")
        else "auto",
    }
    if allowed and isinstance(data.get("tools"), list):
        kept = (_allowed_tool(t, allowed) for t in data["tools"] if isinstance(t, dict))
        out["tools"] = [t for t in kept if t is not None]
    return out


def _tool_family(kind: Any) -> Any:
    # ``web_search_preview`` and its dated names are the one web search tool
    return "web_search" if str(kind).startswith("web_search") else kind


def _allowed_tool(tool: dict, allowed: list[dict]) -> dict | None:
    """``tool`` as the allow list lets it be offered, or None. A function or custom tool goes by name, a hosted tool
    by its type, an MCP tool by its server (with the listed tool names, when the entries give any)."""
    kind = tool.get("type") or "function"
    if kind == "mcp":
        mine = [
            a
            for a in allowed
            if a.get("type") == "mcp"
            and a.get("server_label") == tool.get("server_label")
        ]
        if not mine:
            return None
        names = [a.get("name") for a in mine]
        if not all(names):
            return tool
        had = tool.get("allowed_tools")
        if isinstance(had, list):
            names = [n for n in names if n in had]
        return {**tool, "allowed_tools": names}
    name = (tool.get("function") or {}).get("name") or tool.get("name")
    if name:
        wanted = {
            (a.get("function") or {}).get("name") or a.get("name") for a in allowed
        }
        return tool if name in wanted else None
    families = {_tool_family(a.get("type")) for a in allowed}
    return tool if _tool_family(kind) in families else None
