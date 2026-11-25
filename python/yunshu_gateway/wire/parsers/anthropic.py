"""Anthropic Messages body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any

from ..request import (
    CanonicalRequest,
    cache_kwargs,
    normalize_logit_bias,
    sampler_extras,
)


def resolve_json_schema(req) -> dict | str | None:
    """Resolve json_schema from req.json_schema, req.grammar, or req.response_format.

    The Anthropic API doesn't have a standard structured output mechanism,
    but clients may send response_format (OpenAI-style), json_schema, or grammar directly.
    """
    # Forced-tool grammar from tool_choice="any"/"tool" takes highest
    # priority — clients enforcing a specific tool call should not have
    # their constraint silently overridden by a less specific schema.
    forced = getattr(req, "_forced_tool_grammar", None)
    if forced is not None:
        return forced
    # Forced-thinking grammar — set when thinking={enabled,...} on a model
    # that doesn't natively emit <think> tags. Forces the output to start
    # with <think>...</think> so downstream extract_thinking() can split.
    forced_think = getattr(req, "_forced_thinking_grammar", None)
    if forced_think is not None:
        return forced_think
    # Direct json_schema field takes priority
    js = getattr(req, "json_schema", None)
    if js is not None:
        return js
    # Anthropic structured outputs: output_config.format (GA) or output_format (beta
    # structured-outputs-2025-11-13), both {"type": "json_schema", "schema": {...}}.
    _of = (getattr(req, "output_config", None) or {}).get("format") or getattr(
        req, "output_format", None
    )
    if isinstance(_of, dict) and _of.get("type") == "json_schema" and _of.get("schema"):
        return _of["schema"]
    # Grammar constraint (regex, choice, CFG) — only if actually provided
    grammar = getattr(req, "grammar", None)
    if grammar is not None and isinstance(grammar, (dict, str)):
        return grammar
    # Fall back to OpenAI-style response_format
    rf = getattr(req, "response_format", None)
    if rf is not None:
        rf_type = rf.get("type")
        if rf_type == "json_object":
            return "json_object"
        if rf_type == "json_schema":
            js_obj = rf.get("json_schema", {})
            schema = js_obj.get("schema")
            if schema:
                return schema
            return "json_object"
    return None


def thinking_switches(req) -> tuple[bool | None, int | None]:
    """Anthropic ``thinking`` -> (enable_thinking, thinking_budget).

    ``enabled`` forces thinking on with its budget, ``disabled`` forces it off, and
    ``adaptive`` (Claude Code's default) leaves the model's template default -- except under a
    forced ``tool_choice`` (``any`` / ``tool``), which Anthropic does not combine with thinking:
    there it is off, so a reasoning model cannot spend ``max_tokens`` thinking and return no
    call (M3 web_fetch check, 2026-10-07: 256 tokens of thinking, no tool use).
    No ``thinking`` field means disabled: Messages API reference, "thinking ... omitted =
    disabled" (extended thinking is opt-in).
    """
    th = req.thinking if isinstance(req.thinking, dict) else None
    tc = getattr(req, "tool_choice", None)
    tc = tc if isinstance(tc, dict) else None
    forced = tc is not None and tc.get("type") in ("any", "tool")
    if not th:
        return False, None
    if th.get("type") == "adaptive":
        return (False, None) if forced else (None, None)
    kind = th.get("type")
    if kind == "enabled":
        return True, th.get("budget_tokens")
    if kind == "disabled":
        return False, None
    return None, None


def effective_effort(req) -> str | None:
    """``reasoning_effort`` (Yunshu extension) or Anthropic's ``output_config.effort``."""
    if req.reasoning_effort:
        return str(req.reasoning_effort)
    eff = (req.output_config or {}).get("effort") if req.output_config else None
    return str(eff) if eff else None


def native_kwargs(req: Any) -> dict:
    """``tools=`` for an engine whose template renders tools itself; Anthropic's
    ``disable_parallel_tool_use`` becomes the parallel flag."""
    tools = getattr(req, "_native_tools", None)
    if not tools:
        return {}
    choice = req.tool_choice if isinstance(req.tool_choice, dict) else None
    return {
        "tools": tools,
        "tool_choice": req.tool_choice,
        "parallel_tool_calls": not (choice or {}).get("disable_parallel_tool_use"),
    }


def parse(
    req: Any,
    engine: Any,
    *,
    stop: list[str] | None,
    lora_adapter: str | None = None,
    kv_cache_breakpoints: Any = None,
) -> CanonicalRequest:
    """``req`` is an ``AnthropicMessagesRequest``; ``stop`` the stop list after the handler's
    own additions. A bad ``logit_bias`` raises ``RequestError``."""
    enable_thinking, budget = thinking_switches(req)
    return CanonicalRequest(
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        repetition_penalty=req.repetition_penalty,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        xtc_probability=req.xtc_probability,
        xtc_threshold=req.xtc_threshold,
        **sampler_extras(req),
        logit_bias=normalize_logit_bias(req.logit_bias),
        seed=req.seed,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        stop=stop,
        stop_token_ids=req.stop_token_ids,
        enable_thinking=enable_thinking,
        thinking_budget=budget,
        reasoning_effort=effective_effort(req),
        logprobs=req.logprobs,
        top_logprobs=req.top_logprobs,
        spec_decode=req.spec_decode,
        priority=req.priority,
        timeout=req.timeout,
        json_schema=resolve_json_schema(req),
        tool_kwargs=native_kwargs(req),
        extra={
            "logits_processors": req.logits_processors,
            "lora_adapter": lora_adapter,
            "kv_cache_breakpoints": kv_cache_breakpoints,
            **cache_kwargs(
                engine, prompt_cache_plan=getattr(req, "_prompt_cache_plan", None)
            ),
        },
    )
