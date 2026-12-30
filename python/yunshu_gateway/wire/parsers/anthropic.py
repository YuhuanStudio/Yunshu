"""Anthropic Messages body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yunshu_engine.output_limits import check_effort

from ...request_common import RequestCommon, answer_only_extra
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
        return cast(dict | str, forced)
    # Forced-thinking grammar — set when thinking={enabled,...} on a model
    # that doesn't natively emit <think> tags. Forces the output to start
    # with <think>...</think> so downstream extract_thinking() can split.
    forced_think = getattr(req, "_forced_thinking_grammar", None)
    if forced_think is not None:
        return cast(dict | str, forced_think)
    # Direct json_schema field takes priority
    js = getattr(req, "json_schema", None)
    if js is not None:
        return cast(dict | str, js)
    # Anthropic structured outputs: output_config.format (GA) or output_format (beta
    # structured-outputs-2025-11-13), both {"type": "json_schema", "schema": {...}}.
    _of = (getattr(req, "output_config", None) or {}).get("format") or getattr(
        req, "output_format", None
    )
    if (
        isinstance(_of, dict)
        and _of.get("type") == "json_schema"
        and _of.get("schema") is not None
    ):
        return cast(dict | str, _of["schema"])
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
                return cast(dict | str, schema)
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
        timeout=req.timeout,
        json_schema=resolve_json_schema(req),
        tool_kwargs=native_kwargs(req),
        extra={
            "logits_processors": req.logits_processors,
            "lora_adapter": lora_adapter,
            "chinese_english_penalty": req.chinese_english_penalty,
            "cache_salt": req.cache_salt or None,
            **cache_kwargs(
                engine, prompt_cache_plan=getattr(req, "_prompt_cache_plan", None)
            ),
            **answer_only_extra(req, enable_thinking),
        },
    )


class AnthropicMessage(BaseModel):
    role: str
    content: str | list[dict] | None = None
    # beta `role: "system"` messages: how long the text stays in front of the model, and a
    # per-turn output config (effort; accepted, not applied per message).
    clear_at: str | None = None
    output_config: dict | None = None


class AnthropicTool(BaseModel):
    """Anthropic tool definition.

    Per the Anthropic Messages API spec, tools have: name, description,
    input_schema. The ``type`` field is NOT part of the Anthropic spec —
    Anthropic server-side tools (web_search, computer, etc.) carry versioned
    types like ``web_search_20250305`` but user-defined tools have no type.
    """

    # Server tools (web_search_*, web_fetch_*) and mcp_toolset carry extra fields
    # (max_uses, allowed_domains, user_location, mcp_server_name, ...); keep them.
    model_config = ConfigDict(extra="allow")

    name: str = ""  # mcp_toolset has no name
    description: str | None = None
    input_schema: dict | None = None
    type: str | None = None  # Server-side tools set this; user tools omit it


class AnthropicMessagesRequest(RequestCommon):
    """Anthropic Messages API request model.

    Native Anthropic fields: model, messages, max_tokens, temperature, top_p,
    top_k, stream, stop_sequences, system, thinking, metadata, tools,
    tool_choice.

    Extended fields (Yunshu-specific, not in the Anthropic spec) are marked
    with comments and forwarded to the engine for additional functionality.
    """

    # ── Anthropic-native fields ──
    model: str
    messages: list[AnthropicMessage]
    # Messages API: max_tokens is required (SDK `max_tokens: Required[int]`, min 1); the real
    # API answers 400 invalid_request_error "max_tokens: Field required" and so do we.
    max_tokens: int = Field(..., ge=1, le=1048576)
    temperature: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_k: int = Field(default=None, ge=0)  # type: ignore[assignment]  # None until resolve_sampling
    stream: bool = False
    stop_sequences: list[str] | None = None
    system: str | list[dict] | None = None
    thinking: dict | None = None
    cache_control: dict | None = None
    metadata: dict | None = None
    tools: list[AnthropicTool] | None = None
    tool_choice: dict | str | None = None
    # MCP connector (beta mcp-client): servers this gateway connects to and runs tools on.
    mcp_servers: list[dict] | None = None
    # Sent by Claude Code and the SDKs; accepted so the request validates.
    output_config: dict | None = None
    output_format: dict | None = None  # beta structured outputs (json_schema)
    context_management: dict | None = None
    service_tier: str | None = None
    container: str | dict | None = None
    # Validated explicitly by the Messages handler to retain Anthropic's 400 envelope.
    server_timeout_minutes: Any = None
    resumption: Any = None

    # ── Yunshu-extended fields (forwarded to engine) ──
    lora_adapter: str | None = None
    cache_salt: str | None = Field(
        default=None, max_length=256
    )  # vLLM: separates the prefix cache
    min_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    repetition_penalty: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    frequency_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    presence_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    logit_bias: dict[str, float] | None = None
    seed: int | None = None
    reasoning_effort: str | None = None
    stop_token_ids: list[int] | None = None
    spec_decode: bool = False
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(
        default=0.0, ge=0.0, le=0.5
    )  # engine requires [0,0.5]; le=1.0 made out-of-range 500 not 422
    # sampling controls, missing on /v1/messages —
    # silently ignored (see responses.py / chat.py:352-354).
    min_tokens: int = Field(default=0, ge=0)
    ignore_eos: bool = False
    suppress_tokens: list[int] | None = None
    json_schema: dict | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    logits_processors: list | None = None

    # Client-forwarded field (not Anthropic spec, but commonly sent by SDKs)
    response_format: dict | None = None
    timeout: float | None = Field(
        default=None, ge=1.0, le=600.0
    )  # Request timeout in seconds
    grammar: dict | None = None  # Grammar constraint (regex, choice, CFG)
    stream_options: dict | None = None  # Anthropic stream_options (include_usage)

    @field_validator("reasoning_effort")
    @classmethod
    def _effort_in_vocabulary(cls, v):
        return check_effort(v)

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        if self.output_config and self.output_config.get("effort") is not None:
            check_effort(str(self.output_config["effort"]))
        for field, form in (
            ("output_config.format", (self.output_config or {}).get("format")),
            ("output_format", self.output_format),
        ):
            if form is not None:
                if not isinstance(form, dict) or form.get("type") != "json_schema":
                    raise ValueError(f"{field}.type: only json_schema is supported")
                if not isinstance(form.get("schema"), dict):
                    raise ValueError(f"{field}.schema: must be a JSON Schema object")
        if not self.messages:
            raise ValueError("messages: field is required and cannot be empty")
        if self.tools:
            from ...anthropic_client_tools import expand_toolsets

            object.__setattr__(self, "tools", expand_toolsets(self.tools))
        if self.stop_sequences and len(self.stop_sequences) > 16:
            raise ValueError("stop_sequences: maximum 16 stop sequences")
        if self.stop_sequences and any(not s for s in self.stop_sequences):
            raise ValueError("stop_sequences: individual sequences must be non-empty")
        if self.stop_token_ids and len(self.stop_token_ids) > 16:
            raise ValueError("stop_token_ids: maximum 16 stop token IDs")
        # A malformed tool_choice used to fall through as "auto"; Anthropic answers 400.
        if self.tool_choice is not None:
            _tc = self.tool_choice
            _kinds = ("auto", "any", "none", "tool")
            _kind = _tc.get("type") if isinstance(_tc, dict) else _tc
            if _kind not in _kinds:
                raise ValueError(
                    f"tool_choice.type must be one of {', '.join(_kinds)}, got {_kind!r}"
                )
            if _kind == "tool" and not (
                isinstance(_tc, dict)
                and isinstance(_tc.get("name"), str)
                and _tc["name"]
            ):
                raise ValueError("tool_choice.name is required when type is 'tool'")
        # Validate thinking configuration per Anthropic spec
        if self.thinking:
            if self.thinking.get("display") not in (
                None,
                "summarized",
                "omitted",
                "updates",
            ):
                raise ValueError(
                    "thinking.display must be 'summarized', 'omitted' or 'updates'"
                )
            thinking_type = self.thinking.get("type")
            if thinking_type == "enabled":
                budget = self.thinking.get("budget_tokens")
                if budget is None:
                    raise ValueError(
                        "thinking: budget_tokens is required when thinking is enabled"
                    )
                if not isinstance(budget, int) or budget < 1:
                    raise ValueError(
                        "thinking: budget_tokens must be a positive integer"
                    )
                # Anthropic mandates max_tokens > thinking.budget_tokens (the budget
                # is the reasoning allowance, which must leave room for the visible answer);
                # the API returns 400 otherwise. Was accepted leniently before.
                if (
                    # a count_tokens body takes no max_tokens: nothing to compare against
                    not isinstance(self, AnthropicCountTokensRequest)
                    and isinstance(self.max_tokens, int)
                    and budget >= self.max_tokens
                ):
                    raise ValueError(
                        f"thinking.budget_tokens ({budget}) must be less than max_tokens "
                        f"({self.max_tokens})"
                    )
            elif thinking_type == "disabled":
                pass  # Explicitly disabling thinking is valid
            elif thinking_type == "adaptive":
                pass  # the model decides how much to think (Claude Code's default)
            elif thinking_type is not None:
                raise ValueError(
                    f"thinking.type must be 'enabled', 'disabled' or 'adaptive', got '{thinking_type}'"
                )
        # Validate response_format type if provided
        if self.response_format is not None:
            rf_type = (
                self.response_format.get("type")
                if isinstance(self.response_format, dict)
                else None
            )
            if rf_type not in ("json_object", "json_schema", "text", None):
                raise ValueError(
                    f"response_format.type: must be 'json_object', 'json_schema', or 'text', got '{rf_type}'"
                )
        # Reject an unusable grammar (bad Lark / regex) here, as a 400, rather than
        # when the engine builds the constraint.
        if isinstance(self.grammar, dict):
            from yunshu_engine.grammar_constraint import validate_constraint_spec

            validate_constraint_spec(self.grammar)
        # Per Anthropic spec: top_logprobs requires logprobs=True
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs requires logprobs to be true")
        return self


class AnthropicCountTokensRequest(AnthropicMessagesRequest):
    """``/v1/messages/count_tokens`` takes the Messages body without ``max_tokens`` (the API's
    count_tokens parameters do not include it), so the thinking-budget rule
    (``budget_tokens < max_tokens``) does not reject a valid count request."""

    max_tokens: int = Field(default=1, ge=1, le=1048576)
