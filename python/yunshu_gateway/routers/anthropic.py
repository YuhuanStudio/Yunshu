from __future__ import annotations

"""Anthropic Messages API compatible router.

Supports:
- Messages API (streaming + non-streaming)
- Token counting
- Thinking/reasoning mode
- Image blocks (base64)
- Cache control hints (ephemeral)
- Streaming tool-use deltas (input_json_delta)
- stop_sequences parameter handling
- One engine class (Engine) behind every text and vision model
"""
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)

import contextlib
import os

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yunshu_engine.output_limits import check_effort
from yunshu_engine.tool_arguments import coerce_tool_calls
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import parse_tool_output, tool_formats

from ..anthropic_context_edit import (
    ContextEditError,
    apply_edits,
    estimate_tokens,
)
from ..anthropic_context_edit import validate as validate_edits
from ..auth_guard import check_permission as _check_permission
from ..error_envelope import EngineStreamError
from ..memory_refusal import anthropic_prompt_too_long
from ..request_common import RequestCommon
from ..responses_context import ContextError
from ..streaming import (
    ClosingStreamingResponse,
    run_with_disconnect_guard,
    with_sse_keepalive,
)
from ..usage_shapes import clamp_detail
from ..wire.encoders.anthropic import (
    UNKNOWN_STOP_SENTINEL,
    AnthropicEncoder,
    map_stop_reason,
    public_stop_sequence,
)
from ..wire.encoders.anthropic import to_sse as anthropic_sse
from ..wire.errors import anthropic_error
from ..wire.parsers.anthropic import parse as _parse_anthropic
from ..wire.parsers.anthropic import thinking_switches
from ..wire.parsers.anthropic_messages import (
    convert_messages,
    extract_text,
    unlink_staged,
)
from ..wire.pipeline import OutputEvents
from ..wire.request import RequestError, to_engine_kwargs
from ..wire.rounds import Round, RoundMeta
from .chat import _apply_lora_adapter, _release_lora_adapter

router = APIRouter(tags=["anthropic"])


# ── Anthropic stop_reason mapping ──
# Internal: "stop", "length", "tool_calls"
# Anthropic: "end_turn", "max_tokens", "stop_sequence", "tool_use"


def _detect_matched_stop(
    text: str,
    stop_sequences: list[str] | None,
    finish_reason: str | None,
    stopped_by_stop_sequence: bool | None = None,
) -> str | None:
    """Identify which stop_sequence (if any) terminated the generation.

    Anthropic's protocol requires `stop_reason: "stop_sequence"` and a
    populated `stop_sequence` field whenever a user-supplied stop string
    fires. Cases:

    1) The engine returned text that still CONTAINS the stop sequence
       (no internal trimming) → we find and report it precisely.
    2) The engine trimmed the stop sequence and returned `finish_reason=="stop"`.
       ``stopped_by_stop_sequence`` (when the engine surfaces it) disambiguates a
       real user-stop hit from a natural EOS — BOTH return "stop", and fabricating
       a match on EOS wrongly reports stop_reason="stop_sequence" instead of
       "end_turn". So: if the flag is explicitly False, do NOT fabricate. Only when
       it's True (or unknown — legacy paths that don't set it) fall back to the lone
       provided stop_sequence (always correct), else a placeholder.
    """
    if not stop_sequences:
        return None
    if text:
        for seq in stop_sequences:
            if seq and seq in text:
                return seq
    if stopped_by_stop_sequence is False:
        return None  # natural EOS — not a stop_sequence hit
    if finish_reason == "stop":
        return stop_sequences[0] if len(stop_sequences) == 1 else UNKNOWN_STOP_SENTINEL
    return None


def _enforce_anthropic_tool_choice(tool_calls, tool_choice):
    """Filter parsed tool calls to honor Anthropic tool_choice post-generation.

    The OpenAI chat router runs _enforce_tool_choice on every path, but Anthropic only added
    an advisory system-prompt line and then emitted EVERY parsed tool_use as-is. So a forced
    {"type":"tool","name":X} that the model ignored (calling Y, or emitting multiple calls)
    surfaced the wrong/extra calls and a tool_use stop_reason. Mirror the chat enforcement:
    for a forced tool, drop calls whose name != the forced name; honor
    disable_parallel_tool_use by capping to one call."""
    if tool_choice == "none" or (
        isinstance(tool_choice, dict) and tool_choice.get("type") == "none"
    ):
        return [] if tool_calls else tool_calls
    if not tool_calls or not isinstance(tool_choice, dict):
        return tool_calls

    def _name(t):
        return getattr(t, "name", None) if not isinstance(t, dict) else t.get("name")

    out = tool_calls
    if tool_choice.get("type") == "tool":
        _forced = tool_choice.get("name")
        if _forced:
            out = [t for t in out if _name(t) == _forced]
    if tool_choice.get("disable_parallel_tool_use") and len(out) > 1:
        out = out[:1]
    return out


def _record_metrics(prompt_tokens: int, completion_tokens: int) -> None:
    """Record token counts to the metrics middleware."""
    try:
        from ..middleware.metrics import get_metrics

        get_metrics().record_tokens(prompt_tokens, completion_tokens)
        get_metrics().record_inference()
    except Exception:
        logger.debug("metrics recording failed", exc_info=True)


# ── Request / Response schemas ──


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

    # ── Yunshu-extended fields (forwarded to engine) ──
    lora_adapter: str | None = None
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
    priority: int = Field(default=0, ge=0, le=100)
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
        if not self.messages:
            raise ValueError("messages: field is required and cannot be empty")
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


# ── Content block helpers ──


class AnthropicCountTokensRequest(AnthropicMessagesRequest):
    """``/v1/messages/count_tokens`` takes the Messages body without ``max_tokens`` (the API's
    count_tokens parameters do not include it), so the thinking-budget rule
    (``budget_tokens < max_tokens``) does not reject a valid count request."""

    max_tokens: int = Field(default=1, ge=1, le=1048576)


def _has_image_blocks(content: str | list[dict] | None) -> bool:
    """Check whether a message content contains any image blocks."""
    if not isinstance(content, list):
        return False
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "image":
            return True
        # Anthropic allows image content INSIDE a tool_result block (a tool
        # returning a screenshot). Recurse so the VLM path is selected even when the
        # ONLY image lives there — else has_images=False and the image is dropped.
        if b.get("type") == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list) and any(
                isinstance(x, dict) and x.get("type") == "image" for x in inner
            ):
                return True
    return False


def _clamped_thinking_budget(granted: int | None, max_tokens: int) -> int | None:
    """Thinking budget after the context clamp: strictly below ``max_tokens`` so the answer
    keeps at least one token (the request validator enforces budget_tokens < max_tokens)."""
    if granted is None:
        return None
    return min(granted, max(1, max_tokens - 1))


def _model_reasons_natively(registry: EngineRegistry, model: str) -> bool:
    """True when the served model's card says its template reasons natively (opens <think>)."""
    try:
        from ..model_cards import engine_card, find_card

        card = find_card(registry, model) or engine_card(registry, None)
        return bool(card and card.reasoning.get("supported"))
    except Exception:  # noqa: BLE001 - a card problem must never break serving
        logger.debug("native reasoning lookup failed", exc_info=True)
        return False


def _inject_thinking_instruction(
    registry: EngineRegistry, messages: list[dict], req
) -> bool:
    """Add the ``<think>`` format instruction a non-native model needs when thinking is enabled.

    A model whose template already opens ``<think>`` (card: reasoning.supported) reasons natively and is sent
    nothing. /v1/messages and count_tokens both call this, so the counted prompt is the sent prompt.
    Returns True when an instruction was added.
    """
    th = req.thinking
    if not (isinstance(th, dict) and th.get("type") == "enabled"):
        return False
    if _model_reasons_natively(registry, req.model):
        return False
    budget = th.get("budget_tokens")
    instruction = (
        "\n\nIMPORTANT FORMAT REQUIREMENT: You MUST begin every reply with "
        "an opening <think> tag, write your private step-by-step reasoning, "
        "then write a closing </think> tag, and only after that produce the "
        "final user-facing answer. Do not skip these tags. "
        "Example shape: <think>...reasoning...</think>final answer."
    )
    if isinstance(budget, int) and budget > 0:
        instruction += (
            f" Keep the reasoning inside <think>...</think> to roughly {budget} tokens."
        )
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = (messages[0].get("content") or "") + instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction.strip()})
    return True


def _cacheable_prefix_token_count(system, char_offsets, tokenizer, plan=None) -> int:
    """Tokens in the system text up to the LAST cache_control breakpoint — the portion
    Anthropic bills as cache_creation_input_tokens (everything after it is plain
    input_tokens). Best-effort: the offsets are character positions in the
    system-only assembled text, so this approximates the cacheable prefix in system-token
    space — but that is far better than the old behavior of billing the ENTIRE uncached
    prompt as cache_creation (which reported input_tokens=0 on a first cache_control call).
    """
    if plan is not None:
        return int(plan.get("written", 0))
    if not char_offsets or tokenizer is None or not isinstance(system, list):
        return 0
    # Reassemble exactly as _extract_cache_control_hints measured the offsets:
    # "\n".join of each dict block's text.
    assembled = "\n".join(b.get("text", "") for b in system if isinstance(b, dict))
    prefix = assembled[: max(char_offsets)]
    if not prefix:
        return 0
    try:
        return len(tokenizer.encode(prefix, add_special_tokens=False))
    except TypeError:
        with contextlib.suppress(Exception):
            return len(tokenizer.encode(prefix))
        return 0
    except Exception:
        return 0


def _anthropic_cache_usage(
    prompt_tokens: int, cached_tokens: int, cacheable_prefix_tokens: int = 0
) -> tuple[int, int, int]:
    """Map our single `cached_tokens` signal to Anthropic's three usage counters,
    respecting the invariant input + cache_creation + cache_read == prompt_tokens
    (the old code double-counted: input_tokens=prompt AND cache_read=cached → 2×).

    - cache_read = tokens served from cache (the reused prefix).
    - cache_creation = the cacheable prefix being WRITTEN this turn (the prefix up to the
      last cache_control breakpoint, minus whatever was already served from cache), capped
      at the uncached remainder.
    - input_tokens = the rest (content AFTER the last breakpoint = plain input).

    Previously `cache_creation = ALL uncached` whenever breakpoints existed,
    which reported input_tokens=0 on a first cache_control request (the post-breakpoint
    content was wrongly billed as cache write). `cacheable_prefix_tokens` (0 when no
    breakpoints) now bounds cache_creation so the remainder stays input_tokens.
    Returns (input_tokens, cache_creation_input_tokens, cache_read_input_tokens).
    """
    from ..usage_shapes import client_prompt_tokens

    prompt = client_prompt_tokens(prompt_tokens)
    cache_read = max(0, min(int(cached_tokens or 0), prompt))
    uncached = prompt - cache_read
    writable = max(0, int(cacheable_prefix_tokens or 0) - cache_read)
    cache_creation = min(writable, uncached)
    input_tokens = uncached - cache_creation
    return input_tokens, cache_creation, cache_read


def _extract_cache_control_hints(
    system: str | list[dict] | None,
) -> tuple[list[dict], list[int]]:
    """Extract cache_control hints and character offsets from system messages.

    Anthropic uses cache_control to signal prompt-caching breakpoints.
    Returns a tuple of (hints, char_offsets) where char_offsets are the
    cumulative character positions in the assembled system text at which
    KV cache breakpoints should be placed. These correspond to the end
    of each block that carries a cache_control marker.

    Offsets account for newlines between blocks (matching the \n.join
    in extract_text).
    """
    # KNOWN LIMITATION: only `system` blocks are scanned for cache_control. The common
    # Anthropic pattern of marking cache_control on the LAST content block of a messages[]
    # entry (to cache a long document/conversation prefix) is not detected here, so such a
    # request reports cache_creation/cache_read = 0 and saves no KV breakpoint at that
    # position. This is a missing-feature/misreport, NOT corruption (usage stays
    # self-consistent: input+0+0==prompt; the fast-path KVPrefixCache still warms prefixes
    # automatically). A correct fix requires mapping message-block char offsets onto the
    # FULL chat-templated prompt the engine tokenizes (the offsets here are vs the
    # system-only text), which is a coordinated rework of the breakpoint plumbing.
    if system is None:
        return [], []
    hints: list[dict] = []
    char_offsets: list[int] = []
    if isinstance(system, list):
        cum_len = 0
        block_idx = 0
        for block in system:
            if isinstance(block, dict):
                text = block.get("text", "")
                if block_idx > 0:
                    cum_len += 1  # newline separator from extract_text
                cum_len += len(text)
                block_idx += 1
                if "cache_control" in block:
                    hints.append(block["cache_control"])
                    char_offsets.append(cum_len)
    return hints, char_offsets


# ── Streaming tool-use helpers ──

# Regex to detect tool-call JSON inside model output
_TOOL_CALL_JSON_RE = re.compile(
    r'\{[\s\n]*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*',
)
_TOOL_CALL_XML_RE = re.compile(
    r"<tool_call\s*/?\s*>\s*(.*?)\s*</tool_call\s*/?\s*>",
    re.DOTALL,
)


def _try_parse_tool_call_delta(text: str) -> list[dict] | None:
    """Try to parse partial or complete tool-call JSON from streaming text.

    Returns a list of {"name": str, "arguments": str} dicts if a tool call
    is detected, or None if the text doesn't contain a recognisable tool call.
    """
    # Fast rejection: skip regex entirely if no tool-call trigger chars present
    if "<" not in text and "{" not in text:
        return None
    # Try XML-wrapped tool calls first
    for m in _TOOL_CALL_XML_RE.finditer(text):
        inner = m.group(1).strip()
        try:
            data = json.loads(inner)
            if "name" in data:
                return [
                    {
                        "name": data["name"],
                        "arguments": json.dumps(data.get("arguments", {})),
                    }
                ]
        except json.JSONDecodeError:
            pass

    # Try bare JSON — find the opening brace after name and parse from there.
    # Use json.JSONDecoder.raw_decode for robust parsing that correctly
    # handles nested braces inside string values (avoids false termination
    # on literal '}' characters within JSON string values).
    calls: list[dict] = []
    for m in _TOOL_CALL_JSON_RE.finditer(text):
        name = m.group(1)
        rest = text[m.end() :]
        try:
            decoder = json.JSONDecoder()
            obj, end_idx = decoder.raw_decode(rest)
            args_str = rest[:end_idx]
            calls.append({"name": name, "arguments": args_str})
        except json.JSONDecodeError:
            pass
    return calls or None


def _forced_by_grammar(tc) -> bool:
    """tool_choice any / tool that the tool-call grammar enforces."""
    return isinstance(tc, dict) and tc.get("type") in ("any", "tool")


def _tool_choice_is_auto(tc) -> bool:
    return tc in (None, "auto") or (isinstance(tc, dict) and tc.get("type") == "auto")


def _inject_tool_prompt(messages: list[dict], tool_prompt: str) -> list[dict]:
    """Append the generic tool instructions to the system message (or add one)."""
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] += tool_prompt
    else:
        messages.insert(0, {"role": "system", "content": tool_prompt.strip()})
    return messages


def _apply_native_tools(req, engine) -> bool:
    """Hand the tool definitions to a chat template that renders them itself.

    Qwen3.x's template writes tools and calls in its own format (``<tool_call><function=...>``);
    the injected prompt asks for JSON, and a model caught between the two sometimes emits neither
    (measured: ``{"function": "WebSearch", ...}`` leaking as text). The VLM engine takes ``tools=``.
    Returns False when the engine cannot, and the
    generic prompt is injected instead.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in (req.tools or [])
    ]
    check = getattr(engine, "supports_native_tools", None)
    try:
        if callable(check) and check():
            req._native_tools = tools
            req._native_active = True
            return True
    except Exception:
        logger.debug("native tool support check failed", exc_info=True)
    return False


def _keeps_mid_system(registry: EngineRegistry, requested_model: str | None) -> bool:
    """Whether the loaded model's message adapter keeps mid-conversation system
    messages in place (see ``keeps_mid_conversation_system``)."""
    from yunshu_engine.message_adapter import keeps_mid_conversation_system

    engine = registry.get_engine()
    name = getattr(engine, "model_name", None) if engine is not None else None
    return keeps_mid_conversation_system(
        name if isinstance(name, str) else requested_model
    )


def _drop_token_counters(req) -> None:
    """Remove Claude Code's per-turn ``<total_tokens>`` system messages before cache marking.

    ``mark_anthropic`` appends a marker to every text block, so a marked counter no longer matches the
    counter filter and used to be hoisted into the system prompt, growing it on every turn.
    """
    from yunshu_engine.message_adapter import is_token_counter_message

    def counter(m) -> bool:
        return is_token_counter_message({"role": m.role, "content": m.content})

    if any(counter(m) for m in req.messages):
        req.messages = [m for m in req.messages if not counter(m)]


def _apply_clear_at(req: AnthropicMessagesRequest) -> None:
    """Beta `clear_at: "next_user_message"` on a system message: shown only for the user turn it
    follows. Once a later `user` message exists the message stays in the array (clients resend it
    unchanged) but is not rendered. System messages with no content (output_config only) carry
    nothing to render either."""
    msgs = req.messages
    last_user = max((i for i, m in enumerate(msgs) if m.role == "user"), default=-1)
    keep = [
        m
        for i, m in enumerate(msgs)
        if not (
            m.role == "system"
            and (
                (m.clear_at == "next_user_message" and i < last_user)
                or m.content is None
            )
        )
    ]
    if len(keep) != len(msgs):
        req.messages = keep


def _expand_compaction_blocks(req: AnthropicMessagesRequest) -> None:
    """A `compaction` block the client sent back: everything before it is replaced by its
    summary (a user turn); a block with null content is a no-op and is dropped."""
    from ..responses_context import SUMMARY_PREFIX

    msgs = req.messages

    def blocks(m):
        return (
            [b for b in m.content if isinstance(b, dict)]
            if isinstance(m.content, list)
            else []
        )

    last = max(
        (
            i
            for i, m in enumerate(msgs)
            if any(
                b.get("type") == "compaction" and b.get("content") for b in blocks(m)
            )
        ),
        default=-1,
    )
    out: list[AnthropicMessage] = []
    for i, m in enumerate(msgs):
        if i < last and m.role != "system":
            continue
        if any(b.get("type") == "compaction" for b in blocks(m)):
            summary = next(
                (
                    b["content"]
                    for b in blocks(m)
                    if b.get("type") == "compaction" and b.get("content")
                ),
                None,
            )
            if i == last and summary:
                out.append(
                    AnthropicMessage(role="user", content=SUMMARY_PREFIX + summary)
                )
            rest = [b for b in blocks(m) if b.get("type") != "compaction"]
            if not rest:
                continue
            m = m.model_copy(update={"content": rest})
        out.append(m)
    if out != msgs:
        req.messages = out


async def _compact_context(
    req: AnthropicMessagesRequest, request: Request, edit: dict, count
) -> dict | None:
    """`compact_20260112`: when the input crosses the trigger, the served model summarizes the
    earlier turns (the Responses compaction machinery) and the request continues from the
    summary. Returns {content, usage, pause} or None when the trigger was not crossed."""
    from ..anthropic_context_edit import COMPACT_DEFAULT_TRIGGER, tokens
    from ..responses_context import (
        SUMMARY_PREFIX,
        entries_from_messages,
        summarize_history,
    )

    trigger = (edit.get("trigger") or {}).get("value", COMPACT_DEFAULT_TRIGGER)
    raw = [{"role": m.role, "content": m.content} for m in req.messages]
    if tokens(raw, count) <= trigger:
        return None
    # Keep the last plain user turn (and what follows it) verbatim; summarize what precedes it.
    cut = max(
        (
            i
            for i, m in enumerate(req.messages)
            if m.role == "user"
            and not (
                isinstance(m.content, list)
                and any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in m.content
                )
            )
        ),
        default=0,
    )
    head = [m for m in req.messages[:cut] if m.role != "system"]
    if not head:
        return None
    converted, staged = convert_messages(
        head, has_images=any(_has_image_blocks(m.content) for m in head)
    )
    try:
        summary, usage = await summarize_history(
            request,
            req.model,
            entries_from_messages(converted),
            None,
            edit.get("instructions"),
        )
    finally:
        unlink_staged(staged)
    keep = [m for m in req.messages[:cut] if m.role == "system"] + req.messages[cut:]
    req.messages = [
        AnthropicMessage(role="user", content=SUMMARY_PREFIX + summary),
        *keep,
    ]
    return {
        "content": summary,
        "usage": usage,
        "pause": bool(edit.get("pause_after_compaction")),
    }


async def _apply_context_management(
    registry: EngineRegistry,
    req: AnthropicMessagesRequest,
    request: Request | None = None,
) -> tuple[list[dict] | None, dict | None]:
    """Round-tripped compaction blocks, then the request's context edits over its messages.
    (applied_edits | None when none were asked for, compaction | None)."""
    from ..anthropic_context_edit import COMPACT_EDIT

    _expand_compaction_blocks(req)
    if not (req.context_management or {}).get("edits"):
        return None, None
    edits = validate_edits(req.context_management)
    count = estimate_tokens
    try:
        engine = await _resolve_engine(registry, req.model)
        tok = getattr(engine, "_tokenizer", None)
        if tok is not None:
            count = lambda text: len(tok.encode(text))  # noqa: E731
    except Exception:  # the estimate is enough; the generation path reports a bad model
        logger.debug("context edit: no tokenizer, estimating", exc_info=True)
    msgs, applied = apply_edits(
        [{"role": m.role, "content": m.content} for m in req.messages],
        req.context_management,
        count,
    )
    if applied:
        for m, new in zip(req.messages, msgs, strict=True):
            m.content = new["content"]
    compaction = None
    compact = next((e for e in edits if e["type"] == COMPACT_EDIT), None)
    if compact is not None and request is not None:
        compaction = await _compact_context(req, request, compact, count)
    return applied, compaction


def _compaction_iterations(compaction: dict, usage: dict | None) -> list[dict]:
    u = compaction["usage"]
    zero = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    out = [
        {
            "type": "compaction",
            "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            **zero,
        }
    ]
    if usage is not None:
        out.append(
            {
                "type": "message",
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                **zero,
            }
        )
    return out


def _compaction_message(req: AnthropicMessagesRequest, compaction: dict):
    """`pause_after_compaction`: the response is the compaction block alone, stop_reason compaction."""
    block = {"type": "compaction", "content": compaction["content"]}
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "iterations": _compaction_iterations(compaction, None),
    }
    msg = {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": req.model,
        "content": [block],
        "stop_reason": "compaction",
        "stop_sequence": None,
        "usage": usage,
    }
    if not req.stream:
        return JSONResponse(msg)

    def sse(name, data):
        return (
            f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        )

    async def frames():
        yield sse(
            "message_start",
            {
                "type": "message_start",
                "message": {**msg, "content": [], "stop_reason": None},
            },
        )
        yield sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "compaction", "content": None},
            },
        )
        yield sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "compaction_delta", "content": block["content"]},
            },
        )
        yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": None},
                "usage": usage,
            },
        )
        yield sse("message_stop", {"type": "message_stop"})

    return StreamingResponse(frames(), media_type="text/event-stream")


def _report_context_management(
    result, applied: list[dict] | None, compaction: dict | None = None
):
    """`context_management.applied_edits` on the message (non-stream) or its message_delta, and
    a leading `compaction` block (with `usage.iterations`) when the context was compacted."""
    body = {"applied_edits": applied or []}
    block = (
        {"type": "compaction", "content": compaction["content"]} if compaction else None
    )
    if isinstance(result, StreamingResponse):
        inner = result.body_iterator

        async def tagged():
            pending = b""

            def frame(name, data):
                return (
                    f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                ).encode()

            async for chunk in inner:
                pending += chunk.encode() if isinstance(chunk, str) else bytes(chunk)
                while b"\n\n" in pending:
                    raw, pending = pending.split(b"\n\n", 1)
                    data = [
                        ln[5:].strip()
                        for ln in raw.splitlines()
                        if ln.startswith(b"data:")
                    ]
                    try:
                        ev = json.loads(b"\n".join(data))
                    except ValueError:
                        yield raw + b"\n\n"
                        continue
                    kind = ev.get("type") if isinstance(ev, dict) else None
                    if block is not None and isinstance(ev.get("index"), int):
                        ev["index"] += 1  # the compaction block took index 0
                    if kind == "message_delta":
                        ev["context_management"] = body
                        if compaction:
                            u = ev.setdefault("usage", {})
                            u["iterations"] = _compaction_iterations(compaction, u)
                    if kind in ("message_delta",) or (
                        block is not None
                        and kind
                        in (
                            "content_block_start",
                            "content_block_delta",
                            "content_block_stop",
                        )
                    ):
                        raw = frame(kind, ev)[:-2]
                    yield raw + b"\n\n"
                    if kind == "message_start" and block is not None:
                        yield frame(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {
                                    "type": "compaction",
                                    "content": None,
                                },
                            },
                        )
                        yield frame(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {
                                    "type": "compaction_delta",
                                    "content": block["content"],
                                },
                            },
                        )
                        yield frame(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": 0},
                        )
            if pending:
                yield pending

        result.body_iterator = tagged()
    elif isinstance(result, JSONResponse) and result.status_code == 200:
        data = json.loads(bytes(result.body))
        if isinstance(data, dict) and data.get("type") == "message":
            data["context_management"] = body
            if compaction is not None and block is not None:
                data["content"] = [block, *data.get("content", [])]
                data.setdefault("usage", {})["iterations"] = _compaction_iterations(
                    compaction, data["usage"]
                )
            result.body = json.dumps(data, ensure_ascii=False).encode()
            result.headers["content-length"] = str(len(result.body))
    return result


def _version_error(req: AnthropicMessagesRequest, request: Request):
    """400 for the 2026-10-21 rules (document in assistant, citations in user) or None."""
    from ..anthropic_version import is_strict, validate_messages

    if not is_strict(request.headers.get("anthropic-version")):
        return None
    msg = validate_messages(req.messages)
    if msg is None:
        return None
    return JSONResponse(
        status_code=400,
        content={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": msg},
        },
    )


async def _begin(req: AnthropicMessagesRequest, request: Request):
    """What every Messages request does before it is prepared: version check, ``clear_at``, sampling
    defaults, context management. ``(early_response | None, applied_edits, compaction)``."""
    registry = request.app.state.registry
    if (bad := _version_error(req, request)) is not None:
        return bad, None, None
    _apply_clear_at(req)
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    try:
        applied_edits, compaction = await _apply_context_management(
            registry, req, request
        )
    except ContextEditError as exc:
        return _anthropic_error(400, "invalid_request_error", str(exc)), None, None
    except ContextError as exc:
        return _anthropic_error(exc.status, "api_error", str(exc)), None, None
    if compaction is not None and compaction["pause"]:
        return _compaction_message(req, compaction), None, None
    from yunshu_engine.decode_tail_policy import (
        anthropic_echoes_reasoning,
        set_request_echo,
    )

    set_request_echo(anthropic_echoes_reasoning(req.messages))
    return None, applied_edits, compaction


def _anthropic_error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": kind, "message": message}},
    )


@router.post("/messages", response_model=None)
async def create_message(req: AnthropicMessagesRequest, request: Request):
    """Run the Messages endpoint; unlink staged images unless a stream owns them."""
    early, applied_edits, compaction = await _begin(req, request)
    if early is not None:
        return early
    temp_files: list[str] = []
    try:
        result = await _create_message(req, request, temp_files)
    except BaseException:
        unlink_staged(temp_files)
        raise
    if applied_edits is not None:
        result = _report_context_management(result, applied_edits, compaction)
    # A stream reads its files until it ends (an SSE error frame included); every other
    # return (early error, finished non-stream) is done with them here.
    if isinstance(result, StreamingResponse):
        result.body_iterator = _unlink_after(
            _thinking_events(result.body_iterator, req), temp_files
        )
    else:
        unlink_staged(temp_files)
        if (
            isinstance(result, JSONResponse)
            and result.status_code == 200
            and _hide_thinking(req)
        ):
            body = json.loads(bytes(result.body))
            for block in body.get("content", []):
                if block.get("type") == "thinking":
                    from ..reasoning_token import seal_reasoning

                    if block.get("thinking") and not block.get("signature"):
                        block["signature"] = seal_reasoning(block["thinking"])
                    block["thinking"] = ""
            result.body = json.dumps(body, ensure_ascii=False).encode()
            result.headers["content-length"] = str(len(result.body))
    return result


def _hide_thinking(req: AnthropicMessagesRequest) -> bool:
    # Local models expose reasoning, not Claude's separate progress-update channel.
    # Neither omitted nor updates is permission to return that reasoning text.
    return (req.thinking or {}).get("display") in ("omitted", "updates")


async def _thinking_events(body, req: AnthropicMessagesRequest):
    """Apply the public display policy across ordinary, document and server-tool streams.

    Keep byte fragments until a complete SSE frame, so splitting a UTF-8 codepoint
    never corrupts text. Preserve unknown frames and keepalives verbatim. Local
    reasoning uses the same local opaque envelope as Responses when hidden, so
    clients can replay it without losing reasoning continuity. This is not a
    cryptographic Claude signature. Visible reasoning retains an empty signature.
    """
    pending = b""
    thinking: dict[int, dict] = {}
    hide = _hide_thinking(req)

    def frame(event):
        return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode()

    async for chunk in body:
        pending += chunk.encode() if isinstance(chunk, str) else bytes(chunk)
        while b"\n\n" in pending:
            raw, pending = pending.split(b"\n\n", 1)
            # No thinking block open and no thinking block can start in this frame: pass it
            # through without parsing (same bytes the parse path would yield).
            if not thinking and b'"thinking"' not in raw and b"\\u" not in raw:
                yield raw + b"\n\n"
                continue
            payload = [
                ln[5:].strip() for ln in raw.splitlines() if ln.startswith(b"data:")
            ]
            try:
                event = json.loads(b"\n".join(payload))
            except (ValueError, UnicodeDecodeError):
                yield raw + b"\n\n"
                continue
            if not isinstance(event, dict):
                yield raw + b"\n\n"
                continue
            kind, index = event.get("type"), event.get("index")
            if not isinstance(index, int):  # message-level events pass through
                yield raw + b"\n\n"
                continue
            if (
                kind == "content_block_start"
                and event.get("content_block", {}).get("type") == "thinking"
            ):
                block = event["content_block"]
                thinking[index] = {
                    "signed": False,
                    "empty_sent": False,
                    "signature": block.get("signature", ""),
                    "reasoning": [block.get("thinking", "")] if hide else [],
                }
                if hide and block.get("thinking"):
                    block["thinking"] = ""
                    yield frame(event)
                    continue
            state = thinking.get(index)
            if state is not None:
                delta = event.get("delta", {})
                if (
                    kind == "content_block_delta"
                    and delta.get("type") == "signature_delta"
                ):
                    state["signed"] = True
                elif (
                    kind == "content_block_delta"
                    and delta.get("type") == "thinking_delta"
                    and hide
                ):
                    state["reasoning"].append(delta.get("thinking", ""))
                    if not state["empty_sent"]:
                        delta["thinking"] = ""
                        yield frame(event)
                        state["empty_sent"] = True
                    continue
                elif kind == "content_block_stop":
                    if hide and not state["empty_sent"]:
                        yield frame(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {"type": "thinking_delta", "thinking": ""},
                            }
                        )
                    if not state["signed"]:
                        from ..reasoning_token import seal_reasoning

                        signature = state["signature"]
                        if hide and not signature and any(state["reasoning"]):
                            signature = seal_reasoning("".join(state["reasoning"]))
                        yield frame(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": signature,
                                },
                            }
                        )
                    del thinking[index]
            yield raw + b"\n\n"
    if pending:
        yield pending


async def _unlink_after(body, paths: list[str]):
    try:
        async for chunk in body:
            yield chunk
    finally:
        unlink_staged(paths)


async def _prepare_message(
    req: AnthropicMessagesRequest, request: Request, _temp_files: list[str]
):
    """Everything before generation: a ``_Prepared`` request, or the response that answers it early.

    Requests that declare server tools (web_search / web_fetch) or MCP servers run the
    generate -> execute -> continue loop in ``server_tools.anthropic_loop``, which calls this
    handler again for each generation round with the server tools rewritten as plain
    functions (so the recursion takes the ordinary path below).
    """
    registry = request.app.state.registry
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    _check_permission(request, "can_infer")
    from ..capability_gate import enforce_anthropic

    enforce_anthropic(registry, req)
    from ..anthropic_client_tools import fill_client_tool_schemas
    from ..file_refs import FileRefError, has_file_refs, resolve_file_refs

    # bash_* / text_editor_* / memory_* are declared by type only; the model needs their schema.
    fill_client_tool_schemas(req.tools)
    from ..server_tools.anthropic_loop import create_with_server_tools, has_server_tools

    # Files API references ({"source": {"type": "file", "file_id": ...}}) become inline sources.
    if has_file_refs([m.content for m in req.messages]) or has_file_refs(req.system):
        try:
            from .responses import _file_access

            with _file_access(request):
                req = req.model_copy(
                    update={
                        "messages": [
                            AnthropicMessage(
                                role=m.role, content=resolve_file_refs(m.content)
                            )
                            for m in req.messages
                        ],
                        "system": resolve_file_refs(req.system),
                    }
                )
        except FileRefError as exc:
            return JSONResponse(
                status_code=exc.status,
                content={
                    "type": "error",
                    "error": {
                        "type": "not_found_error"
                        if exc.status == 404
                        else "invalid_request_error",
                        "message": exc.message,
                    },
                },
            )

    from ..anthropic_documents import create_documents, has_documents

    if has_documents([m.content for m in req.messages]):
        return await create_documents(req, request, create_message)

    if has_server_tools(req):
        return await create_with_server_tools(req, request)
    # Build messages list. The canonical system text (top-level `system` field +
    # any role="system" lifted from messages[]) is prepended once AFTER the lift
    # block below — do NOT add it here, or it gets lifted back out and the merge
    # duplicates it / leaves `messages` (what generation consumes) system-less.
    messages = []

    # Extract cache_control hints and compute KV cache breakpoint offsets.
    # char_offsets are cumulative character positions in the system text
    # where the engine should save KV prefix cache entries.
    _cache_hints, _kv_cache_breakpoints = _extract_cache_control_hints(req.system)
    req._anthropic_orig_system = req.system
    from yunshu_engine.prompt_caching import mark_anthropic

    _drop_token_counters(req)
    try:
        req._prompt_cache_plan = mark_anthropic(req)  # type: ignore[attr-defined]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if _kv_cache_breakpoints:
        logger.debug(
            "Anthropic cache_control breakpoints (char offsets): %s",
            _kv_cache_breakpoints,
        )

    has_images = any(_has_image_blocks(m.content) for m in req.messages)

    # Convert Anthropic messages to OpenAI-compatible format
    # This properly handles tool_use/tool_result blocks instead of flattening them
    converted_msgs, _ = convert_messages(
        req.messages,
        has_images=has_images,
        temp_files=_temp_files,
    )
    messages.extend(converted_msgs)

    # Anthropic API semantics: role="system" entries in messages[] should be
    # lifted into the canonical system field, not left in the messages list.
    # This matches omlx behavior and ensures correct cache key computation.
    # Keep reminders at instruction priority; changing them can invalidate a
    # prefix hit, but converting them to user text changes request semantics.
    _system_parts: list[str] = []
    _filtered_messages: list[dict] = []
    _in_place = _keeps_mid_system(registry, req.model)
    _lead = True
    from yunshu_engine.message_adapter import (
        is_token_counter_message,
        post_tool_note_indexes,
    )

    messages = [m for m in messages if not is_token_counter_message(m)]
    # A note right after a tool result stays in place (omlx 5a0a15a7): lifting it into the
    # system block would rewrite the prompt's front every turn.
    _post_tool = post_tool_note_indexes(messages)
    for _idx, msg in enumerate(messages):
        if (
            msg.get("role") == "system"
            and (_lead or not _in_place)
            and _idx not in _post_tool
        ):
            _c = msg.get("content", "")
            # With image blocks anywhere in the request every message's content is a list
            # of parts (Claude Code's mid-conversation system reminders included).
            if isinstance(_c, list):
                _c = "\n".join(
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in _c
                )
            _system_parts.append(_c or "")
        else:
            _lead = False
            _filtered_messages.append(msg)
    messages = _filtered_messages
    # Canonical system text = top-level `system` field, then any lifted
    # role="system" entries from messages[].
    _all_system: list[str] = []
    if req.system:
        _all_system.append(
            extract_text(req.system) if isinstance(req.system, list) else req.system
        )
    _all_system.extend(p for p in _system_parts if p)
    # snapshot the ORIGINAL system (the list-of-blocks carrying cache_control)
    # before collapsing it to a string below. _cacheable_prefix_token_count needs the LIST
    # form to locate the cache_control breakpoint, so the cache_creation_input_tokens
    # logic was DEAD once req.system became a string here (the helper returns 0 for a str) —
    # cache_creation_input_tokens was always 0 even with cache_control breakpoints.
    if _all_system:
        req.system = "\n\n".join(_all_system)
        # Re-prepend ONE canonical system message so it actually reaches the
        # engine — `messages` is what generation consumes (the lift moved it out).
        messages.insert(0, {"role": "system", "content": req.system})

    stop = req.stop_sequences or []

    # Thinking-mode prompt injection — needed for models that don't
    # natively emit <think>...</think> via their chat template (e.g.,
    # Qwen2.5-*-Instruct). The Anthropic API contract requires returning
    # a "thinking" content block whenever thinking={enabled, budget_tokens}
    # is set, so we inject a system instruction telling the model to
    # wrap its reasoning. Native-thinking models (Qwen3 etc.) ignore the
    # added hint because their template emits <think> tokens regardless.
    if (
        req.thinking
        and isinstance(req.thinking, dict)
        and req.thinking.get("type") == "enabled"
    ):
        # A model whose template already opens <think> (card: reasoning.supported)
        # reasons natively: enable_thinking/thinking_budget reach its template, and
        # a prompt instruction or regex grammar would only fight it. Models without
        # native reasoning get the instruction (and, without tools, the grammar).
        _native_reasoning = _model_reasons_natively(registry, req.model)
        _inject_thinking_instruction(registry, messages, req)
        # Always emit a thinking block (empty placeholder if the model stayed silent):
        # Anthropic returns one whenever thinking={enabled}.
        req._thinking_prompt_injected = True
        if not _native_reasoning:
            # When there are no tools and no explicit grammar already requested,
            # force the model to start with <think>...</think> via a regex
            # grammar. This is the most reliable way to guarantee the Anthropic
            # response contains a "thinking" content block.
            if (
                not req.tools
                and getattr(req, "json_schema", None) is None
                and getattr(req, "grammar", None) is None
                and getattr(req, "response_format", None) is None
            ):
                req._forced_thinking_grammar = {
                    "type": "regex",
                    # Require at least one non-trivial character inside <think>...</think>
                    # so the model can't satisfy the grammar with an empty block.
                    "pattern": r"<think>[\s\S]+?</think>[\s\S]*",
                }

    # Inject tool definitions into system prompt if provided
    if req.tools:
        tool_prompt = (
            "\n\nYou have access to the following tools. When you need to call a tool, "
        )
        tool_prompt += 'output a tool call in the following format:\n<tool_call>{"name": "...", "arguments": {...}}</tool_call>\n\n'
        tool_prompt += "Available tools:\n"
        for tool in req.tools:
            tool_prompt += f"- {tool.name}"
            if tool.description:
                tool_prompt += f": {tool.description}"
            if tool.input_schema:
                tool_prompt += f"\n  Parameters: {tool.input_schema}"
            tool_prompt += "\n"

        # Track grammar enforcement for "any" / "tool" tool_choice — pure
        # prompt-injection ("You MUST call …") is advisory; LLMs frequently
        # ignore it and emit prose. Attach a regex grammar that forces the
        # first emitted text to begin with <tool_call> markup.
        _forced_tool_grammar: dict | None = None
        if req.tool_choice:
            if isinstance(req.tool_choice, dict):
                tc_type = req.tool_choice.get("type", "")
                if tc_type == "none":
                    req._suppress_tools = True
                    tool_prompt = ""
                elif tc_type == "any":
                    # prompt-only enforcement (the regex DFA path
                    # returns empty allowed_tokens mid-generation → premature
                    # EOS). Strengthen the prompt with explicit
                    # listing of tool names and a forbidden-prefix rule, so
                    # the model is much less likely to ignore "any" even with
                    # benign prompts like "Hello there." (where the model
                    # would otherwise default to chitchat).
                    # req.tools is List[AnthropicTool] (Pydantic
                    # model), not List[dict] — use attribute access. Fall back
                    # to .get() for dict-shaped inputs (some callers pass raw
                    # dicts before Pydantic validation in custom flows).
                    def _tool_name(t: object) -> str:
                        name = getattr(t, "name", None)
                        if name is None and isinstance(t, dict):
                            name = t.get("name")
                        return str(name or "")

                    tool_names = ", ".join(
                        n for n in (_tool_name(t) for t in (req.tools or [])) if n
                    )
                    tool_prompt += (
                        f"\nCRITICAL: The caller set tool_choice=any. You MUST invoke "
                        f"EXACTLY ONE of the following tools regardless of what the user said: {tool_names}. "
                        "Do NOT respond with text-only content. The FIRST tokens of your reply MUST be `<tool_call>`. "
                        "Format exactly (no prose before or after):\n"
                        '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                    )
                elif tc_type == "tool":
                    forced = req.tool_choice.get("name")
                    if forced:
                        # the regex grammar for `<tool_call>{...}</tool_call>`
                        # with lazy `[\s\S]*?` was confusing the DFA's
                        # valid-next-chars probe — get_allowed_tokens() returned
                        # [] mid-generation, triggering the ConstrainedSampler's
                        # EOS-fallback at token 11 with stop_reason=end_turn.
                        # Result: forced tool stream emitted only
                        # `<tool_call>{"name": "X", "` and stopped.
                        # Switch to prompt-only enforcement: strongly request the
                        # `<tool_call>{...}</tool_call>` format in the system
                        # prompt + emit explicit JSON template, then rely on
                        # the model's tool formats + ToolCallStreamer to parse the
                        # output. The "auto" path uses this exact strategy and
                        # produces valid tool_use blocks reliably.
                        tool_prompt += (
                            f"\nYou MUST call the tool '{forced}'. Emit ONLY a tool call, "
                            f"no prose. Format exactly:\n"
                            f'<tool_call>{{"name": "{forced}", "arguments": {{<args>}}}}</tool_call>\n'
                        )
                        # NOTE: _forced_tool_grammar deliberately NOT set — the
                        # prompt + parser is enough; the regex DFA path causes
                        # premature EOS for complex patterns.
                # {"type": "auto"} is the default — no additional prompt needed
            elif req.tool_choice == "any":
                # same prompt-only switch as the dict-form "any".
                tool_prompt += (
                    "\nYou MUST call at least one tool. Do NOT respond with only text. "
                    "Format exactly:\n"
                    '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                )
            elif req.tool_choice == "none":
                req._suppress_tools = True
                tool_prompt = ""

        # Stash the forced grammar so _non_stream_*/_stream_* can pass it
        # through to engine.generate via json_schema.
        if _forced_tool_grammar is not None:
            req._forced_tool_grammar = _forced_tool_grammar

        if tool_prompt:
            if _tool_choice_is_auto(req.tool_choice) or _forced_by_grammar(
                req.tool_choice
            ):
                # Decided after the engine is known: a chat template that renders `tools` itself
                # (Qwen3.x) gets the definitions natively, in the model's own tool-call format;
                # otherwise this generic prompt is injected.
                req._tool_prompt_pending = tool_prompt
            else:
                messages = _inject_tool_prompt(messages, tool_prompt)

    # Resolve engine
    try:
        engine = await _resolve_engine(registry, req.model)
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "type": "error",
                "error": {
                    "type": "not_found_error"
                    if e.status_code == 404
                    else "overloaded_error",
                    "message": e.detail,
                },
            },
        )

    from ..model_guards import reject_embedding_only, reject_images_for_text_model

    try:
        reject_embedding_only(engine, req.model)
        from ..model_guards import validate_forced_tools

        validate_forced_tools(
            engine,
            req.tools,
            req.tool_choice,
            not (
                isinstance(req.tool_choice, dict)
                and req.tool_choice.get("disable_parallel_tool_use")
            ),
        )
        reject_images_for_text_model(engine, has_images)
    except HTTPException as e:
        for _tf_path in _temp_files:
            with contextlib.suppress(OSError):
                os.unlink(_tf_path)
        return JSONResponse(
            status_code=e.status_code,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": e.detail},
            },
        )

    _pending_tools = getattr(req, "_tool_prompt_pending", "")
    if _pending_tools and not _apply_native_tools(req, engine):
        messages = _inject_tool_prompt(messages, _pending_tools)

    from yunshu_engine.prompt_caching import strip_markers

    _plan = getattr(req, "_prompt_cache_plan", None)
    assert _plan is not None
    _plan["messages"] = messages
    messages = strip_markers(messages, _plan["markers"])
    req.system = strip_markers(req.system, _plan["markers"])
    req.messages = [
        m.model_copy(update={"content": strip_markers(m.content, _plan["markers"])})
        for m in req.messages
    ]

    # Reject prompts over the context window (400) or too large to prefill (413),
    # before we attempt generation (chat.py). Covers stream +
    # non-stream (before the stream branch below).
    try:
        from ..streaming import validate_context_window, validate_prefill_memory
        from ..token_budget import count_prompt_tokens_async

        _pf_tok = getattr(engine, "_tokenizer", None) or getattr(
            engine, "tokenizer", None
        )
        _pf_est = await count_prompt_tokens_async(messages, _pf_tok)
        if getattr(req, "_native_active", False):
            # native tool schemas are rendered by the template, outside `messages`
            from ..token_budget import estimate_tools_tokens

            _pf_est += estimate_tools_tokens(req.tools)
        validate_context_window(_pf_est, req.model, engine)
        validate_prefill_memory(_pf_est)
        from ..token_budget import plan_for_engine

        _th = req.thinking.get("budget_tokens") if req.thinking else None
        _tb = plan_for_engine(_pf_est, req.max_tokens, _th, req.model, engine)
        if _tb is not None and _tb.clamped:
            # prompt + thinking + answer must fit the window: grant what is left
            req.max_tokens = _tb.max_tokens_granted
            if _th is not None and req.thinking is not None:
                req.thinking = {
                    **req.thinking,
                    # the validator's own rule: budget_tokens < max_tokens
                    "budget_tokens": _clamped_thinking_budget(
                        _tb.thinking_budget_granted, req.max_tokens
                    ),
                }
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": e.detail},
            },
        )
    except Exception:
        logger.debug("anthropic prefill validation skipped", exc_info=True)

    # Validate logit_bias before the stream branch: inside the _stream_anthropic generator the
    # 200 + SSE headers are already sent, so a NaN / out-of-range bias must be refused here.
    try:
        _canonical(req, engine, stop=None)
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": e.detail},
            },
        )

    loaded_adapter = _apply_lora_adapter(engine, req.lora_adapter)
    return _Prepared(
        engine=engine,
        messages=messages,
        req=req,
        stop=stop,
        lora_adapter=loaded_adapter,
        kv_cache_breakpoints=_kv_cache_breakpoints,
    )


@dataclass
class _Prepared:
    engine: Any
    messages: list
    req: AnthropicMessagesRequest
    stop: list
    lora_adapter: Any
    kv_cache_breakpoints: Any


async def _create_message(
    req: AnthropicMessagesRequest, request: Request, _temp_files: list[str]
):
    """Anthropic Messages API endpoint.

    Requests that declare server tools (web_search / web_fetch) or MCP servers run the
    generate -> execute -> continue loop in ``server_tools.anthropic_loop``, which calls this
    handler again for each generation round with the server tools rewritten as plain
    functions (so the recursion takes the ordinary path below).
    """
    prepared = await _prepare_message(req, request, _temp_files)
    if not isinstance(prepared, _Prepared):
        return prepared
    engine, messages, req = prepared.engine, prepared.messages, prepared.req
    stop, loaded_adapter = prepared.stop, prepared.lora_adapter
    _kv_cache_breakpoints = prepared.kv_cache_breakpoints
    _plan = req._prompt_cache_plan

    if req.stream:
        return ClosingStreamingResponse(
            _stream_anthropic(
                engine,
                messages,
                req,
                stop,
                request,
                temp_files=_temp_files,
                lora_adapter=loaded_adapter,
                kv_cache_breakpoints=_kv_cache_breakpoints,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    # Structurally FORCE a required/named tool_choice via an assistant prefill (non-stream
    # only — the stream path keeps its ToolCallStreamer forced-name). Anthropic's forced
    # enforcement here is otherwise PROMPT-ONLY (advisory: the regex/DFA grammar was
    # reverted for premature-EOS), so the model could still answer with prose. The prefill
    # commits the assistant turn to a tool call (continue_final_message); it's prepended
    # back before parsing in the non-stream handlers.
    req._tool_prefill = ""
    if (
        not getattr(req, "_suppress_tools", False)
        and req.tools
        and not (
            getattr(req, "_native_active", False)
            and _forced_by_grammar(req.tool_choice)
        )
    ):
        _tc = req.tool_choice
        _tc_type = _tc.get("type") if isinstance(_tc, dict) else _tc
        # Force only the OPENING marker — the model then emits a complete, parseable
        # <tool_call>{…}</tool_call>. (A deeper prefill into the arguments left the markup
        # unclosed/unparseable.) The tool name is steered by the system prompt above and,
        # for the named case, _enforce_anthropic_tool_choice drops any wrong-named call.
        if _tc_type in ("any", "tool"):
            req._tool_prefill = "<tool_call>\n"
        if req._tool_prefill:
            from .chat import _append_tool_prefill

            messages = _append_tool_prefill(messages, req._tool_prefill, engine)
            # Diagnostic rendering must include the same assistant continuation.
            # Keep the marked source intact so cache boundaries still map exactly.
            _plan["messages"] = _append_tool_prefill(
                _plan["messages"], getattr(req, "_tool_prefill", "")
            )

    # Non-streaming: register with request tracker for cancellation support
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    _ns_tracker = None
    _ns_gen = None
    _ns_cancel_event = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _ns_tracker = get_request_tracker()
        _ns_gen = _ns_tracker.register(message_id, req.model)
        _ns_cancel_event = _ns_gen.cancel_event
    except Exception:
        _ns_tracker = None

    try:
        return await _non_stream(
            engine,
            messages,
            req,
            stop,
            cancel_event=_ns_cancel_event,
            lora_adapter=loaded_adapter,
            kv_cache_breakpoints=_kv_cache_breakpoints,
            request=request,
        )
    finally:
        _release_lora_adapter(engine, loaded_adapter)
        if _ns_tracker is not None:
            with contextlib.suppress(Exception):
                _ns_tracker.unregister(message_id)
        # Clean up temp files created for image blocks
        import os as _os

        for _tf_path in _temp_files:
            with contextlib.suppress(OSError):
                _os.unlink(_tf_path)


async def _resolve_engine(registry: EngineRegistry, model_id: str):
    """Resolve the engine serving ``model_id``."""
    engine = registry.get_engine()

    # Single-model mode serves the loaded model under ANY requested name (placeholder),
    # like /chat/completions and /v1/responses — accept the global engine when it's up
    # instead of 404-ing on a model-id mismatch (e.g. the default "local"). Only fall
    # through to the model manager (multi-model mode, where registry.get_engine() is None).
    if engine is not None and engine.is_loaded:
        return engine

    # Multi-model mode

    try:
        engine = await registry.get_engine_for_model(model_id)
    except (KeyError, Exception):
        engine = None

    if engine is None:
        if registry.get_engine() is None:
            raise HTTPException(status_code=503, detail="Engine not initialized")
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    return engine


def _canonical(req, engine, **kw):
    """The request's canonical form; a bad field is a 400 invalid_request_error."""
    try:
        return _parse_anthropic(req, engine, **kw)
    except RequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _non_stream(
    engine,
    messages,
    req,
    stop,
    cancel_event=None,
    lora_adapter=None,
    kv_cache_breakpoints=None,
    request=None,
):
    """Non-streaming response."""
    from fastapi.responses import JSONResponse

    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    creq = _canonical(
        req,
        engine,
        stop=stop,
        lora_adapter=lora_adapter,
        kv_cache_breakpoints=kv_cache_breakpoints,
    )
    try:
        _gen_coro = engine.generate(
            prompt=messages,
            **to_engine_kwargs(creq, cancel_event=cancel_event),
        )
        # disconnect guard: a vanished client stops the generation.
        if request is not None:
            result = await run_with_disconnect_guard(
                request, _gen_coro, cancel_event=cancel_event
            )
            if result is None:
                raise HTTPException(status_code=499, detail="Client disconnected")
        else:
            result = await _gen_coro
    except HTTPException:
        raise  # let the disconnect (499) propagate, not become a 500
    except Exception as e:
        if not isinstance(e, MemoryError):
            logger.error(f"Anthropic generation error: {e}", exc_info=True)
        status, body = anthropic_error(e)
        return JSONResponse(status_code=status, content=body)

    # Engine.generate returns a dict.
    def _g(name, default=0):
        v = result.get(name)
        return default if v is None else v

    prompt_toks = _g("prompt_tokens", 0)
    completion_toks = _g("completion_tokens", 0)
    text = _g("text", "")
    finish_reason = _g("finish_reason", None)
    cached_toks = _g("cached_tokens", 0) or 0
    # completion_toks already includes reasoning (subset, not addend) — don't
    # re-add it (double-count). Matches the chat endpoint + the batched path above.
    _record_metrics(prompt_toks, completion_toks)
    content = []
    visible_text = text
    # ALWAYS separate reasoning from the visible text. Native-thinking models
    # (Qwen3/DeepSeek-R1/GLM-Z1) emit CoT by DEFAULT, independent of the request's
    # thinking config — so gating extract_thinking on enable_thinking leaked the raw
    # <think>…</think> + the entire CoT into the visible text block whenever the client
    # didn't pass thinking={type:enabled}. chat.py/responses.py route reasoning
    # unconditionally; Anthropic was the lone outlier. extract_thinking is a no-op when
    # there are no think tags, so non-thinking models are unaffected.
    from ..streaming import extract_thinking

    thinking_text, visible_text = extract_thinking(text, req.model)
    # A thinking block is returned when there IS reasoning or thinking was requested (the Anthropic
    # placeholder for an injected-but-silent reasoning).
    if thinking_text or getattr(req, "_thinking_prompt_injected", False):
        content.append({"type": "thinking", "thinking": thinking_text, "signature": ""})
    text_block: dict = {"type": "text", "text": visible_text}

    # Check for matched stop sequences — trim BEFORE tool call extraction.
    # Some engine paths trim the stop sequence themselves before returning
    # `finish_reason=="stop"`. In that case, recover by reporting the
    # caller's stop_sequences[0] (correct when only one stop was passed,
    # and "<stop_sequence>" as a placeholder otherwise) so `stop_reason`
    # is set truthfully per Anthropic's protocol.
    matched_stop = _detect_matched_stop(
        visible_text,
        stop,
        finish_reason,
        stopped_by_stop_sequence=_g("stopped_by_stop_sequence", None),
    )
    if matched_stop and visible_text:
        idx = visible_text.find(matched_stop)
        if idx != -1:
            visible_text = visible_text[:idx]
            text_block["text"] = visible_text

    # Include logprobs in the text content block if requested
    if req.logprobs:
        _result_lp = _g("logprobs", None)
        if _result_lp:
            formatted_lp = _format_anthropic_logprobs(_result_lp)
            if formatted_lp:
                text_block["logprobs"] = formatted_lp

    content.append(text_block)

    # Extract tool calls from model output if tools were provided
    _suppress_tool_extraction = getattr(req, "_suppress_tools", False)
    has_tool_calls = False
    if _suppress_tool_extraction and req.tools:
        # tool_choice="none" suppresses tool_use emission, but the model may still
        # emit tool-call markup — keep it out of the visible text.
        text_block["text"] = parse_tool_output(
            visible_text, tool_formats(engine), req.tools
        )[1]
    if req.tools and not _suppress_tool_extraction:
        # Prepend the forced-tool prefill (if any) so the markup is complete for the
        # parser — the model only generated the continuation after it.
        _parse_text = getattr(req, "_tool_prefill", "") + visible_text
        tool_calls, cleaned = parse_tool_output(
            _parse_text, tool_formats(engine), req.tools
        )
        # enforce a forced/none-parallel tool_choice post-generation (parity with
        # chat's _enforce_tool_choice) — drop wrong-named / surplus calls.
        tool_calls = _enforce_anthropic_tool_choice(tool_calls, req.tool_choice)
        tool_calls = coerce_tool_calls(tool_calls, req.tools)
        if tool_calls:
            has_tool_calls = True
            # Replace the text block with the markup-free text
            text_block["text"] = cleaned
            # Per Anthropic spec: omit empty text blocks when tool_use is present
            if not cleaned.strip():
                content.remove(text_block)
            for tc in tool_calls:
                tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
                try:
                    inp = (
                        json.loads(tc["arguments"])
                        if isinstance(tc["arguments"], str)
                        else tc["arguments"]
                    )
                except (json.JSONDecodeError, TypeError):
                    inp = {}
                content.append(
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": tc["name"],
                        "input": inp,
                    }
                )

    stop_reason = map_stop_reason(
        finish_reason, matched_stop, has_tool_calls=has_tool_calls
    )

    # completion_toks already includes reasoning tokens (reasoning_tokens is the
    # detail subset, not an addend) — same fix as chat.py.
    _reasoning_tok = _g("reasoning_tokens", 0) or 0
    if _reasoning_tok == 0 and thinking_text:
        # a model whose reasoning the engine did not count: derive the detail (a subset of the
        # completion tokens, never an addend) from the extracted text
        try:
            _tok = getattr(engine, "_tokenizer", None) or getattr(
                engine, "tokenizer", None
            )
            if _tok is not None and hasattr(_tok, "encode"):
                _reasoning_tok = len(_tok.encode(thinking_text))
        except Exception:
            logger.debug("failed to count thinking tokens", exc_info=True)
    _total_output = completion_toks
    _lg_cache_tok = getattr(engine, "_tokenizer", None) or getattr(
        engine, "tokenizer", None
    )
    _lg_input, _lg_creation, _lg_read = _anthropic_cache_usage(
        prompt_toks,
        cached_toks,
        _cacheable_prefix_token_count(
            getattr(req, "_anthropic_orig_system", req.system),
            kv_cache_breakpoints,
            _lg_cache_tok,
            getattr(req, "_prompt_cache_plan", None),
        ),
    )
    _usage: dict[str, Any] = {
        "input_tokens": _lg_input,
        "output_tokens": _total_output,
        "cache_creation_input_tokens": _lg_creation,
        "cache_read_input_tokens": _lg_read,
    }
    if _reasoning_tok > 0:
        _usage["output_tokens_details"] = {
            "reasoning_tokens": clamp_detail(_reasoning_tok, _total_output)
        }

    return JSONResponse(
        {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": req.model,
            "stop_reason": stop_reason,
            "stop_sequence": public_stop_sequence(matched_stop),
            "usage": _usage,
        }
    )


def _open_stream(
    engine, messages, req, stop, temp_files, lora_adapter, kv_cache_breakpoints
) -> Round:
    """A prepared streaming round: the pipeline events and the encoder of one message, the
    request registered with the tracker (cancel support). ``close()`` releases the LoRA adapter,
    the tracker entry and the staged files, and records metrics."""
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    creq = _canonical(
        req,
        engine,
        stop=stop,
        lora_adapter=lora_adapter,
        kv_cache_breakpoints=kv_cache_breakpoints,
    )
    # tool_choice="none" sets _suppress_tools (see above): the model is told not to
    # call tools and its prompt is emptied of them, so streaming must NOT extract
    # tool_use blocks either — otherwise stray tool-call markup becomes a tool_use
    # block + stop_reason="tool_use", which "none" forbids (non-streaming already
    # honors this via _suppress_tool_extraction).
    has_tools = (
        req.tools is not None
        and len(req.tools) > 0
        and not getattr(req, "_suppress_tools", False)
    )
    # thread the forced tool name + parallel cap so streaming enforces tool_choice
    # like the non-streaming path (parity with chat's ToolCallStreamer wiring).
    _tc = req.tool_choice if isinstance(req.tool_choice, dict) else None
    _forced_name = _tc.get("name") if (_tc and _tc.get("type") == "tool") else None
    _allow_parallel = not (_tc.get("disable_parallel_tool_use") if _tc else False)
    _tool_streamer = (
        ToolCallStreamer(
            tool_formats(engine),
            forced_tool_name=_forced_name,
            allow_parallel=_allow_parallel,
            tools=req.tools,
        )
        if has_tools
        else None
    )
    # Register with request tracker for cancellation support
    _anth_tracker = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _anth_tracker = get_request_tracker()
        _anth_gen = _anth_tracker.register(message_id, req.model)
    except Exception:
        _anth_gen = None
    cancel_event = _anth_gen.cancel_event if _anth_gen else None

    def _split(inp_tokens: int, cached_toks: int) -> tuple[int, int, int]:
        """The shared faithful accounting (input + creation + read == prompt) with the REAL
        cacheable-prefix token count, not bool(breakpoints) (which capped creation at 1)."""
        return _anthropic_cache_usage(
            inp_tokens,
            cached_toks,
            _cacheable_prefix_token_count(
                getattr(req, "_anthropic_orig_system", req.system),
                kv_cache_breakpoints,
                getattr(engine, "_tokenizer", None)
                or getattr(engine, "tokenizer", None),
                getattr(req, "_prompt_cache_plan", None),
            ),
        )

    enc = AnthropicEncoder(
        message_id=message_id, model=req.model, cache_split=_split, stop=stop
    )
    events = OutputEvents(
        engine.generate_stream(
            prompt=messages, **to_engine_kwargs(creq, cancel_event=cancel_event)
        ),
        tool_streamer=_tool_streamer if has_tools else None,
        scan_stop=stop or None,
    )

    def _close() -> None:
        _release_lora_adapter(engine, lora_adapter)
        if _anth_tracker is not None:
            try:
                _anth_tracker.unregister(message_id)
            except Exception:
                logger.debug("tracker unregister failed", exc_info=True)
        # Clean up temp files created for image blocks during streaming
        unlink_staged(temp_files or [])
        # output_tokens already includes reasoning tokens: do NOT add them again.
        _record_metrics(enc.input_tokens, enc.output_tokens)

    return Round(
        events=events,
        encoder=enc,
        meta=RoundMeta(req.model, message_id, cancel_event),
        _close=_close,
    )


async def _stream_anthropic(
    engine,
    messages,
    req,
    stop,
    request,
    temp_files=None,
    lora_adapter=None,
    kv_cache_breakpoints=None,
) -> AsyncIterator[bytes]:
    """Anthropic SSE streaming with keepalive, disconnect detection, and tool-use deltas."""
    rnd = _open_stream(
        engine, messages, req, stop, temp_files, lora_adapter, kv_cache_breakpoints
    )
    enc, events = rnd.encoder, rnd.events

    async def _token_source():
        async for ev in events:
            for d in enc.feed(ev, events.state):
                yield anthropic_sse(d)
        for d in enc.finish(events.state):
            yield anthropic_sse(d)

    try:
        async for event in with_sse_keepalive(
            _token_source(),
            http_request=request,
            cancel_event=rnd.meta.cancel_event,
        ):
            yield event.encode("utf-8") if isinstance(event, str) else event

        # Safety close: blocks still open after the generator completed (an early exit such as
        # max_tokens or generator GC) stop before message_stop; a no-op after a normal finish.
        for d in enc.close_open():
            yield anthropic_sse(d).encode()
        # Only emit message_stop on normal completion, NOT after errors
        yield anthropic_sse(enc.message_stop()).encode()
    except MemoryError as mem_exc:
        prompt_body = anthropic_prompt_too_long(mem_exc)
        if prompt_body is not None:
            yield f"event: error\ndata: {json.dumps(prompt_body)}\n\n".encode()
            return
        for d in enc.abort():
            yield anthropic_sse(d).encode()
        error_event = {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Out of GPU memory"},
        }
        yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()
    except Exception as _stream_exc:
        logger.error("Anthropic streaming error", exc_info=True)
        for d in enc.abort():
            yield anthropic_sse(d).encode()
        error_event = {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": str(_stream_exc)
                if isinstance(_stream_exc, EngineStreamError)
                else "Internal server error",
            },
        }
        yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()
    finally:
        await rnd.aclose()


async def anthropic_round(req: AnthropicMessagesRequest, request: Request) -> Round:
    """One streaming Messages generation, prepared but not consumed (a server-tool loop drives it).

    Runs everything ``create_message`` does before generation. ``Round.response`` is set instead of
    ``events`` when the request is answered early (a refusal, a compaction pause, documents, server
    tools); otherwise iterate ``events`` through ``encoder.feed`` / ``finish`` and call ``close()``."""
    req = req.model_copy(update={"stream": True})
    early, _, _ = await _begin(req, request)
    if early is not None:
        return Round(response=early)
    temp_files: list[str] = []
    try:
        prepared = await _prepare_message(req, request, temp_files)
    except BaseException:
        unlink_staged(temp_files)
        raise
    if not isinstance(prepared, _Prepared):
        unlink_staged(temp_files)
        return Round(response=prepared)
    try:
        return _open_stream(
            prepared.engine,
            prepared.messages,
            prepared.req,
            prepared.stop,
            temp_files,
            prepared.lora_adapter,
            prepared.kv_cache_breakpoints,
        )
    except BaseException:
        _release_lora_adapter(prepared.engine, prepared.lora_adapter)
        unlink_staged(temp_files)
        raise


def _format_anthropic_logprobs(logprobs_list: list[dict] | None) -> list[dict] | None:
    """Format per-token logprobs from GenerationOutput into Anthropic Messages format.

    Anthropic returns logprobs as an array in each text content block:
    [{"token": str, "logprob": float, "top_logprobs": [{"token": str, "logprob": float}, ...]}]

    Returns None if no valid logprobs entries are found.
    """
    # Type/length guard (not truthiness): a raw mx.array would raise on `not x`.
    if not isinstance(logprobs_list, (list, tuple)) or len(logprobs_list) == 0:
        return None
    entries = []
    for lp_entry in logprobs_list:
        if not isinstance(lp_entry, dict):
            continue
        top_lps = lp_entry.get("top_logprobs", [])
        decoded_top = [
            {"token": tlp.get("token", ""), "logprob": tlp.get("logprob", 0.0)}
            for tlp in top_lps
        ]
        entries.append(
            {
                "token": lp_entry.get("token", ""),
                "logprob": lp_entry.get("logprob", 0.0),
                "top_logprobs": decoded_top,
            }
        )
    return entries if entries else None


@router.post("/messages/count_tokens")
async def count_tokens(req: AnthropicCountTokensRequest, request: Request):
    """Token counting endpoint (Anthropic compatible).

    Returns Anthropic-format errors on failure:
      {"type": "error", "error": {"type": "...", "message": "..."}}
    """
    registry = request.app.state.registry
    _check_permission(request, "can_infer")
    if (bad := _version_error(req, request)) is not None:
        return bad
    _apply_clear_at(req)
    try:
        _cm_applied, _ = await _apply_context_management(registry, req)
    except ContextEditError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": str(exc)},
            },
        )
    from ..anthropic_client_tools import fill_client_tool_schemas
    from ..anthropic_documents import has_documents, prepare_documents
    from ..file_refs import has_file_refs, resolve_file_refs

    if has_file_refs([m.content for m in req.messages]):
        from .responses import _file_access

        with _file_access(request):
            req = req.model_copy(
                update={
                    "messages": [
                        AnthropicMessage(
                            role=m.role, content=resolve_file_refs(m.content)
                        )
                        for m in req.messages
                    ]
                }
            )
    if has_documents([m.content for m in req.messages]):
        req, _ = await prepare_documents(
            req, bool(getattr(registry.get_engine(), "has_vision", False))
        )
    fill_client_tool_schemas(req.tools)
    try:
        engine = await _resolve_engine(registry, req.model)
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "type": "error",
                "error": {
                    "type": "not_found_error" if e.status_code == 404 else "api_error",
                    "message": e.detail,
                },
            },
        )

    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None:
        return JSONResponse(
            status_code=503,
            content={
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": "No tokenizer available",
                },
            },
        )

    # Apply chat template for accurate token counting (plain-text join undercounts
    # by missing role markers, special tokens, and generation prompt).
    messages = []
    _native_tools = None
    # mirror create_message's system-lift. Generation
    # LIFTS any role="system" entries out of messages[] and MERGES them with the top-level
    # `system` into ONE canonical system block. count_tokens previously counted only the
    # top-level system here and left the lifted ones in the converted list below, rendering
    # a SECOND <|system|> wrapper per lifted message → an overcount vs the real prompt.
    # Collect them all now (top-level first, then in-message order) and drop them from the
    # converted messages below.
    _sys_parts: list[str] = []
    if req.system:
        _sys_parts.append(
            extract_text(req.system) if isinstance(req.system, list) else req.system
        )
    for _m in req.messages:
        if getattr(_m, "role", None) == "system":
            _c = _m.content
            _sys_parts.append(extract_text(_c) if isinstance(_c, list) else (_c or ""))
    _sys_parts = [p for p in _sys_parts if p]
    if _sys_parts:
        messages.append({"role": "system", "content": "\n\n".join(_sys_parts)})

    # Include tool definitions in the system prompt so that the token count
    # matches what the actual /messages endpoint would send. Mirrors the
    # tool-prompt injection in create_message (lines 532-552).
    if req.tools:
        tool_prompt = (
            "\n\nYou have access to the following tools. When you need to call a tool, "
        )
        tool_prompt += 'output a tool call in the following format:\n<tool_call>{"name": "...", "arguments": {...}}</tool_call>\n\n'
        tool_prompt += "Available tools:\n"
        for tool in req.tools:
            tool_prompt += f"- {tool.name}"
            if tool.description:
                tool_prompt += f": {tool.description}"
            if tool.input_schema:
                tool_prompt += f"\n  Parameters: {tool.input_schema}"
            tool_prompt += "\n"
        # mirror create_message's EXACT enforcement templates so
        # count_tokens doesn't under-report for tool_choice=any/tool (the old short text
        # was ~20-60 tokens shorter than what generation actually injects).
        if req.tool_choice:
            _tc_tool_names = ", ".join(
                n
                for n in (
                    (
                        getattr(t, "name", None)
                        or (t.get("name") if isinstance(t, dict) else None)
                    )
                    for t in (req.tools or [])
                )
                if n
            )
            if isinstance(req.tool_choice, dict):
                tc_type = req.tool_choice.get("type", "")
                if tc_type == "none":
                    tool_prompt = ""
                elif tc_type == "any":
                    tool_prompt += (
                        f"\nCRITICAL: The caller set tool_choice=any. You MUST invoke "
                        f"EXACTLY ONE of the following tools regardless of what the user said: {_tc_tool_names}. "
                        "Do NOT respond with text-only content. The FIRST tokens of your reply MUST be `<tool_call>`. "
                        "Format exactly (no prose before or after):\n"
                        '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                    )
                elif tc_type == "tool":
                    forced = req.tool_choice.get("name")
                    if forced:
                        tool_prompt += (
                            f"\nYou MUST call the tool '{forced}'. Emit ONLY a tool call, "
                            f"no prose. Format exactly:\n"
                            f'<tool_call>{{"name": "{forced}", "arguments": {{<args>}}}}</tool_call>\n'
                        )
            elif req.tool_choice == "any":
                tool_prompt += (
                    "\nYou MUST call at least one tool. Do NOT respond with only text. "
                    "Format exactly:\n"
                    '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                )
            elif req.tool_choice == "none":
                tool_prompt = ""
        if tool_prompt and (
            _tool_choice_is_auto(req.tool_choice) or _forced_by_grammar(req.tool_choice)
        ):
            # Same decision as create_message: a template that renders tools itself gets the
            # definitions natively (no injected prompt), so count what the engine will render.
            if _apply_native_tools(req, engine):
                _native_tools = (
                    req._native_tools if hasattr(req, "_native_tools") else None
                )
                tool_prompt = ""
        if tool_prompt:
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] += tool_prompt
            else:
                messages.insert(0, {"role": "system", "content": tool_prompt.strip()})

    # Mirror create_message's thinking-instruction injection (lines 751-767) so
    # input_tokens reflects what /messages actually sends for thinking-enabled
    # requests — it was previously omitted, under-counting by the instruction block.
    # .
    _inject_thinking_instruction(registry, messages, req)

    # Use the same conversion as /messages for accurate token counting.
    # extract_text flattens tool_use/tool_result to text which
    # undercounts tokens compared to the actual OpenAI-format messages that
    # the /messages endpoint sends to the engine.
    has_images = any(_has_image_blocks(m.content) for m in req.messages)
    converted_msgs, _ct_temp_files = convert_messages(
        req.messages,
        has_images=has_images,
    )
    # the role="system" entries were lifted into the canonical system block
    # above (mirroring generation) — drop them here so the system wrapper isn't counted
    # twice.
    messages.extend(m for m in converted_msgs if m.get("role") != "system")
    try:
        try:
            from yunshu_engine.special_tokens import neutralize_special_text

            # the thinking switch generation renders with (no ``thinking`` = off since 0.1.6: a
            # Qwen template then adds an empty think block, which the count left out)
            from .tokenize import default_thinking_kwargs, prepared_messages

            _enable_thinking, _ = thinking_switches(req)
            # the engine's own default and family adapter when the request names no switch
            # (Gemma-4's template thinks, the engine defaults it off): the count is the
            # prompt_tokens a messages request reports
            prompt = tokenizer.apply_chat_template(
                prepared_messages(
                    registry, req.model, neutralize_special_text(messages, tokenizer)
                ),
                tokenize=False,
                add_generation_prompt=True,
                **({"tools": _native_tools} if _native_tools else {}),
                **default_thinking_kwargs(
                    registry,
                    req.model,
                    {"enable_thinking": _enable_thinking}
                    if _enable_thinking is not None
                    else None,
                ),
            )
        except Exception:
            # Fallback: if chat template fails (e.g. missing template), use plain join.
            # coerce non-str (image/multimodal LIST) content to text first —
            # str.join over a list-valued content raised an uncaught TypeError → 500 instead
            # of a count for any image request whose text template rejected list content.
            text_parts = [
                m["content"]
                if isinstance(m["content"], str)
                else extract_text(m["content"])
                for m in messages
            ]
            prompt = "\n".join(text_parts)
        # avoid double-BOS (Gemma/Llama/Mistral) so count_tokens
        # matches the generation path's prompt_tokens, which now applies the same guard.
        _bos = getattr(tokenizer, "bos_token", None)
        _add = not (
            isinstance(_bos, str)
            and _bos
            and isinstance(prompt, str)
            and prompt.startswith(_bos)
        )
        try:
            tokens = tokenizer.encode(prompt, add_special_tokens=_add)
        except TypeError:
            tokens = tokenizer.encode(prompt)

        # ADD the per-image token estimate. The text tokenizer renders an
        # image_url block to ~0 tokens, but the real /messages path routes to the VLM engine
        # and bills _estimate_image_tokens() per image — so count_tokens grossly undercounted
        # (e.g. ~20 for a 4-image prompt the engine bills at ~2.3k), defeating client
        # budgeting. _ct_temp_files holds exactly one temp file per converted image. 576 ==
        # IMAGE_TOKEN_ESTIMATE (token_counter) == the VLM engine's conservative default.
        _img_tokens = len(_ct_temp_files) * 576
        # Anthropic's count_tokens response is just `{"input_tokens": N}` —
        # do not add a `type` discriminator (clients that strictly validate
        # against Anthropic's schema reject unknown keys).
        counted = len(tokens) + _img_tokens
        if _cm_applied is None:
            return {"input_tokens": counted}
        # The count is of the edited context; the original is what the edits removed, added back.
        return {
            "input_tokens": counted,
            "context_management": {
                "original_input_tokens": counted
                + sum(e["cleared_input_tokens"] for e in _cm_applied)
            },
        }
    finally:
        # convert_messages writes each base64 image to a NamedTemporaryFile
        # (delete=False); count_tokens never sends them to an engine, so unlink them
        # or every count_tokens-with-image call orphans /tmp files (the /messages path
        # cleans these up in its finally — this path previously discarded the list).
        if _ct_temp_files:
            import os as _ct_os

            for _ct_path in _ct_temp_files:
                with contextlib.suppress(OSError):
                    _ct_os.unlink(_ct_path)
