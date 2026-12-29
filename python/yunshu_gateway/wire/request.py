"""The canonical request: what every protocol parser produces and the engine call is built from.

A parser (``wire/parsers/<protocol>.py``) maps one protocol's body onto :class:`CanonicalRequest`;
:func:`to_engine_kwargs` is the one place that spells the ``generate`` / ``generate_stream`` keyword
set. The messages themselves stay in the router (each protocol converts its own turns); the
canonical request carries everything else a generation needs.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, cast

from ..request_common import fold_seed

logger = logging.getLogger(__name__)


class RequestError(ValueError):
    """A request field failed validation; carries the message, not a status (the protocol's
    parser or router maps it: pydantic validators raise 422, handler code raises 400)."""


# ── shared validation (one copy for every protocol) ─────────────────────────


def validate_logit_bias(logit_bias: dict | None) -> None:
    """OpenAI's documented range: every value a finite number in [-100, 100]."""
    for k, v in (logit_bias or {}).items():
        # bool is a subclass of int: {"50256": true} is not numeric
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RequestError(f"logit_bias[{k}]: must be a finite number")
        if math.isnan(v) or math.isinf(v):
            raise RequestError(f"logit_bias[{k}]: must be a finite number")
        if v < -100.0 or v > 100.0:
            raise RequestError(f"logit_bias[{k}]={v}: must be between -100 and 100")


def normalize_logit_bias(logit_bias: dict | None) -> dict[int, float] | None:
    """Validated ``{token_id: bias}`` for the engine (API bodies carry string keys). A key that is
    not an integer is dropped (bad input, not a server error); nothing left -> ``None``."""
    if not logit_bias:
        return None
    validate_logit_bias(logit_bias)
    out: dict[int, float] = {}
    for k, v in logit_bias.items():
        try:
            out[int(k)] = v
        except (ValueError, TypeError):
            logger.warning("Skipping non-integer logit_bias key: %r", k)
    return out or None


def parse_response_format(
    response_format: dict | None, grammar: dict | None = None
) -> dict | str | None:
    """The request's output constraint as an engine spec (a schema dict, ``"json_object"`` or a
    regex / choice / cfg grammar dict); an unsupported construct is a ``RequestError``."""
    spec = parse_response_format_unchecked(response_format, grammar)
    from yunshu_engine.grammar_constraint import validate_constraint_spec

    try:
        validate_constraint_spec(spec)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    return spec


def parse_response_format_unchecked(
    response_format: dict | None, grammar: dict | None = None
) -> dict | str | None:
    """OpenAI ``response_format`` / vLLM-style ``grammar`` -> constraint spec.

    ``grammar`` wins when it names a schema or a regex / choice / cfg constraint;
    ``response_format`` covers json_object, json_schema (strict closes every object) and
    structural_tag. ``None`` is no constraint.
    """
    if grammar is not None:
        gtype = grammar.get("type")
        if gtype == "json":
            schema = grammar.get("schema")
            return cast("dict | str", schema) if schema else "json_object"
        if gtype in ("regex", "choice", "cfg"):
            return grammar
    if response_format is None:
        return None
    rf_type = response_format.get("type")
    if rf_type == "structural_tag":
        from yunshu_gateway.schemas.structured_outputs import structural_tag_grammar

        return {"type": "cfg", "grammar": structural_tag_grammar(response_format)}
    if rf_type == "json_object":
        return "json_object"
    if rf_type == "json_schema":
        js = response_format.get("json_schema", {})
        schema = js.get("schema")
        if schema:
            from yunshu_gateway.schemas.strict import strict_schema

            return cast("dict | str", strict_schema(schema, js.get("strict")))
        return "json_object"
    return None


def native_tool_kwargs(
    tools: list | None,
    tool_choice: Any,
    parallel_tool_calls: bool | None,
    *,
    only_when_forced: bool = False,
) -> dict:
    """``tools=`` for an engine whose chat template renders tool definitions itself; the tool
    choice and parallel flag ride along so the tool-call grammar can enforce them
    (``only_when_forced``: only a forced choice carries them)."""
    if not tools:
        return {}
    kw: dict[str, Any] = {"tools": tools}
    if only_when_forced:
        forced = tool_choice == "required" or (
            isinstance(tool_choice, dict) and bool(tool_choice.get("name"))
        )
        if not forced:
            return kw
    kw["tool_choice"] = tool_choice
    kw["parallel_tool_calls"] = parallel_tool_calls
    return kw


def cache_kwargs(engine: Any, **fields: Any) -> dict:
    """Prompt-cache request fields, for an engine with the renderer contract only."""
    return dict(fields) if hasattr(engine, "_runner_input") else {}


# ── the canonical request ────────────────────────────────────────────────────


@dataclass
class CanonicalRequest:
    """Everything one generation needs besides its messages. ``None`` means "the engine default"."""

    max_tokens: int | None = None
    # sampling
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    top_n_sigma: float | None = None
    repetition_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    typical_p: float | None = None
    mirostat: int | None = None
    mirostat_tau: float | None = None
    mirostat_eta: float | None = None
    dry_multiplier: float | None = None
    dry_base: float | None = None
    dry_allowed_length: int | None = None
    dry_sequence_breakers: list[str] | None = None
    logit_bias: dict[int, float] | None = (
        None  # validated + int-keyed (normalize_logit_bias)
    )
    seed: int | None = None
    # length / stopping
    min_tokens: int | None = None
    ignore_eos: bool | None = None
    suppress_tokens: list[int] | None = None
    stop: list[str] | None = None
    stop_token_ids: list[int] | None = None
    # reasoning
    enable_thinking: bool | None = None
    thinking_budget: int | None = None
    reasoning_effort: str | None = None
    # logprobs
    logprobs: Any = None
    top_logprobs: int | None = None
    prompt_logprobs: int | None = None
    # decode
    spec_decode: bool | None = None
    timeout: float | None = None
    # constraints and tools
    json_schema: dict | str | None = None
    tool_kwargs: dict = field(default_factory=dict)  # native_tool_kwargs(...)
    # per-protocol engine passthroughs (chat_template_kwargs, prompt_cache_*, lora, ...)
    extra: dict[str, Any] = field(default_factory=dict)


SAMPLER_EXTRA_FIELDS = (
    "typical_p",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_sequence_breakers",
)


def sampler_extras(req: Any) -> dict[str, Any]:
    """The typical-p / mirostat / DRY fields of a request model (``RequestCommon``), for a parser to splat."""
    return {k: getattr(req, k, None) for k in SAMPLER_EXTRA_FIELDS}


_PLAIN_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "top_n_sigma",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "xtc_probability",
    "xtc_threshold",
    "typical_p",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_sequence_breakers",
    "seed",
    "min_tokens",
    "ignore_eos",
    "suppress_tokens",
    "stop",
    "stop_token_ids",
    "enable_thinking",
    "thinking_budget",
    "reasoning_effort",
    "logprobs",
    "top_logprobs",
    "spec_decode",
)


def to_engine_kwargs(creq: CanonicalRequest, **overrides: Any) -> dict[str, Any]:
    """The keyword set for ``engine.generate`` / ``generate_stream`` (everything but the prompt).

    ``overrides`` win (per-call values: ``cancel_event``, a per-choice ``seed``, ``raw_prompt``).
    The plain sampling / stopping / reasoning fields are always passed, ``None`` meaning "the engine
    default" (the engine reads them with ``kwargs.get`` / a ``None`` default, as chat always passed
    them); ``extra`` entries and optional constraints that are ``None`` are left out (absent == ``None``
    for every engine consumer: prompt_cache_*, chat_template_kwargs, lora_adapter, json_schema).
    """
    kw: dict[str, Any] = {"max_tokens": creq.max_tokens}
    for name in _PLAIN_FIELDS:
        kw[name] = getattr(creq, name)
    kw["logit_bias"] = creq.logit_bias
    kw["timeout_seconds"] = creq.timeout
    if creq.prompt_logprobs is not None:
        kw["prompt_logprobs"] = creq.prompt_logprobs
    if creq.json_schema is not None:
        kw["json_schema"] = creq.json_schema
    kw.update(creq.tool_kwargs)
    kw.update({k: v for k, v in creq.extra.items() if v is not None})
    kw.update(overrides)
    # the seed of a request built here rather than parsed (MCP ``generate``) and the per-choice seed
    # derived after parsing (``n > 1``) never went through the request model's fold
    if kw.get("seed") is not None:
        kw["seed"] = fold_seed(kw["seed"])
    return kw
