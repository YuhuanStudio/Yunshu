"""OpenAI legacy /v1/completions body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from yunshu_engine.output_limits import (
    COMPLETIONS_DEFAULT_MAX_TOKENS,
    MAX_THINKING_BUDGET,
    check_effort,
    fold_effort,
)

from ...request_common import RequestCommon
from ...wire.request import validate_logit_bias
from ..request import CanonicalRequest, sampler_extras


def parse(req: Any, *, json_schema: Any = None) -> CanonicalRequest:
    """``req`` is a ``CompletionRequest``. ``logprobs`` is the alternatives count in this
    protocol; the engine's boolean and its ``top_logprobs`` are derived at the call site."""
    return CanonicalRequest(
        max_tokens=req.effective_max_tokens(),
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        top_n_sigma=req.top_n_sigma,
        repetition_penalty=req.repetition_penalty,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        xtc_probability=req.xtc_probability,
        xtc_threshold=req.xtc_threshold,
        **sampler_extras(req),
        logit_bias=req.logit_bias or None,
        seed=req.seed,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        enable_thinking=req.enable_thinking,
        thinking_budget=req.thinking_budget,
        reasoning_effort=req.reasoning_effort,
        logprobs=req.logprobs > 0 if req.logprobs is not None else False,
        top_logprobs=(
            req.top_logprobs if req.top_logprobs is not None else req.logprobs
        ),
        prompt_logprobs=req.prompt_logprobs,
        spec_decode=req.spec_decode,
        timeout=req.timeout,
        json_schema=json_schema,
        extra={
            "logits_processors": req.logits_processors,
            "cache_salt": req.cache_salt or None,
        },
    )


class StreamOptions(BaseModel):
    """OpenAI stream_options parameter."""

    include_usage: bool = False
    continuous_usage_stats: bool = False


class CompletionRequest(RequestCommon):
    model: str
    keep_alive: str | int | float | None = None  # Ollama-style, see chat
    # OpenAI Completions API permits prompt as: string, list[string], list[int],
    # or list[list[int]] (batched token-id prompts). Each list element becomes
    # its own choice in the response.
    prompt: str | list[str] | list[int] | list[list[int]]
    # OpenAI /v1/completions reference: "max_tokens ... Defaults to 16".
    max_tokens: int = Field(default=COMPLETIONS_DEFAULT_MAX_TOKENS, ge=0, le=1048576)
    max_completion_tokens: int | None = Field(default=None, ge=0, le=1048576)
    temperature: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_k: int = Field(default=None, ge=0)  # type: ignore[assignment]  # None until resolve_sampling
    min_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_n_sigma: float = Field(default=0.0, ge=0.0, le=10.0)
    repetition_penalty: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    frequency_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    presence_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    logit_bias: dict[int, float] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    # OpenAI permits stop as either a single string or a list[str] (up to 4).
    # Normalize to list[str] internally in @field_validator below.
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None
    echo: bool = False
    logprobs: int = Field(default=0, ge=0, le=5)
    top_logprobs: int | None = Field(default=None, ge=0, le=5)
    seed: int | None = None
    spec_decode: bool = False
    enable_thinking: bool | None = None
    thinking_budget: int | None = Field(default=None, ge=1, le=MAX_THINKING_BUDGET)
    response_format: dict | None = None
    reasoning_effort: str | None = None
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(
        default=0.0, ge=0.0, le=0.5
    )  # engine requires [0,0.5]; le=1.0 made out-of-range 500 not 422
    # serving parity:
    min_tokens: int = Field(default=0, ge=0)
    ignore_eos: bool = False
    suppress_tokens: list[int] | None = None
    # per-prompt-token logprobs (eval/perplexity). int = number of top alternatives.
    prompt_logprobs: int | None = None
    lora_adapter: str | None = None
    cache_salt: str | None = Field(
        default=None, max_length=256
    )  # vLLM: separates the prefix cache
    grammar: dict | None = None  # {"type": "regex", "pattern": "..."} etc.
    # guided-decoding aliases (mirror chat completions).
    # SECURITY: length-capped to bound regex/grammar construction (DoS).
    guided_regex: str | None = Field(default=None, max_length=2048)
    guided_choice: list[str] | None = None
    guided_grammar: str | None = Field(default=None, max_length=32768)
    guided_json: dict | None = None
    user: str | None = None
    suffix: str | None = None  # OpenAI: suffix after inserted text completion
    best_of: int | None = Field(
        default=None, ge=1, le=128
    )  # OpenAI: server-side best-of selection
    n: int = Field(default=1, ge=1, le=128)
    logits_processors: list | None = (
        None  # SAMP-2: User-provided custom logits processors
    )

    timeout: float | None = Field(
        default=None, ge=1.0, le=600.0
    )  # Request timeout in seconds

    @field_validator("reasoning_effort")
    @classmethod
    def _effort_in_vocabulary(cls, v):
        return check_effort(v)

    @field_validator("stop", mode="before")
    @classmethod
    def _normalize_stop(cls, v):
        """Normalize OpenAI's str|list[str] `stop` to internal list[str]."""
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return v

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        self.enable_thinking, self.reasoning_effort = fold_effort(
            self.enable_thinking, self.reasoning_effort
        )
        # fold guided_* aliases into grammar/response_format (native wins).
        if self.grammar is None:
            if self.guided_regex is not None:
                self.grammar = {"type": "regex", "pattern": self.guided_regex}
            elif self.guided_choice:
                self.grammar = {"type": "choice", "choices": self.guided_choice}
            elif self.guided_grammar is not None:
                self.grammar = {"type": "cfg", "grammar": self.guided_grammar}
        if self.guided_json is not None and self.response_format is None:
            self.response_format = {
                "type": "json_schema",
                "json_schema": {"schema": self.guided_json},
            }
        # Validate prompt: string must be non-empty, list must have elements
        if isinstance(self.prompt, str) and not self.prompt.strip():
            raise ValueError("prompt: cannot be empty or whitespace-only")
        if isinstance(self.prompt, list) and not self.prompt:
            raise ValueError("prompt: cannot be an empty list")
        # vLLM / OpenAI: stream_options is only allowed with stream=true (vllm
        # tests/entrypoints/openai test_chat.py::test_stream_options).
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options: only allowed when stream is true")
        if isinstance(self.prompt, list):
            if any(isinstance(p, list) and not p for p in self.prompt):
                raise ValueError("prompt: token-id prompts cannot be empty")
            _flat = [
                t for p in self.prompt for t in (p if isinstance(p, list) else [p])
            ]
            if any(
                isinstance(t, int) and not isinstance(t, bool) and t < 0 for t in _flat
            ):
                raise ValueError("prompt: token ids must be non-negative")
        if self.prompt_logprobs is not None and self.prompt_logprobs < 0:
            raise ValueError("prompt_logprobs: must be >= 0")
        if self.top_logprobs is not None and self.logprobs <= 0:
            raise ValueError("top_logprobs: can only be set when logprobs > 0")
        if self.stop and len(self.stop) > 16:
            raise ValueError("stop: maximum 16 stop sequences")
        if self.stop_token_ids and len(self.stop_token_ids) > 16:
            raise ValueError("stop_token_ids: maximum 16 stop token IDs")
        # Validate response_format type if provided
        if self.response_format is not None:
            rf_type = (
                self.response_format.get("type")
                if isinstance(self.response_format, dict)
                else None
            )
            if rf_type == "json_schema" and not isinstance(
                self.response_format.get("json_schema"), dict
            ):
                # vLLM test_chat_error.py::test_json_schema_response_format_missing_schema
                raise ValueError(
                    "response_format.json_schema: must be provided when type is 'json_schema'"
                )
            if rf_type == "structural_tag":
                from yunshu_gateway.schemas.structured_outputs import (
                    structural_tag_grammar,
                )

                structural_tag_grammar(self.response_format)
            if rf_type not in (
                "json_object",
                "json_schema",
                "structural_tag",
                "text",
                None,
            ):
                raise ValueError(
                    f"response_format.type: must be 'json_object', 'json_schema', or 'text', got '{rf_type}'"
                )
        # Validate grammar type if provided
        if self.grammar is not None:
            gtype = self.grammar.get("type") if isinstance(self.grammar, dict) else None
            if gtype not in ("json", "regex", "choice", "cfg", None):
                raise ValueError(
                    f"grammar.type: must be one of 'json', 'regex', 'choice', 'cfg', got '{gtype}'"
                )
            if gtype == "cfg" and "grammar" in self.grammar:
                from yunshu_engine.grammar_constraint import validate_constraint_spec

                validate_constraint_spec(self.grammar)
        # Validate best_of: must be >= n, and not used with streaming
        if self.best_of is not None:
            if self.best_of < self.n:
                raise ValueError(f"best_of ({self.best_of}) must be >= n ({self.n})")
            if self.stream:
                raise ValueError("best_of is not supported when stream is True")
        validate_logit_bias(self.logit_bias)
        # bound seed to 64-bit signed range (parity with chat.py:449 — downstream
        # samplers seed numpy/Gumbel PRNGs that overflow on an out-of-range int).
        if self.seed is not None and (self.seed < -(2**63) or self.seed >= 2**63):
            raise ValueError("seed: must be within the 64-bit signed integer range")
        return self
