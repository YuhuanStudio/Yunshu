"""OpenAI Chat Completions body -> CanonicalRequest."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import Field, PrivateAttr, field_validator, model_validator

from yunshu_engine.output_limits import (
    MAX_THINKING_BUDGET,
    SOURCE_REQUEST,
    check_effort,
    default_max_output,
    default_source,
    fold_effort,
)

from ...request_common import RequestCommon
from ...wire.parsers.openai_messages import (
    ChatMessage,
    StreamOptions,
    ToolChoiceFunction,
    ToolDefinition,
    ToolFunction,
)
from ...wire.request import (
    validate_logit_bias,
)
from ..request import CanonicalRequest, native_tool_kwargs, sampler_extras


def parse(
    req: Any, *, json_schema: Any = None, native_tools: list | None = None
) -> CanonicalRequest:
    """``req`` is a ``ChatCompletionRequest``; ``json_schema`` the already-resolved constraint,
    ``native_tools`` the tool definitions an engine template renders itself (or None)."""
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
        logit_bias=req.logit_bias
        or None,  # int keys, range-checked by the model validator
        seed=req.seed,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        enable_thinking=req.enable_thinking,
        thinking_budget=req.thinking_budget,
        reasoning_effort=req.reasoning_effort,
        logprobs=req.logprobs,
        top_logprobs=req.top_logprobs,
        # only the non-stream body carries prompt logprobs; a stream never reads them
        prompt_logprobs=None if req.stream else req.prompt_logprobs,
        spec_decode=req.spec_decode,
        timeout=req.timeout,
        json_schema=json_schema,
        tool_kwargs=native_tool_kwargs(
            native_tools, req.tool_choice, req.parallel_tool_calls
        ),
        extra={
            "prompt_cache_key": req.prompt_cache_key,
            "prompt_cache_retention": req.prompt_cache_retention,
            "prompt_cache_options": req.prompt_cache_options,
            "chat_template_kwargs": req.chat_template_kwargs,
            "lora_adapter": req.lora_adapter or None,
            "chinese_english_penalty": req.chinese_english_penalty,
            "cache_salt": req.cache_salt or None,
        },
    )


class ChatCompletionRequest(RequestCommon):
    model: str
    messages: list[ChatMessage]
    # Ollama-style: how long the model stays loaded after this request ("5m", 300, -1, 0).
    keep_alive: str | int | float | None = None
    # OpenAI stored completions: store=true keeps the completion for GET /chat/completions/{id}.
    service_tier: str | None = None
    _input_messages: list[dict] | None = PrivateAttr(default=None)

    @model_validator(mode="wrap")
    @classmethod
    def _remember_input_messages(cls, data, handler):
        messages = (
            deepcopy(data.get("messages"))
            if isinstance(data, dict) and data.get("store")
            else None
        )
        req = handler(data)
        if isinstance(messages, list):
            req._input_messages = messages
        return req

    store: bool | None = None
    metadata: dict[str, str] | None = None
    # Hosted tools opt in to the shared Responses loop; plain client function tools remain client-side.
    web_search_options: dict | None = None
    mcp_servers: list[str | dict] | None = None
    # Accepted SDK hints, reported in x_yunshu.ignored_fields.
    prediction: dict | None = None
    verbosity: str | None = None
    prompt_cache_key: str | None = None
    # vLLM's field: requests with different salts share no prefix-cache entry
    cache_salt: str | None = Field(default=None, max_length=256)
    prompt_cache_retention: str | None = None
    prompt_cache_options: dict | None = None
    temperature: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_k: int = Field(default=None, ge=0)  # type: ignore[assignment]  # None until resolve_sampling
    min_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    repetition_penalty: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    frequency_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    presence_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    logit_bias: dict[int, float] | None = None
    # Omitted -> the model's output limit (OpenAI: up to the model / context limit; see
    # yunshu_engine.output_limits), clamped to the context room by token_budget.
    # OpenAI rejects max_tokens / max_completion_tokens below 1 with a 400 (the legacy
    # completions endpoint is the one that takes 0, for echo-only scoring).
    max_tokens: int = Field(
        default_factory=default_max_output,
        ge=1,
        le=1048576,
    )
    max_completion_tokens: int | None = Field(default=None, ge=1, le=1048576)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: list[str] | None = None

    @field_validator("stop", mode="before")
    @classmethod
    def _stop_str_to_list(cls, v):
        return [v] if isinstance(v, str) else v

    enable_thinking: bool | None = None
    functions: list[ToolFunction] | None = None
    function_call: str | dict | None = None
    tools: list[ToolDefinition] | None = None
    tool_choice: str | ToolChoiceFunction | None = None
    parallel_tool_calls: bool = True
    response_format: dict | None = None
    seed: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    n: int = Field(default=1, ge=1, le=128)
    user: str | None = None
    # OpenAI output modalities: carried so the capability contract can answer 400 for an audio
    # output the model cannot produce (an ignored field would return text only, silently)
    modalities: list[str] | None = None
    audio: dict | None = None
    # Advanced engine parameters
    spec_decode: bool = False
    thinking_budget: int | None = Field(default=None, ge=1, le=MAX_THINKING_BUDGET)
    reasoning_effort: str | None = None
    stop_token_ids: list[int] | None = None
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(
        default=0.0, ge=0.0, le=0.5
    )  # engine requires [0,0.5]; le=1.0 made out-of-range 500 not 422
    # top-nσ (ACL 2025): keep only tokens whose raw logit is within n·σ of the max
    # logit (a temperature-invariant quality filter; 0 = off). Server-wide default
    # (off by default); this per-request value enables it when > 0.
    top_n_sigma: float = Field(default=0.0, ge=0.0, le=10.0)
    # Serving parity:
    min_tokens: int = Field(
        default=0, ge=0
    )  # floor on generated tokens (mask EOS until reached)
    ignore_eos: bool = False  # keep generating past EOS to max_tokens
    suppress_tokens: list[int] | None = None  # hard-ban these token ids from output
    # per-prompt-token logprobs (eval/perplexity), parity with completions.
    prompt_logprobs: int | None = None
    grammar: dict | None = (
        None  # {"type": "json", "schema": {...}} or {"type": "regex", "pattern": "..."}
    )
    # vLLM/SGLang guided-decoding aliases. Clients/SDKs targeting those
    # engines send these named params; map them onto Yunshu's existing
    # grammar/json_schema plumbing (the constraint capability is already built).
    # SECURITY: cap length so a giant user regex/grammar can't drive
    # pathological NFA/parser construction (DoS) — the engine also bounds NFA size.
    guided_regex: str | None = Field(default=None, max_length=2048)
    guided_choice: list[str] | None = None
    guided_grammar: str | None = Field(default=None, max_length=32768)  # EBNF/Lark CFG
    guided_json: dict | None = None  # JSON schema
    lora_adapter: str | None = None  # LoRA adapter ID to apply for this request
    logits_processors: list | None = None  # User-provided custom logits processors

    timeout: float | None = Field(
        default=None, ge=1.0, le=600.0
    )  # Request timeout in seconds
    # vLLM/OpenAI-style chat-template overrides. Clients commonly send
    # {"enable_thinking": false} here (vLLM convention) — accept it and fold a
    # recognized key into the top-level field so it isn't silently ignored.
    chat_template_kwargs: dict | None = None

    @field_validator("reasoning_effort")
    @classmethod
    def _effort_in_vocabulary(cls, v):
        return check_effort(v)

    @classmethod
    def _after_clean(cls, data):
        from ...chat_tool_compat import fold_legacy
        from ...schemas.nulls import fold_allowed_tools

        return fold_allowed_tools(fold_legacy(data))

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        # Honor chat_template_kwargs.enable_thinking (vLLM convention)
        # when the top-level enable_thinking wasn't explicitly set, instead of
        # dropping it silently.
        if self.enable_thinking is None and isinstance(self.chat_template_kwargs, dict):
            _et = self.chat_template_kwargs.get("enable_thinking")
            if isinstance(_et, bool):
                self.enable_thinking = _et
        if self.reasoning_effort is None and isinstance(
            self.chat_template_kwargs, dict
        ):
            _eff = self.chat_template_kwargs.get("reasoning_effort")
            if isinstance(_eff, str) and _eff:
                self.reasoning_effort = check_effort(_eff)
        # OpenAI ReasoningEffort "none" / "minimal": no reasoning
        self.enable_thinking, self.reasoning_effort = fold_effort(
            self.enable_thinking, self.reasoning_effort
        )
        # Fold vLLM/SGLang guided_* aliases into the existing grammar /
        # response_format plumbing (only when the native field isn't already set).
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
        if not self.messages:
            raise ValueError("messages: field is required and cannot be empty")
        # A prompt of only system / developer text is what the user asks (OpenAI answers it);
        # chat templates need a user turn, so the last one is that turn
        if all(m.role in ("system", "developer") for m in self.messages):
            self.messages[-1].role = "user"
        _user_roles = {"user"}
        _user_msgs = [m for m in self.messages if m.role in _user_roles]
        if not _user_msgs:
            raise ValueError(
                "messages: must contain at least one message with role 'user'"
            )

        # Reject if EVERY user message has empty content (None or ""; OpenAI
        # accepts whitespace-only strings such as "\n"). List content (multimodal w/ images) is allowed
        # even with empty text. Prevents the degenerate "nothing to respond to"
        # request that produces zero-token output.
        def _is_empty_content(c) -> bool:
            if c is None:
                return True
            if isinstance(c, str):
                return c == ""
            return False  # list content (multimodal) is non-empty by structure

        if all(_is_empty_content(m.content) for m in _user_msgs):
            raise ValueError(
                "messages: at least one user message must have non-empty content"
            )
        if self.stop and len(self.stop) > 16:
            raise ValueError("stop: maximum 16 stop sequences")
        if self.stop_token_ids and len(self.stop_token_ids) > 16:
            raise ValueError("stop_token_ids: maximum 16 stop token IDs")
        validate_logit_bias(self.logit_bias)
        # Bound seed to 64-bit signed range (downstream samplers may overflow)
        if self.seed is not None and (self.seed < -(2**63) or self.seed >= 2**63):
            raise ValueError("seed: must fit within signed 64-bit integer range")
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
                from yunshu_engine.tool_call_grammar import is_forced

                if self.tools and is_forced(self.tool_choice):
                    raise ValueError(
                        "structural_tag cannot be combined with forced tool_choice"
                    )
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
        # Validate logprobs/top_logprobs consistency
        if self.logprobs and self.top_logprobs is None:
            pass  # OK, top_logprobs defaults to None which is valid
        if (
            not self.logprobs
            and self.top_logprobs is not None
            and self.top_logprobs > 0
        ):
            raise ValueError("top_logprobs requires logprobs=true")
        # vLLM / OpenAI: stream_options is only allowed with stream=true (vllm
        # tests/entrypoints/openai test_chat.py::test_stream_options).
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options: only allowed when stream is true")
        if self.tool_choice not in (
            None,
            "auto",
            "none",
            "required",
        ) and not isinstance(self.tool_choice, ToolChoiceFunction):
            raise ValueError("tool_choice: must be auto, none, required or a function")
        if self.tool_choice in ("required",) or isinstance(
            self.tool_choice, ToolChoiceFunction
        ):
            if not self.tools:
                raise ValueError("tool_choice: requires a non-empty tools list")
        if isinstance(self.tool_choice, ToolChoiceFunction) and self.tools:
            _names = {t.function.name for t in self.tools}
            if self.tool_choice.function.name not in _names:
                raise ValueError(
                    f"tool_choice: function {self.tool_choice.function.name!r} is not in tools"
                )
        if self.prompt_logprobs is not None and self.prompt_logprobs < 0:
            raise ValueError("prompt_logprobs: must be >= 0")
        return self

    def max_tokens_source(self) -> str:
        """Where the effective output cap came from (reported in ``x_yunshu.budget``)."""
        if (
            self.max_completion_tokens is not None
            or "max_tokens" in self.model_fields_set
        ):
            return SOURCE_REQUEST
        return default_source()
