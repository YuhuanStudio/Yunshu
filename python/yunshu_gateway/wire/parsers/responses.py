"""OpenAI Responses body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from yunshu_engine.output_limits import (
    MAX_THINKING_BUDGET,
    check_effort,
    default_max_output,
    fold_effort,
)

from ...request_common import RequestCommon, answer_only_extra
from ..request import (
    CanonicalRequest,
    cache_kwargs,
    native_tool_kwargs,
    normalize_logit_bias,
    sampler_extras,
)


def parse(
    req: Any, engine: Any, *, json_schema: Any = None, logit_bias: dict | None = None
) -> CanonicalRequest:
    """``req`` is a ``ResponsesRequest``. ``logit_bias`` is the already-normalised map when the
    handler validated it up front; otherwise it is normalised here (``RequestError`` on a bad value)."""
    return CanonicalRequest(
        max_tokens=req.max_output_tokens,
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
        logit_bias=logit_bias
        if logit_bias is not None
        else normalize_logit_bias(req.logit_bias),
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
        spec_decode=req.spec_decode,
        timeout=req.timeout,
        json_schema=json_schema,
        tool_kwargs=native_tool_kwargs(
            getattr(req, "_native_tools", None),
            req.tool_choice,
            req.parallel_tool_calls,
            only_when_forced=True,
        ),
        extra={
            **cache_kwargs(
                engine,
                prompt_cache_key=req.prompt_cache_key,
                prompt_cache_retention=req.prompt_cache_retention,
                prompt_cache_options=req.prompt_cache_options,
            ),
            "logits_processors": req.logits_processors,
            **answer_only_extra(req, req.enable_thinking),
            "cache_salt": req.cache_salt or None,
        },
    )


class ResponseInputText(BaseModel):
    type: str = "message"
    role: str = "user"
    # Optional so tool-conversation items (function_call / function_call_output,
    # which carry no `content`) validate. A message-type item still requires
    # content — enforced by the validator below.
    content: str | list[dict] | None = None
    # Responses API tool-conversation item fields (type=function_call /
    # function_call_output) — let a client feed a prior tool call and its result
    # back in for multi-turn agent loops.
    call_id: str | None = None
    name: str | None = None
    arguments: Any = (
        None  # tool_search_call arguments are a JSON value, functions use strings
    )
    # function_call_output / custom_tool_call_output carry a string or a list of content items.
    output: Any = None

    # Every other Responses input item (reasoning, custom_tool_call, web_search_call, mcp_call,
    # mcp_list_tools, mcp_approval_request/response, compaction, item_reference, ...) keeps its
    # own fields; convert_to_messages decides what the model sees.
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def _require_content_for_messages(self):
        if self.type in ("message", "") and self.content is None:
            raise ValueError("content is required for message input items")
        if (
            self.type == "function_call"
            and self.arguments is not None
            and not isinstance(self.arguments, str)
        ):
            raise ValueError("function_call arguments must be a JSON string")
        if self.type == "custom_tool_call" and not isinstance(
            getattr(self, "input", None), str
        ):
            raise ValueError("custom_tool_call input must be a string")
        return self


class ResponseTool(BaseModel):
    """A declared tool. Besides ``function`` it can be ``web_search*``, ``mcp``, ``namespace``
    (Codex), ``custom`` ...; those keep their own fields (extra="allow") and have no ``name``."""

    type: str = "function"
    name: str = ""
    description: str | None = None
    parameters: dict | None = None

    model_config = ConfigDict(extra="allow")


class StreamOptions(BaseModel):
    """OpenAI stream_options parameter."""

    include_usage: bool = False


class ResponsesRequest(RequestCommon):
    model: str
    input: str | list[ResponseInputText]
    instructions: str | None = None
    previous_response_id: str | None = None
    # Conversations API: a conversation id (or {id}); its items are prepended to `input` and this
    # turn is appended to it. Mutually exclusive with previous_response_id.
    conversation: str | dict | None = None
    # [{"type": "compaction", "compact_threshold": N}]: compact the input first when it exceeds N tokens.
    context_management: list[dict] | None = None
    # Omitted -> the model's output limit incl. reasoning tokens (OpenAI Responses reference;
    # yunshu_engine.output_limits), clamped to the context room by token_budget.
    max_output_tokens: int = Field(
        default_factory=default_max_output,
        ge=1,
        le=1048576,
    )
    # OpenAI Chat Completions legacy alias — accept silently and alias to
    # max_output_tokens so old client code doesn't run unbounded against
    # /v1/responses. Caught by validate_request hook below.
    max_completion_tokens: int | None = Field(default=None, ge=1, le=1048576)
    # Compatibility alias of max_output_tokens (Rapid-MLX 3de1c6c4): without it the field fell
    # into extra="allow" and the reply ran to the model's output limit. Conflicting values are
    # a 400, like max_tokens vs max_completion_tokens on chat.
    max_tokens: int | None = Field(default=None, ge=1, le=1048576)
    temperature: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_k: int = Field(default=None, ge=0)  # type: ignore[assignment]  # None until resolve_sampling
    stream: bool = False
    n: int = Field(default=1, ge=1, le=128)
    tools: list[ResponseTool] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool = True
    response_format: dict | None = None
    text: dict | None = None  # Responses API: {format: {type, name, schema, strict}}
    seed: int | None = None
    enable_thinking: bool | None = None
    thinking_budget: int | None = Field(default=None, ge=1, le=MAX_THINKING_BUDGET)
    reasoning_effort: str | None = None
    # OpenAI's canonical Responses API carries reasoning depth as a nested object
    # `reasoning: {effort: "high"}`. Accept it (the validator maps .effort →
    # reasoning_effort); without this field Pydantic silently dropped it and reasoning
    # models were served without thinking.
    reasoning: dict | None = None
    # WebSocket-mode prewarm (Codex): `generate: false` prefills the prompt prefix and
    # returns a response id without producing output.
    generate: bool | None = None
    # Fields real clients (Codex, the OpenAI SDK) send; ``include`` and ``max_tool_calls`` are
    # read by the server-tool loop, the rest are accepted for compatibility.
    include: list[str] | None = None
    max_tool_calls: int | None = Field(default=None, ge=1)
    prompt_cache_key: str | None = None
    cache_salt: str | None = Field(
        default=None, max_length=256
    )  # vLLM: separates the prefix cache
    client_metadata: dict | None = None
    service_tier: str | None = None
    repetition_penalty: float = Field(default=None, ge=0.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    frequency_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    presence_penalty: float = Field(default=None, ge=-2.0, le=2.0)  # type: ignore[assignment]  # None until resolve_sampling
    logit_bias: dict[str, float] | None = None
    min_p: float = Field(default=None, ge=0.0, le=1.0)  # type: ignore[assignment]  # None until resolve_sampling
    top_n_sigma: float = Field(default=0.0, ge=0.0, le=10.0)
    stop: list[str] | None = None

    @field_validator("reasoning_effort")
    @classmethod
    def _effort_in_vocabulary(cls, v):
        return check_effort(v)

    @field_validator("stop", mode="before")
    @classmethod
    def _stop_str_to_list(cls, v):
        return [v] if isinstance(v, str) else v

    stop_token_ids: list[int] | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    spec_decode: bool = False
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(
        default=0.0, ge=0.0, le=0.5
    )  # engine requires [0,0.5]; le=1.0 made out-of-range 500 not 422
    # Extended sampling controls. These were honored on
    # /v1/chat/completions + /v1/completions but were never declared or plumbed here,
    # so a Responses request setting them got them SILENTLY ignored (suppress_tokens →
    # banned words appeared; min_tokens → empty/short output; ignore_eos → forced-length
    # broken). Same gap as chat.py:352-354.
    min_tokens: int = Field(default=0, ge=0)
    ignore_eos: bool = False
    suppress_tokens: list[int] | None = None
    grammar: dict | None = None
    lora_adapter: str | None = None
    stream_options: StreamOptions | None = None  # {"include_usage": true}
    # Whether to store the response for later retrieval via
    # GET /v1/responses/{id} or for previous_response_id chaining.
    # OpenAI's official Responses API defaults to True; match that so callers
    # who chain `previous_response_id` without explicitly setting `store:true`
    # don't silently lose conversation memory.
    store: bool | None = True
    # OpenAI background mode: when true, POST returns immediately with a `queued`
    # response and generation runs asynchronously; the client polls
    # GET /v1/responses/{id} (and may cancel via POST /v1/responses/{id}/cancel).
    # Requires storage (forced on internally). Not supported together with stream
    # (would need resumable SSE) — when both are set, falls through to streaming.
    background: bool = False
    user: str | None = None
    # OpenAI Responses echoes the client's `metadata` map back verbatim (up to
    # 16 string key/value pairs). It was previously declared nowhere and silently dropped
    # (Pydantic extra="ignore"), and every payload echoed {"user_id": user} instead — a
    # client using metadata for request correlation got nothing back. Now echoed.
    metadata: dict | None = None
    # OpenAI Responses fields that used to be dropped silently. ``truncation="auto"``
    # drops the oldest input items when the prompt would overflow the context window
    # (``"disabled"``, the default, answers 400); ``max_tool_calls`` caps the function
    # calls of one response; the rest are echoed on the Response object.
    truncation: Literal["auto", "disabled"] | None = None
    prompt_cache_retention: str | None = None
    prompt_cache_options: dict | None = None
    safety_identifier: str | None = None
    logits_processors: list | None = None  # User-provided custom logits processors

    timeout: float | None = Field(
        default=None, ge=1.0, le=600.0
    )  # Request timeout in seconds

    @classmethod
    def _after_clean(cls, data):
        from ...schemas.nulls import fold_allowed_tools

        return fold_allowed_tools(data)

    @model_validator(mode="before")
    @classmethod
    def _text_format_to_response_format(cls, data):
        """Responses API structured output: ``text.format`` -> the chat-style field."""
        if isinstance(data, dict) and isinstance(data.get("text"), dict):
            form = data["text"].get("format")
            if form is not None and (
                not isinstance(form, dict)
                or form.get("type") not in ("text", "json_object", "json_schema")
            ):
                raise ValueError(
                    "text.format.type: must be text, json_object or json_schema"
                )
        if isinstance(data, dict) and data.get("response_format") is None:
            fmt = (
                (data.get("text") or {}).get("format")
                if isinstance(data.get("text"), dict)
                else None
            )
            if isinstance(fmt, dict):
                if fmt.get("type") == "json_schema":
                    data = dict(data)
                    data["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": fmt.get("name", "response"),
                            "schema": fmt.get("schema", {}),
                            # OpenAI default: strict false when omitted.
                            "strict": fmt.get("strict") is True,
                        },
                    }
                elif fmt.get("type") == "json_object":
                    data = dict(data)
                    data["response_format"] = {"type": "json_object"}
        return data

    @model_validator(mode="after")
    def validate_request(self):
        # the official way to ask for them on Responses
        if self.include and "message.output_text.logprobs" in self.include:
            object.__setattr__(self, "logprobs", True)
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        if isinstance(self.tool_choice, str) and self.tool_choice not in (
            "auto",
            "none",
            "required",
        ):
            raise ValueError(
                "tool_choice: must be auto, none, required or a tool object"
            )
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice: requires a non-empty tools list")
        # the two Chat Completions names of max_output_tokens are taken too; two that disagree are not
        limits = {
            name: int(value)
            for name in ("max_output_tokens", "max_completion_tokens", "max_tokens")
            if name in self.model_fields_set
            and (value := getattr(self, name)) is not None
        }
        first = next(iter(limits), "")
        for name, value in limits.items():
            if value != limits[first]:
                raise ValueError(
                    f"{name}: conflicts with {first} ({value} != {limits[first]}); send one"
                )
        if limits:
            object.__setattr__(self, "max_output_tokens", limits[first])
        # Map the canonical nested reasoning:{effort} → flat reasoning_effort (the form
        # the engine reads) when the flat alias wasn't also sent.
        if self.reasoning_effort is None and isinstance(self.reasoning, dict):
            _eff = self.reasoning.get("effort")
            if isinstance(_eff, str) and _eff:
                object.__setattr__(self, "reasoning_effort", check_effort(_eff))
        # OpenAI ReasoningEffort "none" / "minimal": no reasoning
        _et, _ef = fold_effort(self.enable_thinking, self.reasoning_effort)
        object.__setattr__(self, "enable_thinking", _et)
        object.__setattr__(self, "reasoning_effort", _ef)
        # Validate input: string must be non-empty, list must have elements
        if isinstance(self.input, str) and not self.input.strip():
            raise ValueError("input: cannot be empty or whitespace-only")
        # (a `generate: false` prewarm carries no input by design)
        if (
            isinstance(self.input, list)
            and not self.input
            and self.generate is not False
        ):
            raise ValueError("input: cannot be an empty list")
        # Validate response_format type if provided
        if self.response_format is not None:
            rf_type = (
                self.response_format.get("type")
                if isinstance(self.response_format, dict)
                else None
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
        if self.stop and len(self.stop) > 16:
            raise ValueError("stop: maximum 16 stop sequences")
        if self.stop and any(not s for s in self.stop):
            raise ValueError("stop: individual stop sequences must be non-empty")
        # bound metadata to OpenAI's limit (16 pairs) so an echoed map can't be
        # used to balloon stored-response memory.
        if self.metadata is not None and len(self.metadata) > 16:
            raise ValueError("metadata: maximum 16 key-value pairs")
        return self
