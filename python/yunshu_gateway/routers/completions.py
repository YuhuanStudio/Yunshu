from __future__ import annotations

"""OpenAI Completions API compatible router (text completions, not chat).

Supports:
- Text completions (non-chat)
- Streaming and non-streaming
- Logprobs
- Echo mode
"""
import logging
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from yunshu_engine.output_limits import (
    COMPLETIONS_DEFAULT_MAX_TOKENS,
    MAX_THINKING_BUDGET,
    SOURCE_REQUEST,
    SOURCE_SPEC_DEFAULT,
    check_effort,
    fold_effort,
)
from yunshu_engine.tracing import get_inference_tracer, get_structured_logger

from ..continuous_usage import update_usage, with_continuous_usage
from ..error_envelope import server_error_body
from ..request_common import RequestCommon
from ..usage_shapes import openai_usage
from ..wire.encoders.completions import (
    CompletionBody,
    CompletionsEncoder,
    completion_body,
    to_sse,
    usage_chunk,
)
from ..wire.errors import engine_refusal, openai_error, openai_error_sse, public_failure
from ..wire.parsers.completions import parse as _parse_completions
from ..wire.pipeline import OutputEvents
from ..wire.request import to_engine_kwargs, validate_logit_bias
from ..wire.rounds import Round, RoundMeta
from ._api_common import record_metrics as _record_metrics
from .chat import _apply_lora_adapter, _parse_response_format, _release_lora_adapter

logger = logging.getLogger(__name__)

import contextlib

from ..auth_guard import check_permission as _check_permission
from ..streaming import (
    ClosingStreamingResponse,
    format_openai_done,
    run_with_disconnect_guard,
    validate_context_window,
    validate_prefill_memory,
)
from ..x_yunshu import apply_keep_alive
from .chat import _per_choice_seed, _validate_sampling_params

router = APIRouter(tags=["completions"])


def _classify_prompts_lite(prompt) -> list[str]:
    """Lightweight prompt classifier used when no engine/tokenizer is available.

    Returns a list of string prompts. For token-id forms (list[int],
    list[list[int]]) the caller must decode via a tokenizer; this helper
    falls back to a textual representation only as a last resort.
    """
    if isinstance(prompt, str):
        return [prompt]
    if isinstance(prompt, list):
        if not prompt:
            return [""]
        # list[str]
        if all(isinstance(p, str) for p in prompt):
            return list(prompt)
        # list[int] — single token-id prompt
        if all(isinstance(p, int) for p in prompt):
            return [" ".join(str(t) for t in prompt)]
        # list[list[int]] — batched token-id prompts
        if all(isinstance(p, list) for p in prompt):
            return [" ".join(str(t) for t in inner) for inner in prompt]
    return [str(prompt)]


def _normalize_prompts(prompt, tokenizer) -> list[str]:
    """Normalize an OpenAI-style prompt field into a list of string prompts.

    OpenAI accepts: str | list[str] | list[int] | list[list[int]].
    list[int] is a single token-id prompt; list[list[int]] is N batched
    token-id prompts. Each element becomes its own choice in the response.
    """
    if isinstance(prompt, str):
        return [prompt]
    if not isinstance(prompt, list) or not prompt:
        return [""]
    # list[str]
    if all(isinstance(p, str) for p in prompt):
        return list(prompt)
    # list[int]
    if all(isinstance(p, int) for p in prompt):
        if tokenizer is not None:
            try:
                return [tokenizer.decode(prompt)]
            except Exception:
                pass
        return [" ".join(str(t) for t in prompt)]
    # list[list[int]]
    if all(isinstance(p, list) for p in prompt):
        out: list[str] = []
        for inner in prompt:
            if tokenizer is not None:
                try:
                    out.append(tokenizer.decode(inner))
                    continue
                except Exception:
                    pass
            out.append(" ".join(str(t) for t in inner))
        return out
    return [str(prompt)]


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
    priority: int = Field(default=0, ge=0, le=100)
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


@router.post("/completions", response_model=None)
async def create_completion(req: CompletionRequest, request: Request):
    """OpenAI-compatible text completion endpoint."""
    registry = request.app.state.registry
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    _check_permission(request, "can_infer")
    from ..capability_gate import enforce_completion

    enforce_completion(registry, req)
    apply_keep_alive(registry, req.model, req.keep_alive)
    _validate_sampling_params(req.temperature, req.effective_max_tokens(), req.top_p)

    # Fast path: max_tokens=0 returns prompt_tokens only (OpenAI API behavior).
    _effective_mt = req.effective_max_tokens()
    if _effective_mt == 0:
        # Classify prompt into list-of-string-prompts for token counting.
        _fp_prompts = _classify_prompts_lite(req.prompt)
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        prompt_tok = 0
        # Resolve tokenizer: single-engine first, then multi-model manager.
        # Multi-model mode returns None from registry.get_engine() — must look up via
        # the model_manager so prompt_tok isn't silently 0.
        tokenizer = None
        engine = registry.get_engine()
        if engine and engine.is_loaded:
            tokenizer = getattr(engine, "_tokenizer", None)
        if tokenizer is None:
            try:
                _mm = registry.model_manager
                if _mm is not None:
                    _entry = _mm.get_entry(req.model)
                    if (
                        _entry is not None
                        and _entry.is_loaded
                        and _entry.engine is not None
                    ):
                        tokenizer = getattr(_entry.engine, "_tokenizer", None)
            except Exception:
                logger.debug(
                    "max_tokens=0 multi-model tokenizer lookup failed", exc_info=True
                )
        if tokenizer is not None:
            try:
                if (
                    isinstance(req.prompt, list)
                    and req.prompt
                    and isinstance(req.prompt[0], int)
                ):
                    prompt_tok = len(req.prompt)
                elif (
                    isinstance(req.prompt, list)
                    and req.prompt
                    and isinstance(req.prompt[0], list)
                ):
                    # list[list[int]] — sum per-prompt token count
                    prompt_tok = sum(len(p) for p in req.prompt)
                else:
                    # list[str] or str — sum across all string prompts
                    prompt_tok = sum(len(tokenizer.encode(p)) for p in _fp_prompts)
            except Exception:
                logger.debug("max_tokens=0 token encode failed", exc_info=True)
        # echo text must be the DECODED prompt. For a token-id
        # array prompt, _classify_prompts_lite returns the raw numeric string ("785 3489
        # …"), so echo previously returned numeric IDs instead of the prompt text. Decode
        # token-array prompts here (the tokenizer is already resolved above for counting).
        _echo_texts = _fp_prompts
        if (
            req.echo
            and tokenizer is not None
            and isinstance(req.prompt, list)
            and req.prompt
        ):
            try:
                if isinstance(req.prompt[0], int):
                    _echo_texts = [tokenizer.decode(req.prompt)]
                elif isinstance(req.prompt[0], list):
                    _echo_texts = [tokenizer.decode(p) for p in req.prompt]
            except Exception:
                logger.debug("max_tokens=0 echo decode failed", exc_info=True)
                _echo_texts = _fp_prompts
        return JSONResponse(
            {
                "id": completion_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": req.model,
                # n choices PER prompt (OpenAI returns n completions even at max_tokens=0;
                # the old loop ignored req.n and returned only one per prompt).
                "choices": [
                    {
                        "index": idx,
                        "text": (
                            _echo_texts[idx // max(req.n, 1)]
                            if req.echo and (idx // max(req.n, 1)) < len(_echo_texts)
                            else ""
                        ),
                        "finish_reason": "length",
                    }
                    for idx in range(len(_fp_prompts) * max(req.n, 1))
                ],
                "usage": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": 0,
                    "total_tokens": prompt_tok,
                },
            }
        )

    # Validate stop strings: reject empty strings (would match immediately)
    if req.stop:
        req.stop = [s for s in req.stop if s]
        if not req.stop:
            req.stop = None
    engine = registry.get_engine()

    # Single-model mode serves the loaded model under ANY requested name (placeholder),
    # like /chat/completions — accept the global engine when it's up instead of 404-ing on
    # a model-id mismatch (e.g. the default "local"). Only fall through to the model
    # manager (multi-model mode, where registry.get_engine() is None).
    if engine is None or not engine.is_loaded:
        try:
            engine = await registry.get_engine_for_model(req.model)
        except (KeyError, Exception):
            raise HTTPException(
                status_code=404, detail=f"Model '{req.model}' not found"
            ) from None

    from ..model_guards import reject_embedding_only

    reject_embedding_only(engine, req.model)

    # OpenAI accepts str | list[str] | list[int] | list[list[int]] for prompt.
    # Normalize into a list of string prompts; each becomes its own choice.
    _prompts = _normalize_prompts(req.prompt, getattr(engine, "_tokenizer", None))
    # Streaming with multi-prompt produces interleaved choice_index output; keep
    # the streaming path single-prompt-only for now and reject the combo.
    if req.stream and len(_prompts) > 1:
        raise HTTPException(
            status_code=400,
            detail="Multi-prompt (list[str] / list[list[int]]) is not supported when stream is True. "
            "Use non-streaming mode for multiple prompts.",
        )
    # Single-prompt fast path (streaming + most non-streaming clients).
    prompt = _prompts[0]

    # context-window + prefill-memory validation (chat/responses/
    # anthropic all do this; completions was missing it — an over-window prompt produced
    # garbage/degraded output and monopolized the executor with no clean 400).
    try:
        _ctx_tok = getattr(engine, "_tokenizer", None)
        if _ctx_tok is not None:
            _est_tokens = max((len(_ctx_tok.encode(p)) for p in _prompts), default=0)
            validate_context_window(_est_tokens, req.model, engine)
            validate_prefill_memory(_est_tokens)
            from ..token_budget import plan_for_engine

            _tb = plan_for_engine(
                _est_tokens,
                req.effective_max_tokens(),
                None,
                req.model,
                engine,
                source=(
                    SOURCE_REQUEST
                    if {"max_tokens", "max_completion_tokens"} & req.model_fields_set
                    else SOURCE_SPEC_DEFAULT
                ),
            )
            if _tb is not None and _tb.clamped:
                req.max_tokens = _tb.max_tokens_granted
                if getattr(req, "max_completion_tokens", None) is not None:
                    req.max_completion_tokens = _tb.max_tokens_granted
    except HTTPException:
        raise
    except Exception:
        logger.debug("completions context window validation failed", exc_info=True)

    # Extract JSON schema from response_format or grammar (shared with chat router)
    json_schema = _parse_response_format(req.response_format, req.grammar)
    creq = _parse_completions(req, json_schema=json_schema)

    completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"

    # Structured tracing + logging
    tracer = get_inference_tracer()
    slog = get_structured_logger()
    trace_id = f"cmpl-{uuid.uuid4().hex[:16]}"
    tracer.start_trace(
        trace_id,
        metadata={
            "model": req.model,
            "max_tokens": req.effective_max_tokens(),
            "temperature": req.temperature,
            "stream": req.stream,
            "endpoint": "/completions",
        },
    )
    tracer.span(trace_id, "prefill", {"model": req.model})
    slog.info(
        "inference_request",
        model=req.model,
        trace_id=trace_id,
        max_tokens=req.effective_max_tokens(),
        stream=req.stream,
    )

    if req.stream:
        return ClosingStreamingResponse(
            _stream_completion(
                engine,
                prompt,
                req,
                completion_id,
                request,
                json_schema=json_schema,
                trace_id=trace_id,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming: the fold of the same rounds the stream runs
    loaded_adapter = _apply_lora_adapter(engine, req.lora_adapter)
    try:
        return await _completion_non_stream(
            engine,
            _prompts,
            req,
            creq,
            completion_id,
            request,
            trace_id,
            loaded_adapter,
        )
    finally:
        _release_lora_adapter(engine, loaded_adapter)


def _open_completion_stream(
    engine,
    prompt: str,
    req: CompletionRequest,
    creq,
    completion_id: str,
    *,
    index: int,
    seed_index: int,
    cancel_event,
    lora_adapter: str | None,
    select_logprobs: bool = False,
    on_output=None,
) -> Round:
    """A prepared completion stream of one choice: the pipeline events and the ``CompletionsEncoder``.

    ``select_logprobs`` computes logprobs the client did not ask for (best_of scores its candidates on
    them); the caller strips them from the body. The caller owns the tracker entry and the metrics."""
    echo_lp = bool(req.echo and req.logprobs > 0)
    top = req.top_logprobs if req.top_logprobs is not None else req.logprobs
    enc = CompletionsEncoder(
        completion_id=completion_id,
        model=req.model,
        prompt=prompt,
        echo=req.echo,
        logprobs=max(req.logprobs, int(select_logprobs)),
        top_logprobs=top,
        echo_prompt_logprobs=echo_lp,
        tokenizer=getattr(engine, "_tokenizer", None),
        choice_index=index,
    )
    # the echoed prompt's tokens carry their logprobs; a stream has no prompt_logprobs field
    plp = None if req.stream else req.prompt_logprobs
    if echo_lp:
        plp = max(plp or 0, req.logprobs)
    kwargs = to_engine_kwargs(
        creq,
        raw_prompt=True,  # a /v1/completions string is not a chat turn: no template
        prompt_logprobs=plp,
        seed=_per_choice_seed(req.seed, seed_index),
        cancel_event=cancel_event,
        lora_adapter=lora_adapter,
    )
    if select_logprobs:
        kwargs["logprobs"] = True
    events = OutputEvents(
        engine.generate_stream(prompt=prompt, **kwargs),
        on_error=engine_refusal,
        on_output=on_output,
    )
    return Round(
        events=events,
        encoder=enc,
        meta=RoundMeta(req.model, completion_id, cancel_event),
    )


async def _fold_completion(rnd: Round, body: CompletionBody) -> None:
    """Drive one choice's round to its end, folding the encoder's chunks into ``body``."""
    enc, events = rnd.encoder, rnd.events
    try:
        for chunk in enc.opening():
            body.add(chunk)
        async for ev in events:
            out = ev.output
            if getattr(out, "prompt_logprobs", None) is not None:
                body.prompt_logprobs = out.prompt_logprobs
            for chunk in enc.feed(ev, events.state):
                body.add(chunk)
        for chunk in enc.finish(events.state):
            body.add(chunk)
        body.usage = (
            enc.prompt_tokens,
            enc.completion_tokens,
            enc.reasoning_tokens,
            enc.cached_tokens,
        )
    finally:
        await rnd.aclose()


async def _completion_non_stream(
    engine,
    prompts: list[str],
    req: CompletionRequest,
    creq,
    completion_id: str,
    request: Request,
    trace_id: str,
    loaded_adapter: str | None,
) -> JSONResponse:
    """The non-stream body is the fold of the stream: every (prompt, candidate) runs the round the stream
    runs, one after the other (one MLX thread), and its chunks accumulate; a failed choice is skipped and
    the request fails only when every choice failed."""
    tracer = get_inference_tracer()
    slog = get_structured_logger()
    tracker = None
    cancel_evt = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        tracker = get_request_tracker()
        cancel_evt = tracker.register(completion_id, req.model).cancel_event
    except Exception:
        tracker = None
    try:
        n = max(req.n, 1)
        # best_of operates per prompt; with several prompts it would be ambiguous (OpenAI refuses too)
        if req.best_of is not None and len(prompts) > 1:
            raise HTTPException(
                status_code=400,
                detail="best_of is not supported with multi-prompt requests",
            )
        per_prompt = max(req.best_of, n) if req.best_of is not None else n
        # best_of > n scores the candidates on their logprobs even if the client asked for none
        select = req.best_of is not None and req.best_of > n
        tasks = [
            (pi, p, ci) for pi, p in enumerate(prompts) for ci in range(per_prompt)
        ]

        async def _all():
            done: list[tuple[int, int, CompletionBody]] = []
            errors: list[Exception] = []
            for gi, (pi, p, ci) in enumerate(tasks):
                body = CompletionBody(index=gi, prompt_len=len(p) if req.echo else 0)
                rnd = _open_completion_stream(
                    engine,
                    p,
                    req,
                    creq,
                    completion_id,
                    index=gi,
                    seed_index=gi,
                    cancel_event=cancel_evt,
                    lora_adapter=loaded_adapter,
                    select_logprobs=select,
                )
                try:
                    await _fold_completion(rnd, body)
                except Exception as exc:  # a CancelledError (disconnect) propagates
                    logger.error(f"Choice generation failed: {exc}", exc_info=exc)
                    errors.append(exc)
                    continue
                done.append((pi, ci, body))
            return done, errors

        got = await run_with_disconnect_guard(request, _all(), cancel_event=cancel_evt)
        if got is None:
            logger.info("Completions: client disconnected mid-generation; aborting")
            return JSONResponse(status_code=500, content=server_error_body())
        results, errors = got
        if not results and errors:
            # every choice failed: the last failure answers (a memory refusal is a 507 / 400)
            raise errors[-1]
        if not results:
            raise HTTPException(
                status_code=500, detail="All choices failed to generate"
            )
        results.sort(key=lambda r: (r[0], r[1]))
        # one prompt_tokens per DISTINCT prompt that produced a result (n choices share the prompt)
        prompt_tokens_by_prompt: dict[int, int] = {}
        for pi, _ci, b in results:
            prompt_tokens_by_prompt.setdefault(pi, b.usage[0])
        bodies = [b for _pi, _ci, b in results]
        # OpenAI bills ALL best_of generations, not just the returned n
        total_completion_tokens = sum(b.usage[1] for b in bodies)
        total_reasoning_tokens = sum(b.usage[2] for b in bodies)
        max_cached_tokens = max(b.usage[3] for b in bodies)
        if req.best_of is not None and len(bodies) > n:
            # keep the n best by average completion logprob (stable: ties keep generation order)
            bodies.sort(key=lambda b: b.average_logprob(), reverse=True)
            bodies = bodies[:n]
            if req.logprobs <= 0:
                for b in bodies:
                    b.drop_logprobs()
        if len(prompts) > 1:
            prompt_tokens = sum(prompt_tokens_by_prompt.values())
        else:
            prompt_tokens = bodies[0].usage[0]
        # prompt_logprobs is a per-request property: only a single-prompt request carries it
        plp = None
        if len(prompts) == 1 and req.prompt_logprobs is not None:
            plp = next(
                (b.prompt_logprobs for b in bodies if b.prompt_logprobs is not None),
                None,
            )
        choices = [b.choice(i, prompt_logprobs=plp) for i, b in enumerate(bodies)]

        tracer.end_span(trace_id, "prefill")
        tracer.end_trace(
            trace_id,
            result={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "finish_reason": choices[0]["finish_reason"],
            },
        )
        slog.info(
            "inference_complete",
            model=req.model,
            trace_id=trace_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=total_completion_tokens,
        )
        # total_completion_tokens (engine count) already includes reasoning
        _record_metrics(prompt_tokens, total_completion_tokens)
        usage = openai_usage(
            prompt_tokens,
            total_completion_tokens,
            total_reasoning_tokens,
            max_cached_tokens,
        )
        return JSONResponse(completion_body(completion_id, req.model, choices, usage))
    except Exception as e:
        if not isinstance(e, MemoryError):
            logger.error(f"Completions generation error: {e}", exc_info=True)
        status, body = openai_error(public_failure(e))
        return JSONResponse(status_code=status, content=body)
    finally:
        if tracker is not None:
            with contextlib.suppress(Exception):
                tracker.unregister(completion_id)


@with_continuous_usage
async def _stream_completion(
    engine, prompt, req, completion_id, request, json_schema=None, trace_id=None
) -> AsyncIterator[bytes]:
    """SSE streaming for text completions with keepalive and disconnect detection."""
    from ..streaming import with_sse_keepalive

    creq = _parse_completions(req, json_schema=json_schema)
    include_usage = req.stream_options is not None and req.stream_options.include_usage
    prompt_tok = 0
    completion_tok = 0
    # Track reasoning tokens per-choice to avoid overwrite across n>1 choices
    reasoning_tok_per_choice: dict[int, int] = {}
    completion_tok_per_choice: dict[int, int] = {}
    cached_tok = 0
    n = max(req.n, 1)

    async def _stream_choice(choice_idx: int):
        def _fold(st):
            nonlocal prompt_tok, cached_tok
            prompt_tok = st.prompt_tokens or prompt_tok
            completion_tok_per_choice[choice_idx] = st.completion_tokens
            reasoning_tok_per_choice[choice_idx] = max(
                reasoning_tok_per_choice.get(choice_idx, 0), st.reasoning_tokens
            )
            cached_tok = max(cached_tok, st.cached_tokens)
            update_usage(
                req,
                prompt_tok,
                sum(completion_tok_per_choice.values()),
                sum(reasoning_tok_per_choice.values()),
                cached_tok,
            )

        rnd = _open_completion_stream(
            engine,
            prompt,
            req,
            creq,
            completion_id,
            index=choice_idx,
            seed_index=choice_idx,
            cancel_event=_comp_cancel_evt,
            lora_adapter=loaded_adapter,
            on_output=_fold,
        )
        enc, events = rnd.encoder, rnd.events
        try:
            for chunk in enc.opening():
                yield to_sse(chunk)
            async for ev in events:
                for chunk in enc.feed(ev, events.state):
                    yield to_sse(chunk)
            _fold(events.state)  # the stop-count correction ran after the last output
            # do NOT emit req.suffix as a completion chunk: `suffix` is FIM context, never part of
            # the returned text. Every choice ends with its finish chunk (even with zero tokens).
            for chunk in enc.finish(events.state):
                yield to_sse(chunk)
        finally:
            await rnd.aclose()

    async def _token_source():
        nonlocal _done_emitted, metrics_recorded
        # Stream each choice sequentially (matches OpenAI spec behavior)
        for choice_idx in range(n):
            async for chunk in _stream_choice(choice_idx):
                yield chunk

        if include_usage:
            # Sum reasoning tokens across all choices for total usage
            _total_reasoning = sum(reasoning_tok_per_choice.values())
            _total_completion = (
                sum(completion_tok_per_choice.values())
                if completion_tok_per_choice
                else completion_tok
            )
            yield to_sse(
                usage_chunk(
                    completion_id,
                    req.model,
                    prompt_tok,
                    _total_completion,
                    _total_reasoning,
                    cached_tok,
                )
            )

        # Record metrics for completions streaming path
        _total_completion = (
            sum(completion_tok_per_choice.values())
            if completion_tok_per_choice
            else completion_tok
        )
        if prompt_tok > 0 or _total_completion > 0:
            _record_metrics(prompt_tok, _total_completion)  # already incl. reasoning

        metrics_recorded = True
        _done_emitted = True
        yield format_openai_done()

    metrics_recorded = False
    _done_emitted = False
    loaded_adapter = _apply_lora_adapter(engine, req.lora_adapter)
    # Register with request tracker for cancellation support
    _tracker = None
    _tracker_gen = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _tracker = get_request_tracker()
        _tracker_gen = _tracker.register(completion_id, req.model)
    except Exception:
        _tracker = None
    _comp_cancel_evt = _tracker_gen.cancel_event if _tracker_gen is not None else None

    # SSE line-buffer: accumulate partial data and only yield complete
    # \n\n-terminated SSE events.  Prevents clients from receiving partial
    # SSE lines when TCP chunk boundaries split an event mid-way.
    _sse_buffer = ""

    def _drain_sse_buffer():
        """Return list of complete SSE events from the buffer, keeping any trailing partial line."""
        nonlocal _sse_buffer
        chunks = []
        while "\n\n" in _sse_buffer:
            event, _sse_buffer = _sse_buffer.split("\n\n", 1)
            chunks.append((event + "\n\n").encode("utf-8"))
        return chunks

    try:
        async for event in with_sse_keepalive(
            _token_source(),
            http_request=request,
            cancel_event=_comp_cancel_evt,
        ):
            _sse_buffer += event
            for chunk in _drain_sse_buffer():
                yield chunk
        # Flush any remaining complete event in buffer
        for chunk in _drain_sse_buffer():
            yield chunk
        # If buffer still has residual content without \n\n terminator,
        # append terminator and flush
        if _sse_buffer.strip():
            _sse_buffer += "\n\n"
            for chunk in _drain_sse_buffer():
                yield chunk
    except MemoryError as mem_exc:
        if _comp_cancel_evt is not None:
            _comp_cancel_evt.set()
        # Flush any buffered partial data before error
        if _sse_buffer.strip():
            _sse_buffer += "\n\n"
            for chunk in _drain_sse_buffer():
                yield chunk
        yield openai_error_sse(mem_exc)
        if not _done_emitted:
            yield b"data: [DONE]\n\n"
    except Exception as e:
        if _comp_cancel_evt is not None:
            _comp_cancel_evt.set()
        # Flush any buffered partial data before error
        if _sse_buffer.strip():
            _sse_buffer += "\n\n"
            for chunk in _drain_sse_buffer():
                yield chunk
        logger.error(f"Completions streaming error: {e}", exc_info=True)
        yield openai_error_sse(e)
        if not _done_emitted:
            yield b"data: [DONE]\n\n"
    finally:
        _release_lora_adapter(engine, loaded_adapter)
        if _tracker is not None:
            with contextlib.suppress(Exception):
                _tracker.unregister(completion_id)
        # Fallback metrics recording if generator raised before completing
        if not metrics_recorded:
            _total = (
                sum(completion_tok_per_choice.values())
                if completion_tok_per_choice
                else completion_tok
            )
            _total_reasoning = (
                sum(reasoning_tok_per_choice.values())
                if reasoning_tok_per_choice
                else 0
            )
            if prompt_tok > 0 or _total > 0:
                with contextlib.suppress(Exception):
                    _record_metrics(prompt_tok, _total)  # already incl. reasoning
