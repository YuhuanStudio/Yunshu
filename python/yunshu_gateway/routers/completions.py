from __future__ import annotations

"""OpenAI Completions API compatible router (text completions, not chat).

Supports:
- Text completions (non-chat)
- Streaming and non-streaming
- Logprobs
- Echo mode
"""
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from yunshu_engine.output_limits import (
    SOURCE_REQUEST,
    SOURCE_SPEC_DEFAULT,
)
from yunshu_engine.sse_frames import SSEFramer
from yunshu_engine.tracing import get_inference_tracer, get_structured_logger

from ..continuous_usage import update_usage, with_continuous_usage
from ..error_envelope import server_error_body
from ..large_body import LargeBodyRoute
from ..usage_shapes import openai_usage
from ..wire.encoders.completions import (
    CompletionBody,
    CompletionsEncoder,
    completion_body,
    text_chunk,
    to_sse,
    usage_chunk,
)
from ..wire.errors import engine_refusal, openai_error, openai_error_sse, public_failure
from ..wire.parsers.completions import (
    CompletionRequest,
)
from ..wire.parsers.completions import parse as _parse_completions
from ..wire.pipeline import OutputEvents
from ..wire.request import to_engine_kwargs
from ..wire.rounds import Round, RoundMeta
from ._api_common import record_metrics as _record_metrics
from ._chat_shared import (
    apply_lora_adapter,
    parse_response_format_or_400,
    release_lora_adapter,
)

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
from ._chat_shared import per_choice_seed, validate_sampling_params

router = APIRouter(tags=["completions"], route_class=LargeBodyRoute)


# Token spellings are declared by the tokenizer, not inferred from a model name.
_FIM_FORMS = (
    ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    ("<PRE>", "<SUF>", "<MID>"),
    ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
)


def _fim_prompt(tokenizer, prefix: str, suffix: str) -> str:
    if tokenizer is not None:
        try:
            vocab = tokenizer.get_vocab()
        except (AttributeError, TypeError):
            vocab = {}
        for start, middle, end in _FIM_FORMS:
            if all(token in vocab for token in (start, middle, end)):
                return f"{start}{prefix}{middle}{suffix}{end}"
    raise HTTPException(
        status_code=400,
        detail="suffix requires a tokenizer declaring supported fill-in-the-middle tokens",
    )


def _prompt_ids(prompt, index: int = 0) -> list[int] | None:
    """Original token IDs, without a decode/encode round trip (vLLM token prompts)."""
    if isinstance(prompt, list) and prompt:
        if isinstance(prompt[0], int):
            return list(prompt)
        if isinstance(prompt[0], list):
            return list(prompt[index])
    return None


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
    if tokenizer is None:
        raise HTTPException(503, "prompt: a tokenizer is required for token-id prompts")
    ids = [prompt] if isinstance(prompt[0], int) else prompt
    vocab_size: int | None
    try:
        vocab_size = len(tokenizer)
    except (TypeError, AttributeError):
        vocab_size = getattr(tokenizer, "vocab_size", None)
    if isinstance(vocab_size, int) and any(t >= vocab_size for p in ids for t in p):
        raise HTTPException(400, "prompt: token id is outside the tokenizer vocabulary")
    try:
        return [tokenizer.decode(p) for p in ids]
    except Exception:
        raise HTTPException(400, "prompt: token ids could not be decoded") from None


@router.post("/completions", response_model=None)
async def create_completion(req: CompletionRequest, request: Request):
    """OpenAI-compatible text completion endpoint."""
    registry = request.app.state.registry
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    _check_permission(request, "can_infer")
    from ..capability_gate import enforce_completion

    enforce_completion(registry, req)
    apply_keep_alive(registry, req.model, req.keep_alive, request)
    validate_sampling_params(req.temperature, req.effective_max_tokens(), req.top_p)
    from ..x_yunshu import reserve_quota

    reserve_quota((req.effective_max_tokens() or 1 << 40) * max(1, req.n))

    # Resolve the requested model once for suffix validation, counting and generation.
    engine = None
    if req.suffix is not None:
        if (
            isinstance(req.prompt, list)
            and req.prompt
            and isinstance(req.prompt[0], (int, list))
        ):
            raise HTTPException(
                status_code=400, detail="suffix with token-id prompts is not supported"
            )
        if registry.model_manager is None:
            engine = registry.get_engine()
        if engine is None or not engine.is_loaded:
            try:
                engine = await registry.get_engine_for_model(req.model)
            except Exception as exc:
                raise registry.resolution_error(req.model, exc) from None
        _fim_prompt(getattr(engine, "_tokenizer", None), "", req.suffix)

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
        engine = engine or registry.get_engine()
        if engine and engine.is_loaded:
            tokenizer = getattr(engine, "_tokenizer", None)
        if tokenizer is None:
            try:
                _mm = registry.model_manager
                if _mm is not None:
                    _entry = _mm.get_entry(registry.canonical_id(req.model))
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
                if req.suffix is not None:
                    prompt_tok = sum(
                        len(tokenizer.encode(_fim_prompt(tokenizer, p, req.suffix)))
                        for p in _normalize_prompts(req.prompt, tokenizer)
                    )
                elif (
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
        if req.echo and _prompt_ids(req.prompt) is not None:
            _echo_texts = _normalize_prompts(req.prompt, tokenizer)
        choices = [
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
        ]
        usage = openai_usage(prompt_tok, 0)
        if req.stream:

            async def empty_stream():
                for choice in choices:
                    frame = text_chunk(
                        completion_id,
                        req.model,
                        choice["text"],
                        finish_reason="length",
                        choice_index=choice["index"],
                    )
                    if (
                        req.stream_options
                        and req.stream_options.include_usage
                        and req.stream_options.continuous_usage_stats
                    ):
                        frame["usage"] = usage
                    yield to_sse(frame)
                if req.stream_options and req.stream_options.include_usage:
                    yield to_sse(usage_chunk(completion_id, req.model, prompt_tok, 0))
                yield format_openai_done()

            return ClosingStreamingResponse(
                empty_stream(), media_type="text/event-stream"
            )
        return JSONResponse(completion_body(completion_id, req.model, choices, usage))

    # Validate stop strings: reject empty strings (would match immediately)
    if req.stop:
        req.stop = [s for s in req.stop if s]
        if not req.stop:
            req.stop = None
    engine = engine or registry.get_engine()

    # Single-model mode serves the loaded model under ANY requested name (placeholder),
    # like /chat/completions — accept the global engine when it's up instead of 404-ing on
    # a model-id mismatch (e.g. the default "local"). Only fall through to the model
    # manager (multi-model mode, where registry.get_engine() is None).
    if engine is None or not engine.is_loaded:
        try:
            engine = await registry.get_engine_for_model(req.model)
        except Exception as exc:
            raise registry.resolution_error(req.model, exc) from None

    from ..model_guards import reject_embedding_only

    reject_embedding_only(engine, req.model)

    # OpenAI accepts str | list[str] | list[int] | list[list[int]] for prompt.
    # Normalize into a list of string prompts; each becomes its own choice.
    _prompts = _normalize_prompts(req.prompt, getattr(engine, "_tokenizer", None))
    # context-window + prefill-memory validation (chat/responses/
    # anthropic all do this; completions was missing it — an over-window prompt produced
    # garbage/degraded output and monopolized the executor with no clean 400).
    try:
        _ctx_tok = getattr(engine, "_tokenizer", None)
        if _ctx_tok is not None:
            _est_tokens = max(
                (
                    len(ids)
                    if (ids := _prompt_ids(req.prompt, pi)) is not None
                    else len(
                        _ctx_tok.encode(
                            _fim_prompt(_ctx_tok, p, req.suffix)
                            if req.suffix is not None
                            else p
                        )
                    )
                    for pi, p in enumerate(_prompts)
                ),
                default=0,
            )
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
    json_schema = parse_response_format_or_400(req.response_format, req.grammar)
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
                _prompts,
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
    loaded_adapter = apply_lora_adapter(engine, req.lora_adapter)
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
        release_lora_adapter(engine, loaded_adapter)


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
    charge_prompt: bool = True,
    prompt_index: int = 0,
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
        seed=per_choice_seed(req.seed, seed_index),
        cancel_event=cancel_event,
        lora_adapter=lora_adapter,
    )
    ids = _prompt_ids(req.prompt, prompt_index)
    if ids is not None:
        kwargs["raw_prompt_ids"] = ids
    if select_logprobs:
        kwargs["logprobs"] = True
    events = OutputEvents(
        engine.generate_stream(
            prompt=_fim_prompt(getattr(engine, "_tokenizer", None), prompt, req.suffix)
            if req.suffix is not None
            else prompt,
            **kwargs,
        ),
        on_error=engine_refusal,
        on_output=on_output,
        charge_prompt=charge_prompt,
    )
    return Round(
        events=events,
        encoder=enc,
        meta=RoundMeta(req.model, completion_id, cancel_event),
    )


async def _fold_completion(rnd: Round, body: CompletionBody) -> None:
    """Drive one choice's round to its end, folding the encoder's chunks into ``body``."""
    enc, events = rnd.encoder, cast(Any, rnd.events)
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
                    charge_prompt=ci == 0,
                    prompt_index=pi,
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

    prompts = prompt if isinstance(prompt, list) else [prompt]
    prompt_counts: dict[int, int] = {}
    cache_counts: dict[int, int] = {}

    async def _stream_choice(choice_idx: int):
        pi = choice_idx // n

        def _fold(st):
            nonlocal prompt_tok, cached_tok
            prompt_counts[pi] = st.prompt_tokens or prompt_counts.get(pi, 0)
            prompt_tok = sum(prompt_counts.values())
            completion_tok_per_choice[choice_idx] = st.completion_tokens
            reasoning_tok_per_choice[choice_idx] = max(
                reasoning_tok_per_choice.get(choice_idx, 0), st.reasoning_tokens
            )
            cache_counts[pi] = max(cache_counts.get(pi, 0), st.cached_tokens)
            cached_tok = sum(cache_counts.values())
            update_usage(
                req,
                prompt_tok,
                sum(completion_tok_per_choice.values()),
                sum(reasoning_tok_per_choice.values()),
                cached_tok,
            )

        rnd = _open_completion_stream(
            engine,
            prompts[pi],
            req,
            creq,
            completion_id,
            index=choice_idx,
            seed_index=choice_idx,
            cancel_event=_comp_cancel_evt,
            lora_adapter=loaded_adapter,
            on_output=_fold,
            charge_prompt=choice_idx % n == 0,
            prompt_index=pi,
        )
        enc, events = rnd.encoder, cast(Any, rnd.events)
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
        for choice_idx in range(n * len(prompts)):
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
    try:
        loaded_adapter = apply_lora_adapter(engine, req.lora_adapter)
    except Exception as adapter_exc:  # the 200 header is out: the failure is a frame
        yield openai_error_sse(adapter_exc)
        yield format_openai_done().encode()
        return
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
    _framer = SSEFramer()

    try:
        async for event in with_sse_keepalive(
            _token_source(),
            http_request=request,
            cancel_event=_comp_cancel_evt,
        ):
            for frame in _framer.feed(event):
                yield frame.raw
        # residual content without a \n\n terminator: terminate it and flush
        tail = _framer.finish()
        if tail is not None:
            yield tail.raw + b"\n\n"
    except MemoryError as mem_exc:
        if _comp_cancel_evt is not None:
            _comp_cancel_evt.set()
        # Flush any buffered partial data before error
        tail = _framer.finish()
        if tail is not None:
            yield tail.raw + b"\n\n"
        yield openai_error_sse(mem_exc)
        if not _done_emitted:
            yield format_openai_done().encode()
    except Exception as e:
        if _comp_cancel_evt is not None:
            _comp_cancel_evt.set()
        # Flush any buffered partial data before error
        tail = _framer.finish()
        if tail is not None:
            yield tail.raw + b"\n\n"
        logger.error(f"Completions streaming error: {e}", exc_info=True)
        yield openai_error_sse(e)
        if not _done_emitted:
            yield format_openai_done().encode()
    finally:
        release_lora_adapter(engine, loaded_adapter)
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
