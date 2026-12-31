# Upstream (inspired): vllm-project/vllm (Apache-2.0) tests/entrypoints/openai/chat_completion/test_chat.py (request validation) @ 68088ed
from __future__ import annotations

"""OpenAI Chat Completions compatible router.

Supports:
- Text chat completions (LLM mode)
- Vision chat completions with image input (VLM mode)
- Streaming and non-streaming
- enable_thinking parameter for reasoning models
- Tool calling with extraction from model output
- Context window validation
- SSE keepalive + disconnect guard
- Full OpenAI message format (text, image_url, content arrays)
"""

import asyncio
import contextlib
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine.exceptions import ServingPausedError
from yunshu_engine.memory_admission import MemoryBusyError
from yunshu_engine.output_limits import (
    SOURCE_REQUEST,
)
from yunshu_engine.sse_frames import SSEFramer
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import tool_formats

from ..auth_guard import check_permission as _check_permission
from ..continuous_usage import update_usage, with_continuous_usage
from ..error_envelope import EngineStreamError, server_error_body
from ..large_body import LargeBodyRoute
from ..registry import load_reason
from ..streaming import (
    ClosingStreamingResponse,
    format_openai_done,
    format_openai_usage_chunk,
    validate_context_window,
    validate_prefill_memory,
    with_sse_keepalive,
)
from ..wire.chat_dialect import (
    InvalidStructuredOutputError,
    apply_token_budget,
    bound_clamp_room,
    invalid_output_sse,
    json_output_error_logged,
    tool_schema_conflict,
    validation_extension,
    vlm_tool_plan,
)
from ..wire.encoders.chat import (
    ChatBody,
    ChatEncoder,
    chat_body,
    merge_choice_usage,
    to_sse,
    usage_numbers_of,
)
from ..wire.errors import (
    engine_refusal,
    openai_error,
    openai_error_sse,
    public_failure,
    retry_headers,
)
from ..wire.parsers.openai_chat import ChatCompletionRequest
from ..wire.parsers.openai_chat import parse as _parse_chat
from ..wire.parsers.openai_messages import (
    ToolChoiceFunction,
    extract_messages,
)
from ..wire.parsers.tool_schema import conflict_message
from ..wire.pipeline import OutputEvents
from ..wire.request import (
    to_engine_kwargs,
)
from ..wire.rounds import Round, RoundMeta
from ..x_yunshu import apply_keep_alive
from ._api_common import record_metrics as _record_metrics
from ._chat_shared import (
    messages_have_audio,
    messages_have_images,
    messages_have_video,
    parse_response_format_or_400,
    per_choice_seed,
    validate_sampling_params,
)

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)


router = APIRouter(tags=["chat"], route_class=LargeBodyRoute)


# ── Request / Response schemas (OpenAI-compatible) ──


# ── Endpoints ──


def _enforce_capability_contract(
    registry: EngineRegistry, req: ChatCompletionRequest
) -> None:
    """400 for a request field the served model's capability contract does not cover."""
    from ..capability_gate import enforce

    probe = req.model_dump(exclude_unset=True, mode="json")
    probe["_generate_text"] = True
    enforce(registry, req.model, probe)


@router.post("/chat/completions", response_model=None)
async def create_chat_completion(req: ChatCompletionRequest, request: Request):
    _check_permission(request, "can_infer")
    registry = request.app.state.registry
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    if not req.store:
        return await _create_chat_completion(req, request)
    from yunshu_gateway.chat_store import check_metadata

    try:
        check_metadata(req.metadata)
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": getattr(exc, "message", str(exc)),
                    "type": "invalid_request_error",
                    "param": "metadata",
                    "code": getattr(exc, "code", None),
                }
            },
        )
    from yunshu_gateway.auth_guard import resolve_owner

    resp = await _create_chat_completion(req, request)
    return _tee_store(resp, req, resolve_owner(request))


def _store_completion(
    completion: dict | None, req: ChatCompletionRequest, owner: str
) -> None:
    if not completion or not completion.get("choices"):
        return
    try:
        from yunshu_gateway.chat_store import get_store

        get_store().save(
            completion,
            req._input_messages
            if req._input_messages is not None
            else [m.model_dump(exclude_none=True) for m in req.messages],
            req.metadata,
            owner=owner,
        )
    except Exception:
        logger.warning("storing chat completion failed", exc_info=True)


def _tee_store(resp, req: ChatCompletionRequest, owner: str = ""):
    """Save a finished 200 completion (JSON body, or the stream folded back) when store=true."""
    if isinstance(resp, StreamingResponse):
        inner = resp.body_iterator

        async def _gen():
            from yunshu_gateway.chat_store import completion_from_chunks

            chunks: list[dict] = []
            clean = False
            framer = SSEFramer()
            async for piece in inner:
                yield piece
                for frame in framer.feed(piece):
                    data = frame.data.strip()
                    if data == "[DONE]":
                        clean = True
                    elif data:
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        if (
                            isinstance(obj, dict)
                            and obj.get("object") == "chat.completion.chunk"
                        ):
                            chunks.append(obj)
            if clean:
                _store_completion(completion_from_chunks(chunks), req, owner)

        resp.body_iterator = _gen()
        return resp
    if isinstance(resp, JSONResponse) and resp.status_code == 200:
        try:
            body = json.loads(bytes(resp.body))
        except ValueError:
            return resp
        if isinstance(body, dict) and body.get("object") == "chat.completion":
            _store_completion(body, req, owner)
    elif isinstance(resp, dict) and resp.get("object") == "chat.completion":
        _store_completion(resp, req, owner)
    return resp


async def _create_chat_completion(req: ChatCompletionRequest, request: Request):
    messages, json_schema = await _chat_front(req, request)
    from ..chat_tool_compat import adapt_response
    from ..server_tools.chat_bridge import chat_with_web_search, wants_web_search

    if wants_web_search(req) or req.mcp_servers:
        if "audio" in (req.modalities or ()):
            raise HTTPException(
                400, "Audio output does not support: web search or mcp_servers"
            )
        resp = await chat_with_web_search(req, messages, request)
    else:
        resp = await handle_vlm_chat(req, messages, request, json_schema=json_schema)
    return adapt_response(resp, req)


async def _chat_front(
    req: ChatCompletionRequest, request: Request
) -> tuple[list[dict], dict | str | None]:
    """Everything a chat request needs before an engine is picked: sampling defaults, admission,
    permission, the capability contract, validation, tracing, message extraction and the routing
    decision. Returns the chat messages and the parsed response format; raises for a model that has
    no chat interface."""
    registry = request.app.state.registry
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    from ..x_yunshu import note_ignored

    ignored: tuple[str, ...] = ("prediction", "verbosity")
    if req.service_tier is not None and req.service_tier not in (
        "auto",
        "default",
        "flex",
        "scale",
        "priority",
        "fast",
    ):
        ignored += ("service_tier",)
    note_ignored(req, ignored)
    from yunshu_gateway.admission import lower_title_request

    _check_permission(request, "can_infer")
    _enforce_capability_contract(registry, req)
    await lower_title_request(req.model_dump())
    apply_keep_alive(registry, req.model, req.keep_alive, request)
    validate_sampling_params(req.temperature, req.effective_max_tokens(), req.top_p)
    from ..x_yunshu import reserve_quota

    reserve_quota(req.effective_max_tokens() or 1 << 40)

    # Validate stop strings: reject empty strings (would match immediately)
    if req.stop:
        req.stop = [s for s in req.stop if s]
        if not req.stop:
            req.stop = None

    # Audit: log user field if provided (OpenAI spec: end-user tracking)
    if req.user:
        logger.info(f"[{getattr(request.state, 'request_id', '-')}] user={req.user}")

    # Structured tracing + logging
    from yunshu_engine.tracing import get_inference_tracer, get_structured_logger

    tracer = get_inference_tracer()
    slog = get_structured_logger()

    trace_id = f"chat-{uuid.uuid4().hex[:16]}"
    tracer.start_trace(
        trace_id,
        metadata={
            "model": req.model,
            "max_tokens": req.effective_max_tokens(),
            "temperature": req.temperature,
            "stream": req.stream,
            "endpoint": "/chat/completions",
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

    from yunshu_engine.decode_tail_policy import chat_echoes_reasoning, set_request_echo

    set_request_echo(chat_echoes_reasoning(req.messages))
    await _ingest_files(registry, request, req)
    messages = extract_messages(req.messages)
    has_images = messages_have_images(messages)
    has_audio = messages_have_audio(messages)
    has_video = messages_have_video(messages)

    # Route to VLM/Omni engine if images, audio, or video are present
    if has_images or has_audio or has_video:
        json_schema = parse_response_format_or_400(req.response_format, req.grammar)
        return messages, json_schema

    # Check if the target model is a VLM/Omni (route through VLM handler)
    manager = registry.model_manager
    if manager is not None:
        entry = manager.get_entry(registry.canonical_id(req.model))
        if entry is not None and entry.model_type.name in ("VLM", "LLM"):
            json_schema = parse_response_format_or_400(req.response_format, req.grammar)
            return messages, json_schema

    # Single-model mode (no manager): the global Engine (a VLM/omni or a text-only model on
    # the round driver) is served by the same handler (_prepare_vlm_chat resolves the global).
    from yunshu_engine.engine import Engine as _Engine

    if isinstance(registry.get_engine(), _Engine):
        if not cast(Any, registry.get_engine()).is_loaded:
            raise HTTPException(
                status_code=503, detail="No model loaded (set YUNSHU_MODEL)"
            )
        json_schema = parse_response_format_or_400(req.response_format, req.grammar)
        return messages, json_schema

    # Text-only models run on the round driver inside Engine, like every other chat model;
    # the one chat handler serves them. Anything that is not such an engine has no chat interface.
    engine = registry.get_engine()
    if manager is not None and (
        engine is None or not engine.is_loaded or not engine.resolve_model_id(req.model)
    ):
        try:
            engine = await registry.get_engine_for_model(req.model)
        except Exception as exc:
            raise registry.resolution_error(req.model, exc) from None
    elif engine is None or not engine.is_loaded:
        raise HTTPException(
            status_code=503, detail="No model loaded (set YUNSHU_MODEL)"
        )

    from ..model_guards import reject_embedding_only

    reject_embedding_only(engine, req.model)
    raise HTTPException(
        status_code=400,
        detail=(
            f"Model '{req.model}' is served by {type(engine).__name__}, which has "
            "no chat interface; use its dedicated endpoint (e.g. /v1/ocr for OCR)."
        ),
    )


async def _model_has_vision(registry: EngineRegistry, model: str) -> bool:
    """True when the engine that will serve ``model`` reads images (a PDF's page images go to it)."""
    engine = registry.get_engine()
    if engine is not None and getattr(engine, "is_loaded", False):
        try:
            if engine.resolve_model_id(model):
                return bool(getattr(engine, "has_vision", False))
        except Exception:  # noqa: BLE001 - a lookup failure only means no page images
            pass
    manager = registry.model_manager
    if manager is not None:
        entry = manager.get_entry(registry.canonical_id(model))
        if entry is not None:
            return entry.model_type.name == "VLM"
    return bool(getattr(engine, "has_vision", False))


async def _ingest_files(
    registry: EngineRegistry, request: Request, req: ChatCompletionRequest
) -> None:
    """``{"type": "file"}`` content parts (file_data or a Files API file_id) become the document's text
    (and, for a vision model, page images); a file the caller may not read, or an image-only PDF sent to a
    text model, is a 400."""
    from ..file_ingest import expand_chat_files, has_file_parts

    if not has_file_parts(req.messages):
        return
    from ..file_refs import FileRefError, has_file_refs, resolve_file_refs
    from ._api_common import file_access_for

    try:
        for m in req.messages:
            if isinstance(m.content, list) and has_file_refs(m.content):
                with file_access_for(request):
                    m.content = resolve_file_refs(m.content)
    except FileRefError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from None
    # pypdf / pdfium are synchronous: parse off the event loop
    vision = await _model_has_vision(registry, req.model)
    await asyncio.to_thread(expand_chat_files, req.messages, vision=vision)


@dataclass
class _ChatPrepared:
    """A chat request after every pre-generation step: the engine, the messages (tool prompt applied),
    the native tool definitions and the prompt-token estimate the context guard made."""

    engine: Any
    messages: list[dict]
    native_tools: list[dict] | None
    json_schema: dict | str | None
    vlm_est: int


async def _prepare_vlm_chat(
    req: ChatCompletionRequest,
    messages: list[dict],
    request: Request,
    json_schema: dict | str | None = None,
) -> _ChatPrepared:
    """Pick the engine and run every guard a chat generation needs (tool plan, context window,
    prefill memory, output budget)."""
    registry = request.app.state.registry
    from yunshu_engine.engine import Engine

    # Tools and a response format hold together (engine: one `tool_calls | schema_reply` grammar); what the
    # union cannot express is refused here, before loading/generating.
    if tool_schema_conflict(req, json_schema):
        raise HTTPException(
            status_code=400,
            detail=conflict_message(req.tools, req.tool_choice, json_schema),
        )

    if isinstance(json_schema, dict) and json_schema.get("type") not in (
        "regex",
        "choice",
        "cfg",
    ):
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError

        try:
            Draft202012Validator.check_schema(json_schema)
        except SchemaError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid response_format JSON schema: {exc.message}",
            ) from exc

    manager = registry.model_manager
    engine = None
    # the exception, not its text: a load that failed for memory never fits, and that is a 507
    load_error: BaseException | None = None

    if manager is not None:
        from yunshu_engine.model_manager import ModelType

        if req.model:
            served = registry.canonical_id(req.model)
            for entry in manager.list_entries():
                if (
                    entry.is_loaded
                    and entry.model_id == served
                    and isinstance(getattr(entry, "engine", None), Engine)
                ):
                    engine = entry.engine
                    break
            if engine is None:
                for entry in manager.list_entries():
                    if entry.model_id == served and entry.model_type in (
                        ModelType.VLM,
                        ModelType.LLM,
                    ):
                        try:
                            engine = await manager.get_engine(entry.model_id)
                            break
                        except (ServingPausedError, MemoryBusyError):
                            raise  # their own answer says when to come back
                        except Exception as e:
                            load_error = e
                            logger.warning(
                                f"VLM engine load failed for {entry.model_id}: {e}"
                            )
        else:
            # No model requested — accept any loaded VLM (legacy default behavior)
            for entry in manager.list_entries():
                if entry.is_loaded and isinstance(
                    getattr(entry, "engine", None), Engine
                ):
                    engine = entry.engine
                    break

    # Single-model mode (YUNSHU_MODEL): no manager — the global engine IS the
    # Engine. This is what lets a VLM/omni model be served without multi-model.
    if engine is None:
        _global = registry.get_engine()
        if isinstance(_global, Engine):
            engine = _global

    if engine is None:
        if manager is not None and manager.resolve_model_id(req.model or "") is None:
            raise HTTPException(
                status_code=404, detail=f"Model '{req.model}' not found"
            )
        if isinstance(load_error, MemoryError):  # it never fits
            raise HTTPException(
                status_code=507,
                detail=f"Model '{req.model}' cannot be served: {load_error}",
            )
        if load_error is not None:
            raise HTTPException(
                status_code=503,
                detail=f"Model '{req.model}' failed to load{load_reason(load_error)}",
            )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{req.model}' does not accept image/audio/video input "
                "(it is not a vision-language model)"
            ),
        )

    from ..model_guards import reject_embedding_only, validate_forced_tools

    reject_embedding_only(engine, req.model)
    validate_forced_tools(engine, req.tools, req.tool_choice, req.parallel_tool_calls)

    # An engine without an adapter bank (every vision model) cannot serve a LoRA adapter; say so
    # instead of accepting the request and generating on the base model.
    _unsupported = [
        name
        for name, value in (("lora_adapter", req.lora_adapter),)
        if value and getattr(engine, "get_lora_manager", lambda: None)() is None
    ]
    if _unsupported:
        raise HTTPException(
            status_code=400,
            detail=f"{', '.join(_unsupported)} is not supported for multimodal "
            f"(VLM) model '{req.model}'",
        )

    # Tools: a chat template that renders `tools` itself (Qwen3.x) gets the
    # definitions natively — the model's own tool-call format. Forced
    # tool_choice (none/required/named) keeps the injected prompt, which
    # carries those instructions.
    # (decided before the budget guards below, which must see the tools' size too)
    messages, native_tools = vlm_tool_plan(req, engine, messages)

    # VLM/multimodal chat previously BYPASSED the context + prefill
    # guards entirely (dispatched here before the text-path validation block),
    # yet multimodal prompts (long video/image token expansions) are the most
    # likely to be huge. Enforce the same guards; VLM context now resolves via
    # the engine _config dict path. Safe no-op if context can't be
    # resolved (won't false-reject) — only catches egregiously over-window prompts.
    _vlm_est = 0  # the guard's prompt-token estimate, reused below
    try:
        from yunshu_engine.tokens import (
            IMAGE_TOKEN_ESTIMATE,
            count_message_tokens,
        )

        # A text-only request is checked against the window without an encode when its byte count
        # (an upper bound: a token is at least one byte) provably clears both limits, or when the
        # default output limit can simply be clamped to the room that bound leaves: encoding a long
        # prompt here costs time before the engine, which tokenizes it anyway, can start.
        _bound_checked = False
        if not any(
            isinstance(m.get("content"), list)
            and any(
                isinstance(b, dict) and b.get("type") != "text" for b in m["content"]
            )
            for m in messages
        ):
            from ..streaming import get_max_context_window, get_max_prefill_tokens

            _upper = 0
            for m in messages:
                c = m.get("content", "")
                if isinstance(c, str):
                    _upper += len(c.encode("utf-8", "ignore"))
                elif isinstance(c, list):
                    for b in c:
                        t = b.get("text", "") if isinstance(b, dict) else b
                        _upper += len(str(t).encode("utf-8", "ignore"))
            if native_tools:
                from ..token_budget import estimate_tools_tokens

                _upper += estimate_tools_tokens(native_tools)  # already tokens
            _max_ctx = get_max_context_window(req.model, engine) or 0
            _cap = get_max_prefill_tokens()
            _ctx_safe = (_max_ctx == 0) or (
                _upper + (req.effective_max_tokens() or 0) < _max_ctx * 0.9
            )
            _cap_safe = _upper < _cap * 0.9
            if (
                not _ctx_safe
                and _cap_safe
                and _max_ctx
                and _upper < _max_ctx * 0.9
                and req.max_tokens_source() != SOURCE_REQUEST
                and _max_ctx - _upper >= bound_clamp_room(req)
            ):
                # no max_tokens from the client: the default is the window itself, so the sum above
                # can never clear it; the prompt provably fits, so clamp the default to what is left
                apply_token_budget(req, _upper, engine, basis="upper_bound")
                _bound_checked = True
            elif _ctx_safe and _cap_safe:
                _bound_checked = True
        if not _bound_checked:
            _vtok = getattr(engine, "_tokenizer", None)
            if _vtok is not None:
                from yunshu_engine.media_tokens import make_media_token_counter

                # off the loop: media dimensions are read from disk, and a long prompt is encoded
                _vlm_est = await asyncio.to_thread(
                    count_message_tokens,
                    messages,
                    _vtok,
                    text_counter=(
                        getattr(
                            getattr(engine, "_guard_token_counts", None),
                            "count",
                            None,
                        )
                        if getattr(engine, "_prefix_invariant_dispatch", False)
                        else None
                    ),
                    media_counter=make_media_token_counter(
                        getattr(engine, "_processor", None),
                        getattr(engine, "_config", None),
                    ),
                )  # image/video cost from the processor's patch grid
            else:
                _img = sum(
                    1
                    for m in messages
                    if isinstance(m.get("content"), list)
                    for b in m["content"]
                    if isinstance(b, dict) and b.get("type") == "image_url"
                )
                _vlm_est = sum(len(str(m.get("content", ""))) for m in messages) // 4
                _vlm_est += _img * IMAGE_TOKEN_ESTIMATE
            if native_tools:
                # rendered by the template outside `messages`: count them like count_tokens does
                from ..token_budget import estimate_tools_tokens

                _vlm_est += estimate_tools_tokens(native_tools)
            validate_context_window(_vlm_est, req.model, engine)
            validate_prefill_memory(_vlm_est)
            apply_token_budget(req, _vlm_est, engine)
    except HTTPException:
        raise
    except Exception:
        logger.debug("VLM context/prefill guard estimate failed", exc_info=True)

    return _ChatPrepared(engine, messages, native_tools, json_schema, _vlm_est)


async def handle_vlm_chat(
    req: ChatCompletionRequest,
    messages: list[dict],
    request: Request,
    json_schema: dict | str | None = None,
) -> StreamingResponse | JSONResponse:
    """Handle chat completion via VLM engine (streaming + non-streaming)."""
    prep = await _prepare_vlm_chat(req, messages, request, json_schema)
    engine, messages, native_tools, _vlm_est = (
        prep.engine,
        prep.messages,
        prep.native_tools,
        prep.vlm_est,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    if "audio" in (req.modalities or ()) or req.audio is not None:
        from ..spoken_chat import spoken_chat

        return await spoken_chat(
            req, request, engine, messages, completion_id, json_schema=json_schema
        )

    if req.stream:
        return ClosingStreamingResponse(
            (_stream_vlm_response_multi if req.n > 1 else _stream_vlm_response)(
                engine,
                messages,
                req,
                completion_id,
                request,
                json_schema=json_schema,
                native_tools=native_tools,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return await _chat_non_stream(req, prep, completion_id, request)


async def _fold_choice(
    rnd: Round, json_schema: dict | str | None, body: ChatBody
) -> None:
    """Drive one choice's round to its end, folding the encoder's chunks into ``body``."""
    enc, events = rnd.encoder, cast(Any, rnd.events)
    try:
        async for ev in events:
            out = ev.output
            if getattr(out, "prompt_logprobs", None) is not None:
                body.prompt_logprobs = out.prompt_logprobs
            for chunk in enc.feed(ev, events.state):
                body.add(chunk)
        st = events.state
        enc.sync(st)
        if (
            json_schema is not None
            and st.finish_reason == "stop"
            and not enc.has_tool_calls
        ):
            err = json_output_error_logged(st.text, json_schema)
            if err:
                raise InvalidStructuredOutputError(err)
        for chunk in enc.finish(st):
            body.add(chunk)
        prompt, completion, reasoning, cached = enc.usage_numbers(st)
        if body.reasoning and reasoning == 0 and enc.tokenizer is not None:
            # a model whose reasoning markup the engine's state machine does not count: the detail is
            # derived from the message's reasoning text, a subset of the completion tokens
            with contextlib.suppress(Exception):
                reasoning = min(len(enc.tokenizer.encode(body.reasoning)), completion)
        body.usage = (prompt, completion, reasoning, cached)
    finally:
        await rnd.aclose()


async def _chat_non_stream(
    req: ChatCompletionRequest,
    prep: _ChatPrepared,
    completion_id: str,
    request: Request,
) -> JSONResponse:
    """The non-stream body is the fold of the stream: each of the ``n`` choices runs the same round the
    stream runs (n>1: concurrently, a failed choice fails the request) and its chunks accumulate."""
    n = max(req.n, 1)
    tracker = None
    cancel_evt = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        tracker = get_request_tracker()
        cancel_evt = tracker.register(completion_id, req.model).cancel_event
    except Exception:
        tracker = None
    bodies = [ChatBody(index=i, want_logprobs=bool(req.logprobs)) for i in range(n)]

    async def _one(i: int) -> None:
        sub = req.model_copy(update={"n": 1, "seed": per_choice_seed(req.seed, i)})
        rnd = _open_chat_stream(
            prep.engine,
            prep.messages,
            sub,
            completion_id,
            prep.json_schema,
            prep.native_tools,
            index=i,
            include_usage=True,
            cancel_event=cancel_evt,
            track_usage=False,
            prompt_estimate=prep.vlm_est,
        )
        await _fold_choice(rnd, prep.json_schema, bodies[i])

    async def _all() -> bool:
        tasks = [asyncio.ensure_future(_one(i)) for i in range(n)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return True

    try:
        from ..streaming import run_with_disconnect_guard

        done = await run_with_disconnect_guard(request, _all(), cancel_event=cancel_evt)
    except HTTPException:
        raise
    except InvalidStructuredOutputError as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": exc.message,
                    "type": "invalid_structured_output",
                },
                "x_yunshu": validation_extension(exc.message),
            },
        )
    except Exception as exc:
        if not isinstance(exc, (MemoryError, ValueError, EngineStreamError)):
            logger.error("VLM engine inference failed", exc_info=True)
        status, content = openai_error(public_failure(exc))
        return JSONResponse(
            status_code=status, content=content, headers=retry_headers(exc)
        )
    finally:
        if tracker is not None:
            with contextlib.suppress(Exception):
                tracker.unregister(completion_id)
    if not done:
        return JSONResponse(status_code=500, content=server_error_body())

    body = chat_body(completion_id, req.model, bodies)
    return JSONResponse(body)


def _open_chat_stream(
    engine,
    messages: list[dict],
    req: ChatCompletionRequest,
    completion_id: str,
    json_schema: dict | str | None = None,
    native_tools: list[dict] | None = None,
    *,
    index: int = 0,
    include_usage: bool | None = None,
    tracker_id: str | None = None,
    track_usage: bool = True,
    cancel_event: threading.Event | None = None,
    prompt_estimate: int = 0,
) -> Round:
    """A prepared chat stream of one choice: the pipeline events and the ``ChatEncoder``, the request
    registered with the tracker (cancel support). ``close()`` unregisters it and records metrics."""
    tracker_id = tracker_id or completion_id
    tracker = None
    gen = None
    if cancel_event is None:
        try:
            from yunshu_engine.request_tracker import get_request_tracker

            tracker = get_request_tracker()
            gen = tracker.register(tracker_id, req.model)
        except Exception:
            tracker = None
    cancel_evt = gen.cancel_event if gen is not None else cancel_event
    tool_streamer = (
        ToolCallStreamer(
            tool_formats(engine),
            forced_tool_name=(
                req.tool_choice.function.name
                if isinstance(req.tool_choice, ToolChoiceFunction)
                else None
            ),
            allow_parallel=req.parallel_tool_calls,
            tools=req.tools,
            # a call id is unique in the conversation (a later turn must not reuse `call_0`)
            call_id_prefix=f"call_{uuid.uuid4().hex[:20]}",
            incremental=bool(req.stream),
            recover_text=True,
        )
        if req.tools
        else None
    )
    tok = getattr(engine, "_tokenizer", None)

    def _prompt_fallback() -> int:
        if prompt_estimate:
            return prompt_estimate
        if tok:
            try:
                return cast(int, engine.count_prompt_tokens(messages))
            except Exception:
                logger.debug("operation failed", exc_info=True)
        return 0

    if include_usage is None:
        include_usage = (
            req.stream_options is not None and req.stream_options.include_usage
        )
    enc = ChatEncoder(
        completion_id=completion_id,
        model=req.model,
        include_usage=bool(include_usage),
        want_logprobs=bool(req.logprobs),
        top_logprobs=req.top_logprobs,
        tokenizer=tok,
        prompt_fallback=_prompt_fallback,
        choice_index=index,
    )

    def _sync_usage(st) -> None:
        enc.sync(st)
        if track_usage:
            update_usage(
                req,
                enc.prompt_tokens,
                enc.completion_tokens,
                enc.reasoning_tokens,
                st.cached_tokens,
            )

    stream_kwargs: dict[str, Any] = to_engine_kwargs(
        _parse_chat(req, json_schema=json_schema, native_tools=native_tools),
        messages=messages,
        cancel_event=cancel_evt,
    )
    events = OutputEvents(
        engine.generate_stream(**stream_kwargs),
        tool_streamer=tool_streamer,
        want_logprobs=bool(req.logprobs),
        keep_all_text=json_schema is not None,
        on_error=engine_refusal,
        on_output=_sync_usage,
        require_tool_call=req.tool_choice == "required"
        or isinstance(req.tool_choice, ToolChoiceFunction),
        drop_tool_calls=req.tool_choice == "none",
        charge_prompt=index == 0,
    )

    def _close() -> None:
        if tracker is not None:
            with contextlib.suppress(Exception):
                tracker.unregister(tracker_id)
        if (
            enc.prompt_tokens > 0
            or enc.completion_tokens > 0
            or enc.reasoning_tokens > 0
        ):
            with contextlib.suppress(Exception):
                _record_metrics(
                    enc.prompt_tokens, enc.completion_tokens
                )  # already incl. reasoning

    return Round(
        events=events,
        encoder=enc,
        meta=RoundMeta(req.model, completion_id, cancel_evt),
        _close=_close,
    )


async def chat_round(req: ChatCompletionRequest, request: Request) -> Round:
    """One streaming chat generation, prepared but not consumed (Ollama and Gemini drive it).

    Runs everything ``/v1/chat/completions`` does before generation (admission, permission,
    capability contract, tool plan, context guards), then returns the pipeline events and the
    ``ChatEncoder``. A refusal raises exactly what the route raises."""
    req = req.model_copy(update={"stream": True, "n": 1})
    messages, json_schema = await _chat_front(req, request)
    prep = await _prepare_vlm_chat(req, messages, request, json_schema)
    return _open_chat_stream(
        prep.engine,
        prep.messages,
        req,
        f"chatcmpl-{uuid.uuid4().hex[:24]}",
        prep.json_schema,
        prep.native_tools,
    )


@with_continuous_usage
async def _stream_vlm_response_multi(
    engine,
    messages: list[dict],
    req: ChatCompletionRequest,
    completion_id: str,
    request: Request,
    json_schema: dict | str | None = None,
    native_tools: list[dict] | None = None,
) -> AsyncIterator[bytes]:
    """n>1 streaming on the VLM path: the n choices generate concurrently (the batch runner
    batches them) and their chunks interleave, each carrying its `index`. Every choice is a
    single-choice stream with its own derived seed (the non-stream path's seeds); usage is the
    prompt once plus the completions summed, in one final chunk."""
    import asyncio

    include_usage = req.stream_options is not None and req.stream_options.include_usage
    queue: asyncio.Queue = asyncio.Queue()
    usages: dict[int, dict] = {}
    cancel_evt = None
    tracker = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        tracker = get_request_tracker()
        cancel_evt = tracker.register(completion_id, req.model).cancel_event
    except Exception:
        tracker = None

    async def pump(i: int) -> None:
        sub = req.model_copy(update={"n": 1, "seed": per_choice_seed(req.seed, i)})
        try:
            rnd = _open_chat_stream(
                engine,
                messages,
                sub,
                completion_id,
                json_schema,
                native_tools,
                index=i,
                include_usage=True,
                tracker_id=f"{completion_id}-{i}",
                track_usage=False,
            )
        except Exception as open_exc:  # a pump that dies silently would hang the merge
            await queue.put((i, open_exc))
            await queue.put((i, None))
            return
        enc, events = rnd.encoder, cast(Any, rnd.events)
        try:
            async for ev in events:
                for d in enc.feed(ev, events.state):
                    await queue.put((i, d))
            st = events.state
            enc.sync(st)
            if (
                json_schema is not None
                and st.finish_reason == "stop"
                and not enc.has_tool_calls
            ):
                err = json_output_error_logged(st.text, json_schema)
                if err:
                    await queue.put((i, invalid_output_sse(err).encode()))
                    return
            for d in enc.finish(st):
                await queue.put((i, d))
        except Exception as exc:  # surfaced to the client below
            await queue.put((i, exc))
        finally:
            with contextlib.suppress(Exception):
                await rnd.aclose()
            await queue.put((i, None))

    async def merged() -> AsyncIterator[str | bytes]:
        tasks = [asyncio.create_task(pump(i)) for i in range(req.n)]
        live = req.n
        try:
            while live:
                if cancel_evt is not None and cancel_evt.is_set():
                    break
                try:
                    i, frame = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    continue
                if frame is None:
                    live -= 1
                    continue
                if isinstance(frame, Exception):
                    yield openai_error_sse(frame)
                    break
                if isinstance(frame, bytes):
                    yield frame
                    continue
                if not frame["choices"]:  # the per-choice usage chunk
                    usages[i] = frame.get("usage") or {}
                    continue
                frame["id"] = completion_id
                yield to_sse(frame)
            if include_usage and usages:
                prompt, completion, reasoning, cached = merge_choice_usage(
                    usage_numbers_of(u) for u in usages.values()
                )
                yield format_openai_usage_chunk(
                    completion_id=completion_id,
                    model=req.model,
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    reasoning_tokens=reasoning,
                    cached_tokens=cached,
                ).encode()
            yield format_openai_done().encode()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    try:
        async with contextlib.aclosing(
            cast(
                Any,
                with_sse_keepalive(
                    cast(Any, merged()), http_request=request, cancel_event=cancel_evt
                ),
            )
        ) as out:
            async for frame in out:
                yield frame.encode("utf-8") if isinstance(frame, str) else frame
    finally:
        if tracker is not None:
            with contextlib.suppress(Exception):
                tracker.unregister(completion_id)


@with_continuous_usage
async def _stream_vlm_response(
    engine,
    messages: list[dict],
    req: ChatCompletionRequest,
    completion_id: str,
    request: Request,
    json_schema: dict | str | None = None,
    native_tools: list[dict] | None = None,
) -> AsyncIterator[bytes]:
    """SSE streaming for VLM engine ."""
    try:
        rnd = _open_chat_stream(
            engine, messages, req, completion_id, json_schema, native_tools
        )
    except (
        Exception
    ) as open_exc:  # the 200 header is out: the failure is a frame, not a cut
        logger.error("VLM stream open failed", exc_info=True)
        yield openai_error_sse(open_exc)
        yield format_openai_done().encode()
        return
    enc, events = rnd.encoder, rnd.events
    cancel_evt = cast(Any, rnd.meta).cancel_event
    done_emitted = False

    async def _token_source():
        nonlocal done_emitted
        async for ev in events:
            for d in enc.feed(ev, events.state):
                yield to_sse(d)
        st = events.state
        enc.sync(st)
        if (
            json_schema is not None
            and st.finish_reason == "stop"
            and not enc.has_tool_calls
        ):
            validation_error = json_output_error_logged(st.text, json_schema)
            if validation_error:
                yield invalid_output_sse(validation_error)
                done_emitted = True
                yield format_openai_done()
                return
        for d in enc.finish(st):
            yield to_sse(d)
        done_emitted = True
        yield format_openai_done()

    try:
        async with contextlib.aclosing(
            cast(
                Any,
                with_sse_keepalive(
                    _token_source(), http_request=request, cancel_event=cancel_evt
                ),
            )
        ) as out:
            async for event in out:
                yield event.encode("utf-8")
    except MemoryError as mem_exc:
        if cancel_evt is not None:
            cancel_evt.set()
        yield openai_error_sse(mem_exc)
        if not done_emitted:
            yield format_openai_done().encode()
    except Exception as _vlm_exc:
        if cancel_evt is not None:
            cancel_evt.set()
        logger.error("VLM streaming error", exc_info=True)
        yield openai_error_sse(_vlm_exc)
        if not done_emitted:
            yield format_openai_done().encode()
    finally:
        await rnd.aclose()
