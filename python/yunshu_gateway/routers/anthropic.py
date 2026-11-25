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
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

import contextlib
import os

from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import tool_formats

from ..anthropic_context_edit import (
    ContextEditError,
)
from ..auth_guard import check_permission as _check_permission
from ..error_envelope import EngineStreamError
from ..memory_refusal import anthropic_prompt_too_long
from ..streaming import (
    ClosingStreamingResponse,
    run_with_disconnect_guard,
    with_sse_keepalive,
)
from ..wire import anthropic_dialect as ad
from ..wire.encoders.anthropic import (
    AnthropicBody,
    AnthropicEncoder,
)
from ..wire.encoders.anthropic import to_sse as anthropic_sse
from ..wire.errors import anthropic_error, public_failure
from ..wire.parsers.anthropic import (
    AnthropicCountTokensRequest,
    AnthropicMessage,
    AnthropicMessagesRequest,
    resolve_json_schema,
    thinking_switches,
)
from ..wire.parsers.anthropic_messages import (
    convert_messages,
    extract_text,
    unlink_staged,
)
from ..wire.parsers.tool_schema import conflict_message, tools_conflict_with_schema
from ..wire.pipeline import OutputEvents
from ..wire.request import to_engine_kwargs
from ..wire.rounds import Round, RoundMeta
from ._api_common import file_access_for
from ._api_common import record_metrics as _record_metrics
from ._chat_shared import apply_lora_adapter, release_lora_adapter

router = APIRouter(tags=["anthropic"])


# ── Anthropic stop_reason mapping ──
# Internal: "stop", "length", "tool_calls"
# Anthropic: "end_turn", "max_tokens", "stop_sequence", "tool_use"


# ── Request / Response schemas ──


# ── Content block helpers ──


@router.post("/messages", response_model=None)
async def create_message(req: AnthropicMessagesRequest, request: Request):
    """Run the Messages endpoint; unlink staged images unless a stream owns them."""
    if tools_conflict_with_schema(req.tools, req.tool_choice, resolve_json_schema(req)):
        raise HTTPException(status_code=400, detail=conflict_message())
    early, applied_edits, compaction = await ad.begin(req, request)
    if early is not None:
        return early
    temp_files: list[str] = []
    try:
        result = await _create_message(req, request, temp_files)
    except BaseException:
        unlink_staged(temp_files)
        raise
    if applied_edits is not None:
        result = ad.report_context_management(result, applied_edits, compaction)
    # A stream reads its files until it ends (an SSE error frame included); every other
    # return (early error, finished non-stream) is done with them here.
    if isinstance(result, StreamingResponse):
        result.body_iterator = ad.unlink_after(
            ad.thinking_events(result.body_iterator, req), temp_files
        )
    else:
        unlink_staged(temp_files)
        if (
            isinstance(result, JSONResponse)
            and result.status_code == 200
            and ad.hide_thinking(req)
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

    # bash_* / text_editor_* / memory_* are declared by type only; the model needs their schema.
    fill_client_tool_schemas(req.tools)
    from ..server_tools.anthropic_loop import create_with_server_tools, has_server_tools

    # Files API references ({"source": {"type": "file", "file_id": ...}}) become inline sources.
    req, refusal = ad.resolve_file_refs(req, lambda: file_access_for(request))
    if refusal is not None:
        return refusal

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
    _cache_hints, _kv_cache_breakpoints = ad.extract_cache_control_hints(req.system)
    req._anthropic_orig_system = req.system
    from yunshu_engine.prompt_caching import mark_anthropic

    ad.drop_token_counters(req)
    try:
        req._prompt_cache_plan = mark_anthropic(req)  # type: ignore[attr-defined]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if _kv_cache_breakpoints:
        logger.debug(
            "Anthropic cache_control breakpoints (char offsets): %s",
            _kv_cache_breakpoints,
        )

    has_images = any(ad.has_image_blocks(m.content) for m in req.messages)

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
    messages = ad.lift_system(messages, req, ad.keeps_mid_system(registry, req.model))

    stop = req.stop_sequences or []

    # Thinking-mode prompt injection — needed for models that don't
    # natively emit <think>...</think> via their chat template (e.g.,
    # Qwen2.5-*-Instruct). The Anthropic API contract requires returning
    # a "thinking" content block whenever thinking={enabled, budget_tokens}
    # is set, so we inject a system instruction telling the model to
    # wrap its reasoning. Native-thinking models (Qwen3 etc.) ignore the
    # added hint because their template emits <think> tokens regardless.
    ad.apply_thinking_mode(registry, messages, req)

    messages = ad.plan_tool_prompt(req, messages)

    # Resolve engine
    try:
        engine = await ad.resolve_engine(registry, req.model)
    except HTTPException as e:
        return ad.anthropic_error(
            e.status_code,
            "not_found_error" if e.status_code == 404 else "overloaded_error",
            e.detail,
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
        return ad.anthropic_error(e.status_code, "invalid_request_error", e.detail)

    _pending_tools = getattr(req, "_tool_prompt_pending", "")
    if _pending_tools and not ad.apply_native_tools(req, engine):
        messages = ad.inject_tool_prompt(messages, _pending_tools)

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
                    "budget_tokens": ad.clamped_thinking_budget(
                        _tb.thinking_budget_granted, req.max_tokens
                    ),
                }
    except HTTPException as e:
        return ad.anthropic_error(e.status_code, "invalid_request_error", e.detail)
    except Exception:
        logger.debug("anthropic prefill validation skipped", exc_info=True)

    # Reject prompts over the context window (400) or too large to prefill (413),
    # before we attempt generation (chat.py). Covers stream +
    # non-stream (before the stream branch below).
    try:
        await ad.check_prefill(req, messages, engine)
    except HTTPException as e:
        return ad.anthropic_error(e.status_code, "invalid_request_error", e.detail)

    # Validate logit_bias before the stream branch: inside the _stream_anthropic generator the
    # 200 + SSE headers are already sent, so a NaN / out-of-range bias must be refused here.
    try:
        ad.canonical(req, engine, stop=None)
    except HTTPException as e:
        return ad.anthropic_error(e.status_code, "invalid_request_error", e.detail)

    loaded_adapter = apply_lora_adapter(engine, req.lora_adapter)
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
            message_id=message_id,
        )
    finally:
        release_lora_adapter(engine, loaded_adapter)
        if _ns_tracker is not None:
            with contextlib.suppress(Exception):
                _ns_tracker.unregister(message_id)
        # Clean up temp files created for image blocks
        import os as _os

        for _tf_path in _temp_files:
            with contextlib.suppress(OSError):
                _os.unlink(_tf_path)


async def _non_stream(
    engine,
    messages,
    req,
    stop,
    cancel_event=None,
    lora_adapter=None,
    kv_cache_breakpoints=None,
    request=None,
    message_id=None,
):
    """Non-streaming response: the fold of the stream (the same round the stream runs, its events
    accumulated into one message)."""
    from fastapi.responses import JSONResponse

    message_id = message_id or f"msg_{uuid.uuid4().hex[:24]}"
    rnd = _open_stream(
        engine,
        messages,
        req,
        stop,
        None,
        lora_adapter,
        kv_cache_breakpoints,
        message_id=message_id,
        cancel_event=cancel_event or threading.Event(),
    )
    enc, events = rnd.encoder, rnd.events
    body = AnthropicBody(
        thinking_placeholder=bool(getattr(req, "_thinking_prompt_injected", False))
    )
    logprobs: list = []

    async def _fold() -> bool:
        last = None
        async for ev in events:
            out = ev.output
            if out is not None and out is not last:
                last = out
                lp = getattr(out, "logprobs", None)
                if req.logprobs and isinstance(lp, (list, tuple)):
                    logprobs.extend(lp)
            for d in enc.feed(ev, events.state):
                body.add(d)
        for d in enc.finish(events.state):
            body.add(d)
        return True

    try:
        if request is not None:
            # disconnect guard: a vanished client stops the generation.
            done = await run_with_disconnect_guard(
                request, _fold(), cancel_event=cancel_event
            )
            if not done:
                raise HTTPException(status_code=499, detail="Client disconnected")
        else:
            await _fold()
    except HTTPException:
        raise  # let the disconnect (499) propagate, not become a 500
    except Exception as e:
        if not isinstance(e, MemoryError):
            logger.error(f"Anthropic generation error: {e}", exc_info=True)
        status, err = anthropic_error(public_failure(e))
        return JSONResponse(status_code=status, content=err)
    finally:
        await rnd.aclose()

    # output tokens already include reasoning (a subset detail): record them once
    _record_metrics(enc.input_tokens, enc.output_tokens)
    body.logprobs = ad.format_anthropic_logprobs(logprobs)
    return JSONResponse(body.message(message_id=message_id, model=req.model))


def _open_stream(
    engine,
    messages,
    req,
    stop,
    temp_files,
    lora_adapter,
    kv_cache_breakpoints,
    *,
    message_id=None,
    cancel_event=None,
) -> Round:
    """A prepared streaming round: the pipeline events and the encoder of one message, the
    request registered with the tracker (cancel support). ``close()`` releases the LoRA adapter,
    the tracker entry and the staged files, and records metrics.

    With ``cancel_event`` the caller owns the tracker entry, adapter, staged files and metrics
    (the non-stream body folds this round): ``close()`` releases none of them."""
    message_id = message_id or f"msg_{uuid.uuid4().hex[:24]}"
    creq = ad.canonical(
        req,
        engine,
        stop=stop,
        lora_adapter=lora_adapter,
        kv_cache_breakpoints=kv_cache_breakpoints,
    )
    # tool_choice="none" sets _suppress_tools (see above): the model is told not to
    # call tools and its prompt is emptied of them, so no tool_use block may come out of it
    # (stray tool-call markup would become one + stop_reason="tool_use", which "none" forbids):
    # the streamer still strips the markup from the visible text, and drops the calls.
    suppress = bool(getattr(req, "_suppress_tools", False))
    has_tools = req.tools is not None and len(req.tools) > 0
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
    if cancel_event is None:
        try:
            from yunshu_engine.request_tracker import get_request_tracker

            _anth_tracker = get_request_tracker()
            _anth_gen = _anth_tracker.register(message_id, req.model)
        except Exception:
            _anth_gen = None
        cancel_event = _anth_gen.cancel_event if _anth_gen else None
        caller_owns = False
    else:
        caller_owns = True

    def _split(inp_tokens: int, cached_toks: int) -> tuple[int, int, int]:
        """The shared faithful accounting (input + creation + read == prompt) with the REAL
        cacheable-prefix token count, not bool(breakpoints) (which capped creation at 1)."""
        return ad.anthropic_cache_usage(
            inp_tokens,
            cached_toks,
            ad.cacheable_prefix_token_count(
                getattr(req, "_anthropic_orig_system", req.system),
                kv_cache_breakpoints,
                getattr(engine, "_tokenizer", None)
                or getattr(engine, "tokenizer", None),
                getattr(req, "_prompt_cache_plan", None),
            ),
        )

    enc = AnthropicEncoder(message_id=message_id, model=req.model, cache_split=_split)
    events = OutputEvents(
        engine.generate_stream(
            prompt=messages, **to_engine_kwargs(creq, cancel_event=cancel_event)
        ),
        tool_streamer=_tool_streamer if has_tools else None,
        want_logprobs=bool(req.logprobs),
        drop_tool_calls=suppress,
    )

    def _close() -> None:
        if caller_owns:
            return
        release_lora_adapter(engine, lora_adapter)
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
    early, _, _ = await ad.begin(req, request)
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
        release_lora_adapter(prepared.engine, prepared.lora_adapter)
        unlink_staged(temp_files)
        raise


@router.post("/messages/count_tokens")
async def count_tokens(req: AnthropicCountTokensRequest, request: Request):
    """Token counting endpoint (Anthropic compatible).

    Returns Anthropic-format errors on failure:
      {"type": "error", "error": {"type": "...", "message": "..."}}
    """
    registry = request.app.state.registry
    _check_permission(request, "can_infer")
    if (bad := ad.version_error(req, request)) is not None:
        return bad
    ad.apply_clear_at(req)
    try:
        _cm_applied, _ = await ad.apply_context_management(registry, req)
    except ContextEditError as exc:
        return ad.anthropic_error(400, "invalid_request_error", str(exc))
    from ..anthropic_client_tools import fill_client_tool_schemas
    from ..anthropic_documents import has_documents, prepare_documents
    from ..file_refs import has_file_refs, resolve_file_refs

    if has_file_refs([m.content for m in req.messages]):
        from ._api_common import file_access_for

        with file_access_for(request):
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
        engine = await ad.resolve_engine(registry, req.model)
    except HTTPException as e:
        return ad.anthropic_error(
            e.status_code,
            "not_found_error" if e.status_code == 404 else "api_error",
            e.detail,
        )

    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None:
        return ad.anthropic_error(503, "overloaded_error", "No tokenizer available")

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
            ad.tool_choice_is_auto(req.tool_choice)
            or ad.forced_by_grammar(req.tool_choice)
        ):
            # Same decision as create_message: a template that renders tools itself gets the
            # definitions natively (no injected prompt), so count what the engine will render.
            if ad.apply_native_tools(req, engine):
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
    ad.inject_thinking_instruction(registry, messages, req)

    # Use the same conversion as /messages for accurate token counting.
    # extract_text flattens tool_use/tool_result to text which
    # undercounts tokens compared to the actual OpenAI-format messages that
    # the /messages endpoint sends to the engine.
    has_images = any(ad.has_image_blocks(m.content) for m in req.messages)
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
