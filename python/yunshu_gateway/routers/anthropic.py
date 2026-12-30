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
import asyncio
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine.context_budget import TemplateRefusalError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_SERVER_TIMEOUT_MINUTE_MS = 60_000

import contextlib
import os

from yunshu_engine.media_tokens import make_media_token_counter
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import tool_formats

from ..anthropic_context_edit import (
    ContextEditError,
)
from ..auth_guard import check_permission as _check_permission
from ..error_envelope import EngineStreamError
from ..large_body import LargeBodyRoute
from ..memory_refusal import anthropic_prompt_too_long
from ..streaming import (
    ClosingStreamingResponse,
    anthropic_ping,
    run_with_disconnect_guard,
    with_sse_keepalive,
)
from ..wire import anthropic_dialect as ad
from ..wire.encoders.anthropic import (
    AnthropicBody,
    AnthropicEncoder,
)
from ..wire.encoders.anthropic import to_sse as anthropic_sse
from ..wire.errors import anthropic_error, public_failure, retry_headers
from ..wire.parsers.anthropic import (
    AnthropicCountTokensRequest,
    AnthropicMessage,
    AnthropicMessagesRequest,
    resolve_json_schema,
    thinking_switches,
)
from ..wire.parsers.anthropic_messages import (
    convert_off_loop,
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

router = APIRouter(tags=["anthropic"], route_class=LargeBodyRoute)


# ── Anthropic stop_reason mapping ──
# Internal: "stop", "length", "tool_calls"
# Anthropic: "end_turn", "max_tokens", "stop_sequence", "tool_use"


# ── Request / Response schemas ──


# ── Content block helpers ──


@router.post("/messages", response_model=None)
async def create_message(req: AnthropicMessagesRequest, request: Request):
    """Run the Messages endpoint; unlink staged images unless a stream owns them."""
    timeout = req.server_timeout_minutes
    if timeout is not None and (type(timeout) is not int or not 15 <= timeout <= 60):
        return ad.anthropic_error(
            400,
            "invalid_request_error",
            "server_timeout_minutes must be an integer from 15 to 60",
        )
    resume = req.resumption
    if resume is not None:
        if not isinstance(resume, dict) or resume.get("type") not in (
            "enabled",
            "disabled",
        ):
            return ad.anthropic_error(
                400, "invalid_request_error", "invalid resumption"
            )
        if "token" in resume and (
            resume["token"] is not None or resume["type"] != "enabled"
        ):
            return ad.anthropic_error(
                400,
                "invalid_request_error",
                "resumption.token was not issued by this server",
            )
        if set(resume) - {"type", "token"}:
            return ad.anthropic_error(
                400, "invalid_request_error", "invalid resumption"
            )
    if timeout is not None:
        set_deadline = request.scope.get("yunshu_set_server_deadline")
        if set_deadline is not None:
            set_deadline(timeout * _SERVER_TIMEOUT_MINUTE_MS)
    schema = resolve_json_schema(req)
    if tools_conflict_with_schema(req.tools, req.tool_choice, schema):
        raise HTTPException(
            status_code=400,
            detail=conflict_message(req.tools, req.tool_choice, schema),
        )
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
    from ..x_yunshu import reserve_quota

    reserve_quota(req.max_tokens or 1 << 40)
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

    # Claude Code's built-in WebSearch is a nested /v1/messages request that needs
    # no model (the web_search_* tool + one "Perform a web search for the query: ..."
    # user message): answer it directly with the configured provider (omlx 6e8d36a7
    # parity) and skip a whole model round.
    from ..server_tools.anthropic_web_search import maybe_handle_anthropic_web_search

    web_search_response = await maybe_handle_anthropic_web_search(req, request)
    if web_search_response is not None:
        return web_search_response

    if has_server_tools(req):
        return await create_with_server_tools(req, request)
    # Build messages list. The canonical system text (top-level `system` field +
    # any role="system" lifted from messages[]) is prepended once AFTER the lift
    # block below — do NOT add it here, or it gets lifted back out and the merge
    # duplicates it / leaves `messages` (what generation consumes) system-less.
    messages = []

    from yunshu_engine.prompt_caching import mark_anthropic

    ad.drop_token_counters(req)
    try:
        req._prompt_cache_plan = mark_anthropic(req)  # type: ignore[attr-defined]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    has_images = any(ad.has_image_blocks(m.content) for m in req.messages)

    # Convert Anthropic messages to OpenAI-compatible format
    # This properly handles tool_use/tool_result blocks instead of flattening them
    converted_msgs, _ = await convert_off_loop(
        req.messages,
        has_images=has_images,
        temp_files=_temp_files,
    )
    messages.extend(converted_msgs)

    # Leading role="system" entries join the top-level system field; later ones keep
    # their position, so each turn's prompt extends the previous one.
    messages = ad.lift_system(messages, req)

    stop = req.stop_sequences or []

    # Thinking-mode prompt injection — needed for models that don't
    # natively emit <think>...</think> via their chat template (e.g.,
    # Qwen2.5-*-Instruct). The Anthropic API contract requires returning
    # a "thinking" content block whenever thinking={enabled, budget_tokens}
    # is set, so we inject a system instruction telling the model to
    # wrap its reasoning. Native-thinking models (Qwen3 etc.) ignore the
    # added hint because their template emits <think> tokens regardless.
    if not req._answer_only:  # its grammar would have the summary open with reasoning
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
    )


@dataclass
class _Prepared:
    engine: Any
    messages: list
    req: AnthropicMessagesRequest
    stop: list
    lora_adapter: Any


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
    _plan = cast(Any, req)._prompt_cache_plan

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
        if enc.resumption and body.stop_reason == "max_tokens":
            body._placeholder = False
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
        return JSONResponse(status_code=status, content=err, headers=retry_headers(e))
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
            incremental=bool(req.stream),
            recover_text=True,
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
            ad.cacheable_prefix_token_count(getattr(req, "_prompt_cache_plan", None)),
        )

    from ..anthropic_client_tools import toolset_members

    enc = AnthropicEncoder(
        message_id=message_id,
        model=req.model,
        cache_split=_split,
        toolsets=toolset_members(req.tools),
        resumption=isinstance(req.resumption, dict)
        and req.resumption.get("type") == "enabled",
    )
    events = OutputEvents(
        engine.generate_stream(
            prompt=messages, **to_engine_kwargs(creq, cancel_event=cancel_event)
        ),
        tool_streamer=_tool_streamer if has_tools else None,
        want_logprobs=bool(req.logprobs),
        require_tool_call=ad.forced_by_grammar(req.tool_choice),
        drop_tool_calls=suppress or bool(req._answer_only),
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
) -> AsyncIterator[bytes]:
    """Anthropic SSE streaming with keepalive, disconnect detection, and tool-use deltas."""
    try:
        rnd = _open_stream(engine, messages, req, stop, temp_files, lora_adapter)
    except (
        Exception
    ) as open_exc:  # the 200 header is out: the failure is an error event
        logger.error("Anthropic stream open failed", exc_info=True)
        release_lora_adapter(engine, lora_adapter)
        unlink_staged(temp_files or [])
        status, body = anthropic_error(public_failure(open_exc))
        yield f"event: error\ndata: {json.dumps(body)}\n\n".encode()
        return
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
            cancel_event=cast(Any, rnd.meta).cancel_event,
            keepalive=anthropic_ping,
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
        # the classifier's envelope: the stream then says what the non-stream 503 body says, and
        # when to come back (a refusal that asks for a retry carries the delay here, not a header)
        yield f"event: error\ndata: {json.dumps(anthropic_error(mem_exc)[1])}\n\n".encode()
    except Exception as _stream_exc:
        logger.error("Anthropic streaming error", exc_info=True)
        for d in enc.abort():
            yield anthropic_sse(d).encode()
        refused = isinstance(_stream_exc, TemplateRefusalError)
        error_event = {
            "type": "error",
            "error": {
                "type": "invalid_request_error" if refused else "api_error",
                "message": str(_stream_exc)
                if refused or isinstance(_stream_exc, EngineStreamError)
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
        )
    except BaseException:
        release_lora_adapter(prepared.engine, prepared.lora_adapter)
        unlink_staged(temp_files)
        raise


def _render_and_encode_count(
    tokenizer, messages, native_tools, registry, model, req
) -> tuple[str, list]:
    """count_tokens' chat-template render + encode, run OFF the event loop.

    apply_chat_template and encode are CPU-bound on a long prompt; left on the loop
    they stall every other stream the gateway serves (the /health gap a 400k-token
    count_tokens produced — omlx c1aa36c1 moves the same work to a worker thread).
    Returns ``(prompt, tokens)``; the template-failure plain-join fallback and the
    double-BOS guard are preserved verbatim.
    """
    from yunshu_engine.special_tokens import neutralize_special_text

    from .tokenize import default_thinking_kwargs, prepared_messages

    try:
        # the thinking switch generation renders with (no ``thinking`` = off since 0.1.6: a
        # Qwen template then adds an empty think block, which the count left out)
        _enable_thinking, _ = thinking_switches(req)
        # the engine's own default and family adapter when the request names no switch
        # (Gemma-4's template thinks, the engine defaults it off): the count is the
        # prompt_tokens a messages request reports
        prompt = tokenizer.apply_chat_template(
            prepared_messages(
                registry, model, neutralize_special_text(messages, tokenizer)
            ),
            tokenize=False,
            add_generation_prompt=True,
            **({"tools": native_tools} if native_tools else {}),
            **default_thinking_kwargs(
                registry,
                model,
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
    return prompt, tokens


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
    fill_client_tool_schemas(req.tools)
    try:
        engine = await ad.resolve_engine(registry, req.model)
    except HTTPException as e:
        return ad.anthropic_error(
            e.status_code,
            "not_found_error" if e.status_code == 404 else "api_error",
            e.detail,
        )
    if has_documents([m.content for m in req.messages]):
        # the served model decides whether page images count (multi-model mode has no global engine)
        req, _ = await prepare_documents(
            req, bool(getattr(engine, "has_vision", False))
        )

    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None:
        return ad.anthropic_error(503, "overloaded_error", "No tokenizer available")

    # Apply chat template for accurate token counting (plain-text join undercounts
    # by missing role markers, special tokens, and generation prompt).
    messages = []
    _native_tools = None
    # The same conversion and system placement as /messages (tool_use/tool_result in
    # OpenAI form, mid-conversation system notes in place), so the render is the served one.
    has_images = any(ad.has_image_blocks(m.content) for m in req.messages)
    converted_msgs, _ct_temp_files = await convert_off_loop(
        req.messages,
        has_images=has_images,
    )
    messages = ad.lift_system(converted_msgs, req.model_copy())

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

    try:
        # render + encode off the event loop: a long prompt's CPU-bound template render
        # and encode would stall every other stream the gateway serves (the /health gap a
        # 400k-token count_tokens produced — omlx c1aa36c1). The helper preserves the
        # template-failure fallback and the double-BOS guard verbatim.
        prompt, tokens = await asyncio.to_thread(
            _render_and_encode_count,
            tokenizer,
            messages,
            _native_tools,
            registry,
            req.model,
            req,
        )

        # ADD the per-image token estimate. The text tokenizer renders an
        # image_url block to ~0 tokens, but the real /messages path routes to the VLM engine
        # and bills _estimate_image_tokens() per image — so count_tokens grossly undercounted
        # (e.g. ~20 for a 4-image prompt the engine bills at ~2.3k), defeating client
        # budgeting. _ct_temp_files holds one temp file per converted image; each is charged
        # what this model's processor makes of its size (576 when it cannot say).
        picture = make_media_token_counter(
            getattr(engine, "_processor", None), getattr(engine, "_config", None)
        )
        _img_tokens = await asyncio.to_thread(
            lambda: sum(
                picture({"type": "image_url", "image_url": {"url": str(path)}})
                for path in _ct_temp_files
            )
        )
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
