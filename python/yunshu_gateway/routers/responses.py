from __future__ import annotations

"""OpenAI Responses API compatible router.

The Responses API is OpenAI's newest API format that combines
chat completions with tool use, structured output, and streaming
into a unified interface.

Supports:
- Text and chat responses
- Streaming via SSE
- Tool use (function calling)
- Structured output (response_format)
- Image and audio input (routed to VLM/Omni)
"""
import json
import logging
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine import settings
from yunshu_engine.serving.lease_scope import clear_with_request, lease_scope

from ..large_body import LargeBodyRoute
from ..wire import responses_dialect as rd
from ..wire.errors import openai_error, public_failure, retry_headers
from ..wire.parsers.responses import (
    ResponseInputText,
    ResponsesRequest,
)
from ..wire.parsers.responses import parse as _parse_responses
from ..wire.parsers.tool_schema import conflict_message, tools_conflict_with_schema
from ..wire.pipeline import OutputEvents
from ..wire.request import to_engine_kwargs
from ..wire.responses_bg import BgStream, DetachedRequest, account_background_usage
from ..wire.rounds import Round, RoundMeta

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Response store — keeps the most recent N responses for retrieval via
# GET /v1/responses/{id} when the client sent `store: true` on create.
# In-memory, bounded LRU; not persisted across process restarts.
# ──────────────────────────────────────────────────────────────────────
# previous_response_id hops replayed into a prompt; a longer chain is an error, never truncated.


import asyncio
import contextlib
import threading


async def _vlm_to_responses(req, messages, request, logit_bias, own_input_messages):
    """Run a multimodal (image/audio) request through the chat VLM engine, then
    re-wrap its output in the OpenAI *Responses* shape — both the non-stream
    Response object and the response.* event stream — and honor ``store``.

    The VLM engine only speaks the Chat-Completions surface, so we always invoke it
    NON-streaming to get the full text, then emit a faithful (single-delta) Responses
    event sequence when the client asked for streaming. This trades incremental VLM
    token streaming for protocol correctness (the prior code emitted the wrong event
    family entirely). See."""
    from .chat import handle_vlm_chat

    chat_req = rd.chat_request_from_responses(req, messages, logit_bias)
    vlm_json_schema = parse_response_format_or_400(
        req.response_format or None, req.grammar
    )
    chat_resp = await handle_vlm_chat(
        chat_req, messages, request, json_schema=vlm_json_schema
    )

    # handle_vlm_chat returns a JSONResponse (non-stream forced above). Decode it.
    body = getattr(chat_resp, "body", None)
    chat_data = json.loads(bytes(body)) if body is not None else (chat_resp or {})

    # Allocate the response id (consume the background forced id, like the text path).
    forced_id = getattr(request.state, "_forced_response_id", None)
    if forced_id:
        response_id = forced_id
        with contextlib.suppress(Exception):
            request.state._forced_response_id = None
    else:
        response_id = f"resp-{uuid.uuid4().hex[:24]}"

    out = rd.vlm_response(req, chat_data, response_id)
    payload = out.payload
    if req.store:
        stored_responses.store_response(
            response_id,
            rd.with_storage_keys(
                payload,
                own_input_messages,
                req.previous_response_id,
                _resolve_owner(request),
            ),
        )

    if not req.stream:
        return JSONResponse(payload)

    if out.tool_calls:
        from ..responses_client_tools import replay

        return StreamingResponse(replay(payload), media_type="text/event-stream")

    return StreamingResponse(
        rd.vlm_replay_events(req, out),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


from .. import stored_responses
from ..auth_guard import check_permission as _check_permission
from ..auth_guard import is_admin as _is_admin
from ..auth_guard import resolve_owner as _resolve_owner
from ..server_tools.responses_loop import (
    choice_without_its_tool,
    create_with_server_tools_responses,
    function_tools,
    has_server_tools_responses,
)
from ..streaming import ClosingStreamingResponse, run_with_disconnect_guard
from ..wire.encoders.chat import format_chat_logprobs
from ..wire.encoders.responses import (
    ResponsesBody,
    ResponsesEncoder,
    responses_body,
    to_sse,
)
from ..wire.parsers.responses_messages import (
    convert_to_messages,
    extract_input_files,
)
from ._api_common import file_access_for
from ._api_common import record_metrics as _record_metrics
from ._chat_shared import (
    normalized_logit_bias_or_400,
    parse_response_format_or_400,
    per_choice_seed,
)
from .tokenize import default_thinking_kwargs, prepared_messages

router = APIRouter(tags=["responses"], route_class=LargeBodyRoute)


_BG_STREAMS: OrderedDict[str, BgStream] = OrderedDict()
_BG_STREAMS_MAX = 64
_bg_tasks: set = set()


def _bg_live_count() -> int:
    return sum(1 for b in _BG_STREAMS.values() if not b.done)


def _register_bg_stream(response_id: str, bg: BgStream) -> None:
    _BG_STREAMS[response_id] = bg
    # Evict the oldest FINISHED streams only: dropping a live one makes a reconnect 404.
    for rid in list(_BG_STREAMS):
        if len(_BG_STREAMS) <= _BG_STREAMS_MAX:
            break
        if _BG_STREAMS[rid].done and rid != response_id:
            del _BG_STREAMS[rid]


def _honor_stored_cancel(response_id: str, tracked) -> None:
    """A cancel that landed after the background runner's check but before this request registered
    with the tracker found no entry and only stored status=cancelled: signal the new event, or the
    generation runs to its end holding the model's request lease (cache/clear then answers 409).
    ``cancelled`` (not a bare event.set) marks it a requested cancel, so orphan adoption does not keep the row decoding."""
    cur = stored_responses.get_stored_response(response_id)
    if tracked is not None and cur is not None and cur.get("status") == "cancelled":
        tracked.cancelled = True
        tracked.cancel_event.set()


async def _start_background_response(req: ResponsesRequest, request: Request):
    """OpenAI background mode: store a `queued` response, kick off the full
    non-stream generation in a task under the same id, and return immediately.

    The runner re-enters ``create_response`` with background/stream off and a
    forced id, so generation reuses the entire tested path (sampling, tools,
    storage, request-tracker registration → cancel works). On failure the stored
    status is flipped to ``failed`` so pollers don't hang on ``queued`` forever.
    """

    if req.stream and _bg_live_count() >= (
        settings.get_int("YUNSHU_BG_STREAMS_MAX_LIVE") or 64
    ):
        return JSONResponse(status_code=429, content=rd.BG_STREAMS_BUSY)
    response_id = f"resp-{uuid.uuid4().hex[:24]}"
    owner = _resolve_owner(request)
    queued_payload = rd.queued_payload(req, response_id, owner)
    stored_responses.store_response(response_id, queued_payload)
    bg = BgStream(owner) if req.stream else None
    if bg is not None:
        _register_bg_stream(response_id, bg)
    detached = DetachedRequest(request)

    def _mark_failed(
        message: str = "background generation failed",
        code: str = "internal_error",
        etype: str = "server_error",
    ):
        cur = stored_responses.get_stored_response(response_id)
        if cur is not None and cur.get("status") == "cancelled":
            # a cancel already ended it; the engine's cancel exception is not a failure
            return
        stored_responses.store_response(
            response_id, rd.failed_payload(queued_payload, message, code, etype)
        )

    # The key's concurrency slot and token accounting follow the generation, not the
    # queued reply: the auth middleware leaves the slot to this runner, which releases
    # it and accounts the final usage (the HTTP request settled before any tokens).
    key_id = getattr(request.state, "api_key_id", None)
    if key_id:
        request.state.slot_moved = True

    from yunshu_engine.serving.work_scheduler import WorkClass, current_class

    from ..x_yunshu import RequestInfo, begin_background_charges, stamp_body

    # not the settled HTTP request, but a record of its own, so the stored reply has its stats
    info = RequestInfo(
        response_id, "POST", "/v1/responses", work=current_class.get() or WorkClass()
    )
    info.registry = getattr(
        getattr(getattr(request, "app", None), "state", None), "registry", None
    )

    async def _runner():
        from yunshu_engine.request_tracker import current_request_info

        current_request_info.set(info)  # this task's copy
        charges = begin_background_charges(key_id)
        try:
            # the request that started it has been answered and holds nothing: its model is held between two tool rounds, too
            with lease_scope():
                await _generate()
        finally:
            if key_id:
                account_background_usage(key_id, charges)

    async def _generate():
        # Flip queued → in_progress so a poll mid-generation reflects reality.
        cur = stored_responses.get_stored_response(response_id)
        # honor a cancel that landed during the queued window (cancel_response
        # persisted status=cancelled because the tracker had no entry to signal yet) — bail
        # before burning any GPU work.
        if cur is not None and cur.get("status") == "cancelled":
            return
        if cur is not None and cur.get("status") == "queued":
            _in = dict(cur)
            _in["status"] = "in_progress"
            stored_responses.store_response(response_id, _in)
        err_info: dict = {}
        try:
            request.state._forced_response_id = response_id
            req2 = req.model_copy(update={"background": False, "store": True})
            # generated with background off, but the object says what was asked for (every later copy keeps it)
            object.__setattr__(req2, "background_run", True)
            res = await create_response(req2, detached)
            if isinstance(res, StreamingResponse):
                try:
                    async for chunk in res.body_iterator:
                        if bg is not None:
                            await bg.push(chunk)
                finally:
                    with contextlib.suppress(Exception):
                        await res.body_iterator.aclose()
            elif res is not None:
                body = bytes(getattr(res, "body", b"{}"))
                if bg is not None:
                    await bg.push(b"event: error\ndata: " + body + b"\n\n")
                err_info = rd.error_from_body(body)
            # create_response stores the terminal payload under response_id (store=True).
            # If it returned an error JSONResponse without storing, the entry is still
            # queued/in_progress → surface a failed status instead of hanging.
            final = stored_responses.get_stored_response(response_id)
            if final is None or final.get("status") in ("queued", "in_progress"):
                _mark_failed(**err_info)
            elif isinstance(final.get("usage"), dict):
                stamp_body(info, "responses", final)
        except Exception as exc:
            logger.error("background response generation failed", exc_info=True)
            # say what failed: a poller only sees this record (the log is on the server)
            _mark_failed(
                f"background generation failed: {type(exc).__name__}: {str(exc)[:200]}"
            )
        except asyncio.CancelledError:
            # shutdown / task cancel: pollers must not wait on in_progress forever
            _mark_failed()
            raise
        finally:
            with contextlib.suppress(Exception):
                request.state._forced_response_id = None
            if bg is not None:
                await bg.finish()

    _bg_tasks.add(task := asyncio.create_task(_runner()))
    task.add_done_callback(_bg_tasks.discard)
    if bg is not None:
        return ClosingStreamingResponse(
            bg.follow(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    return JSONResponse(rd.public_stored(queued_payload))


async def _prewarm_response(req: ResponsesRequest, request: Request):
    """``generate: false``: prefill the prompt prefix, return a response id, produce no output.

    Codex opens its Responses WebSocket with a prewarm frame (``generate: false``, empty ``input``,
    the full ``instructions`` and ``tools``), then sends the real request with ``previous_response_id``
    set to the prewarm's id. The point is the cache: the stable prefix (instructions + tool schemas,
    several thousand tokens) is prefilled before the user has typed anything. Here that is a real
    1-token generation through the normal path, whose prompt lands in the prefix cache; the tokens it
    produced are discarded. The stored response carries no input and no output, so chaining onto it
    replays nothing.
    """
    from yunshu_engine.request_tracker import may_keep

    messages_present = bool(req.input) and (
        isinstance(req.input, str) or len(req.input) > 0
    )
    inner = req.model_copy(
        update={
            "generate": None,
            "stream": False,
            "background": False,
            "max_output_tokens": 1,
            "store": False,
            # Qwen-style templates need a user turn to render; the real request replaces it.
            "input": req.input
            if messages_present
            else [ResponseInputText(type="message", role="user", content="Hi")],
        }
    )
    resp = await create_response(inner, request)
    status_code = getattr(resp, "status_code", 200)
    if status_code >= 400:
        return resp
    try:
        prefilled = json.loads(bytes(resp.body))
    except Exception:
        prefilled = {}
    rid = f"resp-{uuid.uuid4().hex[:24]}"
    obj = rd.prewarm_object(req, prefilled, rid)
    if may_keep() or req.store:
        stored_responses.store_response(
            rid,
            {
                **obj,
                "_input_messages": [],
                "_owner": _resolve_owner(request),
            },
        )
    if not req.stream:
        return JSONResponse(obj)

    return StreamingResponse(rd.prewarm_events(obj), media_type="text/event-stream")


@dataclass
class _PreparedResponse:
    engine: Any
    req: ResponsesRequest
    messages: list
    response_id: str
    json_schema: Any
    loaded_adapter: Any
    own_input_messages: Any
    logit_bias: Any
    tok: Any
    slog: Any
    trace_id: Any
    tracer: Any


async def _prepare_response(req: ResponsesRequest, request: Request):
    """Everything before generation: a ``_PreparedResponse``, or the response that answers the request early."""
    registry = request.app.state.registry
    from yunshu_engine.decode_tail_policy import chat_echoes_reasoning, set_request_echo
    from yunshu_engine.request_tracker import may_keep

    # storing is only the API's default when the body does not name it: X-Yunshu-Cache-Store: off overrules a default, not
    # ``store: true``. A background response is kept until it is fetched, that is what was asked for
    if "store" not in req.model_fields_set and not req.background and not may_keep():
        req = req.model_copy(update={"store": False})

    from ..sampling_defaults import resolve_sampling

    await extract_input_files(req.input)
    set_request_echo(chat_echoes_reasoning(convert_to_messages(req)))

    resolve_sampling(registry, req)
    _check_permission(request, "can_infer")
    from ..x_yunshu import reserve_quota

    # a background run outlives this request; its tokens are counted when it ends
    if not req.background:
        reserve_quota(getattr(req, "max_output_tokens", None) or 1 << 40)
    # every file_id this request resolves (inputs, computer screenshots, tool loops) is
    # limited to what the caller may see; the context is per request task
    from ..files_store import ACCESS

    ACCESS.set((_resolve_owner(request), _is_admin(request)))
    from ..capability_gate import enforce_responses

    enforce_responses(registry, req)
    from ..responses_context import (
        ContextError,
        check_conversation,
        error_json,
        needs_state,
        run_stateful_response,
    )

    # a background request keeps its conversation: the runner re-enters here with it, so the
    # items are read, and the reply appended, when the generation runs
    if needs_state(req) and req.background:
        if (refused := check_conversation(req, request)) is not None:
            return refused
    elif needs_state(req):
        # conversation / compaction items / auto compaction: rewrite the request, re-enter here
        return await run_stateful_response(req, request, create_response)
    from ..wire.encoders.responses import RESPONSES_ECHO

    echo = rd.config_echo(req)
    RESPONSES_ECHO.set(echo)
    clear_with_request(echo)
    req, refusal = rd.resolve_input_file_refs(req, lambda: file_access_for(request))
    if refusal is not None:
        return JSONResponse(status_code=refusal[0], content=refusal[1])
    await extract_input_files(req.input)  # file_id references are inline now
    if req.generate is False:
        return await _prewarm_response(req, request)
    # OpenAI background mode: return a queued response immediately and run the
    # full (non-stream) generation asynchronously under the same id. Streaming +
    # background is not supported here (would require resumable SSE), so it only
    # triggers when stream is off.
    if refused := choice_without_its_tool(req):
        return refused
    if req.background:
        return await _start_background_response(req, request)
    if has_server_tools_responses(req):
        return await create_with_server_tools_responses(req, request)
    from ..responses_client_tools import create_client_tools

    if rd.uses_client_tools(req, request):
        return await create_client_tools(req, request, create_response)
    _fn_tools = function_tools(req.tools)
    if _fn_tools != req.tools:
        # The engine sees named functions; the outward custom schema is preserved.
        req = req.model_copy(update={"tools": _fn_tools})
    messages = convert_to_messages(req)
    _own_input_messages = rd.own_input_messages(messages, req.instructions)

    # previous_response_id chaining: replay prior turns when store=true on
    # the predecessor. The Responses API contract says the chain provides
    # implicit conversation memory; without this the model sees only the
    # new turn and can't recall prior context.
    try:
        messages = rd.apply_previous_response_chain(req, messages, request)
    except ContextError as exc:
        return error_json(exc)

    json_schema = parse_response_format_or_400(req.response_format, req.grammar)
    if tools_conflict_with_schema(req.tools, req.tool_choice, json_schema):
        raise HTTPException(
            status_code=400,
            detail=conflict_message(req.tools, req.tool_choice, json_schema),
        )

    _logit_bias = normalized_logit_bias_or_400(req)

    # Structured tracing
    from yunshu_engine.tracing import get_inference_tracer, get_structured_logger

    tracer = get_inference_tracer()
    slog = get_structured_logger()
    trace_id = f"resp-{uuid.uuid4().hex[:16]}"
    tracer.start_trace(
        trace_id,
        metadata={
            "model": req.model,
            "stream": req.stream,
            "endpoint": "/responses",
        },
    )
    slog.info(
        "inference_request", model=req.model, trace_id=trace_id, stream=req.stream
    )

    engine = registry.get_engine()
    # Single-model mode serves the loaded model under ANY requested name (placeholder),
    # exactly like /chat/completions — so accept the global engine when it's up instead
    # of 404-ing on a model-id mismatch (e.g. the default "local"). Only fall through to
    # the model manager (multi-model mode, where registry.get_engine() is None).
    if engine is None or not engine.is_loaded:
        try:
            engine = await registry.get_engine_for_model(req.model)
        except (KeyError, Exception) as e:
            # Don't leak the nested exception message — produces redundant
            # "Model 'X' not found: ... not found in model manager" output.
            logger.debug("responses model resolution failed for %s: %s", req.model, e)
            failure = registry.resolution_error(req.model, e)
            # When the client requested a stream, OpenAI clients expect SSE
            # framing even for terminal errors — returning a JSON 4xx body
            # breaks SSE parsers. Emit response.failed + [DONE].
            if req.stream and failure.status_code == 404:
                return StreamingResponse(
                    rd.model_not_found_events(req.model),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            raise failure from None

    from ..model_guards import reject_embedding_only

    reject_embedding_only(engine, req.model)
    from ..model_guards import validate_forced_tools

    validate_forced_tools(engine, req.tools, req.tool_choice, req.parallel_tool_calls)

    # Reject prompts over the context window (400) or too large to prefill (413),
    # before generation (see chat.py).
    messages, _tok = await rd.fit_prompt(req, messages, engine)

    # Check for VLM/audio routing
    from ._chat_shared import (
        messages_have_audio,
        messages_have_images,
        messages_have_video,
    )

    has_media = (
        messages_have_images(messages)
        or messages_have_audio(messages)
        or messages_have_video(messages)
    )
    from yunshu_engine.engine import Engine

    # A streamed media turn on the VLM engine takes the token-streaming path below: the
    # engine reads the media from the message list. The bridge buffers the whole answer
    # (first output only after the last token), so it keeps the rest.
    if has_media and not isinstance(engine, Engine):
        # previously this returned `handle_vlm_chat(...)` verbatim — a
        # Chat-Completions object (object="chat.completion", choices[].message) for
        # non-stream and chat.completion.chunk SSE events for stream. That breaks
        # every OpenAI Responses SDK client (wrong object type, wrong output shape,
        # wrong event family) AND silently ignored `store` (so GET /v1/responses/{id}
        # and previous_response_id chaining 404'd). Funnel the VLM text through the
        # proper Responses object / event sequence and honor store.
        return await _vlm_to_responses(
            req,
            messages,
            request,
            _logit_bias,
            _own_input_messages,
        )

    # Inject tool definitions
    messages, native = rd.plan_tools(req, messages, engine)
    if native is not None:
        cast(Any, req)._native_tools = native

    # Background mode pre-allocates the id (so the queued response returned to the
    # client and the polled/cancellable generation share one id). Consume it once.
    _forced_id = getattr(request.state, "_forced_response_id", None)
    if _forced_id:
        response_id = _forced_id
        with contextlib.suppress(Exception):
            request.state._forced_response_id = None
    else:
        response_id = f"resp-{uuid.uuid4().hex[:24]}"

    # LoRA adapter lifecycle
    from ._chat_shared import apply_lora_adapter

    loaded_adapter = apply_lora_adapter(engine, req.lora_adapter)
    return _PreparedResponse(
        engine=engine,
        req=req,
        messages=messages,
        response_id=response_id,
        json_schema=json_schema,
        loaded_adapter=loaded_adapter,
        own_input_messages=_own_input_messages,
        logit_bias=_logit_bias,
        tok=_tok,
        slog=slog,
        trace_id=trace_id,
        tracer=tracer,
    )


@router.post("/responses", response_model=None)
async def create_response(req: ResponsesRequest, request: Request):
    """OpenAI Responses API endpoint."""
    prepared = await _prepare_response(req, request)
    if not isinstance(prepared, _PreparedResponse):
        return prepared
    engine, req, messages = prepared.engine, prepared.req, prepared.messages
    response_id, json_schema = prepared.response_id, prepared.json_schema
    loaded_adapter = prepared.loaded_adapter
    _own_input_messages = prepared.own_input_messages
    _tok, slog = prepared.tok, prepared.slog
    trace_id, tracer = prepared.trace_id, prepared.tracer
    from ._chat_shared import release_lora_adapter

    if req.stream:
        if req.n > 1:
            release_lora_adapter(engine, loaded_adapter)
            raise HTTPException(
                status_code=400,
                detail="n>1 is not supported with stream=True for the Responses API. "
                "Use stream=False for multiple completions, or stream=True with n=1.",
            )
        return ClosingStreamingResponse(
            _stream_response(
                engine,
                req,
                messages,
                response_id,
                json_schema,
                loaded_adapter,
                request=request,
                own_input_messages=_own_input_messages,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming: register with request tracker for cancellation support
    _ns_tracker = None
    _ns_gen = None
    _ns_cancel_event = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _ns_tracker = get_request_tracker()
        _ns_gen = _ns_tracker.register(response_id, req.model)
        _ns_cancel_event = _ns_gen.cancel_event
        _honor_stored_cancel(response_id, _ns_gen)
    except Exception:
        _ns_tracker = None

    # Non-streaming: LoRA is released in the finally block below.
    try:
        # The body is the fold of the stream: each of the ``n`` choices runs the round the stream
        # runs (one after the other: a single GPU does not parallelize them) and its events
        # accumulate. A choice whose generation fails is skipped, the others are returned;
        # only an all-failed request fails.
        bodies = [
            ResponsesBody(index=i, multi=req.n > 1, want_logprobs=bool(req.logprobs))
            for i in range(req.n)
        ]
        errors: list[Exception] = []

        async def _all() -> bool:
            for i in range(req.n):
                sub = req.model_copy(update={"seed": per_choice_seed(req.seed, i)})
                rnd = _open_response_stream(
                    engine,
                    sub,
                    messages,
                    response_id,
                    json_schema,
                    loaded_adapter,
                    request,
                    _own_input_messages,
                    cancel_event=_ns_cancel_event or threading.Event(),
                    charge_prompt=i == 0,
                )
                try:
                    await rd.fold_response_choice(rnd, bodies[i], _tok)
                except rd.ForcedCallMissingError:
                    raise
                except Exception as choice_exc:  # isolate this choice's failure
                    logger.warning(
                        "responses n>1: choice %d failed (%s); skipping", i, choice_exc
                    )
                    errors.append(choice_exc)
            return True

        done = await run_with_disconnect_guard(
            request, _all(), cancel_event=_ns_cancel_event
        )
        if not done:
            raise HTTPException(status_code=499, detail="Client disconnected")
        finished = [b for b in bodies if b.done]
        if not finished and errors:
            raise errors[-1]
        total_pt = max((b.usage[0] for b in finished), default=0)
        total_ct = sum(b.usage[1] for b in finished)
        _record_metrics(total_pt, total_ct)
        tracer.end_trace(
            trace_id,
            result={
                "prompt_tokens": total_pt,
                "completion_tokens": total_ct,
                "choices": req.n,
            },
        )
        slog.info(
            "inference_complete",
            model=req.model,
            trace_id=trace_id,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            choices=req.n,
        )
        # A POST /v1/responses/{id}/cancel sets the cancel event; the encoder reports the cut
        # as incomplete, the Response status a cancel names is "cancelled".
        status: Any = (
            "cancelled"
            if _ns_cancel_event is not None and _ns_cancel_event.is_set()
            else finished[-1].status
        )
        _response_payload = responses_body(
            response_id=response_id,
            model=req.model,
            echo=rd.config_echo(req),
            metadata=req.metadata,
            bodies=finished,
            status=status,
        )
        # Persist when the client requested storage so it can be retrieved
        # via GET /v1/responses/{id}. Stash the raw input messages and the
        # predecessor id so previous_response_id chaining can rebuild the
        # full conversation when the client follows up.
        if req.store:
            # A cancel can land while a model loads: the request is in_progress in the store but
            # not yet registered with the tracker, so the cancel handler persisted "cancelled"
            # directly and our cancel event never fired. Do not overwrite that terminal marker.
            _prior = stored_responses.get_stored_response(response_id)
            if _prior is not None and _prior.get("status") == "cancelled":
                return JSONResponse(rd.public_stored(_prior))
            stored_responses.store_response(
                response_id,
                rd.with_storage_keys(
                    _response_payload,
                    _own_input_messages,
                    req.previous_response_id,
                    _resolve_owner(request),
                ),
            )
        return JSONResponse(_response_payload)
    except HTTPException:
        raise  # let the disconnect (499) propagate, not become a 500
    except Exception as e:
        if not isinstance(e, MemoryError):
            logger.error(f"Responses API generation error: {e}", exc_info=True)
        status, body = openai_error(
            e if isinstance(e, rd.ForcedCallMissingError) else public_failure(e)
        )
        return JSONResponse(status_code=status, content=body, headers=retry_headers(e))
    finally:
        release_lora_adapter(engine, loaded_adapter)
        if _ns_tracker is not None:
            with contextlib.suppress(Exception):
                _ns_tracker.unregister(response_id)


def _open_response_stream(
    engine,
    req,
    messages,
    response_id,
    json_schema,
    loaded_adapter=None,
    request=None,
    own_input_messages=None,
    *,
    cancel_event=None,
    charge_prompt: bool = True,
) -> Round:
    """A prepared streaming Responses round: the pipeline events and the encoder of one response, the
    request registered with the tracker. ``complete()`` stores the response and records metrics after
    ``encoder.finish``; ``close()`` releases the LoRA adapter and the tracker entry (and records the
    metrics when ``complete`` never ran).

    With ``cancel_event`` the caller owns the request's tracker entry, adapter and metrics (a
    non-stream response folds one round per choice): ``close()`` releases none of them."""
    from ._chat_shared import release_lora_adapter

    _logit_bias = normalized_logit_bias_or_400(req)
    creq = _parse_responses(
        req, engine, json_schema=json_schema, logit_bias=_logit_bias
    )
    # Register with request tracker for cancellation support.
    # Use the public response_id so POST /v1/responses/{id}/cancel can
    # signal this generation.
    _stream_id = response_id
    _tracker = None
    _tracker_gen = None
    if cancel_event is None:
        try:
            from yunshu_engine.request_tracker import get_request_tracker

            _tracker = get_request_tracker()
            _tracker_gen = _tracker.register(_stream_id, req.model or "")
        except Exception:
            _tracker = None

        _cancel_evt = _tracker_gen.cancel_event if _tracker_gen is not None else None
        _honor_stored_cancel(response_id, _tracker_gen)
    else:
        _cancel_evt = cancel_event

    # hold back tool-call markup from response.output_text.delta: streamed tokens go through a
    # ToolCallStreamer (as on chat) so the delta stream stays clean; the encoder keeps the RAW text
    # (used for end-of-stream tool extraction).
    _resp_tool_streamer = rd.tool_streamer_for(req, engine)

    _tok = getattr(engine, "_tokenizer", None)

    def _resolve_calls(text, finish_reason, matched_stop=None):
        return rd.resolve_tool_calls(
            req, engine, _resp_tool_streamer, text, finish_reason, matched_stop
        )

    def _logprobs_of(ev):
        if not req.logprobs:
            return None
        _flp = format_chat_logprobs(
            ev.logprobs, tokenizer=_tok, top_logprobs=req.top_logprobs
        )
        return _flp.get("content", []) if _flp else None

    enc = ResponsesEncoder(
        response_id=response_id,
        model=req.model,
        resolve_calls=_resolve_calls,
        format_logprobs=_logprobs_of,
        seal=lambda text: rd.seal_extra(req, text),
        cancelled=lambda: _cancel_evt is not None and _cancel_evt.is_set(),
    )
    events = OutputEvents(
        engine.generate_stream(
            prompt=messages,
            **to_engine_kwargs(
                creq, cancel_event=_cancel_evt, lora_adapter=loaded_adapter
            ),
        ),
        tool_streamer=_resp_tool_streamer,
        require_tool_call=rd.forced_by_grammar(req),
        drop_tool_calls=req.tool_choice == "none" or bool(req._answer_only),
        charge_prompt=charge_prompt,
    )
    _done = {"recorded": False}

    def _complete() -> None:
        # Persist final response when the client requested storage. Mirrors the non-streaming path
        # so GET /v1/responses/{id} succeeds. A cancel (POST .../cancel) already persisted the
        # terminal "cancelled"; the generation ending afterwards must not overwrite it.
        _prior_stream = stored_responses.get_stored_response(response_id)
        if getattr(req, "store", None) and not (
            _prior_stream is not None and _prior_stream.get("status") == "cancelled"
        ):
            try:
                stored_responses.store_response(
                    response_id,
                    rd.stream_stored_payload(
                        req,
                        enc,
                        response_id,
                        own_input_messages,
                        messages,
                        _resolve_owner(request) if request is not None else "",
                    ),
                )
            except Exception:
                logger.debug("failed to store streaming response", exc_info=True)
        # completion_tokens already includes reasoning tokens (a subset detail).
        _record_metrics(enc.prompt_tokens, enc.completion_tokens)
        _done["recorded"] = True

    def _close() -> None:
        if cancel_event is not None:
            return
        if _tracker is not None:
            with contextlib.suppress(Exception):
                _tracker.unregister(_stream_id)
        if loaded_adapter is not None:
            release_lora_adapter(engine, loaded_adapter)
        if not _done["recorded"] and (
            enc.prompt_tokens > 0 or enc.completion_tokens > 0
        ):
            with contextlib.suppress(Exception):
                _record_metrics(enc.prompt_tokens, enc.completion_tokens)

    return Round(
        events=events,
        encoder=enc,
        meta=RoundMeta(req.model, response_id, _cancel_evt),
        _close=_close,
        _complete=_complete,
    )


async def _stream_response(
    engine,
    req,
    messages,
    response_id,
    json_schema,
    loaded_adapter=None,
    request=None,
    own_input_messages=None,
):
    """SSE streaming for Responses API using proper event types.

    Emits the correct Responses API SSE events:
      response.created → response.in_progress → response.output_item.added
      → response.content_part.added → response.output_text.delta (per token)
      → response.output_text.done → response.content_part.done
      → response.output_item.done → response.completed

    Usage is reported via the response.completed event (not a separate chunk),
    regardless of include_usage — the flag is kept for backward compatibility
    but usage is always included in response.completed.

    n>1 is rejected at the router level (see create_response) before
    reaching this function.
    """
    from ..streaming import with_sse_keepalive

    try:
        rnd = _open_response_stream(
            engine,
            req,
            messages,
            response_id,
            json_schema,
            loaded_adapter,
            request,
            own_input_messages,
        )
    except (
        Exception
    ) as open_exc:  # the 200 header is out: the failure is an error event
        from ._chat_shared import release_lora_adapter

        logger.error("Responses stream open failed", exc_info=True)
        release_lora_adapter(engine, loaded_adapter)
        for frame in rd.open_failure_frames(open_exc):
            yield frame
        return
    enc, events, _cancel_evt = rnd.encoder, rnd.events, rnd.meta.cancel_event
    try:

        async def _token_source():
            for _d in enc.start():
                yield to_sse(_d)
            async for ev in events:
                for _d in enc.feed(ev, events.state):
                    yield to_sse(_d)
            for _d in enc.finish(events.state):
                yield to_sse(_d)
            rnd.complete()
            # [DONE] sentinel — required by SSE protocol to signal stream end
            yield "data: [DONE]\n\n"

        async for chunk in with_sse_keepalive(
            _token_source(),
            http_request=request,
            cancel_event=_cancel_evt,
            interval=4.0,  # 2 s polls: a status event every 4 s during prefill
            keepalive=lambda: to_sse(enc.keepalive()),
        ):
            yield chunk.encode("utf-8") if isinstance(chunk, str) else chunk
    except Exception as e:
        if _cancel_evt is not None:
            _cancel_evt.set()
        if not isinstance(e, MemoryError):
            logger.error(f"Responses API streaming error: {e}", exc_info=True)
        for frame in rd.abort_frames(enc, e):
            yield frame
        return
    finally:
        await rnd.aclose()


async def responses_round(req: ResponsesRequest, request: Request) -> Round:
    """One streaming Responses generation, prepared but not consumed (a server-tool loop drives it).

    Runs everything ``create_response`` does before generation. ``Round.response`` is set instead of
    ``events`` when the request is answered early (a refusal, stateful rewrite, server tools); otherwise
    iterate ``events`` through ``encoder.start`` / ``feed`` / ``finish``, call ``complete()`` after the
    last event and ``await aclose()``. A cancelled or failed stream: ``encoder.abort(...)``."""
    from ._chat_shared import release_lora_adapter

    req = req.model_copy(update={"stream": True})
    prepared = await _prepare_response(req, request)
    if not isinstance(prepared, _PreparedResponse):
        return Round(response=prepared)
    if prepared.req.n > 1:
        release_lora_adapter(prepared.engine, prepared.loaded_adapter)
        raise HTTPException(
            status_code=400,
            detail="n>1 is not supported with stream=True for the Responses API.",
        )
    try:
        return _open_response_stream(
            prepared.engine,
            prepared.req,
            prepared.messages,
            prepared.response_id,
            prepared.json_schema,
            prepared.loaded_adapter,
            request,
            prepared.own_input_messages,
        )
    except BaseException:
        release_lora_adapter(prepared.engine, prepared.loaded_adapter)
        raise


# ──────────────────────────────────────────────────────────────────────
# Responses API — retrieval and cancellation
# ──────────────────────────────────────────────────────────────────────


@router.get("/responses/{response_id}", response_model=None)
async def get_response(
    response_id: str,
    request: Request,
    stream: bool = False,
    starting_after: int | None = None,
):
    """Retrieve a stored response previously created with `store: true`.

    OpenAI-compatible: returns 404 if the response is unknown or was
    created without storage enabled.
    """
    _check_permission(request, "can_infer")
    payload = stored_responses.get_stored_response(response_id)
    # SECURITY (cross-key IDOR): a stored response is owned by the
    # API key that created it. Treat access by a different key exactly like
    # not-found so the id space isn't enumerable. (Every other per-handle router
    # enforces this —; Responses was missed.)
    if payload is None or not stored_responses.owns_stored(request, payload):
        # Return JSONResponse directly — using HTTPException with a dict
        # detail causes the global error middleware to stringify the dict
        # and re-wrap it (double-encoded error.message). See Bug-3 fix.
        return JSONResponse(status_code=404, content=rd.response_not_found(response_id))
    if stream:
        # Only a background response created with stream=true keeps its events to replay.
        bg = _BG_STREAMS.get(response_id)
        if bg is None:
            return JSONResponse(status_code=400, content=rd.NOT_STREAMABLE)
        if bg.gap_after(starting_after):
            return JSONResponse(status_code=410, content=rd.FRAMES_DROPPED)
        return ClosingStreamingResponse(
            bg.follow(starting_after),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    # Strip internal plumbing (_owner, _input_messages) before returning.
    return JSONResponse(rd.public_stored(payload))


@router.get("/responses/{response_id}/input_items", response_model=None)
async def list_response_input_items(
    response_id: str,
    request: Request,
    limit: int = 20,
    order: str = "desc",
    after: str | None = None,
    before: str | None = None,
):
    """The input items of a stored response (OpenAI ``GET /v1/responses/{id}/input_items``).

    This hop's own input only (``instructions`` and system / developer messages are not listed,
    like the hosted API); ``previous_response_id`` history belongs to the earlier responses.
    Cursor pagination with ``limit`` (1-100), ``order`` (``desc`` default) and ``after`` /
    ``before`` item ids."""
    _check_permission(request, "can_infer")
    payload = stored_responses.get_stored_response(response_id)
    if payload is None or not stored_responses.owns_stored(request, payload):
        return JSONResponse(status_code=404, content=rd.response_not_found(response_id))
    status, body = rd.input_items_page(
        payload, response_id, limit, order, after, before
    )
    return JSONResponse(status_code=status, content=body)


@router.delete("/responses/{response_id}", response_model=None)
async def delete_response(response_id: str, request: Request):
    """Delete a stored response (OpenAI-compatible DELETE /v1/responses/{id}).

    the endpoint was missing entirely — a stored response/conversation could
    never be explicitly deleted (only LRU-evicted after the store cap), so clients got 405
    and a stored conversation lingered until eviction (a minor privacy gap). Returns the
    OpenAI delete envelope. Ownership-gated exactly like GET (delete by a different key is denied as not-found so the id space stays non-enumerable, the IDOR class).
    """
    _check_permission(request, "can_infer")
    payload = stored_responses.get_stored_response(response_id)
    if payload is None or not stored_responses.owns_stored(request, payload):
        return JSONResponse(status_code=404, content=rd.response_not_found(response_id))
    stored_responses.delete_stored_response(response_id)
    return JSONResponse(
        {
            "id": response_id,
            "object": "response.deleted",
            "deleted": True,
        }
    )


@router.post("/responses/{response_id}/cancel", response_model=None)
async def cancel_response(response_id: str, request: Request):
    """Cancel an in-progress response generation.

    Signals the request tracker's cancel_event for the given response_id.
    The active generator polls the event between steps and exits with a
    cancelled finish_reason.  Idempotent: returns the stored payload (if
    any) on subsequent calls.
    """
    _check_permission(request, "can_infer")

    # SECURITY (cross-key cancel IDOR): mirror /v1/cancel's ownership
    # guard. Without it any key could cancel another key's in-flight
    # Responses generation by id (the SSE stream leaks the resp- id). Admins
    # bypass; an in-flight request with no recorded owner stays cancellable.
    cancelled = False
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        tracker = get_request_tracker()
        if not _is_admin(request) and hasattr(tracker, "get_owner"):
            _owner = tracker.get_owner(response_id)
            if _owner and _owner != _resolve_owner(request):
                # Deny as not-found to avoid leaking the id's existence.
                return JSONResponse(
                    status_code=404,
                    content=rd.response_not_found(response_id, " or already finished"),
                )
        cancelled = tracker.cancel(response_id)
    except Exception:
        logger.debug("cancel: request tracker unavailable", exc_info=True)

    stored = stored_responses.get_stored_response(response_id)
    # A stored (already-finalized) response is also ownership-gated.
    if stored is not None and not stored_responses.owns_stored(request, stored):
        stored = None
    if not cancelled and stored is None:
        return JSONResponse(
            status_code=404,
            content=rd.response_not_found(response_id, " or already finished"),
        )

    if stored is not None:
        reply, marker = rd.cancel_reply(stored)
        if marker is not None:
            stored_responses.store_response(response_id, marker)
        return JSONResponse(reply)

    # In-flight: signalled but not yet finalized. Return a synthetic
    # cancelled envelope mirroring OpenAI's shape.
    return JSONResponse(rd.cancelled_envelope(response_id))


@router.post("/responses/input_tokens", response_model=None)
async def count_input_tokens(request: Request):
    """Count the input tokens a `/v1/responses` request would use (OpenAI input_tokens API).

    Builds the prompt the way ``create_response`` does (instructions, input items, conversation,
    compaction items, ``previous_response_id`` chain, function tools rendered natively when the
    template does it, injected otherwise) and counts the rendered template, so the number equals
    the ``usage.input_tokens`` of the same request (a real-server check compares them). Not
    counted: server-side tools (web_search / mcp definitions), the assistant prefill of a forced
    tool_choice on an engine without native tools, and the compaction a ``context_management``
    threshold would trigger."""
    registry = request.app.state.registry

    from ..conversations_store import ConversationError
    from ..responses_context import (
        ContextError,
        count_state_items,
        error_json,
        needs_state,
    )
    from .tokenize import resolve_tokenizer

    _check_permission(request, "can_infer")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid JSON body") from None
    req = rd.count_request(body)
    tok = resolve_tokenizer(registry, str(req.model or ""))
    if needs_state(req):
        try:
            items, prev_id = count_state_items(req, request)
        except (ContextError, ConversationError) as exc:
            return error_json(exc)
        req = req.model_copy(
            update={
                "input": [ResponseInputText(**i) for i in items],
                "conversation": None,
                "context_management": None,
                "previous_response_id": prev_id,
            }
        )
    fn_tools = function_tools(req.tools)
    if fn_tools != req.tools:
        req = req.model_copy(update={"tools": fn_tools})
    await extract_input_files(req.input)
    try:
        messages = rd.apply_previous_response_chain(
            req, convert_to_messages(req), request
        )
    except ContextError as exc:
        return error_json(exc)
    messages, native = rd.plan_tools(
        req,
        messages,
        cast(Any, registry.engine_if_loaded(req.model) if req.tools else None),
    )
    return {
        "object": "response.input_tokens",
        # render + encode off the event loop: a long prompt's CPU-bound chat-template
        # render and encode would stall every other stream (omlx c1aa36c1).
        "input_tokens": await asyncio.to_thread(
            rd.rendered_prompt_tokens,
            tok,
            prepared_messages(registry, req.model or "", messages),
            native,
            default_thinking_kwargs(registry, req.model or "", None),
        ),
    }
