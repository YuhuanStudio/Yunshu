"""Gemini API (``/v1beta``): generateContent, streamGenerateContent, countTokens, models.

A Gemini request is parsed to the chat-completions shape (``wire/parsers/gemini.py``) and runs
through the chat route in-process, so auth, quotas, model routing, the prefix cache, tools and
constrained decoding are the chat route's; the answer is read back as canonical events and
encoded in Gemini's shape (``wire/encoders/gemini.py``). Errors use Google's ``error`` envelope.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..large_body import LargeBodyRoute
from ..streaming import ClosingStreamingResponse, fold_unless_disconnected
from ..wire.encoders import gemini as enc
from ..wire.errors import ErrorInfo, classify, google_error
from ..wire.fold import canonical
from ..wire.parsers.gemini import GeminiRequestError, to_chat_body
from ..wire.parsers.openai_chat import ChatCompletionRequest
from .chat import chat_round

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1beta", tags=["gemini"], route_class=LargeBodyRoute)

_CHAT_METHODS = ["generateContent", "streamGenerateContent", "countTokens"]
_EMBED_METHODS = ["embedContent", "batchEmbedContents"]
_ACTIONS = (*_CHAT_METHODS, *_EMBED_METHODS)


def _error(info: ErrorInfo) -> JSONResponse:
    headers = {"Retry-After": "1"} if info.status == 429 else None
    return JSONResponse(google_error(info), status_code=info.status, headers=headers)


def _model_id(raw: str) -> str:
    return raw.removeprefix("models/")


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        raise GeminiRequestError("Invalid JSON payload received.") from None
    if not isinstance(body, dict):
        raise GeminiRequestError("request body must be a JSON object")
    return body


async def _chat(body: dict, request: Request):
    """The prepared chat round for ``body`` (an OpenAI chat body): same permission check, quota slot,
    model routing, prefix cache and constrained decoding as the chat route."""
    try:
        req = ChatCompletionRequest(**body)
    except ValueError as exc:
        raise GeminiRequestError(str(exc)) from exc
    return await chat_round(req, request)


@router.post("/models/{target:path}")
async def post_model_action(target: str, request: Request):
    model, _, action = target.rpartition(":")
    if not model or action not in _ACTIONS:
        return _error(
            ErrorInfo(
                404,
                f"models/{target} is not found for API version v1beta, or is not supported.",
            )
        )
    model = _model_id(model)
    try:
        body = await _json_body(request)
        if action == "countTokens":
            return await _count_tokens(body, model, request)
        if action in _EMBED_METHODS:
            from ..streaming import run_with_disconnect_guard

            # a client that hangs up stops the remaining embedding slices (run_sliced stops between them)
            out = await run_with_disconnect_guard(
                request, _embed(action, body, model, request), poll_interval=0.2
            )
            if out is None:
                return _error(ErrorInfo(499, "Client disconnected"))
            return out
        stream = action == "streamGenerateContent"
        from .. import gemini_tools

        kinds = gemini_tools.hosted_kinds(body)
        if kinds:
            return await _hosted(body, model, request, kinds, stream)
        chat_body, opts = to_chat_body(body, model, stream=True)
        if opts.candidate_count != 1:
            raise GeminiRequestError("candidateCount other than 1 is not supported.")
        # non-stream is the fold of the stream: one path through the chat route
        rnd = await _chat(chat_body, request)
        events = canonical(rnd.events, rnd.encoder)
        if not stream:
            try:
                done = await fold_unless_disconnected(request, events)
                if done is None:
                    return Response(status_code=499)
            finally:
                await cast(Any, events).aclose()
                await rnd.aclose()
            return JSONResponse(
                enc.body(done, model, include_thoughts=opts.include_thoughts)
            )
        return _stream_response(
            events,
            model,
            opts.include_thoughts,
            sse=request.query_params.get("alt") == "sse",
            rnd=rnd,
            request=request,
        )
    except GeminiRequestError as exc:
        return _error(ErrorInfo(400, str(exc)))
    except Exception as exc:
        info = classify(exc)
        if info.status >= 500:
            logger.exception("gemini %s failed", action)
        return _error(info)


async def _hosted(
    body: dict, model: str, request: Request, kinds: set[str], stream: bool
):
    """A request that declares googleSearch / urlContext / codeExecution: answered by the server tools."""
    from .. import gemini_tools

    def failure(exc) -> ErrorInfo:
        try:
            msg = json.loads(exc.body).get("error", {}).get("message") or exc.body
        except (ValueError, AttributeError):
            msg = exc.body
        return ErrorInfo(exc.status, str(msg)[:500])

    running = asyncio.ensure_future(gemini_tools.run(body, model, request, kinds))
    if stream:
        # a quick refusal still answers with its status; a long run starts the stream early
        await asyncio.wait({running}, timeout=KEEPALIVE_SECONDS)
    if not stream or running.done():
        try:
            full = await running
        except gemini_tools._HostedToolError as exc:
            return _error(failure(exc))
        if not stream:
            return JSONResponse(full)
    sse = request.query_params.get("alt") == "sse"

    async def gen() -> AsyncIterator[bytes]:
        try:
            try:
                chunks = gemini_tools.stream_chunks(await running)
            except gemini_tools._HostedToolError as exc:
                chunks = [google_error(failure(exc))]
            except Exception as exc:  # noqa: BLE001 - the 200 header is out
                logger.exception("gemini hosted tools failed")
                chunks = [google_error(classify(exc))]
            for i, obj in enumerate(chunks):
                text = json.dumps(obj, ensure_ascii=False)
                if sse:
                    yield f"data: {text}\r\n\r\n".encode()
                else:
                    yield (("[" if i == 0 else ",\n") + text).encode()
            if not sse:
                yield b"]"
        finally:
            running.cancel()  # a client that left stops the run; a no-op once done

    return ClosingStreamingResponse(
        _kept_alive(gen(), request),
        media_type="text/event-stream" if sse else "application/json",
    )


# A stream with nothing to say yet (thinking without includeThoughts, a hosted tool running).
KEEPALIVE_SECONDS = 10.0


async def _kept_alive(source, request: Request) -> AsyncIterator[bytes]:
    """``source`` with a blank line whenever it is silent: SSE and JSON both ignore one, and the
    google-genai reader would take a comment line for part of a response."""
    from ..streaming import with_sse_keepalive

    opening = True  # the wrapper's own first comment
    wrapped = with_sse_keepalive(
        source,
        http_request=request,
        interval=KEEPALIVE_SECONDS,
        keepalive=lambda: b"\r\n",
    )
    # closing this generator closes the wrapper, and through it ``source``
    async with contextlib.aclosing(cast(Any, wrapped)) as chunks:
        async for chunk in chunks:
            if opening:
                opening = False
                continue
            yield cast(bytes, chunk)


def _stream_response(
    events, model: str, include_thoughts: bool, *, sse: bool, rnd, request: Request
) -> StreamingResponse:
    async def gen() -> AsyncIterator[bytes]:
        first = True
        try:
            try:
                async for obj in enc.encode_stream(
                    events, model, include_thoughts=include_thoughts
                ):
                    text = json.dumps(obj, ensure_ascii=False)
                    if sse:
                        yield f"data: {text}\r\n\r\n".encode()
                    else:
                        yield (("[" if first else ",\n") + text).encode()
                    first = False
            except Exception as exc:  # noqa: BLE001
                info = classify(exc)
                text = json.dumps(google_error(info), ensure_ascii=False)
                if sse:
                    yield f"data: {text}\r\n\r\n".encode()
                else:
                    yield (("[" if first else ",\n") + text).encode()
                    first = False
            if not sse:
                yield b"[]" if first else b"]"
        finally:
            await events.aclose()
            await rnd.aclose()

    return ClosingStreamingResponse(
        _kept_alive(gen(), request),
        media_type="text/event-stream" if sse else "application/json",
    )


async def _count_tokens(body: dict, model: str, request: Request):
    from .tokenize import TokenizeRequest, tokenize

    inner = body.get("generateContentRequest") or body
    chat_body, _ = to_chat_body(inner, model, stream=False)
    messages = chat_body["messages"]
    resp = await tokenize(
        TokenizeRequest(model=model, messages=messages, tools=chat_body.get("tools")),
        request,
    )
    n = int(resp["count"])
    return JSONResponse(
        {
            "totalTokens": n,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": n}],
        }
    )


def _embed_input(content: Any, where: str) -> str:
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts:
        raise GeminiRequestError(f"{where}: content.parts is required")
    texts = []
    for p in parts:
        if not isinstance(p, dict) or "text" not in p:
            raise GeminiRequestError(f"{where}: only text parts can be embedded")
        texts.append(str(p["text"]))
    return "\n".join(texts)


def _embed_item(item: Any, model: str, where: str) -> tuple[str, int | None]:
    if not isinstance(item, dict):
        raise GeminiRequestError(f"{where}: must be an object")
    named = _model_id(str(item.get("model") or model))
    if named != model:
        raise GeminiRequestError(
            f"{where}: model {named!r} differs from the model in the URL"
        )
    dim = item.get("outputDimensionality", item.get("output_dimensionality"))
    if dim is not None and (not isinstance(dim, int) or dim < 1):
        raise GeminiRequestError(f"{where}: outputDimensionality must be positive")
    # taskType and title steer Google's models; a local embedder has one embedding per text
    return _embed_input(item.get("content"), where), dim


async def _embed(action: str, body: dict, model: str, request: Request):
    """embedContent / batchEmbedContents through the embeddings route's own core."""
    from ..auth_guard import check_permission
    from .embeddings import EmbeddingRequest, embed_and_format

    check_permission(request, "can_infer")
    if action == "embedContent":
        reqs = [body]
    else:
        reqs = cast(list, body.get("requests"))
        if not isinstance(reqs, list) or not reqs:
            raise GeminiRequestError("requests is required")
    items = [
        _embed_item(r, model, f"requests[{i}]" if action != "embedContent" else "body")
        for i, r in enumerate(reqs)
    ]
    dims = {d for _, d in items}
    if len(dims) > 1:
        raise GeminiRequestError("outputDimensionality must be the same in a batch")
    try:
        er = EmbeddingRequest(
            model=model, input=[t for t, _ in items], dimensions=dims.pop()
        )
    except ValueError as exc:
        raise GeminiRequestError(str(exc)) from exc
    out = await embed_and_format(request.app.state.registry, er)
    vectors = [{"values": d["embedding"]} for d in out["data"]]
    if action == "embedContent":
        return JSONResponse({"embedding": vectors[0]})
    return JSONResponse({"embeddings": vectors})


def _model_resource(item: dict) -> dict:
    mid = item["id"]
    ctx = item.get("context_length") or (item.get("yunshu") or {}).get("context_length")
    embed = (item.get("yunshu") or {}).get("kind") == "embedding"
    out: dict[str, Any] = {
        "name": f"models/{mid}",
        "baseModelId": mid,
        "version": "1",
        "displayName": item.get("name") or mid,
        "description": item.get("description") or "",
        "supportedGenerationMethods": list(_EMBED_METHODS if embed else _CHAT_METHODS),
    }
    if isinstance(ctx, int):
        out["inputTokenLimit"] = ctx
    if not embed:
        out_limit = item.get("max_tokens")
        if isinstance(out_limit, int):
            out["outputTokenLimit"] = out_limit
        dflt = item.get("default_parameters") or {}
        for src, dst in (
            ("temperature", "temperature"),
            ("top_p", "topP"),
            ("top_k", "topK"),
        ):
            if isinstance(dflt.get(src), (int, float)):
                out[dst] = dflt[src]
        out["maxTemperature"] = 2.0
    return out


async def _models(request: Request) -> list[dict]:
    from .models import list_models

    return cast(list, (await list_models(request)).get("data", []))


@router.get("/models")
async def list_gemini_models(request: Request):
    try:
        data = await _models(request)
    except HTTPException as exc:
        return _error(classify(exc))
    q = request.query_params
    try:
        size = int(q.get("pageSize") or 50)
        start = int(q.get("pageToken") or 0)
        if size < 0 or start < 0:
            raise ValueError
    except ValueError:
        return _error(
            ErrorInfo(400, "pageSize and pageToken must be non-negative integers.")
        )
    size = min(size or 50, 1000)
    page = data[start : start + size]
    out: dict[str, Any] = {"models": [_model_resource(m) for m in page]}
    if start + size < len(data):
        out["nextPageToken"] = str(start + size)
    return out


@router.get("/models/{name:path}")
async def get_gemini_model(name: str, request: Request):
    wanted = _model_id(name)
    try:
        data = await _models(request)
    except HTTPException as exc:
        return _error(classify(exc))
    for m in data:
        if m["id"] == wanted:
            return _model_resource(m)
    return _error(
        ErrorInfo(404, f"models/{wanted} is not found for API version v1beta.")
    )
