"""Gemini API (``/v1beta``): generateContent, streamGenerateContent, countTokens, models.

A Gemini request is parsed to the chat-completions shape (``wire/parsers/gemini.py``) and runs
through the chat route in-process, so auth, quotas, model routing, the prefix cache, tools and
constrained decoding are the chat route's; the answer is read back as canonical events and
encoded in Gemini's shape (``wire/encoders/gemini.py``). Errors use Google's ``error`` envelope.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..wire.chat_chunks import events_from_chat_sse
from ..wire.encoders import gemini as enc
from ..wire.errors import ErrorInfo, classify, google_error
from ..wire.fold import fold
from ..wire.parsers.gemini import GeminiRequestError, to_chat_body
from .chat import ChatCompletionRequest, create_chat_completion

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1beta", tags=["gemini"])

_METHODS = ["generateContent", "streamGenerateContent", "countTokens"]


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
    """The chat route's own response for ``body`` (an OpenAI chat body)."""
    try:
        req = ChatCompletionRequest(**body)
    except ValueError as exc:
        raise GeminiRequestError(str(exc)) from exc
    return await create_chat_completion(req, request)


def _refusal(resp: Any) -> ErrorInfo | None:
    """An error the chat route returned as a response instead of raising."""
    status = getattr(resp, "status_code", 200)
    if status == 200 and hasattr(resp, "body_iterator"):
        return None
    if status == 200:
        return None
    try:
        j = json.loads(bytes(resp.body))
    except Exception:
        j = {}
    err = j.get("error", j) if isinstance(j, dict) else {}
    msg = err.get("message") if isinstance(err, dict) else None
    return ErrorInfo(status, msg or "request failed", status in (429, 503))


@router.post("/models/{target:path}")
async def post_model_action(target: str, request: Request):
    model, _, action = target.rpartition(":")
    if not model or action not in _METHODS:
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
        stream = action == "streamGenerateContent"
        chat_body, opts = to_chat_body(body, model, stream=True)
        if opts.candidate_count != 1:
            raise GeminiRequestError("candidateCount other than 1 is not supported.")
        # non-stream is the fold of the stream: one path through the chat route
        resp = await _chat(chat_body, request)
        if (info := _refusal(resp)) is not None:
            return _error(info)
        events = events_from_chat_sse(resp.body_iterator)
        if not stream:
            try:
                done = await fold(events)
            finally:
                await events.aclose()
            return JSONResponse(
                enc.body(done, model, include_thoughts=opts.include_thoughts)
            )
        return _stream_response(
            events,
            model,
            opts.include_thoughts,
            sse=request.query_params.get("alt") == "sse",
            source=resp.body_iterator,
        )
    except GeminiRequestError as exc:
        return _error(ErrorInfo(400, str(exc)))
    except Exception as exc:
        info = classify(exc)
        if info.status >= 500:
            logger.exception("gemini %s failed", action)
        return _error(info)


def _stream_response(
    events, model: str, include_thoughts: bool, *, sse: bool, source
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
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                await aclose()

    return StreamingResponse(
        gen(), media_type="text/event-stream" if sse else "application/json"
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
    return JSONResponse({"totalTokens": int(resp["count"])})


def _model_resource(item: dict) -> dict:
    mid = item["id"]
    ctx = item.get("context_length") or (item.get("yunshu") or {}).get("context_length")
    out: dict[str, Any] = {
        "name": f"models/{mid}",
        "baseModelId": mid,
        "version": "1",
        "displayName": item.get("name") or mid,
        "description": item.get("description") or "",
        "supportedGenerationMethods": list(_METHODS),
    }
    if isinstance(ctx, int):
        out["inputTokenLimit"] = ctx
    return out


async def _models(request: Request) -> list[dict]:
    from .models import list_models

    return (await list_models(request)).get("data", [])


@router.get("/models")
async def list_gemini_models(request: Request):
    try:
        data = await _models(request)
    except HTTPException as exc:
        return _error(classify(exc))
    return {"models": [_model_resource(m) for m in data]}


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
