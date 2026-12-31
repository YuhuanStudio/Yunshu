"""Ollama-compatible API (`/api/*`): a thin translation layer over the OpenAI routes.

Ollama clients (the official `ollama` SDKs, Open WebUI, Continue, ...) speak NDJSON
`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`.
Each chat request is translated to the matching chat-completions request and run through that route in-process; the rest (models, embeddings) goes back to this same server over
loopback (so streaming is real, and auth, model routing, prefix cache, tools and constrained
decoding behave exactly as on the OpenAI routes). Model management supports native MLX
repositories and persistent names without duplicating checkpoints; registry uploads and
GGUF conversion are unsupported.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from yunshu_engine.sse_frames import SSEFramer
from yunshu_engine.version import yunshu_version

from ..large_body import LargeBodyRoute
from ..streaming import (
    ClosingStreamingResponse,
    abandon_on_disconnect,
    fold_unless_disconnected,
)
from ..wire.errors import public_failure
from ..wire.fold import canonical, parse_arguments
from ..wire.parsers.openai_chat import ChatCompletionRequest
from .chat import chat_round

if TYPE_CHECKING:
    from ..registry import EngineRegistry

router = APIRouter(prefix="/api", tags=["ollama"], route_class=LargeBodyRoute)

_NS = 1_000_000_000
_logger = logging.getLogger(__name__)
_ignored_options: set[str] = set()


def _note_ignored_options(options, served=()):
    if options is not None and not isinstance(options, dict):
        raise OllamaError(400, "options must be an object")
    for name in sorted((options or {}).keys() - set(served)):
        # a client's text: quoted, cut, and told for so many names at most
        if name not in _ignored_options and len(_ignored_options) < 200:
            _ignored_options.add(name)
            _logger.warning("ignoring unsupported Ollama option: %.80r", str(name))


class OllamaError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message


def error_response(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _expires_at(manager, entry) -> str:
    """When the idle unload frees a loaded model; far ahead for one that stays (Ollama clients
    read that as "forever")."""
    left = manager.expires_in(entry) if manager is not None and entry else None
    ahead = timedelta(days=365 * 100) if left is None else timedelta(seconds=left)
    return (datetime.now(UTC) + ahead).isoformat().replace("+00:00", "Z")


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _client(request: Request) -> httpx.AsyncClient:
    headers = {}
    rid = getattr(request.state, "request_id", None)
    if (
        rid
    ):  # same id on the loopback call: cancel / DELETE /v1/requests/{id} still work
        headers["X-Request-Id"] = rid
    if request.headers.get("authorization"):
        headers["Authorization"] = request.headers["authorization"]
    if request.headers.get("x-api-key"):
        headers["x-api-key"] = request.headers["x-api-key"]
    from ..loopback import self_base
    from ..request_class import CLASS_HEADER
    from ..security import outward
    from ..security.principal import INTERNAL_HEADER, INTERNAL_SECRET

    headers[INTERNAL_HEADER] = INTERNAL_SECRET
    headers.update(outward.forward_headers())
    if named := request.headers.get(CLASS_HEADER):
        headers[CLASS_HEADER] = named
    return httpx.AsyncClient(base_url=self_base(request), headers=headers, timeout=None)


def _err_from(resp_text: str, status: int) -> OllamaError:
    try:
        j = json.loads(resp_text)
        e = j.get("error", j)
        msg = e.get("message") if isinstance(e, dict) else str(e)
    except Exception:
        msg = resp_text[:300]
    return OllamaError(status, msg or "request failed")


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        raise OllamaError(400, "invalid JSON body") from None
    if not isinstance(body, dict):
        raise OllamaError(400, "request body must be a JSON object")
    return body


def _model_name(body: dict) -> str:
    m = body.get("model") or body.get("name")
    if not m or not isinstance(m, str):
        raise OllamaError(400, "model is required")
    return m


def _native_model_id(registry: EngineRegistry, model: str) -> str:
    """Ollama's omitted :latest tag and configured aliases resolve to a native id."""

    manager = registry.model_manager
    if manager is None:
        return model
    entry = manager.get_entry(model) or manager.get_entry(model.removesuffix(":latest"))
    mid = getattr(entry, "model_id", None)
    return mid if isinstance(mid, str) and mid else model


def _details(model_id: str) -> dict:
    low = model_id.lower()
    quant = next((q for q in ("4bit", "8bit", "bf16", "fp16", "mxfp4") if q in low), "")
    return {
        "parent_model": "",
        "format": "safetensors",
        "family": low.split("-")[0],
        "families": [low.split("-")[0]],
        "parameter_size": "",
        "quantization_level": quant.upper() if quant else "",
    }


def _card_details(m: dict) -> tuple[dict, int]:
    """(details, size in bytes) from a `/v1/models` item; name heuristics when it has no card."""
    card = m.get("yunshu")
    if not isinstance(card, dict):
        return _details(m["id"]), 0
    from ..model_card_formats import ollama_show

    return ollama_show(card)["details"], int(
        (card.get("memory") or {}).get("weights_bytes") or 0
    )


def _digest(model_id: str) -> str:
    return hashlib.sha256(model_id.encode()).hexdigest()


def _sampling(options: dict | None, fmt: Any, body: dict) -> dict:
    """Map Ollama `options` / `format` / `think` / `keep_alive` onto OpenAI-route fields."""
    if options is not None and not isinstance(options, dict):
        raise OllamaError(400, "options must be an object")
    o = options or {}
    out: dict[str, Any] = {}
    mappings = (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("repeat_penalty", "repetition_penalty"),
        ("typical_p", "typical_p"),
        ("mirostat", "mirostat"),
        ("mirostat_tau", "mirostat_tau"),
        ("mirostat_eta", "mirostat_eta"),
    )
    unknown = o.keys() - {src for src, _ in mappings} - {"num_predict", "stop"}
    _note_ignored_options(dict.fromkeys(unknown))
    for src, dst in mappings:
        if o.get(src) is not None:
            out[dst] = o[src]
    n = o.get("num_predict")
    if n is not None:
        if type(n) not in (int, float) or (
            isinstance(n, float) and not math.isfinite(n)
        ):
            raise OllamaError(400, "options.num_predict must be a number")
        n = int(n)  # Ollama FromMap truncates JSON numbers to integers.
        if n > 0:
            out["max_tokens"] = n
    # unset / nonpositive (Ollama MLX runner): no max_tokens, so the request runs to the model's output limit
    # or the context window like every other route (an invented 8192 cut long answers short).
    stop = o.get("stop")
    if stop:
        out["stop"] = [stop] if isinstance(stop, str) else stop
    if fmt == "json":
        out["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        out["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": fmt, "strict": True},
        }
    elif fmt not in (None, ""):
        raise OllamaError(400, "format must be json or a JSON schema object")
    if body.get("logprobs"):
        out["logprobs"] = True
        top = body.get("top_logprobs")
        if isinstance(top, int) and not isinstance(top, bool) and top > 0:
            out["top_logprobs"] = top
    think = body.get("think")
    if isinstance(think, bool):
        out["enable_thinking"] = think
    elif isinstance(think, str):  # "low" | "medium" | "high"
        out["reasoning_effort"] = think
    elif think is not None:
        raise OllamaError(400, "think must be a boolean or reasoning effort string")
    return out


def _image_mime(raw: str) -> str:
    """MIME type of a base64 image from its magic bytes (Ollama sends no type)."""
    try:
        head = base64.b64decode(raw[:32] + "=" * (-len(raw[:32]) % 4))
    except ValueError:
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _to_openai_messages(messages: list[dict]) -> list[dict]:
    out = []
    pending: list[tuple[str, str]] = []  # (function name, call id) not yet answered
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        imgs = m.get("images") or []
        msg: dict[str, Any] = {"role": role}
        if imgs:
            parts: list[dict] = [{"type": "text", "text": content}]
            for img in imgs:
                if isinstance(img, (bytes, bytearray)):
                    img = base64.b64encode(img).decode()
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{_image_mime(img)};base64,{img}"},
                    }
                )
            msg["content"] = parts
        else:
            msg["content"] = content
        if m.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "id": tc.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        # As it arrived: Ollama's wire carries the arguments as a JSON string and a
                        # client may echo back the object this router answers with. Encoding here
                        # made the string a JSON string of a JSON string; the chat parser encodes
                        # what is already typed and passes a string through untouched.
                        "arguments": tc["function"].get("arguments") or {},
                    },
                }
                for i, tc in enumerate(m["tool_calls"])
            ]
            pending = [(c["function"]["name"], c["id"]) for c in msg["tool_calls"]]
        if role == "tool":
            name = m.get("tool_name") or m.get("name")
            cid = m.get("tool_call_id")
            if not cid:  # pair by function name, else the oldest unanswered call
                i = next((i for i, (n, _) in enumerate(pending) if n == name), 0)
                cid = pending.pop(i)[1] if pending else "call_0"
            msg["tool_call_id"] = cid
            if name:
                msg["name"] = name
        out.append(msg)
    return out


def _done_reason(fr: str | None) -> str:
    return {"length": "length", "stop": "stop", "tool_calls": "stop"}.get(
        fr or "stop", fr or "stop"
    )


def _request_load_ms() -> float | None:
    """The registry's measured lease/load time for this request, also on in-process rounds."""
    from yunshu_engine.request_tracker import current_request_info

    return getattr(current_request_info.get(), "load_ms", None)


def _timing(
    t0: float, usage: dict | None, t_first: float | None, xy: dict | None = None
) -> dict:
    """Ollama's own timing fields (ns). Engine-side ``x_yunshu`` numbers win when the
    upstream sent them; otherwise the gateway clock is used."""
    xy = xy or {}

    def ns(ms: float | None) -> int | None:
        return None if ms is None else int(ms * 1_000_000)

    total = ns(xy.get("total_ms"))
    if total is None:
        total = int((time.perf_counter() - t0) * _NS)
    pe = ns(xy.get("prefill_ms"))
    if pe is None:
        pe = ns(xy.get("ttft_ms"))
    if pe is None:
        pe = int(((t_first or time.perf_counter()) - t0) * _NS)
    ev = ns(xy.get("decode_ms"))
    if ev is None:
        ev = max(total - pe, 0)
    u = usage or {}
    out = {
        "total_duration": total,
        "load_duration": ns(xy.get("load_ms", _request_load_ms())) or 0,
        "prompt_eval_count": xy.get("prompt_tokens") or u.get("prompt_tokens", 0),
        "prompt_eval_duration": pe,
        "eval_count": xy.get("completion_tokens") or u.get("completion_tokens", 0),
        "eval_duration": ev,
    }
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:  # prefix-cache hit: Ollama's prompt_eval_cached_count
        out["prompt_eval_cached_count"] = int(cached)
    return out


def _ndjson(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode()


def _completion_logprobs(lp: dict | None) -> list[dict]:
    """/v1/completions logprobs (parallel arrays) as Ollama's per-token entries."""
    if not isinstance(lp, dict):
        return []
    toks = lp.get("tokens") or []
    vals = lp.get("token_logprobs") or []
    tops = lp.get("top_logprobs") or []
    out = []
    for i, tok in enumerate(toks):
        entry = {
            "token": tok,
            "logprob": vals[i] if i < len(vals) else 0.0,
            "bytes": list(str(tok).encode()),
            "top_logprobs": [
                {"token": t, "logprob": v, "bytes": list(str(t).encode())}
                for t, v in ((tops[i] if i < len(tops) and tops[i] else {}).items())
            ],
        }
        out.append(entry)
    return out


async def _run_completion(request: Request, body: dict, model: str, stream: bool):
    """/api/generate with ``raw`` (no chat template) or ``suffix`` (fill in the middle): the
    completions route in-process, its chunks written back as Ollama objects."""
    from ..wire.parsers.completions import CompletionRequest
    from .completions import create_completion

    registry = request.app.state.registry
    fields = CompletionRequest.model_fields
    kw = {
        k: v
        for k, v in _sampling(body.get("options"), body.get("format"), body).items()
        if k in fields and k not in ("logprobs", "top_logprobs")
    }
    if body.get("logprobs"):
        top = body.get("top_logprobs")
        if top is not None and (type(top) is not int or not 0 <= top <= 20):
            raise OllamaError(
                400, "top_logprobs must be between 0 and 20 with raw or suffix"
            )
        kw["logprobs"] = min(top, 5) if top else 1
    if body.get("images"):
        raise OllamaError(400, "images are not supported with raw or suffix")
    try:
        creq = CompletionRequest(
            model=_native_model_id(registry, model),
            prompt=body.get("prompt", ""),
            suffix=body.get("suffix"),
            stream=stream,
            keep_alive=body.get("keep_alive"),
            stream_options=cast(Any, {"include_usage": True} if stream else None),
            **kw,
        )
    except ValueError as exc:
        raise OllamaError(400, str(exc)) from exc
    t0 = time.perf_counter()
    resp = await create_completion(creq, request)

    def obj(text: str, done: bool, extra: dict, lp: list[dict]) -> dict:
        r: dict[str, Any] = {
            "model": model,
            "created_at": _now(),
            "response": text,
            "done": done,
        }
        if lp:
            r["logprobs"] = lp
        r.update(extra)
        return r

    if not stream:
        if resp.status_code >= 400:
            raise _err_from(bytes(resp.body).decode(), resp.status_code)
        j = json.loads(bytes(resp.body))
        ch = (j.get("choices") or [{}])[0]
        extra = {
            "done_reason": _done_reason(ch.get("finish_reason")),
            **_timing(t0, j.get("usage"), None, None),
        }
        return JSONResponse(
            obj(
                ch.get("text", ""),
                True,
                extra,
                _completion_logprobs(ch.get("logprobs")),
            )
        )

    async def gen() -> AsyncIterator[bytes]:
        usage = None
        finish = None
        t_first = None
        framer = SSEFramer()
        try:
            async for piece in resp.body_iterator:
                for frame in framer.feed(piece):
                    data = frame.data.strip()
                    if not data or data == "[DONE]":
                        continue
                    j = json.loads(data)
                    if "error" in j:
                        raise OllamaError(
                            500, str(j["error"].get("message", j["error"]))
                        )
                    if j.get("usage"):
                        usage = j["usage"]
                    for ch in j.get("choices") or []:
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        lp = _completion_logprobs(ch.get("logprobs"))
                        if ch.get("text") or lp:
                            t_first = t_first or time.perf_counter()
                            yield _ndjson(obj(ch.get("text", ""), False, {}, lp))
            extra = {
                "done_reason": _done_reason(finish),
                **_timing(t0, usage, t_first, None),
            }
            yield _ndjson(obj("", True, extra, []))
        except Exception as e:  # noqa: BLE001
            from ..wire.errors import ollama_error

            yield _ndjson({"error": ollama_error(e)[1]})
        finally:
            close = getattr(resp.body_iterator, "aclose", None)
            if close is not None:
                await close()

    return ClosingStreamingResponse(gen(), media_type="application/x-ndjson")


async def _load_or_unload(request: Request, body: dict, *, generate: bool):
    """An empty prompt / messages request: load the model, or unload it with ``keep_alive: 0``."""
    from ..x_yunshu import parse_keep_alive

    registry = request.app.state.registry
    model = _model_name(body)
    mid = _native_model_id(registry, model)
    try:
        seconds = parse_keep_alive(body.get("keep_alive"))
    except ValueError as exc:
        raise OllamaError(400, str(exc)) from exc
    unload = seconds == 0
    load_ns = 0
    # the permission of /v1/models/unload and /load: an unload that is not allowed is refused, a load is not done
    # (the next chat loads the model as any request does, with the server's own idle time)
    from ..auth_guard import check_permission, is_admin

    if unload:
        check_permission(request, "can_unload_models")
        manager = registry.model_manager
        if manager is not None and manager.get_entry(mid) is not None:
            await manager.unload_model(mid)
    elif is_admin(request):
        manager = registry.model_manager
        entry = manager.get_entry(mid) if manager is not None else None
        cold = entry is not None and not entry.is_loaded
        started = time.perf_counter()
        await registry.get_engine_for_model(mid)
        if cold:
            load_ns = int((time.perf_counter() - started) * _NS)
        from ..x_yunshu import apply_keep_alive

        apply_keep_alive(registry, mid, body.get("keep_alive"), request)
    reason = "unload" if unload else "load"
    out: dict[str, Any] = {"model": model, "created_at": _now(), "done": True}
    if generate:
        out["response"] = ""
    else:
        out["message"] = {"role": "assistant", "content": ""}
    out["done_reason"] = reason
    out["load_duration"] = load_ns
    return JSONResponse(out)


async def _run_chat(request: Request, body: dict, *, generate: bool):
    """Shared by /api/chat and /api/generate: returns a JSONResponse or StreamingResponse."""
    registry = request.app.state.registry
    model = _model_name(body)
    stream = body.get("stream", True)
    if generate:
        unsupported = [k for k in ("template", "context") if body.get(k)]
        if unsupported:
            raise OllamaError(
                400,
                f"{', '.join(unsupported)} is not supported: the chat template of the "
                "checkpoint is used (send raw: true to bypass it)",
            )
        if body.get("raw") or body.get("suffix") is not None:
            return await _run_completion(request, body, model, bool(stream))
        msgs: list[dict] = []
        if body.get("system"):
            msgs.append({"role": "system", "content": body["system"]})
        msgs.append(
            {
                "role": "user",
                "content": body.get("prompt", ""),
                **({"images": body["images"]} if body.get("images") else {}),
            }
        )
    else:
        msgs = cast(list, body.get("messages"))
        if not isinstance(msgs, list):
            raise OllamaError(400, "messages is required")
    oa: dict[str, Any] = {
        "model": _native_model_id(registry, model),
        "messages": _to_openai_messages(msgs),
        "stream": bool(stream),
        **_sampling(body.get("options"), body.get("format"), body),
    }
    if stream:
        oa["stream_options"] = {"include_usage": True}
    if body.get("tools"):
        oa["tools"] = body["tools"]
    if body.get("keep_alive") is not None:
        oa["keep_alive"] = body["keep_alive"]
    t0 = time.perf_counter()

    def shape(
        content: str,
        thinking: str,
        tcs: list[dict],
        done: bool,
        extra: dict,
        logprobs: list[dict] | None = None,
    ) -> dict:
        if generate:
            r = {
                "model": model,
                "created_at": _now(),
                "response": content,
                "done": done,
            }
            if thinking:
                r["thinking"] = thinking
        else:
            m: dict[str, Any] = {"role": "assistant", "content": content}
            if thinking:
                m["thinking"] = thinking
            if tcs:
                m["tool_calls"] = tcs
            r = {"model": model, "created_at": _now(), "message": m, "done": done}
        if logprobs:
            r["logprobs"] = logprobs
        r.update(extra)
        return r

    # The chat route itself, in this process: the same permission check, quota slot, model
    # routing, prefix cache and constrained decoding, with no socket in between.
    try:
        chat_req = ChatCompletionRequest(**oa)
    except ValueError as exc:
        raise OllamaError(400, str(exc)) from exc
    # One generation path: the non-stream body is the fold of the stream's events.
    rnd = await chat_round(chat_req, request)
    if not stream:
        events = canonical(cast(Any, rnd.events), rnd.encoder)
        try:
            done = await fold_unless_disconnected(request, events)
            if done is None:
                return Response(status_code=499)
        except Exception as exc:
            raise public_failure(exc) from exc
        finally:
            await cast(Any, events).aclose()
            await rnd.aclose()
        extra = {
            "done_reason": _done_reason(done.finish),
            **_timing(t0, done.usage, None, None),
        }
        return JSONResponse(
            shape(
                done.text,
                done.reasoning,
                [
                    {
                        "function": {
                            "name": c["name"],
                            "arguments": parse_arguments(c["arguments"]),
                        }
                    }
                    for c in done.tool_calls
                ],
                True,
                extra,
                done.logprobs,
            )
        )

    # Streaming: a refusal before the first chunk raised above (an error status, not an empty stream).

    async def gen() -> AsyncIterator[bytes]:
        usage = None
        finish = None
        t_first = None
        tcs: list[dict] = []
        events = canonical(cast(Any, rnd.events), rnd.encoder)
        try:
            async for ev in events:
                if ev.kind == "usage":
                    usage = ev.output
                elif ev.kind == "tool_call":
                    tcs.append(
                        {
                            "function": {
                                "name": ev.tool["name"],
                                "arguments": parse_arguments(ev.tool["arguments"]),
                            }
                        }
                    )
                elif ev.kind == "finish":
                    finish = ev.text
                else:
                    t_first = t_first or time.perf_counter()
                    reasoning = ev.kind == "reasoning"
                    text = "" if ev.kind == "logprobs" else ev.text
                    yield _ndjson(
                        shape(
                            "" if reasoning else text,
                            ev.text if reasoning else "",
                            [],
                            False,
                            {},
                            ev.logprobs,
                        )
                    )
            extra = {
                "done_reason": _done_reason(finish),
                **_timing(t0, usage, t_first, None),
            }
            if (
                tcs and not generate
            ):  # Ollama streams the calls in a chunk of their own, then done
                yield _ndjson(shape("", "", tcs, False, {}))
            yield _ndjson(shape("", "", [], True, extra))
        except Exception as e:  # noqa: BLE001
            # The chat stream failed after its headers: Ollama's terminal error is a
            # {"error": ...} line, never a "done" line that reads as a clean finish.
            from ..wire.errors import ollama_error

            yield _ndjson({"error": ollama_error(e)[1]})
        finally:
            await cast(Any, events).aclose()
            await rnd.aclose()

    return ClosingStreamingResponse(gen(), media_type="application/x-ndjson")


def _wrap(fn):
    async def inner(request: Request):
        try:
            return await fn(request)
        except OllamaError as e:
            return error_response(e.status, e.message)
        except HTTPException as e:
            return error_response(e.status_code, str(e.detail))
        except Exception as e:  # noqa: BLE001
            from ..wire.errors import ollama_error

            status, message = ollama_error(e)
            return error_response(status, message)

    inner.__name__ = fn.__name__
    return inner


@router.post("/chat")
@_wrap
async def chat(request: Request):
    body = await _json_body(request)
    if body.get("messages") == []:
        return await _load_or_unload(request, body, generate=False)
    return await _run_chat(request, body, generate=False)


@router.post("/generate")
@_wrap
async def generate(request: Request):
    body = await _json_body(request)
    if not body.get("prompt") and not body.get("images"):
        # Ollama: an empty prompt loads the model, or unloads it with keep_alive 0.
        return await _load_or_unload(request, body, generate=True)
    return await _run_chat(request, body, generate=True)


def _embed_input(inp: Any) -> Any:
    """Ollama ``input``: a string, a list of strings, or objects ``{text, image}`` (``audio`` is
    not supported) that may be mixed with strings; objects become the embedder's multimodal items."""
    items = inp if isinstance(inp, list) else [inp]
    if not any(isinstance(x, dict) for x in items):
        return inp
    out: list[dict] = []
    for x in items:
        if isinstance(x, str):
            out.append({"text": x})
        elif isinstance(x, dict):
            if x.get("audio") or x.get("video"):
                raise OllamaError(
                    400, "audio and video embedding inputs are not supported"
                )
            item: dict[str, Any] = {}
            if x.get("text") is not None:
                item["text"] = x["text"]
            if x.get("image"):
                img = x["image"]
                if isinstance(img, str) and not img.startswith(("data:", "http", "/")):
                    img = f"data:{_image_mime(img)};base64,{img}"
                item["image"] = img
            if not item:
                raise OllamaError(400, "an input object needs text or image")
            out.append(item)
        else:
            raise OllamaError(400, "input entries must be strings or objects")
    return out


async def _load_if_cold(registry, model: str) -> int:
    """Load ``model`` when it is registered and not loaded; the nanoseconds that took (Ollama's
    ``load_duration``), else 0. A failed load is the reply: the call that follows would only wait
    for the same room again."""
    manager = registry.model_manager
    entry = manager.get_entry(registry.canonical_id(model)) if manager else None
    if entry is None or entry.is_loaded:
        return 0
    start = time.perf_counter()
    await registry.get_engine_for_model(model)
    return int((time.perf_counter() - start) * _NS)


@router.post("/embed")
@_wrap
@abandon_on_disconnect
async def embed(request: Request):
    registry = request.app.state.registry
    body = await _json_body(request)
    model = _model_name(body)
    inp = body.get("input")
    if inp is None:
        raise OllamaError(400, "input is required")
    inp = _embed_input(inp)
    _note_ignored_options(body.get("options"))
    if body.get("keep_alive") is not None:
        from ..x_yunshu import apply_keep_alive

        apply_keep_alive(
            registry, _native_model_id(registry, model), body["keep_alive"], request
        )
    t0 = time.perf_counter()
    load_ns = await _load_if_cold(registry, _native_model_id(registry, model))
    async with _client(request) as c:
        payload: dict[str, Any] = {
            "model": _native_model_id(registry, model),
            "input": inp,
        }
        if body.get("dimensions"):
            payload["dimensions"] = body["dimensions"]
        resp = await c.post("/v1/embeddings", json=payload)
    if resp.status_code != 200:
        raise _err_from(resp.text, resp.status_code)
    j = resp.json()
    return {
        "model": model,
        "embeddings": [d["embedding"] for d in j["data"]],
        "total_duration": int((time.perf_counter() - t0) * _NS),
        "load_duration": load_ns,
        "prompt_eval_count": j.get("usage", {}).get("prompt_tokens", 0),
    }


@router.post("/embeddings")
@_wrap
@abandon_on_disconnect
async def embeddings_legacy(request: Request):
    registry = request.app.state.registry
    body = await _json_body(request)
    model = _model_name(body)
    _note_ignored_options(body.get("options"))
    async with _client(request) as c:
        resp = await c.post(
            "/v1/embeddings",
            json={
                "model": _native_model_id(registry, model),
                "input": body.get("prompt", ""),
            },
        )
    if resp.status_code != 200:
        raise _err_from(resp.text, resp.status_code)
    return {"embedding": resp.json()["data"][0]["embedding"]}


async def _list_models(request: Request) -> list[dict]:
    async with _client(request) as c:
        resp = await c.get("/v1/models")
    if resp.status_code != 200:
        raise _err_from(resp.text, resp.status_code)
    return cast(list, resp.json().get("data", []))


@router.get("/tags")
@_wrap
async def tags(request: Request):
    out = []
    for m in await _list_models(request):
        mid = m["id"]
        details, size = _card_details(m)
        out.append(
            {
                "name": mid,
                "model": mid,
                "modified_at": datetime.fromtimestamp(
                    m.get("created") or time.time(), UTC
                )
                .isoformat()
                .replace("+00:00", "Z"),
                "size": size,
                "digest": _digest(mid),
                "details": details,
            }
        )
    return {"models": out}


@router.get("/ps")
@_wrap
async def ps(request: Request):

    registry = request.app.state.registry
    manager = registry.model_manager
    loaded = (
        {e.model_id for e in manager.list_entries() if e.is_loaded} if manager else None
    )
    entries = {e.model_id: e for e in manager.list_entries()} if manager else {}
    out = []
    for m in await _list_models(request):
        if loaded is not None and m["id"] not in loaded:
            continue
        if (m.get("yunshu") or {}).get("state", {}).get("loaded") is False:
            continue
        mid = m["id"]
        details, size = _card_details(m)
        out.append(
            {
                "name": mid,
                "model": mid,
                "size": size,
                "digest": _digest(mid),
                "details": details,
                "expires_at": _expires_at(manager, entries.get(mid)),
                "size_vram": size,
            }
        )
    return {"models": out}


@router.post("/show")
@_wrap
async def show(request: Request):
    body = await _json_body(request)
    model = _model_name(body)
    base = model.removesuffix(":latest")
    found = [m for m in await _list_models(request) if m["id"] in (model, base)]
    if not found:
        raise OllamaError(404, f"model '{model}' not found")
    mid = found[0]["id"]
    card = found[0].get("yunshu")
    if not isinstance(card, dict):  # upstream without model cards
        return {
            "modelfile": f"FROM {mid}\n",
            "parameters": "",
            "template": "",
            "details": _details(mid),
            "model_info": {"general.architecture": _details(mid)["family"]},
            "capabilities": ["embedding"] if "embed" in mid.lower() else ["completion"],
            "license": "",
            "modified_at": _now(),
        }
    from ..model_card_formats import ollama_show

    out = ollama_show(card)
    out["license"] = ""
    out["modified_at"] = _now()
    return out


@router.get("/version")
async def version():
    return {"version": yunshu_version()}


@router.post("/copy")
@_wrap
async def copy(request: Request):
    from ..ollama_models import copy_model

    body = await _json_body(request)
    source, destination = body.get("source"), body.get("destination")
    if (
        not isinstance(source, str)
        or not source
        or not isinstance(destination, str)
        or not destination
    ):
        raise OllamaError(400, "source and destination are required")
    await copy_model(request, source, destination)
    return Response(status_code=200)


@router.delete("/delete")
@_wrap
async def delete(request: Request):
    from ..ollama_models import delete_model

    await delete_model(request, _model_name(await _json_body(request)))
    return Response(status_code=200)


def _status_success(body):
    if body.get("stream", True):

        async def events():
            yield _ndjson({"status": "success"})

        return StreamingResponse(events(), media_type="application/x-ndjson")
    return {"status": "success"}


@router.post("/create")
@_wrap
async def create(request: Request):
    from ..ollama_models import copy_model

    body = await _json_body(request)
    model = _model_name(body)
    source = body.get("from")
    if not isinstance(source, str) or not source:
        raise OllamaError(
            400, "from is required: create supports naming an existing native MLX model"
        )
    unsupported = [
        key
        for key in (
            "files",
            "adapters",
            "quantize",
            "parameters",
            "template",
            "system",
            "messages",
        )
        if body.get(key)
    ]
    if unsupported:
        raise OllamaError(400, "Unsupported create fields: " + ", ".join(unsupported))
    await copy_model(request, source, model)
    return _status_success(body)


@router.post("/pull")
@_wrap
async def pull(request: Request):
    from ..ollama_models import check_pull, pull_events, pull_model

    body = await _json_body(request)
    name = _model_name(body)
    if body.get("stream", True):
        check_pull(request, name)  # auth / mode / name errors are HTTP errors

        async def events():
            async for line in pull_events(request, name):
                yield _ndjson(line)

        return StreamingResponse(events(), media_type="application/x-ndjson")
    await pull_model(request, name)
    return _status_success(body)


@router.api_route("/blobs/{digest}", methods=["HEAD", "POST"])
async def blobs(digest: str, request: Request):
    """Modelfile / GGUF layers: there is no blob store, so no digest exists and none can be pushed."""
    if request.method == "HEAD":
        return Response(status_code=404)
    return error_response(
        501,
        "blob uploads are unsupported: create takes `from` (an existing native MLX model)",
    )


@router.post("/push")
async def push_na(request: Request):
    return error_response(
        501,
        "Ollama registry uploads are unsupported: Yunshu serves native MLX repositories",
    )


@router.post("/web_search")
async def ollama_web_search(request: Request):
    """Ollama's ``POST /api/web_search`` ({query, max_results<=10} -> {results: [{title, url, content}]}), on the server's own search."""
    from ..auth_guard import check_permission
    from ..server_tools.search import SearchError, run_search

    check_permission(request, "can_infer")
    try:
        body = await request.json()
    except ValueError:
        return error_response(400, "invalid JSON body")
    query = body.get("query") if isinstance(body, dict) else None
    if not isinstance(query, str) or not query.strip():
        return error_response(400, "query is required")
    try:
        limit = min(10, max(1, int(body.get("max_results") or 5)))
    except (TypeError, ValueError):
        return error_response(400, "max_results must be an integer")
    try:
        _, rows = await run_search(query, limit=limit)
    except SearchError as exc:
        return error_response(503 if exc.code == "unavailable" else 400, exc.message)
    return JSONResponse(
        {
            "results": [
                {"title": r.title, "url": r.url, "content": r.snippet}
                for r in rows[:limit]
            ]
        }
    )


@router.post("/web_fetch")
async def ollama_web_fetch(request: Request):
    """Ollama's ``POST /api/web_fetch`` ({url} -> {title, content, links}), on the server's own fetcher."""
    from ..auth_guard import check_permission
    from ..server_tools.webfetch import FetchError, fetch_url

    check_permission(request, "can_infer")
    try:
        body = await request.json()
    except ValueError:
        return error_response(400, "invalid JSON body")
    url = body.get("url") if isinstance(body, dict) else None
    if not isinstance(url, str) or not url.strip():
        return error_response(400, "url is required")
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    try:
        page = await fetch_url(url)
    except FetchError as exc:
        return error_response(502, f"{exc.code}: {exc.message}")
    import re

    links = list(dict.fromkeys(re.findall(r"https?://[^\s)\]>\"']+", page.text)))[:50]
    return JSONResponse({"title": page.title, "content": page.text, "links": links})
