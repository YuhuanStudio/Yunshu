"""LM Studio's native REST API (lmstudio.ai/docs/developer/rest), for clients written against it.

``/api/v0/{chat/completions,completions,embeddings}`` are the ``/v1`` routes under another path: the
path is rewritten before the middleware, so auth, quotas, guards and accounting are those of ``/v1``.
``/api/v0/models`` and ``/api/v1/models`` reshape the model list; ``/api/v1/chat`` runs a
``/v1/responses`` request in process and answers in LM Studio's shapes. LM Studio's plugin
integrations do not exist here (an ephemeral MCP server does)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from yunshu_common.big_text import dump_body
from yunshu_engine.sse_frames import SSEFramer

from ..large_body import LargeBodyRoute
from ..model_card_formats import _quant_label_dict
from ..ws_transport import AsgiCall
from ..x_yunshu import CACHE_STORE_HEADER, cache_store_off

router = APIRouter(route_class=LargeBodyRoute)

ALIASES = {
    "/api/v0/chat/completions": "/v1/chat/completions",
    "/api/v0/completions": "/v1/completions",
    "/api/v0/embeddings": "/v1/embeddings",
}


class LMStudioPaths:
    """Outermost ASGI middleware: the OpenAI-shaped v0 paths are the ``/v1`` routes."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        target = ALIASES.get(scope.get("path", "")) if scope["type"] == "http" else None
        if target:
            scope = {**scope, "path": target, "raw_path": target.encode()}
        await self.app(scope, receive, send)


async def _listed(request: Request) -> list[dict]:
    from .models import list_models

    listed: list[dict] = (await list_models(request))["data"]
    return listed


# LM Studio knows these kinds of model (/api/v0 ``type``: llm, vlm, embeddings); it has no word for the others.
_V0_TYPES = {"chat": "llm", "vlm": "vlm", "omni": "vlm", "embedding": "embeddings"}


def _facts(m: dict) -> dict:
    """LM Studio's fields, from our card."""
    card = m.get("yunshu") or {}
    ctx = (card.get("context") or {}).get("length")
    loaded = bool((card.get("state") or {}).get("loaded"))
    return {
        "publisher": m.get("publisher"),
        "arch": card.get("family"),
        "compatibility_type": "mlx",
        "quantization": _quant_label_dict(card.get("quantization")),
        "state": "loaded" if loaded else "not-loaded",
        "max_context_length": ctx,
    }


def _v0_model(m: dict) -> dict:
    kind = (m.get("yunshu") or {}).get("kind") or ""
    return {
        "id": m["id"],
        "object": "model",
        "type": _V0_TYPES[kind],
        **_facts(m),
    }


def _v0_listed(rows: list[dict]) -> list[dict]:
    return [m for m in rows if (m.get("yunshu") or {}).get("kind") in _V0_TYPES]


@router.get("/api/v0/models")
async def v0_models(request: Request) -> dict:
    return {
        "object": "list",
        "data": [_v0_model(m) for m in _v0_listed(await _listed(request))],
    }


@router.get("/api/v0/models/{model_id:path}")
async def v0_model(model_id: str, request: Request) -> dict:
    for m in _v0_listed(await _listed(request)):
        if m["id"] == model_id:
            return _v0_model(m)
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")


def _v1_listed(rows: list[dict]) -> list[dict]:
    """/api/v1 types: llm, embedding, decision."""
    kinds = {"chat", "vlm", "omni", "embedding", "decision"}
    return [m for m in rows if (m.get("yunshu") or {}).get("kind") in kinds]


def _v1_model(m: dict) -> dict:
    card = m.get("yunshu") or {}
    quant = card.get("quantization") or {}
    own = card.get("kind")
    kind = {"embedding": "embedding", "decision": "decision"}.get(own or "", "llm")
    facts = _facts(m)
    out: dict[str, Any] = {
        "type": kind,
        "publisher": m.get("publisher"),
        "key": m["id"],
        "display_name": m.get("display_name"),
        "quantization": {
            "name": facts["quantization"],
            "bits_per_weight": quant.get("bits"),
        },
        "size_bytes": card.get("size_bytes")
        or (card.get("memory") or {}).get("estimated_bytes"),
        "params_string": (
            f"{card['parameters'] / 1e9:.1f}B" if card.get("parameters") else None
        ),
        "loaded_instances": [
            {"id": m["id"], "config": {"context_length": facts["max_context_length"]}}
        ]
        if facts["state"] == "loaded"
        else [],
        "max_context_length": facts["max_context_length"],
        "format": "mlx",
    }
    if kind == "llm":
        out["architecture"] = facts["arch"]
        out["capabilities"] = {
            "vision": "image" in (card.get("input_modalities") or []),
            "trained_for_tool_use": bool((card.get("tools") or {}).get("supported")),
        }
    return out


@router.get("/api/v1/models")
async def v1_models(request: Request) -> dict:
    return {"models": [_v1_model(m) for m in _v1_listed(await _listed(request))]}


# ── /api/v1/models/{load,unload,download} ──────────────────────────────────


async def _object_body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise _bad("the body is not JSON") from None
    if not isinstance(body, dict):
        raise _bad("the body is a JSON object")
    return body


# LM Studio loads an instance with a config of its own. A model here is loaded once by the
# server, at the server's settings: no per-instance context length, expert count, attention
# toggle, KV placement or evaluation batch. A request that asks for one is told so, rather
# than told the model loaded with a config it never got.
_LOAD_KNOBS = {
    "context_length": "the context a model runs at is a server setting, not per instance",
    "eval_batch_size": "evaluation batch size is a server setting, not per instance",
    "flash_attention": "attention is what the checkpoint's layer runs; there is no toggle",
    "num_experts": "the expert count is the checkpoint's, not a load option",
    "offload_kv_cache_to_gpu": "KV placement is a server setting, not per instance",
}


@router.post("/api/v1/models/load")
async def v1_load(request: Request) -> dict:
    """Load a model (LM Studio's own path, our model manager behind it)."""
    from .models import LoadModelRequest, load_model

    body = await _object_body(request)
    asked = [knob for knob in _LOAD_KNOBS if body.get(knob) not in (None, False)]
    if asked:
        raise _bad(
            "{} cannot be set here: {}".format(
                ", ".join(sorted(asked)),
                "; ".join(_LOAD_KNOBS[knob] for knob in sorted(asked)),
            )
        )
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _bad("model is required")
    started = time.monotonic()
    result = await load_model(LoadModelRequest(model=model.strip()), request)
    card = next((m for m in await _listed(request) if m["id"] == model.strip()), None)
    facts = _facts(card) if card else {}
    loaded: dict[str, Any] = {
        "type": _v1_model(card)["type"] if card else "llm",
        # one instance per model here, named by the model id, as /api/v1/models lists it
        "instance_id": model.strip(),
        "load_time_seconds": round(time.monotonic() - started, 3),
        "status": result.get("status") or "loaded",
    }
    if body.get("echo_load_config"):
        # what the model actually runs at, as far as this server knows it
        loaded["load_config"] = {
            "context_length": facts.get("max_context_length"),
            "quantization": facts.get("quantization"),
        }
    return loaded


@router.post("/api/v1/models/unload")
async def v1_unload(request: Request) -> dict:
    """Unload a model instance (LM Studio's body, our unload route behind it)."""
    from .models import unload_model

    body = await _object_body(request)
    instance_id = body.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise _bad("instance_id is required")
    await unload_model(instance_id.strip(), request)
    return {"instance_id": instance_id.strip()}


# LM Studio's download states; ours are more of them, so a cancelled job is a failed one.
_DOWNLOAD_STATES: dict[str | None, str] = {
    "queued": "downloading",
    "running": "downloading",
    "paused": "paused",
    "done": "completed",
    "failed": "failed",
    "cancelled": "failed",
}


def _iso(seconds: float | None) -> str | None:
    return (
        datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")
        if seconds is not None
        else None
    )


def _download_view(job: dict) -> dict[str, Any]:
    eta = job.get("eta_s")
    return {
        "job_id": job["id"],
        "status": _DOWNLOAD_STATES.get(job.get("state"), "failed"),
        **({"bytes_per_second": job["rate_bps"]} if job.get("rate_bps") else {}),
        **({"estimated_completion": _iso(time.time() + eta)} if eta else {}),
        **({"completed_at": _iso(job["finished"])} if job.get("finished") else {}),
        **({"total_size_bytes": job["bytes_total"]} if job.get("bytes_total") else {}),
        "downloaded_bytes": job.get("bytes_done") or 0,
        **({"started_at": _iso(job["started"])} if job.get("started") else {}),
        **({"error": job["error"]} if job.get("error") else {}),
    }


@router.post("/api/v1/models/download", status_code=202)
async def v1_download(request: Request) -> dict:
    """Start a hub download (LM Studio's path, the download registry behind it)."""
    from .admin_models import DownloadRequest, start_download

    body = await _object_body(request)
    # a quantization is a choice of checkpoint here, carried by the repo id
    if body.get("quantization") not in (None, ""):
        raise _bad(
            "quantization cannot be set here: pick the checkpoint by its repo id"
        )
    repo = body.get("model")
    if not isinstance(repo, str) or not repo.strip():
        raise _bad("model is required")
    job = await start_download(DownloadRequest(repo=repo.strip()), request)
    return _download_view(job)


@router.get("/api/v1/models/download/status/{job_id}")
async def v1_download_status(job_id: str, request: Request) -> dict:
    from .. import downloads as dl
    from ..auth_guard import check_permission

    check_permission(request, "can_manage_models")  # as GET /v1/yunshu/downloads/{id}
    job = dl.get_registry().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return _download_view(job.to_dict())


# ── /api/v1/chat ────────────────────────────────────────────────────────────


def _bad(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


def responses_request(body: dict) -> dict:
    """An LM Studio ``/api/v1/chat`` body as a ``/v1/responses`` body."""
    if not isinstance(body, dict) or not body.get("model") or "input" not in body:
        raise _bad("model and input are required")
    given = body["input"]
    if isinstance(given, list):
        parts = []
        for item in given:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind in ("text", "message"):
                parts.append({"type": "input_text", "text": item.get("content", "")})
            elif kind == "image" and item.get("data_url"):
                parts.append({"type": "input_image", "image_url": item["data_url"]})
            else:
                raise _bad("input items are {type: text | image}")
        given = [{"role": "user", "content": parts}]
    out: dict[str, Any] = {
        "model": body["model"],
        "input": given,
        "stream": bool(body.get("stream")),
        "store": body.get("store", True),
    }
    for theirs, ours in (
        ("system_prompt", "instructions"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("repeat_penalty", "repetition_penalty"),
        ("max_output_tokens", "max_output_tokens"),
        ("previous_response_id", "previous_response_id"),
    ):
        if body.get(theirs) is not None:
            out[ours] = body[theirs]
    effort = body.get("reasoning")
    if effort == "off":
        out["reasoning"] = {"effort": "none"}
    elif effort == "on":
        out["enable_thinking"] = True
    elif effort is not None:
        out["reasoning"] = {"effort": effort}
    tools = []
    for item in body.get("integrations") or []:
        if not isinstance(item, dict) or item.get("type") != "ephemeral_mcp":
            raise _bad(
                "integrations: only ephemeral_mcp servers (there are no plugins)"
            )
        tool = {
            "type": "mcp",
            "server_label": item.get("server_label"),
            "server_url": item.get("server_url"),
            "require_approval": "never",
        }
        for key in ("allowed_tools", "headers"):
            if item.get(key):
                tool[key] = item[key]
        tools.append(tool)
    if tools:
        out["tools"] = tools
    return out


def _tool_item(item: dict) -> dict:
    try:
        arguments = json.loads(item.get("arguments") or "{}")
    except ValueError:
        arguments = {}
    return {
        "type": "tool_call",
        "tool": item.get("name"),
        "arguments": arguments,
        "output": item.get("output") or item.get("error") or "",
        "provider_info": {
            "type": "ephemeral_mcp",
            "server_label": item.get("server_label"),
        },
    }


def chat_result(response: dict, *, store: bool) -> dict:
    """A finished Response object as ``/api/v1/chat``'s result."""
    output: list[dict] = []
    for item in response.get("output") or []:
        kind = item.get("type")
        if kind == "reasoning":
            text = "".join(s.get("text", "") for s in item.get("summary") or [])
            output.append({"type": "reasoning", "content": text})
        elif kind == "message":
            text = "".join(c.get("text", "") for c in item.get("content") or [])
            output.append({"type": "message", "content": text})
        elif kind == "mcp_call":
            output.append(_tool_item(item))
    usage = response.get("usage") or {}
    ours = usage.get("x_yunshu") or response.get("x_yunshu") or {}
    stats: dict[str, Any] = {
        "input_tokens": usage.get("input_tokens", 0),
        "total_output_tokens": usage.get("output_tokens", 0),
        "reasoning_output_tokens": (usage.get("output_tokens_details") or {}).get(
            "reasoning_tokens", 0
        ),
    }
    if ours.get("decode_tps") is not None:
        stats["tokens_per_second"] = ours["decode_tps"]
    if ours.get("ttft_ms") is not None:
        stats["time_to_first_token_seconds"] = ours["ttft_ms"] / 1000
    result = {
        "model_instance_id": response.get("model"),
        "output": output,
        "stats": stats,
    }
    if store:
        result["response_id"] = response.get("id")
    return result


def _event(name: str, **fields: Any) -> str:
    data = json.dumps({"type": name, **fields}, ensure_ascii=False)
    return f"event: {name}\ndata: {data}\n\n"


async def chat_events(
    chunks: AsyncIterator[bytes], model: str, *, store: bool
) -> AsyncIterator[str]:
    """``/v1/responses`` stream bytes as ``/api/v1/chat``'s events."""
    yield _event("chat.start", model_instance_id=model)
    framer = SSEFramer()
    open_block = ""

    def switch(to: str) -> list[str]:
        nonlocal open_block
        if to == open_block:
            return []
        out = [_event(f"{open_block}.end")] if open_block else []
        if to:
            out.append(_event(f"{to}.start"))
        open_block = to
        return out

    async for chunk in chunks:
        for frame in framer.feed(chunk):
            try:
                data = json.loads(frame.data)
            except ValueError:
                continue  # keep-alive comments and [DONE]
            kind = data.get("type", "")
            if kind == "response.reasoning_summary_text.delta":
                for e in switch("reasoning"):
                    yield e
                yield _event("reasoning.delta", content=data["delta"])
            elif kind == "response.output_text.delta":
                for e in switch("message"):
                    yield e
                yield _event("message.delta", content=data["delta"])
            elif (
                kind == "response.output_item.done"
                and data["item"].get("type") == "mcp_call"
            ):
                for e in switch(""):
                    yield e
                item = _tool_item(data["item"])
                call = {k: item[k] for k in ("tool", "arguments", "provider_info")}
                yield _event(
                    "tool_call.start",
                    tool=call["tool"],
                    provider_info=call["provider_info"],
                )
                yield _event("tool_call.arguments", **call)
                yield _event("tool_call.success", **call, output=item["output"])
            elif kind in ("response.completed", "response.incomplete"):
                for e in switch(""):
                    yield e
                yield _event(
                    "chat.end", result=chat_result(data["response"], store=store)
                )
            elif kind in ("response.failed", "error"):
                error = (
                    (data.get("response") or {}).get("error") or data.get("error") or {}
                )
                for e in switch(""):
                    yield e
                yield _event(
                    "error",
                    error={
                        "type": "internal_error",
                        "message": error.get("message") or "generation failed",
                    },
                )


@router.post("/api/v1/chat", response_model=None)
async def v1_chat(request: Request) -> Response:
    try:
        body = await request.json()
    except ValueError:
        raise _bad("the body is not JSON") from None
    payload = responses_request(body)
    if "store" not in body and cache_store_off(request.headers.get(CACHE_STORE_HEADER)):
        payload["store"] = False  # a default does not overrule the header
    headers = [
        (k, v)
        for k, v in request.scope["headers"]
        if k not in (b"content-length", b"content-type")
    ]
    headers.append((b"content-type", b"application/json"))
    inner = AsgiCall(
        request.app,
        method="POST",
        path="/v1/responses",
        headers=headers,
        body=dump_body(payload),
        client=request.scope.get("client"),
        server=request.scope.get("server"),
    )
    status = await inner.wait_started()
    store = payload["store"]
    if status != 200 or not payload["stream"]:
        try:
            raw = b"".join([c async for c in inner.chunks()])
        finally:
            await inner.close()
        if status != 200:
            return Response(raw, status_code=status, media_type="application/json")
        return JSONResponse(chat_result(json.loads(raw), store=store))

    async def relay() -> AsyncIterator[str]:
        try:
            async for event in chat_events(inner.chunks(), body["model"], store=store):
                yield event
        finally:
            await inner.close()

    return StreamingResponse(relay(), media_type="text/event-stream")
