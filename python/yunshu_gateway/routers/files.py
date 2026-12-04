"""Files API: OpenAI and Anthropic (beta files-api-2025-04-14) on the same /v1/files paths.

The Anthropic SDKs always send ``anthropic-version``; the OpenAI SDK never
does, so that header picks the schema. One local store backs both.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from yunshu_engine.apc.disk_budget import is_enospc

from ..auth_guard import actor as _actor
from ..files_store import FileStore, FileStoreError, get_store
from ..ownership import may_access
from ._api_common import (
    auth,
    error_response,
    int_param,
    is_anthropic,
    iso,
    paginate_ids,
)

router = APIRouter(tags=["files"])

OPENAI_PURPOSES = ("assistants", "batch", "fine-tune", "vision", "user_data", "evals")
_CHUNK = 1 << 20


def openai_file(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": m["id"],
        "object": "file",
        "bytes": m["bytes"],
        "created_at": m["created_at"],
        "expires_at": m.get("expires_at"),
        "filename": m["filename"],
        "purpose": m["purpose"],
        "status": "processed",
        "status_details": None,
    }


def anthropic_file(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": m["id"],
        "type": "file",
        "filename": m["filename"],
        "mime_type": m["mime_type"],
        "size_bytes": m["bytes"],
        "created_at": iso(m["created_at"]),
        "downloadable": bool(m.get("downloadable")),
    }


async def read_upload(store: FileStore, upload: Any) -> bytes:
    buf = bytearray()
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        buf += chunk
        if len(buf) > store.max_bytes:
            raise FileStoreError(
                413, f"File exceeds the {store.max_bytes} byte limit", "file_too_large"
            )
    return bytes(buf)


@router.post("/files")
async def create_file(request: Request):
    if (r := auth(request)) is not None:
        return r
    anth = is_anthropic(request)
    store = get_store()
    try:
        form = await request.form()
    except Exception:
        return error_response(request, 400, "Expected a multipart/form-data body")
    upload = form.get("file")
    if upload is None or isinstance(upload, str):
        return error_response(
            request, 400, "'file' is required (multipart file part)", param="file"
        )
    purpose = form.get("purpose")
    expires_after = None
    if not anth:
        if purpose not in OPENAI_PURPOSES:
            return error_response(
                request,
                400,
                f"Invalid value for 'purpose': must be one of {', '.join(OPENAI_PURPOSES)}",
                "invalid_value",
                "purpose",
            )
        ea = _parse_expires(form)
        if isinstance(ea, JSONResponse):
            return ea
        expires_after = ea
    try:
        data = await read_upload(store, upload)
        if not data and not anth:
            return error_response(
                request, 400, "The uploaded file is empty", param="file"
            )
        meta = await asyncio.to_thread(
            store.put,
            data,
            upload.filename or "file",
            cast(str, purpose or "user_data"),
            upload.content_type,
            expires_after,
            owner=_actor(request)[0],
        )
    except FileStoreError as exc:
        return error_response(request, exc.status, exc.message, exc.code)
    except OSError as exc:
        if not is_enospc(exc):
            raise
        # nothing was kept: the store removes its temp file and the half-written blob
        return error_response(
            request,
            507,
            "The server's disk is full, the file was not stored; free space and retry",
            "insufficient_storage",
        )
    return JSONResponse(anthropic_file(meta) if anth else openai_file(meta))


def _parse_expires(form) -> int | None | JSONResponse:
    anchor = form.get("expires_after[anchor]")
    seconds = form.get("expires_after[seconds]")
    raw = form.get("expires_after")
    if raw and isinstance(raw, str):
        import json

        try:
            obj = json.loads(raw)
            anchor, seconds = obj.get("anchor"), obj.get("seconds")
        except (ValueError, AttributeError):
            pass
    if anchor is None and seconds is None:
        return None
    try:
        secs = int(seconds)
    except (TypeError, ValueError):
        secs = -1
    if anchor != "created_at" or not 3600 <= secs <= 2592000:
        return JSONResponse(
            {
                "error": {
                    "message": "expires_after must be {anchor: 'created_at', seconds: 3600..2592000}",
                    "type": "invalid_request_error",
                    "param": "expires_after",
                    "code": "invalid_value",
                }
            },
            status_code=400,
        )
    return secs


@router.get("/files")
async def list_files(request: Request):
    if (r := auth(request)) is not None:
        return r
    anth = is_anthropic(request)
    store = get_store()
    if anth:
        limit = int_param(request, "limit", 20, 1, 1000)
    else:
        limit = int_param(request, "limit", 10000, 1, 10000)
    if isinstance(limit, JSONResponse):
        return limit
    q = request.query_params
    actor, admin = _actor(request)
    items = [
        m
        for m in store.list(None if anth else q.get("purpose"))
        if may_access(m.get("owner"), actor, admin)
    ]
    if anth:
        page, more = paginate_ids(items, limit, q.get("after_id"), q.get("before_id"))
        data = [anthropic_file(m) for m in page]
        return {
            "data": data,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "has_more": more,
        }
    order = q.get("order", "desc")
    if order not in ("asc", "desc"):
        return error_response(
            request, 400, "'order' must be 'asc' or 'desc'", param="order"
        )
    if order == "asc":
        items = items[::-1]
    after = q.get("after")
    if after:
        from ..files_store import normalize_id

        after = normalize_id(after)
    page, more = paginate_ids(items, limit, after)
    data = [openai_file(m) for m in page]
    return {
        "object": "list",
        "data": data,
        "has_more": more,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


@router.get("/files/{file_id}")
async def retrieve_file(file_id: str, request: Request):
    if (r := auth(request)) is not None:
        return r
    try:
        meta = get_store().get_meta_for(file_id, *_actor(request))
    except FileStoreError as exc:
        return error_response(request, exc.status, exc.message, exc.code)
    return anthropic_file(meta) if is_anthropic(request) else openai_file(meta)


@router.delete("/files/{file_id}")
async def delete_file(file_id: str, request: Request):
    if (r := auth(request)) is not None:
        return r
    try:
        meta = get_store().get_meta_for(file_id, *_actor(request))
        get_store().delete(file_id)
    except FileStoreError as exc:
        return error_response(request, exc.status, exc.message, exc.code)
    if is_anthropic(request):
        return {"id": meta["id"], "type": "file_deleted"}
    return {"id": meta["id"], "object": "file", "deleted": True}


@router.get("/files/{file_id}/content")
async def file_content(file_id: str, request: Request):
    if (r := auth(request)) is not None:
        return r
    store = get_store()
    try:
        meta = store.get_meta_for(file_id, *_actor(request))
    except FileStoreError as exc:
        return error_response(request, exc.status, exc.message, exc.code)
    if is_anthropic(request) and not meta.get("downloadable"):
        return error_response(
            request,
            403,
            "Files you uploaded cannot be downloaded; only files created by tools can.",
        )
    return FileResponse(
        store.blob_path(meta["id"]),
        media_type=meta["mime_type"],
        filename=meta["filename"],
        content_disposition_type="attachment",
    )
