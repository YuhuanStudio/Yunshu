"""File references in chat / messages / responses requests: resolve ``file_id`` blocks to inline content."""

from __future__ import annotations

import base64
import copy
from typing import Any, cast

from .files_store import (
    ACCESS,
    FileNotFound,
    FileStore,
    FileStoreError,
    get_store,
    guess_mime,
    normalize_id,
    valid_id,
)


class FileRefError(FileStoreError):
    """A request references a file that is missing or unusable."""


def _store_or_error(file_id: str) -> tuple[FileStore, dict[str, Any]]:
    store = get_store()
    try:
        access = ACCESS.get()
        if access is not None:
            return store, store.get_meta_for(file_id, *access)
        return store, store.get_meta(file_id)
    except FileNotFound:
        raise FileRefError(
            404, f"File not found: '{file_id}'", "file_not_found"
        ) from None


def read_file_bytes(file_id: str, viewer: tuple[str, bool] | None = None) -> bytes:
    """``viewer`` is (owner, may see everything), for a caller outside ``file_access``."""
    try:
        access = viewer or ACCESS.get()
        if access is not None:
            get_store().get_meta_for(file_id, *access)
        return get_store().read(file_id)
    except FileNotFound:
        raise FileRefError(
            404, f"File not found: '{file_id}'", "file_not_found"
        ) from None


def file_mime(file_id: str) -> str:
    _, meta = _store_or_error(file_id)
    return meta.get("mime_type") or guess_mime(meta.get("filename"))


def text_of(file_id: str, viewer: tuple[str, bool] | None = None) -> str:
    """Decode a stored file as text (utf-8, undecodable bytes replaced)."""
    return read_file_bytes(file_id, viewer).decode("utf-8", errors="replace")


def _data_url(file_id: str) -> str:
    data = read_file_bytes(file_id)
    b64 = base64.b64encode(data).decode()
    return f"data:{file_mime(file_id)};base64,{b64}"


def resolve_file_block(block: dict[str, Any]) -> dict[str, Any]:
    """Return ``block`` with any stored-file reference inlined; other blocks
    are returned unchanged. Handles:

    * Anthropic ``{"type": "image"|"document", "source": {"type": "file", "file_id"}}``
      -> base64 source (text/* documents become a ``text`` source).
    * OpenAI Responses ``input_file`` / ``input_image`` with ``file_id``
      -> ``file_data`` / ``image_url`` data URL.
    * Chat Completions ``{"type": "file", "file": {"file_id"}}`` -> ``file_data``.
    * ``image_url`` whose url is a stored file id -> data URL.
    """
    if not isinstance(block, dict):
        return block
    t = block.get("type")
    src = block.get("source")
    if (
        t in ("image", "document")
        and isinstance(src, dict)
        and src.get("type") == "file"
    ):
        fid = cast(str, src.get("file_id"))
        mime = file_mime(fid)
        data = read_file_bytes(fid)
        new = {k: v for k, v in block.items() if k != "source"}
        if t == "document" and mime.startswith("text/"):
            new["source"] = {
                "type": "text",
                "media_type": "text/plain",
                "data": data.decode("utf-8", errors="replace"),
            }
        else:
            new["source"] = {
                "type": "base64",
                "media_type": mime,
                "data": base64.b64encode(data).decode(),
            }
        return new
    if t == "input_file" and block.get("file_id"):
        fid = block["file_id"]
        _, meta = _store_or_error(fid)
        new = {k: v for k, v in block.items() if k != "file_id"}
        new["filename"] = block.get("filename") or meta.get("filename")
        new["file_data"] = _data_url(fid)
        return new
    if (
        t == "file"
        and isinstance(block.get("file"), dict)
        and block["file"].get("file_id")
    ):
        f = dict(block["file"])
        fid = f.pop("file_id")
        _, meta = _store_or_error(fid)
        f.setdefault("filename", meta.get("filename"))
        f["file_data"] = _data_url(fid)
        return {**block, "file": f}
    if t == "input_image" and block.get("file_id"):
        new = {k: v for k, v in block.items() if k != "file_id"}
        new["image_url"] = _data_url(block["file_id"])
        return new
    if t == "image_url":
        iu = block.get("image_url")
        url = iu.get("url") if isinstance(iu, dict) else iu
        if isinstance(url, str) and valid_id(normalize_id(url)):
            data_url = _data_url(url)
            return {
                **block,
                "image_url": {**iu, "url": data_url}
                if isinstance(iu, dict)
                else data_url,
            }
    return block


def resolve_file_refs(obj: Any) -> Any:
    """Deep-copy ``obj`` (a messages/input structure) resolving every file block."""
    if isinstance(obj, list):
        return [resolve_file_refs(x) for x in obj]
    if isinstance(obj, dict):
        resolved = resolve_file_block(obj)
        if resolved is not obj:
            return resolved
        return {k: resolve_file_refs(v) for k, v in obj.items()}
    return copy.copy(obj)


def has_file_refs(obj: Any) -> bool:
    if isinstance(obj, list):
        return any(has_file_refs(x) for x in obj)
    if isinstance(obj, dict):
        if resolve_needed(obj):
            return True
        return any(has_file_refs(v) for v in obj.values())
    return False


def resolve_needed(block: dict[str, Any]) -> bool:
    t = block.get("type")
    src = block.get("source")
    if (
        t in ("image", "document")
        and isinstance(src, dict)
        and src.get("type") == "file"
    ):
        return True
    if t in ("input_file", "input_image") and block.get("file_id"):
        return True
    if (
        t == "file"
        and isinstance(block.get("file"), dict)
        and block["file"].get("file_id")
    ):
        return True
    if t == "image_url":
        iu = block.get("image_url")
        url = iu.get("url") if isinstance(iu, dict) else iu
        return isinstance(url, str) and valid_id(normalize_id(url))
    return False
