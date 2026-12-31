"""The pictures, sound, video, resources and links an agent sends, and the files a person sends it: what is kept, and how big.

Nothing is fetched: a web link stays a link. A file is read only from inside the project or the session's own folder, and
only when it is a picture, a sound or a video.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

MAX_ITEM = 8 * 1024 * 1024  # bytes of one picture, sound or attachment
MAX_SESSION = 48 * 1024 * 1024  # of everything one session keeps for replay
MAX_ATTACHMENTS = 4
# no SVG: it is a document that can carry script
PICTURES = ("image/png", "image/jpeg", "image/gif", "image/webp")
SOUNDS = (
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp4",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
    "audio/aac",
)


VIDEOS = ("video/mp4", "video/webm", "video/quicktime")


# a link's own word about its type is not enough to read a file: its name must say the same
_SUFFIXES = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".gif", ".webp"), "image"),
    **dict.fromkeys(
        (".wav", ".mp3", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".weba"), "audio"
    ),
    **dict.fromkeys((".mp4", ".webm", ".mov"), "video"),
}


def _kind(mime: str) -> str:
    if mime in PICTURES:
        return "image"
    if mime in SOUNDS:
        return "audio"
    return "video" if mime in VIDEOS else "file"


def _local(uri: str, roots: tuple[Path, ...]) -> Path | None:
    """The file a link names, when it is inside one of ``roots``."""
    parsed = urlparse(uri)
    if parsed.scheme not in ("", "file"):
        return None
    path = Path(unquote(parsed.path))
    if not path.is_absolute():
        path = roots[0] / path
    try:
        real = path.resolve(strict=True)
    except OSError:
        return None
    inside = any(real.is_relative_to(r.resolve()) for r in roots)
    return real if inside and real.is_file() else None


class Kept:
    """The session's budget: media over it, or over the size of one item, is named but not carried."""

    def __init__(self, roots: tuple[Path, ...]) -> None:
        self.roots = roots
        self.used = 0

    def _data(self, item: dict[str, Any], data: str) -> dict[str, Any]:
        size = len(data) * 3 // 4
        if item["kind"] == "file":
            return item
        if (
            not data
        ):  # some agents keep the picture for the model and send the block without it
            return {**item, "note": "empty"}
        if size > MAX_ITEM or self.used + size > MAX_SESSION:
            return {**item, "note": "too_large"}
        self.used += size
        return {**item, "data": data}

    def item(self, block: Any) -> dict[str, Any] | None:
        """One ACP content block that is not text, as the console shows it."""
        if not isinstance(block, dict):
            return None
        kind = block.get("type")
        if kind in ("image", "audio"):
            mime = str(block.get("mimeType", ""))
            item = {"kind": _kind(mime), "mime": mime}
            return self._data(item, str(block.get("data", "")))
        if kind == "resource":
            res = block.get("resource") or {}
            mime = str(res.get("mimeType") or "")
            item = {"kind": _kind(mime), "mime": mime, "uri": str(res.get("uri", ""))}
            if "blob" in res:
                return self._data(item, str(res["blob"]))
            return {**item, "kind": "file", "text": str(res.get("text", ""))[:4000]}
        if kind == "resource_link":
            uri = str(block.get("uri", ""))
            mime = str(block.get("mimeType") or mimetypes.guess_type(uri)[0] or "")
            item = {
                "kind": _kind(mime),
                "mime": mime,
                "uri": uri,
                "name": str(block.get("name", "")),
            }
            if urlparse(uri).scheme in ("http", "https"):
                return {**item, "kind": "link"}
            path = _local(uri, self.roots)
            if path is None:
                return {**item, "kind": "file", "note": "outside"}
            if item["kind"] == "file":
                return item
            # ``.mp4`` and ``.webm`` hold sound alone too
            named = _SUFFIXES.get(path.suffix.lower())
            if named != item["kind"] and not (
                named == "video" and item["kind"] == "audio"
            ):
                return {**item, "kind": "file"}
            if path.stat().st_size > MAX_ITEM:
                return {**item, "note": "too_large"}
            return self._data(item, base64.b64encode(path.read_bytes()).decode())
        return None


def attachment(raw: dict[str, Any]) -> tuple[str, str, bytes]:
    """``(name, mime, bytes)`` of what the person attached; ValueError when it is not usable."""
    name = Path(str(raw.get("name") or "file")).name
    name = "".join(c for c in name if c.isprintable())
    while len(name.encode()) > 200:  # a file system's limit is in bytes
        name = name[1:]
    name = name or "file"
    if name in (".", ".."):
        name = "file"
    mime = str(
        raw.get("mime") or mimetypes.guess_type(name)[0] or "application/octet-stream"
    )
    try:
        data = base64.b64decode(str(raw.get("data", "")), validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"{name} is not base64.") from e
    if len(data) > MAX_ITEM:
        raise ValueError(f"{name} is over {MAX_ITEM // (1024 * 1024)} MB.")
    return name, mime, data


def place(folder: Path, name: str, data: bytes) -> Path:
    """The attachment as a file in the session's own folder, under its own name."""
    target = folder / "attachments" / uuid.uuid4().hex[:8] / name
    target.parent.mkdir(parents=True, mode=0o700)
    target.write_bytes(data)
    return target
