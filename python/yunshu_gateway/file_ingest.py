"""Chat Completions ``{"type": "file"}`` parts: the document ingestion of the Anthropic path (PDF text layer, page images
for vision models) turned into the text / image_url parts every chat model reads.

A text file becomes a text part; a PDF becomes its text layer (``[Page n]`` per page) and, for a vision model, the
first ``MAX_PAGE_IMAGES`` pages as images; an image-only PDF sent to a text model is a 400, never base64 in the prompt.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes

from fastapi import HTTPException

MAX_BYTES = 32 * 1024 * 1024
MAX_PAGE_IMAGES = 20
_TEXT_MIME = (
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/toml",
    "application/x-ndjson",
)


def decode_file_data(file_data: str, filename: str | None) -> tuple[bytes, str]:
    """``(bytes, mime)`` of a ``file_data`` value: a data URL, or bare base64 (the type then follows the filename or the bytes)."""
    mime = ""
    payload = file_data
    if file_data.startswith("data:"):
        head, _, payload = file_data.partition(",")
        mime = head[5:].split(";")[0]
    if len(payload) > MAX_BYTES * 4 // 3 + 4:
        raise HTTPException(413, "File exceeds 32 MiB")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, "file_data is not valid base64") from exc
    if not mime or mime == "application/octet-stream":
        mime = (
            mimetypes.guess_type(filename or "")[0]
            or ("application/pdf" if raw.startswith(b"%PDF") else "")
            or "application/octet-stream"
        )
    return raw, mime


def is_text_mime(mime: str) -> bool:
    return mime.startswith("text/") or mime in _TEXT_MIME


def text_of(raw: bytes) -> str:
    """A text file's content, within the one document bound."""
    from .anthropic_documents import check_length

    text = raw.decode("utf-8", errors="replace")
    check_length(len(text))
    return text


def pdf_text_block(name: str, raw: bytes) -> tuple[str, int]:
    """``(text, pages)``: the text layer, one ``[Page n]`` section per page; empty text when the PDF has none."""
    from .anthropic_documents import pdf_text

    pages = pdf_text(raw)
    if not any(p.strip() for p in pages):
        return "", len(pages)
    body = "\n".join(f"[Page {i + 1}]\n{p.strip()}" for i, p in enumerate(pages))
    return f"[file: {name} (PDF, {len(pages)} pages)]\n{body}", len(pages)


def file_parts(name: str, raw: bytes, mime: str, *, vision: bool) -> list[dict]:
    """The chat content parts of one file."""
    if is_text_mime(mime):
        return [
            {
                "type": "text",
                "text": f"[file: {name}]\n{text_of(raw)}",
            }
        ]
    if mime == "application/pdf":
        text, pages = pdf_text_block(name, raw)
        if not vision:
            if not text:
                raise HTTPException(
                    400,
                    f"{name}: image-only PDF (no text layer); this model cannot read page images, "
                    "use a vision model",
                )
            return [{"type": "text", "text": text}]
        from .anthropic_documents import pdf_images

        parts: list[dict] = [{"type": "text", "text": text}] if text else []
        for block in pdf_images(raw, MAX_PAGE_IMAGES):
            if block["type"] == "text":
                parts.append({"type": "text", "text": block["text"]})
            else:
                src = block["source"]
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{src['media_type']};base64,{src['data']}"
                        },
                    }
                )
        if pages > MAX_PAGE_IMAGES:
            parts.append(
                {
                    "type": "text",
                    "text": f"[{name}: pages {MAX_PAGE_IMAGES + 1}-{pages} are given as text only]",
                }
            )
        return parts
    raise HTTPException(
        400,
        f"{name}: unsupported file type {mime}; send a PDF or a text file "
        "(images go in an image_url part)",
    )


def has_file_parts(messages) -> bool:
    return any(
        isinstance(m.content, list)
        and any(isinstance(p, dict) and p.get("type") == "file" for p in m.content)
        for m in messages
    )


def expand_chat_files(messages, *, vision: bool) -> None:
    """Replace every ``file`` content part of ``messages`` (ChatMessage objects) with its text / image parts."""
    for m in messages:
        if not isinstance(m.content, list):
            continue
        out: list = []
        for p in m.content:
            if not (isinstance(p, dict) and p.get("type") == "file"):
                out.append(p)
                continue
            f = p.get("file") or {}
            name = f.get("filename") or "file"
            data = f.get("file_data")
            if not isinstance(data, str) or not data:
                raise HTTPException(
                    400, "file part needs file_data (a data URL) or a known file_id"
                )
            raw, mime = decode_file_data(data, f.get("filename"))
            out.extend(file_parts(name, raw, mime, vision=vision))
        m.content = out
