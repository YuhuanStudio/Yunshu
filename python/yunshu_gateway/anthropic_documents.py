"""Bounded document ingestion and source-checked Anthropic citation round trips.

PDFs expose their text layer and page images to vision models. Image-only PDFs
require a vision model instead of silently sending base64 to a text model. Citation markers are accepted only for
exact, in-range source spans, and are translated to the public citation schema.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

_MAX_BYTES = 32 * 1024 * 1024
# The text of one document, on every route: a resource bound above any context window. Whether it fits the model is
# the context check's answer, which carries the exact token counts.
_MAX_CHARS = 8 * 1024 * 1024
_MARK = re.compile(r"\[\[cite:(\d+):(\d+):(\d+)\]\]")


@dataclass
class Document:
    index: int
    title: str | None
    text: str
    kind: str
    spans: list[tuple[int, int]]
    enabled: bool
    images: list[dict] = field(default_factory=list)

    def citation(self, start, end):
        if not (0 <= start < end <= len(self.text)):
            raise HTTPException(502, "Model returned an out-of-range citation")
        base = {
            "document_index": self.index,
            "document_title": self.title,
            "cited_text": self.text[start:end],
        }
        if self.kind == "text":
            return {
                **base,
                "type": "char_location",
                "start_char_index": start,
                "end_char_index": end,
            }
        matching = [i for i, (a, b) in enumerate(self.spans) if a < end and b > start]
        if not matching:
            raise HTTPException(502, "Citation does not cover document content")
        if self.kind == "pdf":
            return {
                **base,
                "type": "page_location",
                "start_page_number": matching[0] + 1,
                "end_page_number": matching[-1] + 2,
            }
        return {
            **base,
            "type": "content_block_location",
            "start_block_index": matching[0],
            "end_block_index": matching[-1] + 1,
        }


_WORKER = str(Path(__file__).with_name("pdf_worker.py"))
# one child process per document: its wall time, its memory, and how many run at once
_WALL_S = 30.0
_MEMORY_BYTES = 2 * 1024**3
_slots = threading.BoundedSemaphore(2)


class PdfError(Exception):
    """The PDF could not be processed: ``status`` 400 unreadable, 413 past a limit, 503 try again."""

    status = 400


class PdfLimitError(PdfError):
    status = 413


class PdfBusyError(PdfError):
    status = 503


_RETRY_AFTER_S = 5


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def run_pdf_worker(mode, data, max_pages, limit, wall=None):
    wall = _WALL_S if wall is None else min(wall, _WALL_S)
    # a caller on the event loop must not sit waiting for a slot: every stream would stop with it
    if _on_event_loop():
        got = _slots.acquire(blocking=False)
    else:
        got = _slots.acquire(timeout=wall)
    if not got:
        raise PdfBusyError("too many documents are being processed, try again")
    try:
        args = [mode, str(max_pages), str(limit), str(_MEMORY_BYTES), str(wall)]
        done = subprocess.run(  # kills the child when the time is up
            [sys.executable, "-I", _WORKER, *args],
            input=bytes(data),
            capture_output=True,
            timeout=wall,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PdfLimitError("processing took too long") from exc
    finally:
        _slots.release()
    if done.returncode != 0:
        raise PdfLimitError("processing needed too much memory or time")
    out = json.loads(done.stdout)
    if "error" in out:
        raise PdfError(out["error"])
    return out


def _http_error(what: str, exc: PdfError) -> HTTPException:
    headers = {"Retry-After": str(_RETRY_AFTER_S)} if exc.status == 503 else None
    return HTTPException(exc.status, f"{what}: {exc}", headers=headers)


def check_length(chars: int) -> None:
    if chars > _MAX_CHARS:
        raise HTTPException(
            413, f"Extracted document exceeds {_MAX_CHARS} characters of text"
        )


def pdf_text(data):
    """The text of each page. A document past the bound is a 413, never a silent cut."""
    try:
        out = run_pdf_worker("text", data, 100, _MAX_CHARS)
        if out["page_count"] > 100:
            raise PdfError("PDF must contain at most 100 pages")
    except PdfError as exc:
        raise _http_error("Cannot read PDF", exc) from exc
    check_length(sum(map(len, out["pages"])))
    return out["pages"]


def pdf_images(data, max_pages=None):
    try:
        out = run_pdf_worker("render", data, max_pages or 100, _MAX_BYTES)
    except PdfError as exc:
        raise _http_error("Cannot render PDF", exc) from exc
    if out.get("too_large"):
        raise HTTPException(413, "Rendered PDF images exceed 32 MiB")
    images = []
    for number, png in enumerate(out["images"], 1):
        images.append({"type": "text", "text": f"[PDF page {number}]"})
        source = {"type": "base64", "media_type": "image/png", "data": png}
        images.append({"type": "image", "source": source})
    return images


async def read_document(block, index, render_pdf_images=False):
    source = block.get("source") or {}
    kind = source.get("type")
    media = source.get("media_type")
    images = []
    if kind == "url":
        import tempfile

        from yunshu_engine import netguard

        with tempfile.TemporaryDirectory(prefix="yunshu_document_") as directory:
            path = Path(directory) / "document.pdf"
            await netguard.download_to_file(
                source.get("url", ""),
                str(path),
                max_bytes=_MAX_BYTES,
                timeout=30,
                allow_private=False,
            )
            data = path.read_bytes()
        kind, media = "base64", "application/pdf"
    elif kind == "base64":
        encoded = source.get("data") or ""
        if not isinstance(encoded, str) or len(encoded) > (_MAX_BYTES * 4 // 3 + 4):
            raise HTTPException(413, "Document exceeds 32 MiB")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, "Invalid document base64") from exc
    if kind == "text" and media == "text/plain":
        parts, doc_kind = [source.get("data", "")], "text"
    elif kind == "content":
        content = source.get("content", [])
        if isinstance(content, str):
            parts = [content]
        elif isinstance(content, list) and all(
            isinstance(p, dict) and p.get("type") in ("text", "image") for p in content
        ):
            parts = [
                p.get("text", "") if p.get("type") == "text" else "" for p in content
            ]
            images = [p for p in content if p.get("type") == "image"]
        else:
            raise HTTPException(400, "Document content supports text and image blocks")
        doc_kind = "content"
    elif kind == "base64" and media == "application/pdf":
        parts, doc_kind = await asyncio.to_thread(pdf_text, data), "pdf"
        if render_pdf_images:
            images = await asyncio.to_thread(pdf_images, data)
        elif not any(p.strip() for p in parts):
            raise HTTPException(400, "Image-only PDF requires a vision model")
    else:
        raise HTTPException(
            400, "Unsupported document source; use text/plain, PDF, or text content"
        )
    if not all(isinstance(p, str) for p in parts):
        raise HTTPException(400, "Document text must be a string")
    text, spans = "", []
    for part in parts:
        start = len(text)
        text += part
        spans.append((start, len(text)))
        check_length(len(text))
    return Document(
        index,
        block.get("title"),
        text,
        doc_kind,
        spans,
        bool((block.get("citations") or {}).get("enabled")),
        images,
    )


def attach_citations(content, documents):
    out = []
    for block in content:
        if block.get("type") != "text":
            out.append(block)
            continue
        text = block.get("text", "")
        cursor = 0
        for match in _MARK.finditer(text):
            index, start, end = map(int, match.groups())
            if index >= len(documents) or not documents[index].enabled:
                raise HTTPException(
                    502, "Model referenced an unavailable citation source"
                )
            citation = documents[index].citation(start, end)
            span = text[cursor : match.start()]
            if span:
                out.append(
                    {
                        **block,
                        "type": "text",
                        "text": span,
                        "citations": [*(block.get("citations") or []), citation],
                    }
                )
            elif out and out[-1].get("type") == "text":
                out[-1].setdefault("citations", []).append(citation)
            else:
                raise HTTPException(502, "Citation has no preceding response text")
            cursor = match.end()
        if cursor < len(text) or cursor == 0:
            out.append({**block, "text": text[cursor:]})
    return out


def has_documents(value):
    if isinstance(value, list):
        return any(has_documents(v) for v in value)
    if isinstance(value, dict):
        return value.get("type") == "document" or has_documents(value.get("content"))
    return False


async def prepare_documents(req, render_pdf_images=False):
    from .wire.parsers.anthropic import AnthropicMessage

    docs = []

    async def render(blocks):
        out = []
        for block in blocks:
            if not isinstance(block, dict):
                out.append(block)
                continue
            if block.get("type") == "tool_result" and isinstance(
                block.get("content"), list
            ):
                out.append({**block, "content": await render(block["content"])})
                continue
            if block.get("type") != "document":
                out.append(block)
                continue
            try:
                doc = await read_document(block, len(docs), render_pdf_images)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(400, f"Cannot load document: {exc}") from exc
            docs.append(doc)
            text = f"[Document {doc.index}, title={json.dumps(doc.title)}, context={json.dumps(block.get('context'))}]\n{doc.text}"
            if doc.enabled and doc.text:
                text += f"\nTo cite this source, append [[cite:{doc.index}:START:END]] to the relevant statement. START and END are exact zero-based character offsets in the document text, end exclusive."
            out.append({"type": "text", "text": text})
            out.extend(doc.images)
            out.append(
                {
                    "type": "text",
                    "text": f"[End document {doc.index}]",
                    **(
                        {"cache_control": block["cache_control"]}
                        if "cache_control" in block
                        else {}
                    ),
                }
            )
        return out

    messages = [
        AnthropicMessage(
            role=m.role,
            content=await render(m.content)
            if isinstance(m.content, list)
            else m.content,
        )
        for m in req.messages
    ]
    return req.model_copy(update={"messages": messages}), docs


async def create_documents(req, request, inner):
    registry = request.app.state.registry
    from .wire.anthropic_dialect import resolve_engine as _resolve_engine

    vision = bool(getattr(registry.get_engine(), "has_vision", False))
    if registry.get_engine() is None and registry.model_manager is not None:
        engine = await _resolve_engine(registry, req.model)
        vision = bool(getattr(engine, "has_vision", False))
    adapted, docs = await prepare_documents(req, vision)
    if req.stream and not any(d.enabled for d in docs):
        # No citation to attach: stream the generation as it happens.
        return await inner(adapted, request)
    if req.stream:
        response = await inner(adapted, request)
        if isinstance(response, StreamingResponse):
            return StreamingResponse(
                stream_citations(response, docs),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        # Non-stream error responses retain their HTTP status.
        if response.status_code != 200:
            return response
    else:
        response = None
    adapted = adapted.model_copy(update={"stream": False})
    response = response or await inner(adapted, request)
    if response.status_code != 200:
        return response
    body = json.loads(response.body)
    body["content"] = attach_citations(body.get("content", []), docs)
    if not req.stream:
        return JSONResponse(body)
    return StreamingResponse(replay(body), media_type="text/event-stream")


async def replay(body):
    def event(kind, **data):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data}, ensure_ascii=False)}\n\n"

    yield event(
        "message_start",
        message={
            **body,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            **({"stop_details": None} if "stop_details" in body else {}),
            "usage": {**body["usage"], "output_tokens": 0},
        },
    )
    for index, block in enumerate(body["content"]):
        kind = block["type"]
        initial = dict(block)
        if kind == "text":
            initial.update(text="", citations=[])
        elif kind == "tool_use":
            initial["input"] = {}
        elif kind == "thinking":
            initial.update(thinking="", signature="")
        yield event("content_block_start", index=index, content_block=initial)
        if kind == "text":
            yield event(
                "content_block_delta",
                index=index,
                delta={"type": "text_delta", "text": block["text"]},
            )
            for citation in block.get("citations", []):
                yield event(
                    "content_block_delta",
                    index=index,
                    delta={"type": "citations_delta", "citation": citation},
                )
        elif kind == "tool_use":
            yield event(
                "content_block_delta",
                index=index,
                delta={
                    "type": "input_json_delta",
                    "partial_json": json.dumps(block["input"]),
                },
            )
        elif kind == "thinking":
            yield event(
                "content_block_delta",
                index=index,
                delta={"type": "thinking_delta", "thinking": block["thinking"]},
            )
            yield event(
                "content_block_delta",
                index=index,
                delta={
                    "type": "signature_delta",
                    "signature": block.get("signature", ""),
                },
            )
        yield event("content_block_stop", index=index)
    yield event(
        "message_delta",
        delta={
            "stop_reason": body["stop_reason"],
            "stop_sequence": body.get("stop_sequence"),
            **(
                {"stop_details": body["stop_details"]} if "stop_details" in body else {}
            ),
        },
        usage=body["usage"],
    )
    yield event("message_stop")


async def stream_citations(response, documents):
    """Strip split source markers while forwarding text before generation ends."""
    from yunshu_engine.sse_frames import iter_json_events

    buffers, has_text = {}, set()

    def event(data):
        return (
            f"event: {data['type']}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        )

    def drain(index, final=False):
        text = buffers.get(index, "")
        out = []
        while text:
            match = _MARK.search(text)
            if match:
                prefix = text[: match.start()]
                if prefix:
                    out.append({"type": "text_delta", "text": prefix})
                    has_text.add(index)
                doc, start, end = map(int, match.groups())
                if doc >= len(documents) or not documents[doc].enabled:
                    raise HTTPException(
                        502, "Model referenced an unavailable citation source"
                    )
                if index not in has_text:
                    raise HTTPException(502, "Citation has no preceding response text")
                out.append(
                    {
                        "type": "citations_delta",
                        "citation": documents[doc].citation(start, end),
                    }
                )
                text = text[match.end() :]
                continue
            # Retain only a possible marker suffix, bounded even for bad model output.
            cut = len(text)
            for pos in range(len(text)):
                suffix = text[pos:]
                if "[[cite:".startswith(suffix) or re.fullmatch(
                    r"\[\[cite:[0-9:]*\]?", suffix
                ):
                    cut = pos
                    break
            if final:
                if cut < len(text) and text[cut:].startswith("[[cite:"):
                    raise HTTPException(502, "Model returned an incomplete citation")
                cut = len(text)
            if len(text) - cut > 128:
                raise HTTPException(502, "Model returned an oversized citation marker")
            if cut:
                out.append({"type": "text_delta", "text": text[:cut]})
                has_text.add(index)
            text = text[cut:]
            break
        buffers[index] = text
        return [
            {"type": "content_block_delta", "index": index, "delta": d} for d in out
        ]

    try:
        async for kind, data in iter_json_events(
            response.body_iterator, dicts_only=True
        ):
            if kind == "__comment__":
                yield data + "\n\n"
                continue
            index = data.get("index")
            if (
                kind == "content_block_delta"
                and data.get("delta", {}).get("type") == "text_delta"
            ):
                buffers[index] = buffers.get(index, "") + data["delta"]["text"]
                for translated in drain(index):
                    yield event(translated)
            else:
                if kind == "content_block_stop":
                    for translated in drain(index, final=True):
                        yield event(translated)
                yield event(data)
    except HTTPException as exc:
        yield event(
            {"type": "error", "error": {"type": "api_error", "message": exc.detail}}
        )
    finally:
        close = getattr(response.body_iterator, "aclose", None)
        if close:
            await close()
