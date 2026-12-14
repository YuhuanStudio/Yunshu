"""Chat Completions ``{"type": "file"}`` parts: PDF text layer, page images for vision models, a 400 for an
image-only PDF sent to a text model, text files inline, file_id references (route level, generation captured)."""

from __future__ import annotations

import base64
import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import chat

pypdf = pytest.importorskip("pypdf")


def _pdf(text: str | None) -> bytes:
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    if text is not None:
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


@pytest.fixture
def client(monkeypatch):
    seen: dict = {}

    async def front(req, request):
        # the real front does much more; the file step is what is under test
        await chat._ingest_files(request.app.state.registry, request, req)
        from yunshu_gateway.wire.parsers.openai_messages import extract_messages

        return extract_messages(req.messages), None

    async def handle(req, messages, request, json_schema=None):
        seen["messages"] = messages
        from fastapi.responses import JSONResponse

        return JSONResponse({"object": "chat.completion", "choices": []})

    monkeypatch.setattr(chat, "_chat_front", front)
    monkeypatch.setattr(chat, "handle_vlm_chat", handle)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(chat.router, prefix="/v1")
    return TestClient(app), seen


def _body(part: dict) -> dict:
    return {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "summarise"}, part],
            }
        ],
    }


def _pdf_part(raw: bytes) -> dict:
    return {
        "type": "file",
        "file": {"filename": "doc.pdf", "file_data": _data_url(raw, "application/pdf")},
    }


def test_pdf_text_layer_reaches_a_text_model(client, monkeypatch):
    c, seen = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    r = c.post("/v1/chat/completions", json=_body(_pdf_part(_pdf("BLUE"))))
    assert r.status_code == 200, r.text
    content = seen["messages"][0]["content"]
    assert isinstance(content, str)  # text-only parts collapse to one string
    assert "[file: doc.pdf (PDF, 1 pages)]" in content and "BLUE" in content


def test_pdf_pages_become_images_for_a_vision_model(client, monkeypatch):
    pytest.importorskip("pypdfium2")
    c, seen = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(True))
    r = c.post("/v1/chat/completions", json=_body(_pdf_part(_pdf("BLUE"))))
    assert r.status_code == 200, r.text
    content = seen["messages"][0]["content"]
    imgs = [p for p in content if p["type"] == "image_url"]
    assert len(imgs) == 1
    assert imgs[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert any("BLUE" in p.get("text", "") for p in content)


def test_image_only_pdf_to_a_text_model_is_a_400(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    r = c.post("/v1/chat/completions", json=_body(_pdf_part(_pdf(None))))
    assert r.status_code == 400
    assert "image-only PDF" in r.text


def test_text_file_and_bare_base64_pdf(client, monkeypatch):
    c, seen = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    part = {
        "type": "file",
        "file": {
            "filename": "notes.txt",
            "file_data": _data_url(b"hello notes", "text/plain"),
        },
    }
    assert c.post("/v1/chat/completions", json=_body(part)).status_code == 200
    assert "hello notes" in seen["messages"][0]["content"]
    bare = {
        "type": "file",
        "file": {
            "filename": "d.pdf",
            "file_data": base64.b64encode(_pdf("RED")).decode(),
        },
    }
    assert c.post("/v1/chat/completions", json=_body(bare)).status_code == 200
    assert "RED" in seen["messages"][0]["content"]


def test_unsupported_type_and_missing_data_are_400(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    zip_part = {
        "type": "file",
        "file": {"filename": "a.zip", "file_data": _data_url(b"PK", "application/zip")},
    }
    assert c.post("/v1/chat/completions", json=_body(zip_part)).status_code == 400
    empty = {"type": "file", "file": {"filename": "a.pdf"}}
    assert c.post("/v1/chat/completions", json=_body(empty)).status_code == 400


def test_file_id_resolves_through_the_files_store(client, monkeypatch):
    c, seen = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    import yunshu_gateway.file_refs as refs

    raw = _pdf("GREEN")
    monkeypatch.setattr(
        refs,
        "_store_or_error",
        lambda fid: (None, {"filename": "stored.pdf", "mime_type": "application/pdf"}),
    )
    monkeypatch.setattr(
        refs, "_data_url", lambda fid: _data_url(raw, "application/pdf")
    )
    part = {"type": "file", "file": {"file_id": "file-abc"}}
    r = c.post("/v1/chat/completions", json=_body(part))
    assert r.status_code == 200, r.text
    assert "GREEN" in seen["messages"][0]["content"]
    assert "stored.pdf" in seen["messages"][0]["content"]


def _const(v):
    async def f(*a, **k):
        return v

    return f


def test_responses_input_file_pdf_gets_the_text_layer():
    from yunshu_gateway.wire.parsers.responses_messages import extract_input_text

    block = {
        "type": "input_file",
        "filename": "doc.pdf",
        "file_data": _data_url(_pdf("YELLOW"), "application/pdf"),
    }
    out = extract_input_text([{"type": "input_text", "text": "q"}, block])
    assert "YELLOW" in out and "[file: doc.pdf (PDF, 1 pages)]" in out
    scan = {**block, "file_data": _data_url(_pdf(None), "application/pdf")}
    assert "without a text layer" in extract_input_text([scan])


def test_stream_request_gets_the_same_document(client, monkeypatch):
    c, seen = client
    monkeypatch.setattr(chat, "_model_has_vision", _const(False))
    body = {**_body(_pdf_part(_pdf("PINK"))), "stream": True}
    assert c.post("/v1/chat/completions", json=body).status_code == 200
    assert "PINK" in seen["messages"][0]["content"]
