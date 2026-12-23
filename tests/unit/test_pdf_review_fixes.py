"""Owner-password PDFs open, long documents are refused rather than cut, a busy server says so with 503, the
child ends itself without its parent, and Responses input files are parsed off the event loop."""

import asyncio
import base64
import io
import subprocess
import sys
import threading
import time

import pytest
from fastapi import HTTPException

pypdf = pytest.importorskip("pypdf")

from test_pdf_worker_limits import _pdf  # noqa: E402

from yunshu_gateway import anthropic_documents as docs  # noqa: E402
from yunshu_gateway import file_ingest  # noqa: E402
from yunshu_gateway.wire.parsers import responses_messages as rm  # noqa: E402


def _encrypted(user: str) -> bytes:
    writer = pypdf.PdfWriter(io.BytesIO(_pdf(1)))
    writer.encrypt(user_password=user, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_an_owner_password_alone_does_not_refuse():
    assert [p.strip() for p in docs.pdf_text(_encrypted(""))] == ["hello world"]
    with pytest.raises(HTTPException) as err:
        docs.pdf_text(_encrypted("secret"))
    assert err.value.status_code == 400


def test_a_long_document_is_refused_not_cut(monkeypatch):
    monkeypatch.setattr(docs, "_MAX_CHARS", 1000)
    with pytest.raises(HTTPException) as err:
        file_ingest.pdf_text_block("a.pdf", _pdf(100, lines=50))
    assert err.value.status_code == 413
    assert file_ingest.pdf_text_block("a.pdf", _pdf(1))[1] == 1


def test_every_route_has_the_same_bound(monkeypatch):
    assert docs._MAX_CHARS == 8 * 1024 * 1024
    monkeypatch.setattr(docs, "_MAX_CHARS", 100)
    big = b"x" * 101
    url = "data:text/plain;base64," + base64.b64encode(big).decode()
    calls = [
        lambda: file_ingest.file_parts("a.txt", big, "text/plain", vision=False),
        lambda: rm.input_file_text({"type": "input_file", "file_data": url}),
        lambda: asyncio.run(
            docs.read_document(
                {
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": big.decode(),
                    }
                },
                0,
            )
        ),
    ]
    for call in calls:
        with pytest.raises(HTTPException) as err:
            call()
        assert err.value.status_code == 413


def _hold_every_slot():
    taken = 0
    while docs._slots.acquire(blocking=False):
        taken += 1
    return taken


def test_busy_is_503_with_retry_after_and_never_blocks_the_loop(monkeypatch):
    monkeypatch.setattr(docs, "_WALL_S", 0.2)
    taken = _hold_every_slot()
    try:

        async def on_loop():
            monkeypatch.setattr(docs, "_WALL_S", 30.0)
            start = time.monotonic()
            with pytest.raises(HTTPException) as err:
                docs.pdf_text(_pdf(1))
            assert (
                time.monotonic() - start < 10
            )  # the wall it must not wait for is 30 s
            return err.value

        err = asyncio.run(on_loop())
        assert err.status_code == 503 and err.headers["Retry-After"]
    finally:
        for _ in range(taken):
            docs._slots.release()


def test_the_child_ends_at_its_deadline_without_a_parent_to_kill_it():
    args = ["text", "100", "100000000", str(2 * 1024**3), "0.0"]
    done = subprocess.run(
        [sys.executable, "-I", docs._WORKER, *args],
        input=_pdf(100, lines=3000),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 78


def _input(data: bytes):
    url = "data:application/pdf;base64," + base64.b64encode(data).decode()
    return [
        {
            "role": "user",
            "content": [{"type": "input_file", "filename": "a.pdf", "file_data": url}],
        }
    ]


def test_responses_input_is_parsed_once_off_the_loop(monkeypatch):
    threads = []
    real = file_ingest.pdf_text_block

    def recorded(*a, **kw):
        threads.append(threading.current_thread())
        return real(*a, **kw)

    monkeypatch.setattr(file_ingest, "pdf_text_block", recorded)
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    items = _input(_pdf(1))
    typed = ResponsesRequest(model="m", input=items).input

    async def request():
        await rm.extract_input_files(typed)
        await rm.extract_input_files(items)
        return [rm.extract_input_text(items[0]["content"]) for _ in range(3)]

    texts = asyncio.run(request())
    assert all("hello world" in t for t in texts)
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


def test_responses_busy_reaches_the_client(monkeypatch):
    def busy(*a, **kw):
        raise HTTPException(503, "busy", headers={"Retry-After": "5"})

    monkeypatch.setattr(file_ingest, "pdf_text_block", busy)
    with pytest.raises(HTTPException) as err:
        asyncio.run(rm.extract_input_files(_input(_pdf(1))))
    assert err.value.status_code == 503
