"""PDF work runs in a child process with a wall limit, a memory limit and early output limits."""

import io
import json
import subprocess
import sys

import pytest
from fastapi import HTTPException

pypdf = pytest.importorskip("pypdf")

from yunshu_gateway import anthropic_documents as docs  # noqa: E402


def _pdf(pages: int, lines: int = 1) -> bytes:
    """``pages`` pages that all share one compressed text stream of ``lines`` lines."""
    from pypdf.generic import DictionaryObject, NameObject, StreamObject

    writer = pypdf.PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    stream = StreamObject()
    stream.set_data(b"BT /F1 9 Tf 10 10 Td " + b"(hello world) Tj " * lines + b"ET")
    shared = writer._add_object(stream.flate_encode())
    ref = writer._add_object(font)
    for _ in range(pages):
        page = writer.add_blank_page(200, 200)
        page[NameObject("/Contents")] = shared
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): ref})}
        )
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_an_ordinary_document_reads_and_renders():
    data = _pdf(2)
    assert [p.strip() for p in docs.pdf_text(data)] == ["hello world"] * 2
    pytest.importorskip("pypdfium2")
    assert [b["type"] for b in docs.pdf_images(data)] == ["text", "image"] * 2


def test_extraction_stops_at_the_text_limit(monkeypatch):
    monkeypatch.setattr(docs, "_MAX_CHARS", 20_000)
    out = docs.run_pdf_worker("text", _pdf(100, lines=500), 100, 20_000)
    assert 20_000 < sum(map(len, out["pages"])) < 40_000
    with pytest.raises(HTTPException) as err:
        docs.pdf_text(_pdf(100, lines=500))
    assert err.value.status_code == 413


def test_a_document_past_the_wall_limit_is_killed(monkeypatch, tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text("import time; time.sleep(60)")
    monkeypatch.setattr(docs, "_WORKER", str(slow))
    monkeypatch.setattr(docs, "_WALL_S", 0.5)
    with pytest.raises(HTTPException) as err:
        docs.pdf_text(b"%PDF")
    assert err.value.status_code == 413 and "too long" in err.value.detail


def test_the_worker_ends_itself_past_its_memory_limit():
    args = [
        "text",
        "100",
        "1000000",
        str(1024**2),
        "30",
    ]  # less than the interpreter itself
    done = subprocess.run(
        [sys.executable, "-I", docs._WORKER, *args],
        input=_pdf(100, lines=2000),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 77


def test_page_limit_and_bad_input_are_client_errors():
    for data in (_pdf(101), b"not a pdf"):
        with pytest.raises(HTTPException) as err:
            docs.pdf_text(data)
        assert err.value.status_code == 400
    assert json.dumps(err.value.detail)
