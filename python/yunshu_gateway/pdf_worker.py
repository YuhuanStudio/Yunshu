"""PDF text extraction and rendering in a child process, so a hostile file costs one bounded process.

Run by path with ``python -I``: it imports only the PDF libraries. The request is the PDF on stdin and
``mode max_pages limit memory_bytes wall_seconds`` as arguments; the answer is one JSON object on stdout.
The child watches its own limits too, so it ends even when the parent that would have killed it is gone.
"""

from __future__ import annotations

import base64
import io
import json
import os
import resource
import sys
import threading
import time


def _watch(limit: int, wall: float) -> None:
    unit = (
        1 if sys.platform == "darwin" else 1024
    )  # ru_maxrss: bytes there, KiB on Linux

    parent = os.getppid()
    deadline = time.monotonic() + wall
    # the kernel's own backstop, for a parser that never lets the watching thread run
    cpu = int(wall) + 5
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))

    def watch() -> None:
        while resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit < limit:
            if time.monotonic() > deadline or os.getppid() != parent or parent == 1:
                os._exit(78)
            time.sleep(0.02)
        os._exit(77)

    threading.Thread(target=watch, daemon=True).start()


def text(data: bytes, max_pages: int, max_chars: int) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    # an owner password alone (print or copy restrictions) opens with the empty user password
    if reader.is_encrypted and not reader.decrypt(""):
        return {"error": "PDF needs a password"}
    pages, total = [], 0
    for index, page in enumerate(reader.pages):
        if index >= max_pages:
            break
        pages.append(page.extract_text() or "")
        total += len(pages[-1])
        if total > max_chars:
            break  # enough to say it is too long, or to truncate
    return {"pages": pages, "page_count": len(reader.pages)}


def render(data: bytes, max_pages: int, max_bytes: int) -> dict:
    import pypdfium2 as pdfium

    images, total = [], 0
    with pdfium.PdfDocument(data) as pdf:
        if len(pdf) > 100:
            return {"error": "PDF must contain at most 100 pages"}
        for index in range(min(len(pdf), max_pages)):
            page = pdf[index]
            try:
                scale = min(1.5, 1536 / max(page.get_size()))
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil()
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                    image.close()
                finally:
                    bitmap.close()
            finally:
                page.close()
            total += buffer.tell()
            if total > max_bytes:
                return {"too_large": True}
            images.append(base64.b64encode(buffer.getvalue()).decode())
    return {"images": images}


def main(argv: list[str]) -> None:
    mode, max_pages, limit, memory = argv[0], *map(int, argv[1:4])
    _watch(memory, float(argv[4]))
    data = sys.stdin.buffer.read()
    try:
        out = {"text": text, "render": render}[mode](data, max_pages, limit)
    except Exception as exc:  # noqa: BLE001 - any parser failure is the answer
        out = {"error": str(exc)[:300] or type(exc).__name__}
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
