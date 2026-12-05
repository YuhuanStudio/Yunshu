"""The one text/event-stream frame decoder.

Every consumer of SSE bytes this gateway itself produced (the WebSocket bridge, the background-response
replay buffer, the server-tool loops, the tool-reasoning cache) reads frames through ``SSEFramer``;
none of them splits ``\\n\\n`` or ``data:`` lines on its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class Frame:
    event: str | None  # the ``event:`` name, if any
    data: str  # the ``data:`` lines joined with a newline ("" for a comment-only frame)
    comments: list[str]  # ``:`` comment lines, stripped, without the colon
    # the frame exactly as it was on the wire, including its blank-line terminator
    raw: bytes

    def json(self) -> Any:
        """The data parsed as JSON; ``ValueError`` when it is not (``[DONE]`` included)."""
        return json.loads(self.data)


class SSEFramer:
    """Incremental decoder: ``feed(bytes | str)`` -> the complete frames now available."""

    def __init__(self) -> None:
        # CRLF-normalised; only the unterminated tail is kept between feeds
        self._buf = bytearray()
        self.copies = 0  # bytes copied into frames (a linear-cost witness for tests)
        self.scanned = 0  # bytes searched for a frame end

    def feed(self, chunk: bytes | bytearray | str) -> list[Frame]:
        new = chunk.encode() if isinstance(chunk, str) else bytes(chunk)
        lone_lf = new.startswith(b"\n")  # judged on the raw bytes, before CRLF folding
        new = new.replace(b"\r\n", b"\n")
        buf = self._buf
        if buf.endswith(b"\r") and lone_lf:
            del buf[-1:]  # a CRLF split across two feeds
        self.scanned += len(new) + 1
        # a "\n\n" may straddle the old tail and the new bytes
        start = max(0, len(buf) - 1)
        buf += new
        out: list[Frame] = []
        pos = 0
        while True:
            i = buf.find(b"\n\n", max(pos, start))
            if i < 0:
                break
            raw = bytes(buf[pos:i])
            self.copies += len(raw)
            out.append(_decode(raw, raw + b"\n\n"))
            pos = i + 2
        if pos:
            del buf[:pos]  # one shift per feed, not per frame
        return out

    @property
    def pending_len(self) -> int:
        """Size of the unterminated trailing frame, without copying it."""
        return len(self._buf)

    def pending(self) -> bytes:
        """Bytes of an unterminated trailing frame."""
        return bytes(self._buf)

    def finish(self) -> Frame | None:
        """The unterminated trailing frame (kept as is), or None."""
        rest, self._buf = bytes(self._buf), bytearray()
        return _decode(rest, rest) if rest.strip() else None


def _decode(block: bytes, raw: bytes) -> Frame:
    event = None
    data: list[str] = []
    comments: list[str] = []
    for line in block.decode("utf-8", errors="replace").split("\n"):
        if not line:
            continue
        if line.startswith(":"):
            comments.append(line[1:].strip())
            continue
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            event = value.strip()
        elif name == "data":
            data.append(value)
    return Frame(event, "\n".join(data), comments, raw)


async def iter_json_events(body, *, dicts_only: bool = False):
    """Yield ``(name, object)`` for every JSON data frame of an async byte/str iterator; a
    comment-only frame yields ``("__comment__", <block text>)``; a frame whose data is not JSON
    (``[DONE]``) is skipped."""
    framer = SSEFramer()
    async for chunk in body:
        for fr in framer.feed(chunk):
            if not fr.data:
                yield "__comment__", fr.raw.decode("utf-8", "replace").rstrip("\n")
                continue
            try:
                obj = json.loads(fr.data.strip())
            except ValueError:
                continue
            if dicts_only and not isinstance(obj, dict):
                continue
            name = fr.event
            if not name:
                name = obj.get("type", "") if isinstance(obj, dict) else ""
            yield name, obj
