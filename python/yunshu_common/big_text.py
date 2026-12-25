"""Requests with pictures in them, without holding up everybody else.

A picture of 20 MB is one JSON string of 26 million characters. ``json.loads``, ``json.dumps``, a search for a marker and
``b64decode`` each go through it in one call that keeps the interpreter lock for 10 to 40 ms, on whatever thread it runs, and
no stream gets a token out in that time. Here such a string is found by its quotes, and the rest of the work is done on what
is left; what has to read all of it does so in short pieces or in a hash, which gives the lock back.

Small requests go through the plain calls: nothing here does anything below ``BODY_MIN`` bytes or ``STRING_MIN`` characters.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import secrets
from collections.abc import Callable
from typing import Any

STRING_MIN = 32 << 10  # characters: from here a string is hashed instead of written out
BODY_MIN = 256 << 10  # bytes: a smaller body is parsed as it is (under 0.2 ms)
_WINDOW = STRING_MIN // 2
_THREAD_MIN = (
    1 << 20
)  # characters: hashing less takes under 0.5 ms and stays where it is
_PIECE = 1 << 20  # base64 characters decoded in one call, a multiple of 4 (0.7 ms)

# Stands for a long string in a compacted value. Random per process, so no request can contain it: a request that spells out
# the hash of someone's picture is not that picture's request.
_MARK = "\0" + secrets.token_hex(16)


# ── values ─────────────────────────────────────────────────────────────────────────────────


def big_characters(value: Any) -> int:
    """Characters in the long strings of a JSON value."""
    total = 0
    todo: list[Any] = [[value]]
    for node in todo:  # grows meanwhile
        for v in node.values() if isinstance(node, dict) else node:
            if isinstance(v, str):
                if len(v) >= STRING_MIN:
                    total += len(v)
            elif isinstance(v, (dict, list, tuple)):
                todo.append(v)
    return total


def _each_long(value: Any, change: Callable[[str], Any]) -> Any:
    """A copy of a JSON value with ``change`` applied to its long strings."""
    if isinstance(value, str):
        return change(value) if len(value) >= STRING_MIN else value
    if isinstance(value, dict):
        return {k: _each_long(v, change) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_each_long(v, change) for v in value]
    return value


def compact(value: Any, memo: dict | None = None) -> Any:
    """``value`` with every long string replaced by its digest: equal exactly when the values are, and cheap to write out.
    The same object when there is none. For keys that live in this process. ``memo`` (keep it no longer than the value)
    remembers the digests, for a value that is asked about more than once."""
    if not big_characters(value):
        return value
    known: dict[int, tuple[str, dict]] = {} if memo is None else memo

    def digest(text: str) -> dict:
        entry = known.get(id(text))
        if entry is None:
            name = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
            # with the string itself, or its id could become another string's
            entry = known[id(text)] = (text, {_MARK: name})
        return entry[1]

    try:
        return _each_long(value, digest)
    except RecursionError:
        return value


async def compacted(value: Any, memo: dict | None = None) -> Any:
    """``compact`` for the event loop: a lot of text is hashed in a thread."""
    if big_characters(value) < _THREAD_MIN:
        return compact(value, memo)
    return await asyncio.to_thread(compact, value, memo)


def json_size(value: Any) -> int:
    """About the bytes of ``value`` as compact JSON: what is escaped inside a long string is not counted."""
    size = 0

    def count(text: str) -> str:
        nonlocal size
        size += (
            len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))
        )
        return ""

    text = json.dumps(
        _each_long(value, count),
        default=str,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return size + len(text.encode())


# ── base64 ─────────────────────────────────────────────────────────────────────────────────


def decode_base64(data: str | bytes) -> bytes:
    """``base64.b64decode(data)``, a long one in pieces, so that a thread doing it lets others run in between."""
    if len(data) <= _PIECE:
        return base64.b64decode(data)
    last = (len(data) - 1) // _PIECE * _PIECE
    try:
        # a pad character before the end, a line break or anything else outside the alphabet: decoded in one go, as ever
        if data.find("=" if isinstance(data, str) else b"=", 0, last) < 0:  # type: ignore[arg-type]
            return b"".join(
                binascii.a2b_base64(data[i : i + _PIECE], strict_mode=True)
                for i in range(0, len(data), _PIECE)
            )
    except ValueError:  # binascii.Error is one
        pass
    return base64.b64decode(data)


# ── bodies ─────────────────────────────────────────────────────────────────────────────────


class Outline:
    """A JSON body and what is left of it without its long plain strings.

    Taken out are runs between two quotes with neither a quote nor a backslash in them, in printable ASCII: base64, mostly.
    ``skeleton`` has a short name in the place of each. A search for something that starts with a quote or a backslash finds
    in the skeleton what it finds in the body."""

    __slots__ = ("raw", "skeleton", "_spans", "_texts")

    def __init__(self, raw: bytes) -> None:
        self.raw = self.skeleton = raw
        self._spans: dict[str, tuple[int, int]] = {}
        if len(raw) >= BODY_MIN and (spans := _plain_runs(raw)):
            self._texts: dict[str, str] = {}
            tag = secrets.token_hex(16)  # not in the body
            parts, at = [], 0
            for i, (start, end) in enumerate(spans):
                name = f"{tag}-{i}"
                self._spans[name] = (start, end)
                parts += [raw[at:start], name.encode()]
                at = end
            self.skeleton = b"".join([*parts, raw[at:]])

    def light(self) -> Any:
        """The body parsed, with names for the long strings (``json.loads`` errors as they come)."""
        return json.loads(self.skeleton)

    def parse(self) -> Any:
        """What ``json.loads(raw)`` returns or raises; a new value on every call."""
        if not self._spans:
            return json.loads(self.raw)
        try:
            tree = [json.loads(self.skeleton)]
        except ValueError:
            return json.loads(self.raw)  # the error with its place in the body
        found = 0
        todo: list[Any] = [tree]
        while todo:
            node = todo.pop()
            for k, v in node.items() if isinstance(node, dict) else enumerate(node):
                if isinstance(v, str):
                    if v in self._spans:
                        node[k] = self._text(v)
                        found += 1
                elif isinstance(v, (dict, list)):
                    todo.append(v)
        if found != len(
            self._spans
        ):  # as an object's key, or under a key that stands twice
            return json.loads(self.raw)
        return tree[0]

    def _text(self, name: str) -> str:
        text = self._texts.get(name)
        if text is None:
            start, end = self._spans[name]
            text = self._texts[name] = str(memoryview(self.raw)[start:end], "ascii")
        return text


def _plain_runs(raw: bytes) -> list[tuple[int, int]]:
    import numpy as np

    runs, at, size = [], 0, len(raw)
    while at < size:
        if raw.find(b'"', at, at + _WINDOW) >= 0:
            at += _WINDOW
            continue
        start = raw.rfind(b'"', 0, at) + 1
        end = raw.find(b'"', at)
        if end < 0:
            break
        # the opening quote must be one, not an escaped quote inside a string
        if start > 1 and raw[start - 2] != 0x5C and raw.find(b"\\", start, end) < 0:
            view = np.frombuffer(raw, np.uint8, end - start, start)
            if view.min() >= 0x20 and view.max() < 0x80:
                runs.append((start, end))
        at = end + 1
    return runs


def dump_body(value: Any) -> bytes:
    """``json.dumps(value).encode()``, long plain strings copied in instead of written out character by character."""
    if big_characters(value) < BODY_MIN:
        return json.dumps(value).encode()
    import numpy as np

    tag = secrets.token_hex(16)
    texts: list[bytes] = []

    def name(text: str) -> str:
        if not text.isascii() or '"' in text or "\\" in text:
            return text
        data = text.encode()
        view = np.frombuffer(data, np.uint8)
        if view.min() < 0x20 or view.max() == 0x7F:
            return text
        texts.append(data)
        return f"{tag}-{len(texts) - 1}-"

    head, *rest = (
        json.dumps(_each_long(value, name)).encode().split(tag.encode() + b"-")
    )
    parts = [head]
    for piece in rest:  # each starts with "<number>-"
        number, _, after = piece.partition(b"-")
        parts += [texts[int(number)], after]
    return b"".join(parts)
