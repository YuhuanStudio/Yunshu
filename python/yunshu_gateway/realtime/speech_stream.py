"""A reply spoken while it is still being written: visible text in, pieces a voice can say out.

``SentenceFeed`` takes the reply's text deltas and releases a piece at the end of a sentence (the first one also
at a clause, once it is long enough to sound natural), for Latin, Chinese and Japanese punctuation. Pieces that
pile up behind a slow voice are handed over together, so it sees as much text as is already there. A piece is
never cut inside a fenced code block or a thinking block. ``speakable`` is what of a piece the voice says: no
thinking, no code blocks, no markdown signs, no URLs. The pieces concatenate to the reply; the transcript
deltas go out as the text is generated, so they are never behind the sound.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

_ALWAYS = "。！？…\n!?"  # ends a sentence by itself
_CLAUSE = "，、；："  # ends a clause; the ASCII ones need a space after them
_CLOSERS = "」』”’\"')）】*_"
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e"}
)

_THINK = re.compile(r"<think[^>]*>.*?(?:</think>|\Z)|^.*?</think>", re.S)
_FENCE = re.compile(r"(```|~~~).*?(?:\1|\Z)", re.S)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_LINE_MARK = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+|\d{1,3}[.)]\s+)", re.M)
_SIGNS = re.compile(r"\*{1,3}|_{2,3}|~~|`|^\s*\|?[-:| ]{3,}\|?\s*$|\|", re.M)


def speakable(text: str) -> str:
    """What a voice says of ``text``; "" when there is nothing to say."""
    text = _FENCE.sub(" ", _THINK.sub("", text))
    text = _URL.sub("", _LINK.sub(r"\1", text))
    text = _SIGNS.sub("", _LINE_MARK.sub("", text))
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text if any(c.isalnum() for c in text) else ""


def _weight(text: str) -> int:
    """Rough spoken length: an ideograph or kana counts as three Latin characters."""
    said = speakable(text)
    return sum(3 if "぀" <= c <= "鿿" else 1 for c in said)


def _unfinished(text: str) -> bool:
    """Inside a fenced block or a thinking block that has not closed."""
    return (
        text.count("```") % 2 == 1
        or text.count("~~~") % 2 == 1
        or text.count("<think") > text.count("</think>")
    )


def _ends_here(text: str, i: int) -> bool:
    """Whether the full stop at ``i`` ends a sentence: a space follows, and it is no abbreviation or initial."""
    if i + 1 >= len(text) or not (text[i + 1].isspace() or text[i + 1] in _CLOSERS):
        return False
    word = re.search(r"[A-Za-z.]*$", text[:i])
    before = word.group(0).lower() if word else ""
    return not (before in _ABBREVIATIONS or len(before) == 1)


def boundary(text: str, first: bool) -> int:
    """How many characters of ``text`` make the next piece, 0 while none is complete."""
    for i, c in enumerate(text):
        ascii_clause = c in ",;:" and i + 1 < len(text) and text[i + 1] == " "
        if c in _ALWAYS or (c == "." and _ends_here(text, i)):
            least = 8
        elif first and (c in _CLAUSE or ascii_clause):
            least = 30
        else:
            continue
        end = i + 1
        while end < len(text) and text[end] in _CLOSERS:
            end += 1
        if end == len(text) and c != "\n":
            return 0  # a closing quote or bracket may still follow
        piece = text[:end]
        if _weight(piece) >= least and not _unfinished(piece):
            return end
    if _weight(text) > 400 and not _unfinished(text):  # no punctuation at all
        return text.rfind(" ") + 1
    return 0


class SentenceFeed:
    """One reply: ``push`` its visible deltas, ``close`` it, iterate the pieces."""

    def __init__(self) -> None:
        self.started = False  # a first piece is ready: time to start the voice
        self._buffer = ""
        self._ready: asyncio.Queue[str | None] = asyncio.Queue()
        self._ended = False

    def push(self, delta: str) -> None:
        self._buffer += delta
        while end := boundary(self._buffer, first=not self.started):
            self._ready.put_nowait(self._buffer[:end])
            self._buffer = self._buffer[end:]
            self.started = True

    def close(self) -> None:
        if self._ended:
            return
        self._ended = True
        if self._buffer:
            self._ready.put_nowait(self._buffer)
            self._buffer = ""
            self.started = True
        self._ready.put_nowait(None)

    async def pieces(self) -> AsyncIterator[str]:
        """Each piece in order; the first alone, later ones joined with whatever else is already waiting."""
        first = True
        done = False
        while not done:
            piece = await self._ready.get()
            if piece is None:
                return
            while not first and not self._ready.empty():
                more = self._ready.get_nowait()
                if more is None:
                    done = True
                    break
                piece += more
            first = False
            yield piece
