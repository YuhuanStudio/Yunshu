"""A reply spoken while it is still being written: visible text in, pieces a voice can say out.

``SentenceFeed`` takes the reply's text deltas and releases a piece at the end of a sentence (the first one also
at a clause, once it is long enough to sound natural), for Latin, Chinese and Japanese punctuation. Pieces that
pile up behind a slow voice are handed over together, so it sees as much text as is already there. A piece is
never cut inside a fenced code block, a thinking block or a link's text. The buffer is scanned once, forward.
``speakable`` is what of a piece the voice says: no thinking, no code blocks, no markdown signs, no URLs, no
emoji. The pieces concatenate to the reply.

``heard`` is the part of a spoken reply a listener got, from the audio sent for each piece.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

_ALWAYS = "。！？…\n!?"  # ends a sentence by itself
_CLAUSE = "，、；："  # ends a clause; the ASCII ones need a space after them
_CLOSERS = "」』”’\"')）】*_"
_RUN = _CLOSERS + "!?！？。….;"  # what still belongs to the sentence that ended
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st vs etc e.g i.e fig approx u.s u.k a.m p.m inc ltd co gen col mt".split()  # noqa: SIM905
)
# Without any punctuation: spoken length (an ideograph or kana counts 3) after which a piece is cut anyway.
_CJK_RUN, _LATIN_RUN = 120, 400
_LEAST_SENTENCE, _LEAST_CLAUSE = 8, 30

_THINK = re.compile(r"<think[^>]*>.*?(?:</think>|\Z)|^.*?</think>", re.S)
_FENCE = re.compile(r"^[ \t]{0,3}(```|~~~).*?(?:^[ \t]{0,3}\1[^\n]*|\Z)", re.S | re.M)
_LINK = re.compile(r"!?\[([^\]\n]*)\]\([^)\n]*\)")
_URL = re.compile(r"(?:https?://|www\.)[!-~]+")
_LINE_MARK = re.compile(
    r"^[ \t]{0,3}(?:#{1,6}[ \t]+|>[ \t]?|[-*+][ \t]+|\d{1,3}[.)][ \t]+)", re.M
)
_TABLE = re.compile(r"^[ \t]*\|.*$", re.M)
_SIGNS = re.compile(r"(?<![\s\d])\*{1,3}|\*{1,3}(?![\s\d])|_{2,3}|~~|`")
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿⬀-⯿️‍]")


def _cjk(c: str) -> bool:
    return "぀" <= c <= "鿿"


def speakable(text: str) -> str:
    """What a voice says of ``text``; "" when there is nothing to say."""
    text = _FENCE.sub(" ", _THINK.sub("", text))
    text = _URL.sub("", _LINK.sub(r"\1", text))
    text = _TABLE.sub(lambda m: m[0].replace("|", " ").strip(" -:"), text)
    text = _EMOJI.sub("", _SIGNS.sub("", _LINE_MARK.sub("", text)))
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text if any(c.isalnum() for c in text) else ""


class SentenceFeed:
    """One reply: ``push`` its visible deltas, ``close`` it, iterate the pieces.

    ``thinking``: the reply may open inside a thinking block whose opening mark the prompt already carries, so
    nothing is released before ``</think>`` (or ``reasoning_apart``)."""

    def __init__(self, thinking: bool = False) -> None:
        self.started = False  # a first piece is ready: time to start the voice
        self._buffer = ""
        self._ready: asyncio.Queue[str | None] = asyncio.Queue()
        self._ended = False
        self._think = thinking
        self._fence = ""  # the mark that closes the open code block
        self._at = 0  # scanned up to here
        self._weight = 0  # spoken length of the buffer up to _at
        self._run = 0  # spoken length since the last punctuation
        self._cjk = False
        self._bracket = 0

    def reasoning_apart(self) -> None:
        """The engine reports reasoning by itself: the text deltas are the answer."""
        self._think = False

    def push(self, delta: str) -> None:
        self._buffer += delta
        while end := self._scan():
            self._release(end)

    def _release(self, end: int) -> None:
        self._ready.put_nowait(self._buffer[:end])
        self._buffer = self._buffer[end:]
        self._at = self._weight = self._run = self._bracket = 0
        self._cjk = False
        self.started = True

    def _scan(self) -> int:
        """Go on through the buffer; the length of the next piece, 0 while none is complete."""
        text = self._buffer
        n = len(text)
        while (i := self._at) < n:
            if self._think:
                j = text.find("</think>", i)
                if j < 0:
                    self._at = max(i, n - 7)
                    return 0
                self._think = False
                self._at = j + 8
                continue
            c = text[i]
            if i == 0 or text[i - 1] == "\n" or (self._fence and c in "`~"):
                # a fence counts only at the start of a line
                j = i
                while j < min(n, i + 3) and text[j] in " \t":
                    j += 1
                start = text.rfind("\n", 0, i) + 1
                mark = text[j : j + 3]
                if len(mark) < 3 and ("```".startswith(mark) or "~~~".startswith(mark)):
                    if mark and j + len(mark) == n:
                        return 0
                if mark in ("```", "~~~") and not text[start:j].strip():
                    if not self._fence:
                        self._fence = mark
                        self._at = j + 3
                        continue
                    if mark == self._fence:
                        self._fence = ""
                        self._at = j + 3
                        continue
            if self._fence:
                j = text.find("\n", i)
                self._at = n if j < 0 else j + 1
                continue
            if c == "<":
                if "<think".startswith(text[i : i + 6]):
                    if n - i < 6:
                        return 0
                    self._think = True
                    self._at = i + 6
                    continue
            if c == "[":
                self._bracket += 1
            elif c == "]":
                self._bracket = max(0, self._bracket - 1)
            elif c == "\n":
                self._bracket = 0
            if c.isalnum():
                size = 3 if _cjk(c) else 1
                self._cjk = self._cjk or size == 3
                self._weight += size
                self._run += size
            end = self._cut_after(i)
            if end is None:
                return 0  # what follows decides
            if end:
                return end
            self._at = i + 1
        return 0

    def _cut_after(self, i: int) -> int | None:
        """The cut after the character at ``i``: its length, 0 for none, None while the next ones are unknown."""
        text, n, c = self._buffer, len(self._buffer), self._buffer[i]
        ascii_clause = c in ",;:"
        mark = c in _ALWAYS or c in _CLAUSE or c == "." or ascii_clause
        if not mark:
            limit = _CJK_RUN if self._cjk else _LATIN_RUN
            if self._run < limit or self._bracket:
                return 0
            if _cjk(c):
                return i + 1
            return i + 1 if c == " " else 0
        self._run = 0
        if self._bracket:
            return 0
        if ascii_clause or c == ".":
            if i + 1 >= n:
                return None
            if ascii_clause and text[i + 1] != " ":
                return 0
            if c == "." and not (text[i + 1].isspace() or text[i + 1] in _RUN):
                return 0
        if c in "!?":  # inside an address or a name it ends nothing
            if i + 1 >= n:
                return None
            after = text[i + 1]
            if not (after.isspace() or after in _RUN or _cjk(after)):
                return 0
        clause = c in _CLAUSE or ascii_clause
        if clause and self.started:
            return 0
        if self._weight < (_LEAST_CLAUSE if clause else _LEAST_SENTENCE):
            return 0
        end = i + 1
        while end < n and text[end] in _RUN:
            end += 1
        if c == "\n":
            return end
        if end == n:
            return None  # a closing quote or bracket may still follow
        if c == ".":
            word = re.search(r"[A-Za-z0-9.]*$", text[max(0, i - 16) : i])
            before = word[0].lower() if word else ""
            if before in _ABBREVIATIONS or (len(before) == 1 and before.isalpha()):
                return 0
            after = text[end:].lstrip()
            if not after:
                return None
            # "Fig. 3", "am 3. Oktober", "approx. ten"
            if (
                after[0].islower()
                or after[0].isdigit()
                or (before.isdigit() and len(before) < 3)
            ):
                return 0
        return end

    def close(self) -> None:
        if self._ended:
            return
        self._ended = True
        if self._buffer:
            self._release(len(self._buffer))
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


def _estimate_ms(said: str) -> int:
    return sum(220 if _cjk(c) or "가" <= c <= "힯" else 70 for c in said)


def heard(spoken: list[list], end_ms: float) -> str:
    """The text a listener got after ``end_ms`` of audio. ``spoken``: ``[piece, ms sent, finished]`` in order. A
    piece that was not spoken (0 ms, finished) goes with what follows it; inside a piece the cut is by the
    proportion of what the voice says."""
    kept, passed, pending = "", 0.0, ""
    for piece, ms, finished in spoken:
        said = speakable(piece)
        if not said:
            pending += piece
            continue
        length = ms if finished else max(ms, _estimate_ms(said))
        if length <= 0 or end_ms <= passed:
            break
        if end_ms >= passed + length:
            kept += pending + piece
            pending = ""
            passed += length
            continue
        target = len(said) * (end_ms - passed) / length
        low, high = 0, len(piece)
        while low < high:
            mid = (low + high) // 2
            if len(speakable(piece[:mid])) < target:
                low = mid + 1
            else:
                high = mid
        kept += pending + piece[:low]
        break
    return _THINK.sub("", kept).strip()
