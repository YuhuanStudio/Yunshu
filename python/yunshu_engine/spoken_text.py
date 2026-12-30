"""Clause boundaries and token places for speech; the visible answer is never rewritten."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Exclude incomplete constructs too: streaming must not read a URL or code before its closing delimiter arrives.
_OMIT = re.compile(
    r"(?P<fence>```|~~~)[^\n]*(?:\n[\s\S]*?(?:(?P=fence)|\Z)|\Z)|`[^`]*(?:`|\Z)"
    r"|\[[^\]]*(?:\]\([^)]*(?:\)|\Z)|\Z)"
    r"|(?:https?://|www\.)\S*"
    r"|(?m:^[^\n]*\|[^\n]*(?:\n|$))"
    r"|(?m:^(?: {4}|\t)[^\n]*(?:\n|$))"
    r"|<think>[\s\S]*?(?:</think>|\Z)|<tool_call>[\s\S]*?(?:</tool_call>|\Z)"
)
# A full-width mark ends a clause at once. A Latin one only before white space: 3.13, 1,000 and e.g. are read whole.
_END = re.compile(r"[。！？；，、：\n]|[.!?;,:](?=\s)")
_LATIN = re.compile(r"[0-9A-Za-zÀ-ɏ'’.,%$€£-]")
# characters of the first clause: sound starts here when no mark came earlier
FIRST = 12
# a mark this close behind them ends the clause instead: a rest of one character is not spoken well
AHEAD = 4


def selected(text: str, *, final: bool = False) -> tuple[str, list[int]]:
    """Plain spoken characters and their offsets in the original text."""
    keep = [True] * len(text)
    for match in _OMIT.finditer(text):
        keep[match.start() : match.end()] = [False] * (match.end() - match.start())
    if not final:
        # A clause can reach twelve characters in the middle of ``https://``
        # or an opening tag. Hold the ambiguous suffix until it is resolved;
        # otherwise characters already spoken cannot be taken back.
        for opener in ("http://", "https://", "www.", "<think>", "<tool_call>"):
            for n in range(1, len(opener)):
                if text.endswith(opener[:n]):
                    at = len(text) - n
                    if opener.startswith("<") or not at or not text[at - 1].isalnum():
                        keep[at:] = [False] * n
    places = [i for i, char in enumerate(text) if keep[i] and char not in "*_#~"]
    return "".join(text[i] for i in places), places


@dataclass
class SpokenClause:
    ids: list[int]
    places: list[int]


def _whole(tokenizer: Any, ids: list[int]) -> str:
    return str(tokenizer.decode(ids)).rstrip("\ufffd")


class Clauses:
    """Retain the written tokens until a punctuation boundary (first clause: twelve characters, never inside a word).

    Each returned token points into the original committed-token list, including after removing markup or re-tokenizing
    around omitted code and links. Work is proportional to the unspoken rest: what was spoken is dropped from the window,
    except back to the last line start, where markup that spans tokens begins.
    """

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: list[int] = []  # the window: written tokens from ``base`` on
        self.ends: list[
            int
        ] = []  # characters of the window complete after each of them
        self.base = 0
        self.consumed = 0  # characters of the window that are spoken
        self.first = True

    def feed(self, token: int) -> None:
        self.ids.append(token)
        self.ends.append(len(_whole(self.tokenizer, self.ids)))

    def _forget(self, raw: str) -> None:
        """Drop whole tokens before the line that is being read, when nothing open reaches back over it."""
        line = raw.rfind("\n", 0, self.consumed) + 1
        if line <= 0 or raw[:line].count("```") % 2 or raw[:line].count("~~~") % 2:
            return
        if raw[:line].count("`") % 2 or raw.rfind("<", 0, line) > raw.rfind(
            ">", 0, line
        ):
            return
        cut = next((i + 1 for i, e in enumerate(self.ends) if e == line), 0)
        if not cut or _whole(self.tokenizer, self.ids[cut:]) != raw[line:]:
            return
        del self.ids[:cut]
        self.ends = [e - line for e in self.ends[cut:]]
        self.base += cut
        self.consumed -= line

    def _end(self, tail: str, final: bool) -> int:
        found = _END.search(tail)
        end = found.end() if found else 0
        if self.first and not 0 < end <= FIRST + AHEAD and len(tail) >= FIRST + AHEAD:
            at = FIRST
            while (
                at < len(tail) and _LATIN.match(tail[at - 1]) and _LATIN.match(tail[at])
            ):
                at += 1
            # a word that is still being written is not cut: it ends with the next character
            if at < len(tail) or not _LATIN.match(tail[at - 1]):
                end = min(end, at) if end else at
        return end or (len(tail) if final else 0)

    def take(self, final: bool = False) -> SpokenClause | None:
        raw = _whole(self.tokenizer, self.ids)
        text, offsets = selected(raw, final=final)
        start = next(
            (j for j, p in enumerate(offsets) if p >= self.consumed), len(offsets)
        )
        while True:
            tail = text[start:]
            end = self._end(tail, final) if tail.strip() else 0
            if not end:
                return None
            spoken = tail[:end]
            if any(c.isalnum() for c in spoken):
                break
            # a mark alone is skipped: the voice invents words for it
            start += end
            self.consumed = offsets[start - 1] + 1
        self.first = False
        # Retokenization may join characters across an omitted span. The hidden
        # of the original character at each spoken token's end stays its place.
        ids = self.tokenizer.encode(spoken, add_special_tokens=False)
        places = []
        k = 0
        for i in range(len(ids)):
            chars = len(_whole(self.tokenizer, ids[: i + 1]))
            at = offsets[start + max(0, chars - 1)] + 1
            while k < len(self.ends) - 1 and self.ends[k] < at:
                k += 1
            places.append(self.base + k)
        self.consumed = offsets[start + end - 1] + 1
        self._forget(raw)
        return SpokenClause(ids, places)
