"""Pieces of a reply and token places for speech; the visible answer is never rewritten."""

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
_LATIN = re.compile(r"[0-9A-Za-zÀ-ɏ'’.,%$€£-]")
# The voice was trained on ten text tokens at a time, each piece hearing what was said before it.
PIECE = 10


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
    places: list[int] = []
    for i, char in enumerate(text):
        if not keep[i] or char in "*_#~":
            continue
        if char == "\n" and places and text[places[-1]] == "\n":
            continue  # an empty line is one pause, not many
        places.append(i)
    return "".join(text[i] for i in places), places


@dataclass
class SpokenClause:
    ids: list[int]
    places: list[int]
    last: bool = False  # nothing of the reply comes after it


def _whole(tokenizer: Any, ids: list[int]) -> str:
    return str(tokenizer.decode(ids)).rstrip("\ufffd")


class Clauses:
    """The spoken part of a reply in pieces of ``PIECE`` written tokens, never cut inside a word or a number.

    Each returned token points into the original committed-token list, including after removing markup or re-tokenizing
    around omitted code and links. A piece waits until something follows it, so the last one is known as the last. Work
    is proportional to the unspoken rest: what was spoken is dropped from the window, except back to the last line start,
    where markup that spans tokens begins.
    """

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: list[int] = []  # the window: written tokens from ``base`` on
        self.ends: list[
            int
        ] = []  # characters of the window complete after each of them
        self.base = 0
        self.consumed = 0  # characters of the window that are spoken
        self.begun = False
        self.ended = False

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

    def _piece(self, text: str, offsets: list[int], start: int) -> int:
        """Where the piece that begins at ``start`` ends in ``text``: after ``PIECE`` written tokens, at a word's end."""
        tokens, end, done = 0, start, self.consumed
        for e in self.ends:
            if e <= done:
                continue
            reached = end
            while reached < len(offsets) and offsets[reached] < e:
                reached += 1
            if reached > end:  # tokens of omitted markup say nothing
                tokens, end = tokens + 1, reached
            if tokens == PIECE:
                break
        while (
            0 < end < len(text)
            and _LATIN.match(text[end - 1])
            and _LATIN.match(text[end])
        ):
            end += 1
        return end

    def take(self, final: bool = False) -> SpokenClause | None:
        """The next piece, or None: wait for more text (``final``: the reply is over)."""
        if self.ended:
            return None
        raw = _whole(self.tokenizer, self.ids)
        text, offsets = selected(raw, final=final)
        start = next(
            (j for j, p in enumerate(offsets) if p >= self.consumed), len(offsets)
        )
        if not self.begun and not any(c.isalnum() for c in text[start:]):
            return (
                None  # nothing to say yet, and marks alone make the voice invent words
            )
        end = self._piece(text, offsets, start)
        if not final and end >= len(text):
            return None
        last = final and not text[end:].strip()
        if last:
            end = len(text)
            self.ended = True
        self.begun = True
        spoken = text[start:end]
        # Retokenization may join characters across an omitted span. The hidden
        # of the original character at each spoken token's end stays its place.
        ids = self.tokenizer.encode(spoken, add_special_tokens=False) if spoken else []
        places = []
        k = 0
        for i in range(len(ids)):
            chars = len(_whole(self.tokenizer, ids[: i + 1]))
            at = offsets[start + max(0, chars - 1)] + 1
            while k < len(self.ends) - 1 and self.ends[k] < at:
                k += 1
            places.append(self.base + k)
        if spoken:
            self.consumed = offsets[end - 1] + 1
            self._forget(raw)
        return SpokenClause(ids, places, last)
