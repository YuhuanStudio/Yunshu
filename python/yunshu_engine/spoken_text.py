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
_END = re.compile(r"[。！？；，.!?;,\n]")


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


class Clauses:
    """Retain the written tokens until a punctuation boundary (first clause: twelve characters).

    Each returned token points into the original committed-token list, including
    after removing markup or re-tokenizing around omitted code and links.
    """

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.consumed = 0
        self.first = True

    def feed(self, token: int) -> None:
        self.ids.append(token)

    def take(self, final: bool = False) -> SpokenClause | None:
        raw = self.tokenizer.decode(self.ids).rstrip("�")
        text, offsets = selected(raw, final=final)
        start = next(
            (j for j, p in enumerate(offsets) if p >= self.consumed), len(offsets)
        )
        tail = text[start:]
        if not tail.strip():
            return None
        boundary = _END.search(tail)
        end = boundary.end() if boundary else 0
        if self.first and len(tail) >= 12:
            end = min(end or 12, 12)
        if not end and final:
            end = len(tail)
        if not end:
            return None
        spoken = tail[:end]
        raw_end = offsets[start + end - 1] + 1
        self.consumed = raw_end
        self.first = False
        # Retokenization may join characters across an omitted span. The hidden
        # of the original character at each spoken token's end stays its place.
        ids = self.tokenizer.encode(spoken, add_special_tokens=False)
        ends = [
            len(self.tokenizer.decode(self.ids[: i + 1]).rstrip("�"))
            for i in range(len(self.ids))
        ]
        places = []
        k = 0
        for i in range(len(ids)):
            chars = len(self.tokenizer.decode(ids[: i + 1]).rstrip("�"))
            at = offsets[start + max(0, chars - 1)] + 1
            while k < len(ends) - 1 and ends[k] < at:
                k += 1
            places.append(k)
        return SpokenClause(ids, places)
