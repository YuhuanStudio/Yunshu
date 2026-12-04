"""Prefix test for token tuples without copying the prefix of every candidate."""

from __future__ import annotations

from typing import cast


def starts_with(tokens, stored) -> bool:
    """``tokens[:len(stored)] == stored`` that rejects a non-matching ``stored`` in O(1).

    The slice copies up to the whole prompt, and a cache probe asks it of every entry (O(entries x
    prompt)). Length and the first / middle / last token settle almost every non-match; only an entry
    that passes them pays the one real compare."""
    n = len(stored)
    if n > len(tokens):
        return False
    if n == 0:
        return True
    if (
        tokens[n - 1] != stored[n - 1]
        or tokens[0] != stored[0]
        or tokens[n >> 1] != stored[n >> 1]
    ):
        return False
    return cast(bool, tokens[:n] == stored)


_CHUNK = 1024


def common_prefix_len(a, b) -> int:
    """Length of the longest common prefix of two token sequences, in O(that length) with copies of at most
    ``_CHUNK`` tokens: ``a[:n] == b[:n]`` holds exactly when ``n <= common_prefix_len(a, b)`` (and ``n`` fits both)."""
    limit = min(len(a), len(b))
    i = 0
    while i < limit:
        j = min(i + _CHUNK, limit)
        if a[i:j] != b[i:j]:
            while a[i] == b[i]:
                i += 1
            return i
        i = j
    return limit
