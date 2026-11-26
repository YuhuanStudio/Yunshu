"""Prefix test for token tuples without copying the prefix of every candidate."""

from __future__ import annotations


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
    return tokens[:n] == stored
