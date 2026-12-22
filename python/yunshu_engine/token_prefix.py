"""Prefix test for token tuples without copying the prefix of every candidate."""

from __future__ import annotations

import hashlib
from array import array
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

# prompt lengths whose hash the serve log keeps: 4096 tokens and every doubling of it
_HASH_FROM = 4096


def prefix_hashes(tokens) -> dict[str, str]:
    """``{"4096": hex, "8192": hex, ...}``: a 64-bit hash of the first N prompt tokens for each doubling N the prompt
    reaches. Two logged requests share at least N tokens when their hashes at N are equal, so overlap can be measured
    from the serve log, which holds no text and no token ids."""
    out: dict[str, str] = {}
    digest = hashlib.blake2b(digest_size=8)
    done, size = 0, _HASH_FROM
    while size <= len(tokens):
        digest.update(array("I", tokens[done:size]).tobytes())
        out[str(size)] = digest.copy().hexdigest()
        done, size = size, size * 2
    return out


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
