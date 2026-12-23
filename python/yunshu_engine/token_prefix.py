"""Prefix test for token tuples without copying the prefix of every candidate."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
from array import array
from typing import cast

from . import paths

logger = logging.getLogger(__name__)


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


def _log_key() -> bytes | None:
    """This installation's random key for the serve log's prefix hashes, made on first use (0600); a damaged one is
    replaced, with a warning."""
    path = paths.home() / "serve_log.key"
    try:
        old = path.read_bytes() if path.exists() else None
        if old is not None and len(old) == 32:
            return old
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=path.parent)  # 0600
        try:
            os.write(fd, os.urandom(32))
            os.fsync(fd)
            os.close(fd)
            if old is None:
                with contextlib.suppress(FileExistsError):
                    os.link(tmp, path)  # of two processes starting, one key wins
            else:
                logger.warning(
                    "%s is damaged; writing a new key: prefix hashes of older log lines no longer compare",
                    path,
                )
                os.replace(tmp, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
        key = path.read_bytes()
    except OSError as exc:
        logger.warning("no serve log key, prefix hashes are left out: %s", exc)
        return None
    return key if len(key) == 32 else None


def prefix_hashes(tokens, salt: int | None = None) -> dict[str, str]:
    """``{"4096": hex, "8192": hex, ...}``: a keyed 64-bit hash of the first N prompt ids for each doubling N the prompt
    reaches. Two lines of one installation's log share at least N ids when their hashes at N are equal, so overlap can
    be measured from the serve log, which holds no text and no token ids; without the key a guess of a prompt cannot
    be checked against it. ``salt``: a media request's content identity (another picture is another prefix)."""
    out: dict[str, str] = {}
    if len(tokens) < _HASH_FROM:
        return out
    key = _log_key()
    if key is None:
        return out
    digest = hashlib.blake2b(digest_size=8, key=key)
    if salt is not None:
        digest.update(str(salt).encode())
    done, size = 0, _HASH_FROM
    while size <= len(tokens):
        digest.update(array("q", tokens[done:size]).tobytes())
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
