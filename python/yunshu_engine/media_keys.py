"""Prefix-cache key ids of a media prompt: each medium's content stands at its own position (SPEC-90).

The cache used to fold all media of a request into the salt that names its namespace, so one more image made every
stored prefix unreachable, the text before the first image included. Here the salt stays the text one and the
placeholder ids of each image are replaced, in the key sequence only, by ids derived from that image's content: a
prefix is reusable up to the first image that differs. The ids are negative, so no token of any vocabulary and no text
prompt can equal them.

Only a family that declares ``media_span_keys`` uses this: the state at token n must not depend on media after n
(mRoPE positions are assigned left to right, the vision tower attends within one image, no deepstack features).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

# part of every id: change it when the meaning of a span's ids changes
SCHEMA = b"yunshu-media-span-1"


def prompt_keys(prompt_kwargs: Any) -> list[int] | None:
    """The content keys a prepared media prompt carries (its ``yunshu_key_ids`` entry), or None."""
    return (prompt_kwargs or {}).get("yunshu_key_ids")


def spans_of(ids: Sequence[int], media_ids: set[int]) -> list[tuple[int, int]]:
    """Half-open runs of media placeholder ids, in prompt order."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, t in enumerate(ids):
        if t in media_ids:
            if start is None:
                start = i
        elif start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(ids)))
    return spans


def image_key_ids(
    ids: Sequence[int],
    media_ids: set[int],
    digests: Sequence[bytes],
    grids: Sequence[Sequence[int]],
    merge: int,
    processor: bytes = b"",
) -> list[int] | None:
    """``ids`` with image k's placeholder run replaced by ids of (the processor's settings, its source bytes, its
    patch grid, the offset).
    None when the runs do not line up with the images one to one (the caller keeps the whole-media salt)."""
    spans = spans_of(ids, media_ids)
    if len(spans) != len(digests) or len(digests) != len(grids):
        return None
    out = [int(t) for t in ids]
    for (start, end), digest, grid in zip(spans, digests, grids, strict=True):
        t, h, w = (int(x) for x in grid)
        if end - start != t * h * w // (merge * merge):
            return None
        stream = hashlib.shake_256(
            SCHEMA + processor + b"\0" + digest + f":{t}x{h}x{w}".encode()
        ).digest(4 * (end - start))
        words = np.frombuffer(stream, dtype="<u4")
        out[start:end] = (-1 - (words % (2**31 - 1)).astype(np.int64)).tolist()
    return out


def key_media_ids(keys: Sequence[int], media_ids: set[int]) -> set[int]:
    """The ids that mark media in ``keys``: the model's placeholders and every content id (all negative)."""
    present = set(keys)
    return {t for t in present if t < 0 or t in media_ids}


def cut_outside_spans(keys: Sequence[int], n: int, align) -> int:
    """``n`` when it does not end inside a media run, else the largest aligned length in front of that run (0 when
    there is none): a checkpoint never splits a medium. ``align(n)`` returns the largest allowed cut at or below
    ``n``."""
    while 0 < n < len(keys) and keys[n - 1] < 0 and keys[n] < 0:
        while n > 0 and keys[n - 1] < 0:
            n -= 1
        n = align(n)
    return max(n, 0)


def file_digest(path: Any) -> bytes:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").digest()
