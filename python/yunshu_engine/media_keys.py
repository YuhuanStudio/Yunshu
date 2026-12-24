"""Prefix-cache key ids of a media prompt: each medium's content stands at its own position (SPEC-90).

The cache used to fold all media of a request into the salt that names its namespace, so one more image made every
stored prefix unreachable, the text before the first image included. Here the salt stays the text one and the
placeholder ids of each image are replaced, in the key sequence only, by ids derived from that image's content: a
prefix is reusable up to the first image that differs. The ids are negative, so no token of any vocabulary and no text
prompt can equal them.

A model whose state at token n depends on media after n (``media_probe``) keys every medium at every position instead
(``by_span=False``).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

# part of every id: change it when the meaning of a span's ids changes
SCHEMA = b"yunshu-media-span-2"


def prompt_keys(prompt_kwargs: Any) -> list[int] | None:
    """The content keys a prepared media prompt carries (its ``yunshu_key_ids`` entry), or None."""
    return (prompt_kwargs or {}).get("yunshu_key_ids")


# what the processor returns that is the media itself (named by the files / samples) or the token ids
CONTENT_FIELDS = (
    "input_ids",
    "attention_mask",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
)


def describe(value: Any) -> bytes:
    """dtype, shape and bytes of one array-like (nested lists of arrays in order)."""
    if isinstance(value, list | tuple):
        return b"[" + b",".join(describe(v) for v in value) + b"]"
    if isinstance(value, str | int | float | bool | type(None)):
        return repr(value).encode()
    array = np.asarray(value)
    if array.dtype == object:
        # its bytes are addresses, which another object can have later
        raise TypeError("an object array has no content to name")
    return f"{array.dtype}{array.shape}:".encode() + array.tobytes()


def layout_digest(raw: dict) -> bytes:
    """Every processor output that is neither the media itself nor laid out along the prompt (grids, sizes, lengths,
    seconds per grid): the same bytes in another shape or time step are another prompt state. Token types and masks as
    long as the prompt follow from the token ids, which the keys hold position by position; in the name they would give
    every longer turn of a conversation other keys."""
    ids = raw.get("input_ids")
    length = None if ids is None else int(ids.shape[-1])
    h = hashlib.sha256()
    for name in sorted(raw):
        value = raw[name]
        if name in CONTENT_FIELDS or value is None:
            continue
        shape: tuple[int, ...] = getattr(value, "shape", ())
        if (
            name
            in {
                "token_type_ids",
                "mm_token_type_ids",
                "attention_mask",
            }
            and len(shape) >= 2
            and shape[-1] == length
        ):
            continue
        if (
            name in {"position_ids", "images_seq_mask", "labels"}
            and len(shape) >= 2
            and shape[-1] == length
        ):
            continue
        if name == "cross_attention_mask" and len(shape) >= 2 and shape[1] == length:
            continue
        try:
            h.update(name.encode() + describe(value))
        except TypeError:
            h.update(os.urandom(32))  # cannot be named: never reused
    return h.digest()


def processed_digest(raw: dict) -> bytes:
    """The processed media arrays themselves, for content the files and settings cannot name."""
    h = hashlib.sha256()
    for name in ("pixel_values", "pixel_values_videos", "input_features"):
        if raw.get(name) is not None:
            h.update(name.encode() + describe(raw[name]))
    return h.digest()


def span_scope(prompt_kwargs: Any) -> bool:
    """True when a prepared media prompt's keys name each medium at its own position (``media_probe``)."""
    return bool((prompt_kwargs or {}).get("yunshu_span_keys"))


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


def _content_ids(seed: bytes, n: int) -> list[int]:
    words = np.frombuffer(hashlib.shake_256(SCHEMA + seed).digest(4 * n), dtype="<u4")
    return (-1 - (words % (2**31 - 1)).astype(np.int64)).tolist()


def image_key_ids(
    ids: Sequence[int],
    media_ids: set[int],
    digests: Sequence[bytes],
    grids: Sequence[Sequence[int]] | None,
    merge: int,
    processor: bytes = b"",
    by_span: bool = True,
) -> list[int] | None:
    """``ids`` with each medium's placeholder run replaced by ids of (the processor's settings, content, offset).

    ``by_span``: image k's run names image k only, so the prefix is reusable up to the first medium that differs; None
    when the runs do not line up with the images one to one (or, with ``grids``, a run's length is not its grid's).
    Otherwise (a model whose state in front of a medium depends on later ones, ``media_probe``) every medium counts at
    every position: each run and the first key name all of them, so only the same media set matches. One function and
    one namespace for both; only the scope differs."""
    spans = spans_of(ids, media_ids)
    out = [int(t) for t in ids]
    # the placeholder ids say what kind of medium a run is; the digests are listed by kind, not by place
    kinds = [
        np.asarray(ids[start:end], dtype=np.int64).tobytes() for start, end in spans
    ]
    if not by_span:
        everything = hashlib.sha256(b"\0".join((processor, *digests, *kinds))).digest()
        for i, (start, end) in enumerate(spans):
            out[start:end] = _content_ids(everything + f":{i}".encode(), end - start)
        if out:
            out[0] = _content_ids(everything + b":head", 1)[0]
        return out
    if len(spans) != len(digests) or (grids is not None and len(grids) != len(spans)):
        return None
    for k, ((start, end), digest) in enumerate(zip(spans, digests, strict=True)):
        shape = f"{end - start}"
        if grids is not None:
            t, h, w = (int(x) for x in grids[k])
            if end - start != t * h * w // (merge * merge):
                return None
            shape = f"{t}x{h}x{w}"
        seed = processor + b"\0" + digest + f":{shape}".encode() + kinds[k]
        out[start:end] = _content_ids(seed, end - start)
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
