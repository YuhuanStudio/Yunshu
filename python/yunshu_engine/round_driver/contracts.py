"""The public types and helpers family code (``arch/``) shares with the round driver.

``arch`` imports the driver's contract from here (and from ``layer`` / ``batch`` / ``decode_set`` / ``allocate`` /
``stage_profile`` / ``ngram``), never from ``driver`` itself and never a ``_``-prefixed name: the driver imports
``arch`` through its layer, so the other direction would be a cycle (``tests/unit/test_import_direction.py``).
Nothing here imports ``driver``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from .speech_tap import CommittedSpeechTap as CommittedSpeechTap


@dataclass
class Event:
    """One token (or the end) of a request, as a driver step reports it."""

    handle: Any
    token: int | None
    logprob: dict | None = None
    finish: str | None = None
    cached_tokens: int = 0
    prompt_logprobs: list | None = None
    # this token is not a reply token: the request fails here, after the events in front of it
    fault: BaseException | None = None
    # why a finish other than the request's own limits happened ("repeat": the loop watch)
    stopped_by: str | None = None


# ``chunk_gate``'s third answer beside None (run) and an exception (refuse): leave the row out of this step
CHUNK_WAIT = object()


class PerRow(list):
    """Reported logprobs of an n-row window: entry j is row j's ``[logprob, *top]``."""


@dataclass
class Item:
    """One row's share of a driver step."""

    kind: str  # "d": decode window, "p": prefill chunk
    row: Any  # the driver's row
    seg: Any = None  # the prompt Segment of a prefill chunk
    start: int = 0
    end: int = 0
    at: int = 0  # first packed / padded position of the row's tokens
    count: int = 0  # tokens of the row in the step
    tokens: Any = None  # a decode window's tokens (pending + drafts); None: just the pending token


# Attribute names of cache classes that keep arrays beyond keys / values (a family registers its own, e.g. the
# Flash-Next QSA indexer state), so the driver names no family.
_EXTRA_BUFFER_ATTRS: list[str] = []


def register_cache_buffers(*names: str) -> None:
    """Declare cache attributes (arrays) that ``cache_buffers`` must also return."""
    for name in names:
        if name not in _EXTRA_BUFFER_ATTRS:
            _EXTRA_BUFFER_ATTRS.append(name)


def kv_arrays(c) -> list:
    """The K / V arrays of one cache layer: a segmented cache lists its prefix and tail buffers without merging them
    (reading ``keys`` would copy the whole history); empty when the layer holds none."""
    listed = getattr(c, "kv_buffers", None)
    if listed is not None:
        buffers: list[Any] = listed()
        return buffers
    return [c.keys, c.values] if getattr(c, "keys", None) is not None else []


def state_arrays(entry) -> list:
    """What evaluating ``entry.state`` queues, without reading a segmented cache's ``state`` (which merges its tail into
    the prefix buffer, a full copy per step): its K / V buffers and indexer arrays; other caches' own state."""
    listed = getattr(entry, "kv_buffers", None)
    if listed is None:
        return [entry.state]
    out: list[Any] = listed()
    for name in _EXTRA_BUFFER_ATTRS:
        a = getattr(entry, name, None)
        if isinstance(a, mx.array):
            out.append(a)
    return out


def cache_buffers(cache: list) -> list:
    """A row's cache arrays (KV buffers, GDN conv / recurrent state)."""
    out = []
    for c in cache:
        kv = kv_arrays(c)
        if kv:
            out += kv
            if getattr(c, "k_scales", None) is not None:  # int8 row cache
                out += [c.k_scales, c.v_scales]
            for name in _EXTRA_BUFFER_ATTRS:
                a = getattr(c, name, None)
                if isinstance(a, mx.array):
                    out.append(a)
        elif getattr(c, "caches", None) is not None:  # a CacheList of sub-caches
            out += cache_buffers(list(c.caches))
        else:
            out += [a for a in getattr(c, "cache", ()) if isinstance(a, mx.array)]
    return out


def static_rows(processors, penalty, generated: int, logits: mx.array) -> mx.array:
    """The static bans and biases of a row on the device fast paths: every processor but ``penalty`` (applied per window
    row by its own arithmetic), in list order, on every row of ``logits``."""
    for p in processors or ():
        if p is not penalty:
            logits = p.pure_at(generated, logits)
    return logits


def _row_path(tokens, parents, j) -> list:
    """Window tokens on the root-to-``j`` path (root first, ``j`` included)."""
    if parents is None:
        return list(tokens[: j + 1])
    chain, at = [], j
    while at >= 0:
        chain.append(tokens[at])
        at = parents[at]
    return chain[::-1]


def window_processed(
    processors, logits: mx.array, context, generated: int, tokens=None, parents=None
) -> mx.array:
    """The request's processors on every row of a window, in list order, each row exactly as the
    serial step that draws it: ``logits`` [n, V]; ``context`` the row's token context (ending
    with the window root); ``generated`` the draw index of row 0; ``tokens`` the window's tokens
    (root first) and ``parents`` its tree (None: a chain), or ``tokens`` None for the prompt's
    first draw (nothing fed yet). Row j sees the committed context plus its path, and a stateful
    token mask counts ``generated + depth`` draws, as ``process_last_token`` would have."""
    from ..constrained_spec import PENALTY_CONTEXT

    n = int(logits.shape[0])
    rows = []
    for j in range(n):
        path = _row_path(tokens, parents, j) if tokens is not None else []
        depth = max(len(path) - 1, 0)
        row = logits[j : j + 1]
        for p in processors:
            if hasattr(p, "pure_at"):
                row = p.pure_at(generated + depth, row)
            elif hasattr(p, "window_row"):
                row = p.window_row(path, row)
            elif getattr(p, "windowed_history", False):
                row = p.follow_context(context, row, path[1:])
            else:
                history = [*context[-PENALTY_CONTEXT:], *path[1:]][-PENALTY_CONTEXT:]
                row = p(mx.array(history, dtype=mx.int32), row)
        rows.append(row)
    return rows[0] if n == 1 else mx.concatenate(rows, axis=0)
