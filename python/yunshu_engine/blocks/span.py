"""Prompt span plans (structural block): where one prefill step cuts a prompt, shared by every model layer.

Two plans exist, one function: ``span_end(aligned=False)`` the absolute atom grid plus the row's APC checkpoints and
nothing else (layers whose prefill is not split-invariant, so a cold run and a hit run the same spans);
``aligned=True`` split-invariant prefill, atoms that merge into one segment up to a checkpoint or the 64-aligned
tail of the prompt.
Pure functions of the row's prompt length and checkpoints; no MLX. The one side effect: ``span_end`` counts
``prefill_span_bounded`` in the engagement counters when the beside-decode cap truncates a span (SPEC-65).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from yunshu_engine import engagement

if TYPE_CHECKING:
    import mlx.core as mx

TAIL_ALIGN = 64  # split-invariant prefill boundaries
ATTN_BLOCK = 512  # default prefill attention query block (absolute grid)
LANE_TAIL = 256  # partial atoms up to this many tokens use lane projections


# The one "this prompt segment runs split-invariant" bit (MODM M-9). The plan says whether a model can
# (``LayerPlan.split_invariant``); the driver stamps ``Segment.split`` from it; the layer's prefill runs the forward
# inside ``split_scope(segment.split)``; kernels ask ``split_active()``. Context-local like ``gdn_prefill.prefill_scope``.
_SPLIT: ContextVar[bool] = ContextVar("segment_split_invariant", default=False)


@contextlib.contextmanager
def split_scope(active: bool) -> Iterator[None]:
    token = _SPLIT.set(bool(active))
    try:
        yield
    finally:
        _SPLIT.reset(token)


def split_active() -> bool:
    """True inside the forward of a prompt segment that must be split-invariant (never during decode / verify)."""
    return _SPLIT.get()


# Interior capture ("rewind"): a prompt whose last APC checkpoint lies ``rows`` rows before its end runs as ONE span and the
# sequence-state layers (recurrent state, causal windows) record their state at the checkpoint while the span passes it, on
# the cache they update (``record_rewind``); K/V-type caches need no capture (a prefix of the final cache, trimmed).
_REWIND: ContextVar[int] = ContextVar("segment_rewind_rows", default=0)
REWIND_ATTR = "_yunshu_rewind"


@contextlib.contextmanager
def rewind_scope(rows: int) -> Iterator[None]:
    token = _REWIND.set(int(rows))
    try:
        yield
    finally:
        _REWIND.reset(token)


def rewind_rows() -> int:
    """Rows of the current span after its interior checkpoint (0: no capture requested)."""
    return _REWIND.get()


def record_rewind(cache: Any, index: int, value: Any) -> None:
    """Keep ``value`` as slot ``index`` of ``cache`` at the interior checkpoint."""
    cache.__dict__.setdefault(REWIND_ATTR, {})[index] = value


def take_rewind(cache: Any) -> dict:
    """The slots captured on ``cache`` (cleared)."""
    return cast(dict, cache.__dict__.pop(REWIND_ATTR, None) or {})


@dataclass(frozen=True)
class AtomGrid:
    """The absolute prefill atom grid of a non-split-invariant layer (``RoundDriver.atom``): ``chunk`` tokens per atom below
    ``long_from``, ``long_chunk`` from there. A prefill that restarts at a grid point runs the atoms a cold prefill runs;
    at any other point it runs different spans and the bits differ, so APC checkpoints of such a layer sit on the grid."""

    chunk: int
    long_from: int
    long_chunk: int

    def atom(self, pos: int) -> int:
        return self.long_chunk if pos >= self.long_from else self.chunk

    def floor(self, n: int) -> int:
        """The largest grid point <= ``n`` (0 when ``n`` is inside the first atom)."""
        a = self.atom(n)
        return n // a * a

    def on(self, n: int) -> bool:
        return n > 0 and self.floor(n) == n

    @property
    def key(self) -> str:
        return f"atoms{self.chunk}-{self.long_from}-{self.long_chunk}"


@dataclass
class Segment:
    """One row's prompt chunk for this step."""

    cache: list
    tokens: mx.array  # [T] int32
    block: int = ATTN_BLOCK  # prefill attention query block (the driver's chunk)
    long_from: int = 1 << 60  # positions from here on use the coarser grid
    long_block: int = ATTN_BLOCK
    # Media prompt (images / video / audio): the span's prompt embeddings [T, D] (visual features
    # already scattered in) and its mRoPE positions [3, T]; None for a plain token span.
    embeds: mx.array | None = None
    position_ids: mx.array | None = None
    split: bool = False  # stamped by the driver from the load decision: this segment runs split-invariant

    @property
    def length(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def lane(self) -> bool:
        """Short partial atom (a prompt's tail, the token after a checkpoint):
        its projections run the row-invariant lane matmul, which reads each
        weight once per <= 128 rows and needs no stock-layout copy of the
        weights (a stock call of 1..256 rows costs ~100 ms of untiling on a
        27B target). A function of the atom alone, so hit == miss."""
        return self.length < self.block and self.length <= LANE_TAIL


def cut(row: Any, start: int, atom: Callable[[int], int], *, tail: bool) -> int:
    """End of the one prompt atom that starts at ``start``: the next multiple of the atom size, cut at the row's
    next APC checkpoint and at the prompt's end. ``tail``: the split-invariant tail rule too, the rows after the
    prompt's last 64-aligned boundary always run apart (a cell that contains the boundary is cut there even when
    no checkpoint is planned)."""
    a = atom(start)
    n = len(row.req.ids)
    end = min((start // a + 1) * a, n)
    inline = getattr(row, "inline_at", 0)
    if tail and not inline:  # an interior-captured prompt has no separate tail pass
        limit = (n - 1) // TAIL_ALIGN * TAIL_ALIGN
        if start < limit < end:
            end = limit
    for c in row.ckpts:
        if start < c < end and c != inline:
            return cast(int, c)
    return end


def span_end(
    row: Any, start: int, budget: int, atom: Callable[[int], int], *, aligned: bool
) -> int:
    """End of the prompt segment that starts at ``start``. Not ``aligned``: one atom (layers whose prefill is not
    split-invariant), capped at ``budget`` so a decode round runs between spans while other rows stream (SPEC-65:
    the driver passes the decode budget -- the chunk, capped at the default ``CHUNK`` -- when rows decode, and the
    idle budget, never below one atom, when it does not, so an alone prefill is never capped; the cap floors to
    ``TAIL_ALIGN``, keeping every cut on the
    64 grid, and never skips a checkpoint: a shorter checkpoint cut still wins, the checkpoint is reached one span
    later). ``aligned``: consecutive atoms (as many as ``budget`` takes, one atom size) become ONE
    segment; a run stops at a checkpoint and before the prompt's tail."""
    if not aligned:
        end = cut(row, start, atom, tail=False)
        if end - start > budget:
            # never past the cut: with less than one TAIL_ALIGN of budget left in the step, ``start + TAIL_ALIGN`` can lie beyond the
            # prompt's end (a 38-token prompt got done = 64, so it was never "waiting" and never decoded: a livelock of the runner
            # thread, seen as a hang in test_batched_row_equals_the_row_alone_and_a_dead_end_fails_only_its_row) or past a checkpoint
            end = min(end, start + max((budget // TAIL_ALIGN) * TAIL_ALIGN, TAIL_ALIGN))
            engagement.count("prefill_span_bounded")
        return end
    end = cut(row, start, atom, tail=True)
    n = len(row.req.ids)
    limit = n if getattr(row, "inline_at", 0) else (n - 1) // TAIL_ALIGN * TAIL_ALIGN
    while end not in row.ckpts and end < limit:
        nxt = cut(row, end, atom, tail=True)
        if nxt > limit or nxt - start > budget or atom(end) != atom(start):
            break
        end = nxt
    inline = getattr(row, "inline_at", 0)
    if inline and start < inline < end < n:
        end = inline  # the budget ended the run past the checkpoint but before the prompt: cut and store there as usual
    return end
