"""Prompt span plans (structural block): where one prefill step cuts a prompt, shared by every model layer.

Two plans exist. ``grid_cut``: the absolute atom grid plus the row's APC checkpoints and nothing else (layers whose
prefill is not split-invariant, so a cold run and a hit run the same spans). ``aligned_run``: split-invariant
prefill, atoms that merge into one segment up to a checkpoint or the 64-aligned tail of the prompt.
Pure functions of the row's prompt length and checkpoints; no MLX.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

TAIL_ALIGN = 64  # split-invariant prefill boundaries


def grid_checkpoints(
    ckpts: list, atom: Callable[[int], int], split_invariant: bool
) -> list:
    """The checkpoints a prompt may be cut at. A layer whose prefill is not split-invariant gives different bits
    when a span is cut where the plain (cache-off) plan has no cut, so its checkpoints sit only on the atom grid:
    a cache hit and a cold prefill then run the same spans. A split-invariant layer keeps every checkpoint."""
    if split_invariant:
        return list(ckpts)
    return [c for c in ckpts if c % atom(c - 1) == 0]


def grid_cut(row: Any, start: int, atom: Callable[[int], int]) -> int:
    """End of the one prompt atom that starts at ``start``: the next multiple of the atom size, cut at the
    row's next APC checkpoint and at the prompt's end."""
    a = atom(start)
    n = len(row.req.ids)
    end = min((start // a + 1) * a, n)
    for c in row.ckpts:
        if start < c < end:
            return cast(int, c)
    return end


def aligned_cut(row: Any, start: int, atom: Callable[[int], int]) -> int:
    """``grid_cut`` plus the split-invariant tail rule: the rows after the prompt's last 64-aligned boundary
    always run apart (a cell that contains the boundary is cut there even when no checkpoint is planned)."""
    a = atom(start)
    n = len(row.req.ids)
    end = min((start // a + 1) * a, n)
    limit = (n - 1) // TAIL_ALIGN * TAIL_ALIGN
    if start < limit < end:
        end = limit
    for c in row.ckpts:
        if start < c < end:
            end = c
            break
    return end


def aligned_run(row: Any, start: int, budget: int, atom: Callable[[int], int]) -> int:
    """Consecutive atoms (as many as ``budget`` takes, one atom size) become ONE segment; a run stops at a
    checkpoint and before the prompt's tail."""
    end = aligned_cut(row, start, atom)
    limit = (len(row.req.ids) - 1) // TAIL_ALIGN * TAIL_ALIGN
    while end not in row.ckpts and end < limit:
        nxt = aligned_cut(row, end, atom)
        if nxt > limit or nxt - start > budget or atom(end) != atom(start):
            break
        end = nxt
    return end
