"""Prompt span plans (structural block): where one prefill step cuts a prompt, shared by every model layer.

Two plans exist, one function: ``span_end(aligned=False)`` the absolute atom grid plus the row's APC checkpoints and
nothing else (layers whose prefill is not split-invariant, so a cold run and a hit run the same spans);
``aligned=True`` split-invariant prefill, atoms that merge into one segment up to a checkpoint or the 64-aligned
tail of the prompt.
Pure functions of the row's prompt length and checkpoints; no MLX.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

TAIL_ALIGN = 64  # split-invariant prefill boundaries


def cut(row: Any, start: int, atom: Callable[[int], int], *, tail: bool) -> int:
    """End of the one prompt atom that starts at ``start``: the next multiple of the atom size, cut at the row's
    next APC checkpoint and at the prompt's end. ``tail``: the split-invariant tail rule too, the rows after the
    prompt's last 64-aligned boundary always run apart (a cell that contains the boundary is cut there even when
    no checkpoint is planned)."""
    a = atom(start)
    n = len(row.req.ids)
    end = min((start // a + 1) * a, n)
    if tail:
        limit = (n - 1) // TAIL_ALIGN * TAIL_ALIGN
        if start < limit < end:
            end = limit
    for c in row.ckpts:
        if start < c < end:
            return cast(int, c)
    return end


def span_end(
    row: Any, start: int, budget: int, atom: Callable[[int], int], *, aligned: bool
) -> int:
    """End of the prompt segment that starts at ``start``. Not ``aligned``: one atom (layers whose prefill is not
    split-invariant). ``aligned``: consecutive atoms (as many as ``budget`` takes, one atom size) become ONE
    segment; a run stops at a checkpoint and before the prompt's tail."""
    if not aligned:
        return cut(row, start, atom, tail=False)
    end = cut(row, start, atom, tail=True)
    limit = (len(row.req.ids) - 1) // TAIL_ALIGN * TAIL_ALIGN
    while end not in row.ckpts and end < limit:
        nxt = cut(row, end, atom, tail=True)
        if nxt > limit or nxt - start > budget or atom(end) != atom(start):
            break
        end = nxt
    return end
