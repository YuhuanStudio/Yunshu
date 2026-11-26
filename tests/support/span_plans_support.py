"""Shared helpers of test_span_plans.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

TAIL_ALIGN = 64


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


def _row(n: int, ckpts: list[int]):
    return SimpleNamespace(req=SimpleNamespace(ids=list(range(n))), ckpts=ckpts)


def _atoms():
    return {
        "flat512": lambda p: 512,
        "flat64": lambda p: 64,
        "long": lambda p: 512 if p < 2048 else 1024,
        "odd": lambda p: 96,
    }
