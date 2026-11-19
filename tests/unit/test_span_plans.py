"""Frozen oracle: the three span functions ``blocks/span.span_end`` / ``cut`` replaced, and the layers' plans."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from yunshu_engine.blocks import span

TAIL_ALIGN = 64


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


def _row(n: int, ckpts: list[int]):
    return SimpleNamespace(req=SimpleNamespace(ids=list(range(n))), ckpts=ckpts)


def _atoms():
    return {
        "flat512": lambda p: 512,
        "flat64": lambda p: 64,
        "long": lambda p: 512 if p < 2048 else 1024,
        "odd": lambda p: 96,
    }


CASES = list(
    itertools.product(
        (1, 63, 64, 65, 127, 128, 129, 500, 512, 513, 1000, 2047, 2048, 2049, 5000),
        ([], [64], [128, 1024], [300], [64, 640, 2048], [1, 2]),
        _atoms().items(),
    )
)


@pytest.mark.parametrize("n,ckpts,atom_item", CASES, ids=lambda x: str(x)[:24])
def test_cut_equals_the_old_grid_and_aligned_cuts(n, ckpts, atom_item) -> None:
    atom = atom_item[1]
    row = _row(n, ckpts)
    for start in sorted(
        {0, 1, 63, 64, 100, 128, 500, 512, 1000, 2048, 2500} & set(range(n))
    ):
        assert span.cut(row, start, atom, tail=False) == grid_cut(row, start, atom)
        assert span.cut(row, start, atom, tail=True) == aligned_cut(row, start, atom)


@pytest.mark.parametrize("n,ckpts,atom_item", CASES, ids=lambda x: str(x)[:24])
def test_span_end_equals_the_old_grid_and_run_plans(n, ckpts, atom_item) -> None:
    atom = atom_item[1]
    row = _row(n, ckpts)
    for start in sorted({0, 64, 128, 512, 1024, 2048} & set(range(n))):
        for budget in (1, 512, 1024, 2048, 8192):
            assert span.span_end(row, start, budget, atom, aligned=False) == grid_cut(
                row, start, atom
            )
            assert span.span_end(row, start, budget, atom, aligned=True) == aligned_run(
                row, start, budget, atom
            )


def test_each_layer_declares_the_plan_it_had() -> None:
    pytest.importorskip("mlx_vlm")
    from yunshu_engine.arch.qwen4.layer import FlashNextLayer
    from yunshu_engine.arch.qwen35.layer import PackedLayer
    from yunshu_engine.round_driver.layer import DenseLayer, GenericLayer

    assert PackedLayer.aligned_spans is True
    assert FlashNextLayer.aligned_spans is False
    assert GenericLayer.aligned_spans is False and DenseLayer.aligned_spans is False
    assert GenericLayer.scoring_span == 32  # the old SCORING_SPAN
    assert PackedLayer.scoring_span is None and FlashNextLayer.scoring_span is None


@pytest.mark.parametrize("scoring", [False, True])
def test_layer_span_end_equals_the_old_layer_rules(scoring: bool) -> None:
    pytest.importorskip("mlx_vlm")
    from yunshu_engine.arch.qwen4.layer import FlashNextLayer
    from yunshu_engine.arch.qwen35.layer import PackedLayer
    from yunshu_engine.round_driver.layer import GenericLayer

    atom = _atoms()["flat64"]
    row = _row(700, [128])
    for start in (0, 64, 128, 640):
        packed = PackedLayer.__new__(PackedLayer)
        fn = FlashNextLayer.__new__(FlashNextLayer)
        gen = GenericLayer.__new__(GenericLayer)
        assert packed.span_end(
            row, start, 4096, atom=atom, scoring=scoring
        ) == aligned_run(row, start, 4096, atom)
        assert fn.span_end(row, start, 4096, atom=atom, scoring=scoring) == grid_cut(
            row, start, atom
        )
        want = grid_cut(row, start, atom)
        if scoring:
            want = min(want, start + 32)
        assert gen.span_end(row, start, 4096, atom=atom, scoring=scoring) == want
