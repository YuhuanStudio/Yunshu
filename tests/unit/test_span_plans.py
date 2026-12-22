"""Frozen oracle: the three span functions ``blocks/span.span_end`` / ``cut`` replaced, and the layers' plans."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any, cast

import pytest

from tests.support.span_plans_support import (  # noqa: F401,F811
    TAIL_ALIGN,
    _atoms,
    _row,
    aligned_cut,
    aligned_run,
)
from yunshu_engine import engagement
from yunshu_engine.blocks import span


def production_atom(p: int) -> int:
    """The round driver's atom(): 512 below LONG_FROM, 2048 beyond."""
    return 512 if p < 16384 else 2048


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
            want = grid_cut(row, start, atom)
            if want - start > budget:
                # SPEC-65: the beside-decode cap truncates the atom, floored to the 64 grid
                # ... but never past the atom's own cut (the prompt's end, a checkpoint)
                want = min(
                    want,
                    start + max((budget // TAIL_ALIGN) * TAIL_ALIGN, TAIL_ALIGN),
                )
            assert span.span_end(row, start, budget, atom, aligned=False) == want
            if budget >= atom(start):
                # frozen: a budget of at least one atom never caps -- an alone prefill
                # keeps the old plan exactly (single-stream TTFT unchanged)
                assert span.span_end(
                    row, start, budget, atom, aligned=False
                ) == grid_cut(row, start, atom)
            assert span.span_end(row, start, budget, atom, aligned=True) == aligned_run(
                row, start, budget, atom
            )


def test_beside_decode_cap_props() -> None:
    """SPEC-65: while other rows decode the cap keeps every span on the 64 grid, never past the
    checkpoint cut, and the checkpoint beyond a capped span is reached one span later."""
    engagement.reset()
    atom = production_atom
    n = 50_000
    row = _row(n, [])
    start = 16_384  # a 2048 atom
    for budget in (1, 63, 64, 100, 512):
        end = span.span_end(row, start, budget, atom, aligned=False)
        assert end - start == max((budget // TAIL_ALIGN) * TAIL_ALIGN, TAIL_ALIGN)
        assert end % TAIL_ALIGN == start % TAIL_ALIGN == 0
    # a checkpoint cut shorter than the budget wins; the cap does not fire
    ck = _row(n, [start + 300])
    assert span.span_end(ck, start, 512, atom, aligned=False) == start + 300
    # the cap floors to one TAIL_ALIGN, never below
    assert span.span_end(row, start, 0, atom, aligned=False) == start + TAIL_ALIGN
    # a checkpoint beyond the capped span is cut at the next span
    ck2 = _row(n, [start + 600])
    capped = span.span_end(ck2, start, 512, atom, aligned=False)
    assert capped == start + 512
    assert span.span_end(ck2, capped, 512, atom, aligned=False) == start + 600
    # alone (idle budget >= one atom): the old plan exactly, and no counter
    engagement.reset()
    assert span.span_end(row, start, 2048, atom, aligned=False) == start + 2048
    assert span.span_end(row, 0, 2048, atom, aligned=False) == 512
    assert "prefill_span_bounded" not in engagement.snapshot()


def test_beside_decode_cap_counts_engagement() -> None:
    """The counter proves the cap engaged: once per capped span, never for an alone prefill."""
    engagement.reset()
    atom = production_atom
    row = _row(50_000, [])
    span.span_end(row, 16_384, 512, atom, aligned=False)
    span.span_end(row, 16_896, 512, atom, aligned=False)
    span.span_end(row, 0, 512, atom, aligned=False)  # a 512 atom fits: no cap
    assert engagement.snapshot()["prefill_span_bounded"]["count"] == 2


def test_each_layer_declares_the_plan_it_had() -> None:
    pytest.importorskip("mlx_vlm")
    from yunshu_engine.arch import registry

    packed, fn = registry.adapter("qwen3_5"), registry.adapter("flash_next")
    gen, dense = registry.adapter("generic"), registry.adapter("dense")
    assert packed.aligned_spans is True
    assert fn.aligned_spans is False
    assert gen.aligned_spans is False and dense.aligned_spans is False
    assert gen.scoring_span == 32  # the old SCORING_SPAN
    assert packed.scoring_span is None and fn.scoring_span is None


@pytest.mark.parametrize("scoring", [False, True])
def test_layer_span_end_equals_the_old_layer_rules(scoring: bool) -> None:
    pytest.importorskip("mlx_vlm")
    from types import SimpleNamespace

    from tests.support.driver_layers import layer

    atom = _atoms()["flat64"]
    row = _row(700, [128])
    for start in (0, 64, 128, 640):
        lm = SimpleNamespace()
        packed = layer("qwen3_5", lm)
        fn = layer("flash_next", lm)
        gen = layer("generic", lm)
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


def test_the_cap_never_ends_a_span_past_the_prompt_or_a_checkpoint() -> None:
    """A 38-token prompt that gets the leftover of a step's budget (< 64) used to end at start + 64 = 64 > 38: the row's ``done``
    passed its prompt length, it never counted as waiting for prefill nor as decoding, and the runner spun on it forever
    (the intermittent hang of test_batched_row_equals_the_row_alone_and_a_dead_end_fails_only_its_row, 4 of 20 runs)."""
    atom = production_atom
    for n in (1, 38, 63, 64, 100):
        row = _row(n, [])
        for budget in (0, 1, 10, 63):
            for start in range(0, n, 7):
                end = span.span_end(row, start, budget, atom, aligned=False)
                assert start < end <= n, (n, start, budget, end)
    ck = _row(200, [90])
    for budget in (0, 10, 63):
        assert span.span_end(ck, 64, budget, atom, aligned=False) <= 90
