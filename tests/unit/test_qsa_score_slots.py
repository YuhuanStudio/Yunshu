"""SPEC-27 lever (e1): the per-slot decode score kernel against the per-row matmul it replaces.

The reference contract (mlx-serve ``batched_slots.zig``): the batched score sheet matches the
per-row fp32 scores within the reduction-order bound (2e-4 max diff — the kernel's 4-step
butterfly sums the 128 dims in a different order than the matmul), and the picked-block sets
are equal. These run the same contract on yunshu's shapes (4 indexer heads, head_dim 128,
query windows T=1 — plain steps and head draft steps — and T=2, the width-2 MTP verify window
the driver's decode steps mostly are) through yunshu's own ``select_blocks`` — both of its
select paths (the few-rows split and the one-threadgroup-per-row kernel) — plus the decline
paths that keep a caller on the per-row flow. The pick-equality cases use integer-quantized
bf16 operands: their dot products are exact in fp32 under any reduction order, so the picks
must be equal, ties included (the tie-break at the cut is the select contract's). The
continuous-data case carries the 2e-4 bound; production-scale near-tie behaviour is the branch
quality gate's job.
"""

from __future__ import annotations

import math

import mlx.core as mx
import pytest

from yunshu_engine import engagement
from yunshu_engine.arch.qwen4.kernels import qsa_score_slots as ss
from yunshu_engine.arch.qwen4.kernels.qsa_fused_select import select_blocks
from yunshu_engine.kernels import select

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

DIVISOR = math.sqrt(ss.DIM)
TOP_K = 512


def _declines(who: str) -> dict[str, int]:
    return {
        r: n
        for (op, impl, r), n in select.declines().items()
        if (op, impl) == ("qsa", who)
    }


def _rand(shape, seed):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def _int_bf16(shape, seed):
    # integer operands in [-2, 2]: bf16-exact, and every dot product is an integer <= 512,
    # exact in fp32 under any reduction order — the two paths must agree bit-for-bit.
    return (mx.random.normal(shape, key=mx.random.key(seed)) > 0.0).astype(
        mx.int32
    ) * 4 - 2


def _banks(nbs, seed0):
    return [_rand((nb, ss.DIM), seed0 + 17 * i) for i, nb in enumerate(nbs)]


def _row_scores(b, queries, banks):
    """The per-row path's own arithmetic for row b: its bf16 query window against a view of
    its cached fp32 bank copy (select_tiled's keys = pooled.astype(f32).transpose — no hidden
    copy)."""
    q = queries[b : b + 1].astype(mx.float32)  # [1, heads, T, dim]
    keys = banks[b].astype(mx.float32).T[None, None]  # [1, 1, dim, nb]
    return q @ keys  # [1, heads, T, nb]


# The reference's own case shapes: small banks (the one-threadgroup select path) and the
# 4096-block bank (the few-rows split path's MIN_BLOCKS boundary).
REF_CASES = [[520, 613, 700, 577, 640], [2048, 2500, 3100, 4096]]


@pytest.mark.parametrize("nbs", REF_CASES)
@pytest.mark.parametrize("t", [1, 2])
def test_score_sheet_matches_the_per_row_matmul(nbs, t):
    c = len(nbs)
    queries = _rand((c, ss.HEADS, t, ss.DIM), 0x51A0)
    banks = _banks(nbs, 0xCAFE)
    sheet = ss.score_slots(queries, banks, nbs)
    assert sheet is not None
    assert sheet.shape == (c, ss.HEADS, t, max(nbs))
    assert sheet.dtype == mx.float32
    for b, nb in enumerate(nbs):
        ref = _row_scores(b, queries, banks)
        diff = mx.max(mx.abs(sheet[b, :, :, :nb] - ref[0, :, :, :]))
        mx.eval(diff)
        # the reference's bound: the butterfly reduction order differs from the matmul's by
        # <= 2e-4 on random bf16 data (batched_slots.zig's contract test).
        assert float(diff) < 2e-4


@pytest.mark.parametrize("nbs", REF_CASES + [[75000]])
@pytest.mark.parametrize("t", [1, 2])
def test_picked_blocks_equal_the_per_row_path(nbs, t):
    c = len(nbs)
    queries = _int_bf16((c, ss.HEADS, t, ss.DIM), 0xBEEF).astype(mx.bfloat16)
    banks = [
        _int_bf16((nb, ss.DIM), 0x1234 + 7 * i).astype(mx.bfloat16)
        for i, nb in enumerate(nbs)
    ]
    sheet = ss.score_slots(queries, banks, nbs)
    assert sheet is not None
    batched = select_blocks(
        sheet, mx.array([[nb] * t for nb in nbs], dtype=mx.int32), TOP_K, DIVISOR
    )  # [C, T, TOP_K]
    for b, nb in enumerate(nbs):
        ref = _row_scores(b, queries, banks)
        # integer operands: the sheet and the per-row scores are the same exact fp32 values.
        same_scores = mx.max(mx.abs(sheet[b, :, :, :nb] - ref[0, :, :, :]))
        mx.eval(same_scores)
        assert float(same_scores) == 0.0
        row_picks = select_blocks(
            ref, mx.array([[nb] * t], dtype=mx.int32), TOP_K, DIVISOR
        )[0]  # [T, TOP_K]
        assert bool(mx.array_equal(batched[b], row_picks))


@pytest.mark.parametrize("t", [1, 2])
def test_the_long_shape_covers_its_last_partial_chunk(t):
    # 75000 blocks = 1171 full 64-block chunks + a partial one: the last columns must be
    # written (the 300K-context decode shape, one slot).
    nb = 75000
    queries = _rand((1, ss.HEADS, t, ss.DIM), 0x0DD1)
    bank = _rand((nb, ss.DIM), 0x0DD2)
    sheet = ss.score_slots(queries, [bank], [nb])
    assert sheet is not None and sheet.shape == (1, ss.HEADS, t, nb)
    ref = _row_scores(0, queries, [bank])
    for col in (nb - 1, nb - 2, nb // 2, 0):
        diff = mx.max(mx.abs(sheet[0, :, :, col] - ref[0, :, :, col]))
        mx.eval(diff)
        assert float(diff) < 2e-4


def test_per_position_complete_masks_the_earlier_position():
    # The T=2 verify-window shape: position 0 completes two blocks fewer than the bank (the
    # two positions' visible counts differ by the window width). top_k < nb so the selection
    # discriminates — the batched picks must equal the per-row path's picks under the same
    # per-position complete counts, and position 0's picks must never name a block at or past
    # its own complete count.
    nb, t, top_k = 64, 2, 32
    queries = _int_bf16((1, ss.HEADS, t, ss.DIM), 0x0077).astype(mx.bfloat16)
    bank = _int_bf16((nb, ss.DIM), 0x0088).astype(mx.bfloat16)
    sheet = ss.score_slots(queries, [bank], [nb])
    assert sheet is not None
    complete = mx.array([[nb - 2, nb]], dtype=mx.int32)
    picks = select_blocks(sheet, complete, top_k, DIVISOR)[0]  # [T, top_k]
    ref = _row_scores(0, queries, [bank])
    row_picks = select_blocks(ref, complete, top_k, DIVISOR)[0]
    mx.eval(picks, row_picks)
    assert bool(mx.array_equal(picks, row_picks))
    # no pick at position 0 names a block at or past its own complete count (the picks are
    # ascending with -1 first, and -1 is below every block index, so the max is the check —
    # MLX has no boolean indexing).
    assert float(mx.max(picks[0])) < nb - 2


def test_declines_keep_the_caller_on_the_per_row_path():
    good_q = mx.zeros((2, ss.HEADS, 1, ss.DIM)).astype(mx.bfloat16)
    good_bank = mx.zeros((64, ss.DIM)).astype(mx.bfloat16)
    before = dict(_declines("score_slots"))

    def declined(queries, banks, nbs):
        return ss.score_slots(queries, banks, nbs) is None

    assert declined(good_q.astype(mx.float32), [good_bank, good_bank], [64, 64])
    assert declined(
        mx.zeros((13, ss.HEADS, 1, ss.DIM)).astype(mx.bfloat16),
        [good_bank] * 13,
        [64] * 13,
    )
    assert declined(good_q, [], [])
    assert declined(
        mx.zeros((1, ss.HEADS, 1, ss.DIM)).astype(mx.bfloat16),
        [mx.zeros((0, ss.DIM)).astype(mx.bfloat16)],
        [0],
    )  # empty bank
    assert declined(good_q, [mx.zeros((64, ss.DIM))], [64])  # f32 bank
    assert declined(
        mx.zeros((2, ss.HEADS, 5, ss.DIM)).astype(mx.bfloat16),
        [good_bank, good_bank],
        [64, 64],
    )  # T beyond MAX_T
    assert declined(
        mx.zeros((2, ss.HEADS, 0, ss.DIM)).astype(mx.bfloat16),
        [good_bank, good_bank],
        [64, 64],
    )  # T == 0
    assert declined(good_q, [good_bank], [])  # length mismatch
    after = _declines("score_slots")
    assert sum(after.values()) - sum(before.values()) == 8


def test_engagement_counts_calls_and_slots():
    queries = mx.zeros((3, ss.HEADS, 1, ss.DIM)).astype(mx.bfloat16)
    banks = [mx.zeros((64, ss.DIM)).astype(mx.bfloat16) for _ in range(3)]
    calls_before = engagement.value("qsa.score_slots.calls")
    sheet = ss.score_slots(queries, banks, [64, 64, 64])
    assert sheet is not None
    mx.eval(sheet)
    assert engagement.value("qsa.score_slots.calls") == calls_before + 1
    assert engagement.value("qsa.score_slots.slots").get(3, 0) >= 1
