"""The ZenQSA block indexer port picks exactly what ``qsa_fused_select.select_blocks`` picks: the same cut, exact
ties at the cut taken from the HIGHEST block index down, ascending with ``-1`` first.

SPEC-20 removed the fp32 score workspace: the score kernel writes u16 12-bit bins, the select histograms the
bins and emits the provisional strictly-above bitmap plus the cut bin's candidate ids, and the refine kernel
recomputes the candidates' fp32 values through the same MPP matmul2d path (bitwise-equal to what the score
kernel computed -- measured, job 1212-141906) and runs the sub-passes and the tie walk. The tests map to the
architecture: the select is judged against a numpy mirror of its 12-bit cut on adversarial score patterns (at
the bins level, which is all it reads); the refine's two resolution paths must agree bitwise; and end-to-end
picks are judged against the fp32 reference -- bitwise exactly on structured q/k constructions whose every
score is exact in fp32, within the near-tie bound on random ones.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as qfs
from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs
from yunshu_engine.utils.hardware import is_paravirtual_metal  # noqa: E402

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available() or is_paravirtual_metal(),
    # the hosted runner's paravirtual Metal cannot build these kernels: its SDK lacks
    # MetalPerformancePrimitives (0.1.9 release run); the served Qwen4 path is not offered there either
    reason="needs a physical Apple GPU",
)

TOPK, HI, DIM = 512, 4, 128
DIVISOR = math.sqrt(DIM)
BLOCKS = (300, 8192, 32768)


def patterns(rng, rows, blocks):
    """The adversarial score patterns ``tests/unit/test_qsa_fused_select.py`` judges, plus the one that forces the
    2-pass select's fallback: more blocks than the candidate gather holds (1920) sharing the cut bin's top bits."""
    normal = rng.normal(size=(1, HI, rows, blocks)).astype(np.float32)
    yield "normal", normal
    yield "int0-3", rng.integers(-1, 4, size=(1, HI, rows, blocks)).astype(np.float32)
    yield "all-equal", np.ones((1, HI, rows, blocks), np.float32)
    yield "all-zero-relu", -np.abs(normal)  # every relu is 0: a full-width tie
    cut = np.full((1, HI, rows, blocks), -1.0, np.float32)
    cut[..., :300] = 5.0 + rng.random((1, HI, rows, 300))
    cut[..., 300:1200] = 2.0  # a wide tie straddling the cut, inside the gather
    yield "cutoff-tie", cut
    half = normal.copy()
    half[..., rng.permutation(blocks)[: blocks // 2]] = 0.5
    yield "half-tie", half
    mixed = normal.copy()
    mixed[..., rng.permutation(blocks)[: blocks // 3]] = -0.0  # negative zeros
    yield "neg-zero", mixed
    if blocks >= 2560:
        wide = np.full((1, HI, rows, blocks), -1.0, np.float32)
        wide[..., :500] = 5.0 + rng.random((1, HI, rows, 500))
        wide[..., 500 : 500 + 3000] = (
            2.0  # 3000 equal blocks straddle the cut: the bin overflows the gather
        )
        yield "cut-bin-overflow", wide


def complete_cases(rows, blocks):
    """Every block complete, the last row one short, a shrinking ramp, and rows at / below / one past the top-k."""
    return (
        [blocks] * rows,
        [blocks] * (rows - 1) + [blocks - 1],
        [max(blocks - 3 * r, 1) for r in range(rows)],
        [min(blocks, 300)] * rows,
        [min(blocks, TOPK)] * rows,
        [min(blocks, TOPK + 1)] * rows,
    )


def head_summed(raw):
    """The non-negative fp32 scores ``select_blocks``' kernel derives from ``raw`` ``[1, HI, rows, blocks]``: the
    sum over heads of ``max(score, 0)`` in head order, divided, with a zero score normalised to ``+0.0`` (a
    ``-0.0`` reads back as the largest uint and would sort above every real score)."""
    acc = mx.maximum(raw[:, 0], 0)
    for h in range(1, HI):
        acc = acc + mx.maximum(raw[:, h], 0)
    scores = acc / DIVISOR
    return mx.contiguous(
        mx.where(scores == 0.0, mx.zeros_like(scores), scores)
        .astype(mx.float32)
        .reshape(-1, raw.shape[-1])
    )


def bins_of(scores_np):
    """The u16 bin sidecar for fp32 ``scores`` exactly as the score kernel writes it: ``score >> 19``."""
    return (scores_np.view(np.uint32) >> 19).astype(np.uint16)


def numpy_cut(bins_row, comp, top_k):
    """The numpy mirror of the select's 12-bit cut on one row's bins: the histogram, the top-down scan for the
    bin holding the wanted-th largest key, the provisional strictly-above set and the candidate set."""
    if comp <= top_k:
        return None  # the early path: every complete block is a pick, no cut
    hist = np.bincount(bins_row[:comp].astype(np.int64), minlength=4096)
    above = 0
    for b in range(4095, -1, -1):
        cnt = int(hist[b])
        if above < top_k <= above + cnt:
            wanted = top_k - above
            return {
                "bin0": b,
                "wanted": wanted,
                "all": cnt == wanted,
                "prov": np.flatnonzero(bins_row[:comp] >= b)
                if cnt == wanted
                else np.flatnonzero(bins_row[:comp] > b),
                "cand": np.flatnonzero(bins_row[:comp] == b),
            }
        above += cnt
    raise AssertionError("the histogram never reaches the cut")


def assert_contract(got, complete):
    """The output contract: ascending, ``-1`` first, ``min(top_k, complete)`` picks, and a row with no cut to find
    picks its whole causal range."""
    rows, top_k = got.shape
    for r in range(rows):
        row = got[r]
        real = row[row >= 0]
        pad = top_k - len(real)
        assert list(row[:pad]) == [-1] * pad, f"row {r} is not -1 first"
        assert len(real) == min(top_k, int(complete[r])), (
            f"row {r} has {len(real)} picks, expected {min(top_k, int(complete[r]))}"
        )
        assert list(real) == sorted(real), f"row {r} is not ascending"
        if int(complete[r]) <= top_k:
            assert list(real) == list(range(len(real))), (
                f"row {r} has no cut to find but did not pick its whole causal range"
            )


@needs_metal
@pytest.mark.parametrize("blocks", (300, 8192))
def test_select_from_bins_matches_the_numpy_cut(blocks):
    """SPEC-20: the select reads only the u16 bins, so it is judged at the bins level -- provisional bitmap,
    candidate list, count and cut state against the numpy mirror of its 12-bit cut, on the adversarial pattern
    set (ties at the cut, neg-zeros, an overflowing cut bin) and every complete-count case (rows below / at /
    past the top-k take the early path)."""
    rng = np.random.default_rng(500 + blocks)
    rows = 64
    mask_words = (blocks + 31) // 32
    for complete in complete_cases(rows, blocks):
        comp_mx = mx.contiguous(mx.array(complete, dtype=mx.int32).reshape(-1))
        off = mx.array([0, rows, 0, 0, mask_words], dtype=mx.int32)
        for name, raw_np in patterns(rng, rows, blocks):
            scores_np = np.array(head_summed(mx.array(raw_np)))
            bins = mx.array(bins_of(scores_np))
            prov, cand, count, tstate = qzs._kernel("select", TOPK)(
                inputs=[bins, comp_mx, off],
                grid=(rows * qzs.SELECT_THREADS, 1, 1),
                threadgroup=(qzs.SELECT_THREADS, 1, 1),
                output_shapes=[
                    (rows, mask_words),
                    (rows, qzs.ZEN_MAX_CAND),
                    (rows,),
                    (rows * 3,),
                ],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.int32],
            )
            mx.eval(prov, cand, count, tstate)
            prov_np, cand_np = np.array(prov), np.array(cand)
            count_np, tstate_np = np.array(count), np.array(tstate)
            for r in range(rows):
                c = int(complete[r])
                words = (c + 31) // 32
                cut = numpy_cut(bins_of(scores_np)[r], c, TOPK)
                if cut is None:
                    # the early path: the whole causal range, count 0, nothing for the refine to do
                    want_words = np.array(
                        [
                            0xFFFFFFFF if w * 32 + 32 <= c else (1 << (c - w * 32)) - 1
                            for w in range(words)
                        ],
                        dtype=np.uint32,
                    )
                    assert np.array_equal(prov_np[r, :words], want_words), (
                        f"{name} blocks={blocks} row {r} comp={c}: early-path bitmap wrong"
                    )
                    assert int(count_np[r]) == 0, (
                        f"{name} row {r}: early-path count != 0"
                    )
                    continue
                # the provisional bitmap
                want = np.zeros(words, dtype=np.uint32)
                for b in cut["prov"]:
                    want[b // 32] |= 1 << (b % 32)
                assert np.array_equal(prov_np[r, :words], want), (
                    f"{name} blocks={blocks} row {r} comp={c}: provisional bitmap wrong"
                )
                # the count and the cut state (an all-row has nothing to collect: count -1)
                want_count = -1 if cut["all"] else len(cut["cand"])
                assert int(count_np[r]) == want_count, (
                    f"{name} row {r}: count {int(count_np[r])} != {want_count} candidates"
                )
                assert int(tstate_np[r * 3]) == cut["bin0"], (
                    f"{name} row {r}: bin0 wrong"
                )
                assert int(tstate_np[r * 3 + 1]) == cut["wanted"], (
                    f"{name} row {r}: wanted wrong"
                )
                assert bool(tstate_np[r * 3 + 2]) == cut["all"], (
                    f"{name} row {r}: all wrong"
                )
                # the candidate list: the set when it fits, a subset of the cut bin when it overflows
                if cut["all"]:
                    continue
                got_set = set(
                    cand_np[r, : min(int(count_np[r]), qzs.ZEN_MAX_CAND)].tolist()
                )
                want_set = set(cut["cand"].tolist())
                if len(want_set) <= qzs.ZEN_MAX_CAND:
                    assert got_set == want_set, f"{name} row {r}: candidate set wrong"
                else:
                    assert got_set <= want_set and len(got_set) == qzs.ZEN_MAX_CAND, (
                        f"{name} row {r}: overflowed candidate list wrong"
                    )


@needs_metal
def test_score_kernel_bins_track_the_fp32_matmul():
    """The score kernel's bins against the fp32 matmul ``select_tiled`` scores derive: bf16 operands are exact in
    fp32 and only the dot product's summation order differs, so a bin can flip only when the fp32 score sits
    within rounding distance of a 12-bit bin boundary -- every mismatch must be boundary-adjacent, and the
    mismatch rate stays negligible."""
    rng = np.random.default_rng(11)
    rows, blocks = 64, 8192
    q = mx.array(rng.normal(size=(1, HI, rows, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, 1, blocks, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    complete = np.full(rows, blocks, dtype=np.int32)

    ref = q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
    want = np.array(head_summed(ref))

    row_tiles, block_tiles = (
        rows // qzs.PREFILL_ROWS,
        (blocks + qzs.SCORE_BLOCKS - 1) // qzs.SCORE_BLOCKS,
    )
    steps = min(
        qzs.MAX_STEPS, max(1, -(-row_tiles * block_tiles // qzs.MIN_SCORE_GROUPS))
    )
    bins = qzs._kernel("score", TOPK)(
        inputs=[
            mx.contiguous(q.transpose(0, 2, 1, 3)).reshape(rows, HI, DIM),
            mx.contiguous(k.reshape(1, blocks, DIM)),
            mx.array(complete, dtype=mx.int32),
            qzs._divisor(DIVISOR),
            mx.array([0, rows, 0, steps], dtype=mx.int32),
        ],
        grid=(
            -(-block_tiles // steps) * qzs.SCORE_THREADS,
            row_tiles * qzs.SCORE_THREADS,
            1,
        ),
        threadgroup=(qzs.SCORE_THREADS, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.uint16],
    )[0]
    mx.eval(bins)
    got = np.array(bins)

    want_bits = want.view(np.uint32)
    ref_bins = (want_bits >> 19).astype(np.uint16)
    mismatch = got != ref_bins
    n_mismatch = int(mismatch.sum())
    frac = (want_bits[mismatch] & ((1 << 19) - 1)).astype(np.float64) / float(1 << 19)
    # a bin flip needs the fp32 value within ~1e-3 relative of a boundary; the summation-order difference
    # is ~1e-7 relative, so a boundary-adjacent mismatch is the only legitimate kind
    assert np.all((frac < 1e-3) | (frac > 1.0 - 1e-3)), (
        f"{n_mismatch} bin mismatches, some far from any 12-bit boundary -- the bins writer is wrong"
    )
    assert n_mismatch <= want.size // 1000, (
        f"{n_mismatch} of {want.size} bins differ: too many"
    )


def _structured_qk(rows, blocks, group_k):
    """Exact-value q/k: head 0 of each row is e1 or e2 (disjoint 64-dim supports, every other head zero), so
    every dot product is 64.0 (a sum of 64 ones -- exact in any summation order) or 0.0, and the picks cannot
    be flipped by the bf16/fp32 summation-order ambiguity."""
    q_np = np.zeros((1, HI, rows, DIM), np.float32)
    k_np = np.zeros((1, 1, blocks, DIM), np.float32)
    for r in range(rows):
        q_np[0, 0, r] = group_k["q_row"][r]
    for b in range(blocks):
        k_np[0, 0, b] = group_k["k_block"][b]
    q = mx.array(q_np).astype(mx.bfloat16)
    k = mx.array(k_np).astype(mx.bfloat16)
    return q, k, q_np, k_np


@needs_metal
def test_zen_select_picks_exactly_on_structured_ties():
    """End-to-end bitwise picks on constructions whose every score is exact in fp32 (dots of disjoint
    64-dim support vectors: 64.0 or 0.0 -- no summation-order ambiguity), with hand-computed expected
    picks. The all-equal rows put every block in one bin (count = comp > ZEN_MAX_CAND: the refine's
    dense path) and take the top-k from the HIGHEST index down; the group rows straddle the cut with
    thousands of exactly-equal keys (the tie budget); the short rows take the early path and one row
    whose whole causal range ties takes the all-rows route."""
    rows, blocks = 64, 8192
    e1 = np.zeros(DIM, np.float32)
    e1[:64] = 1.0
    e2 = np.zeros(DIM, np.float32)
    e2[64:] = 1.0

    def mk(q_rows, k_blocks, comp):
        q_np = np.zeros((1, HI, rows, DIM), np.float32)
        k_np = np.zeros((1, 1, blocks, DIM), np.float32)
        for r in range(rows):
            q_np[0, 0, r] = q_rows[r]
        for b in range(blocks):
            k_np[0, 0, b] = k_blocks[b]
        return (
            mx.array(q_np).astype(mx.bfloat16),
            mx.array(k_np).astype(mx.bfloat16),
            mx.array(np.array(comp, dtype=np.int32)[None]),
        )

    hi_ids = list(range(blocks - TOPK, blocks))  # the highest 512 block ids, ascending

    # all-equal: every score 64/inv -- one bin, count = comp > ZEN_MAX_CAND (dense path), top-512 = highest ids
    q_all, k_all, comp_all = mk([e1] * rows, [e1] * blocks, [blocks] * rows)
    got = np.array(qzs.zen_select(q_all, k_all, comp_all, TOPK, DIVISOR))[0]
    assert_contract(got, [blocks] * rows)
    assert np.array_equal(got, np.tile(np.array(hi_ids, np.int32), (rows, 1))), (
        "all-equal rows did not pick the highest top-k block ids"
    )

    # groups: e1 rows tie on blocks [0, 2500), e2 rows tie on [2500, blocks) -- both cuts sit inside
    # multi-thousand-block exact tie sets straddling the top-k (the dense path: 2500 and 5692 candidates)
    q_row = [e1 if r % 2 == 0 else e2 for r in range(rows)]
    k_block = [e1] * 2500 + [e2] * (blocks - 2500)
    q_grp, k_grp, comp_grp = mk(q_row, k_block, [blocks] * rows)
    got = np.array(qzs.zen_select(q_grp, k_grp, comp_grp, TOPK, DIVISOR))[0]
    assert_contract(got, [blocks] * rows)
    want = np.zeros((rows, TOPK), np.int32)
    for r in range(rows):
        want[r] = np.array(
            range(2500 - TOPK, 2500) if r % 2 == 0 else range(blocks - TOPK, blocks),
            np.int32,
        )
    assert np.array_equal(got, want), (
        f"group rows differ: {int((got != want).any(axis=-1).sum())} of {rows} rows"
    )

    # short rows on the group structure: comp 300 and 512 take the early path (whole causal range);
    # comp 513 on an e2 row is one past the top-k with the whole range tied at 0 -- equal keys taken
    # from the highest index down: [1, 513)
    comp_short = [blocks] * (rows - 3) + [300, TOPK, TOPK + 1]
    q_sh, k_sh, comp_sh = mk(q_row, k_block, comp_short)
    got = np.array(qzs.zen_select(q_sh, k_sh, comp_sh, TOPK, DIVISOR))[0]
    assert_contract(got, comp_short)
    assert np.array_equal(
        got[rows - 3], np.array([-1] * (TOPK - 300) + list(range(300)), np.int32)
    )
    assert np.array_equal(got[rows - 2], np.array(list(range(TOPK)), np.int32))
    assert np.array_equal(
        got[rows - 1], np.array(list(range(1, TOPK + 1)), np.int32)
    ), "the 513-tied-row did not take its picks from the highest index down"


@needs_metal
def test_refine_fast_path_equals_forced_dense():
    """The refine kernel's two cut-resolution paths must produce bitwise-equal final bitmaps: run the pipeline
    (rows with ~a few dozen candidates each take the sorted fast path), then re-run the refine with every
    row's COUNT overridden past ZEN_MAX_CAND -- the dense path recomputes every block's value and runs the
    full radix + word-walk emit on the same cut state -- and compare."""
    rng = np.random.default_rng(77)
    rows, blocks = 64, 8192
    q4 = mx.array(rng.normal(size=(1, HI, rows, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k3 = mx.array(rng.normal(size=(1, 1, blocks, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp_np = np.array([blocks] * (rows - 2) + [blocks - 500, blocks - 5], np.int32)
    complete = mx.array(comp_np[None])
    q2 = mx.contiguous(q4.transpose(0, 2, 1, 3)).reshape(rows, HI, DIM)
    keys = mx.contiguous(k3.reshape(1, blocks, DIM))
    comp = mx.contiguous(complete.astype(mx.int32).reshape(-1))
    div = qzs._divisor(DIVISOR)
    mask_words = (blocks + 31) // 32
    block_tiles = (blocks + qzs.SCORE_BLOCKS - 1) // qzs.SCORE_BLOCKS
    steps = min(
        qzs.MAX_STEPS,
        max(1, -(-(rows // qzs.PREFILL_ROWS) * block_tiles // qzs.MIN_SCORE_GROUPS)),
    )
    off = mx.array([0, rows, 0, steps, mask_words], dtype=mx.int32)

    bins = qzs._kernel("score", TOPK)(
        inputs=[q2, keys, comp, div, off],
        grid=(
            -(-block_tiles // steps) * qzs.SCORE_THREADS,
            (rows // qzs.PREFILL_ROWS) * qzs.SCORE_THREADS,
            1,
        ),
        threadgroup=(qzs.SCORE_THREADS, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.uint16],
    )[0]
    prov, cand, count, tstate = qzs._kernel("select", TOPK)(
        inputs=[bins, comp, off],
        grid=(rows * qzs.SELECT_THREADS, 1, 1),
        threadgroup=(qzs.SELECT_THREADS, 1, 1),
        output_shapes=[
            (rows, mask_words),
            (rows, qzs.ZEN_MAX_CAND),
            (rows,),
            (rows * 3,),
        ],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.int32],
    )
    mx.eval(prov, cand, count)
    n_fast = int((np.array(count) > 0).sum())
    assert n_fast > 0, "no row took the candidate path"

    q_pad = mx.concatenate(
        [q2.reshape(rows, HI * DIM), mx.zeros((4, HI * DIM), dtype=q2.dtype)]
    )
    grid = (rows * qzs.SELECT_THREADS, 1, 1)

    def refine(count_arr):
        return qzs._kernel("refine", TOPK)(
            inputs=[cand, count_arr, tstate, prov, q_pad, keys, div, comp, off],
            grid=grid,
            threadgroup=(qzs.SELECT_THREADS, 1, 1),
            output_shapes=[(rows, mask_words)],
            output_dtypes=[mx.uint32],
        )[0]

    fast = refine(count)
    dense = refine(mx.full((rows,), qzs.ZEN_MAX_CAND + 1, mx.int32))
    mx.eval(fast, dense)
    fast_np, dense_np = np.array(fast), np.array(dense)
    # refine writes only the words that hold a row's complete blocks; the words past them are never written
    # (uninitialized output, whatever an earlier test left in the reused buffer) and expand never reads them
    # (it bounds by `comp`), so only the valid words are compared
    valid = np.arange(mask_words)[None, :] < ((comp_np + 31) // 32)[:, None]
    differ = ((fast_np != dense_np) & valid).any(axis=-1)
    assert not differ.any(), (
        f"the fast and dense refine paths differ on {int(differ.sum())} of {rows} rows, first row "
        f"{int(differ.argmax())}"
    )
    # and the end-to-end picks from both agree with the full zen_select
    got = qzs.zen_select(q4, k3, complete, TOPK, DIVISOR)
    mx.eval(got)
    picks_fast = np.array(
        qzs._kernel("expand", TOPK)(
            inputs=[fast, comp, off],
            grid=grid,
            threadgroup=(qzs.SELECT_THREADS, 1, 1),
            output_shapes=[(rows * TOPK,)],
            output_dtypes=[mx.int32],
        )[0]
    ).reshape(rows, TOPK)
    assert_contract(picks_fast, comp_np)
    assert np.array_equal(picks_fast, np.array(got)[0]), (
        "the manual pipeline differs from zen_select"
    )


@needs_metal
def test_zen_select_picks_what_select_tiled_picks():
    """The whole port against the path it replaces: the picks agree except where a score's last bits flip a near
    tie at the cut, and every row keeps the contract."""
    rng = np.random.default_rng(7)
    rows, blocks = 128, 8192
    q = mx.array(rng.normal(size=(1, HI, rows, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, 1, blocks, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp = (np.arange(rows, dtype=np.int32) * 37 + 600).clip(0, blocks)
    comp[-3:] = (
        300,
        TOPK - 1,
        TOPK,
    )  # below, at and one past the top-k: -1 padding and the cut boundary
    complete = mx.array(comp[None])

    want = qfs.select_tiled(
        q.astype(mx.float32), k.astype(mx.float32), complete, TOPK, DIVISOR
    )
    got = qzs.zen_select(q, k, complete, TOPK, DIVISOR)
    mx.eval(want, got)
    want_np, got_np = np.array(want)[0], np.array(got)[0]

    assert_contract(got_np, comp)
    differ = (want_np != got_np).any(axis=-1)
    n_diff = int(differ.sum())
    print(f"qsa_zen_select vs select_tiled: {n_diff} of {rows} rows' picks differ")
    for r in np.flatnonzero(differ):
        swap = len(set(want_np[r].tolist()) ^ set(got_np[r].tolist()))
        assert swap <= 2, f"row {r} differs in {swap} blocks, more than a near-tie flip"
    assert n_diff <= max(2, rows // 64), (
        f"{n_diff} of {rows} rows differ: more than near ties at the cut explain"
    )


@needs_metal
def test_zen_select_spans_chunks_and_banks(monkeypatch):
    """The batching boundaries: at 64K blocks the 32 MiB bound leaves 192-row chunks (the workspace is bins +
    candidate lists + bitmaps), so 256 rows per bank run as two chunks, and two banks make every chunk read its
    own rows' complete counts (offset by bank and by chunk). The boundary rows sit either side of the chunk
    split. Compared against select_tiled over the whole call, so a chunk or bank that reads another's complete
    counts fails loudly.

    The budget is pinned to the old 32 MiB bound: at the 256 MiB default this shape is ONE chunk and the
    two-chunk boundary coverage below would be lost (the new default's own batching is judged by
    test_score_budget_sizes_the_row_batches)."""
    from yunshu_engine import settings

    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "32")
    assert settings.get_int("YUNSHU_QSA_SCORE_BUDGET_MB") == 32
    rng = np.random.default_rng(23)
    rows, blocks = (
        256,
        65536,
    )  # cache_rows = 192 at 65536 blocks (bins + lists + bitmaps): two chunks per bank
    step = max(blocks // (rows * 2), 1)
    q = mx.array(rng.normal(size=(2, HI, rows, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(2, 1, blocks, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp = np.stack(
        [
            (np.arange(rows, dtype=np.int32) * step + 1500).clip(0, blocks),
            (np.arange(rows, dtype=np.int32) * step + 2500).clip(0, blocks),
        ]
    )
    comp[:, rows // 2 - 1] = (
        300  # a short row, the last of the first chunk: -1 padding at the split
    )
    comp[:, rows // 2] = (
        blocks - 1
    )  # one block short, the first row of the second chunk
    complete = mx.array(comp)

    want = qfs.select_tiled(
        q.astype(mx.float32), k.astype(mx.float32), complete, TOPK, DIVISOR
    )
    got = qzs.zen_select(q, k, complete, TOPK, DIVISOR)
    mx.eval(want, got)
    want_np, got_np = np.array(want), np.array(got)

    for b in range(2):
        assert_contract(got_np[b], comp[b])
    differ = (want_np != got_np).any(axis=-1)
    n_diff = int(differ.sum())
    print(
        f"qsa_zen_select 2 banks x {rows} rows at {blocks} blocks (2 chunks each): "
        f"{n_diff} of {want_np.shape[0] * want_np.shape[1]} rows' picks differ"
    )
    for b, r in zip(*np.nonzero(differ), strict=True):
        swap = len(set(want_np[b, r].tolist()) ^ set(got_np[b, r].tolist()))
        assert swap <= 2, (
            f"bank {b} row {r} differs in {swap} blocks, more than a near-tie flip"
        )
    assert n_diff <= 8, f"{n_diff} rows differ: more than near ties at the cut explain"


@needs_metal
def test_score_budget_sizes_the_row_batches(monkeypatch):
    """SPEC-13: YUNSHU_QSA_SCORE_BUDGET_MB is the per-call score workspace budget that sizes the row
    batches. At 65536 blocks -- the block count where ZenQSA's old 32 MiB bound split a 256-row prompt
    into small chunks -- the 256 MiB default keeps the whole prompt in ONE batch while the old bound
    splits it. A row's picks do not depend on the batch split, so both must pick exactly the same blocks
    (equality, not closeness), and both must match select_tiled within the near-tie bound.
    An unusable (0) budget falls back to the default."""
    from yunshu_engine import settings

    setting = settings.REGISTRY["YUNSHU_QSA_SCORE_BUDGET_MB"]
    assert setting.default == 256
    assert setting.stability == "stable"
    assert (
        not setting.decide and not setting.added
    )  # measured and decided: a stable knob
    assert setting.default_source.startswith("measured:")
    assert setting.applies == "reload"

    rows, blocks = (
        256,
        65536,
    )  # 32 MiB -> cache_rows 192 (two chunks); 256 MiB -> 1728 (one chunk)
    assert qzs._cache_bytes() == 256 << 20
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "32")
    assert qzs._cache_bytes() == 32 << 20
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "0")
    assert qzs._cache_bytes() == 256 << 20, (
        "an unusable budget falls back to the default"
    )

    rng = np.random.default_rng(31)
    q = mx.array(rng.normal(size=(1, HI, rows, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, 1, blocks, DIM)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp = np.array([blocks] * (rows - 1) + [blocks - 500], np.int32)
    complete = mx.array(comp)[None]

    want = qfs.select_tiled(
        q.astype(mx.float32), k.astype(mx.float32), complete, TOPK, DIVISOR
    )
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "256")
    got_new = qzs.zen_select(q, k, complete, TOPK, DIVISOR)
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "32")
    got_old = qzs.zen_select(q, k, complete, TOPK, DIVISOR)
    mx.eval(want, got_new, got_old)
    want_np, new_np, old_np = np.array(want), np.array(got_new), np.array(got_old)

    assert_contract(new_np[0], comp)
    assert_contract(old_np[0], comp)
    assert (new_np == old_np).all(), (
        "picks differ between the one-chunk (256 MiB) and two-chunk (32 MiB) splits"
    )
    for name, got_np in (("256MiB", new_np), ("32MiB", old_np)):
        differ = (want_np != got_np).any(axis=-1)
        n_diff = int(differ.sum())
        assert n_diff <= 8, (
            f"{name}: {n_diff} rows differ: more than near ties at the cut explain"
        )
        for b, r in zip(*np.nonzero(differ), strict=True):
            swap = len(set(want_np[b, r].tolist()) ^ set(got_np[b, r].tolist()))
            assert swap <= 2, (
                f"{name} row {r} differs in {swap} blocks, more than a near-tie flip"
            )


def test_the_zen_path_is_on_by_default_and_gated_by_shape(monkeypatch):
    """``YUNSHU_QSA_ZEN_SELECT`` is on by default (the measured win; the opt-out stays for A/B and bisecting),
    and the gate needs 64 rows, more blocks than the top-k and bf16 operands (the ported geometry): everything
    else stays on the fp32 matmul path."""
    from yunshu_engine import settings

    setting = settings.REGISTRY["YUNSHU_QSA_ZEN_SELECT"]
    assert setting.default is True
    assert setting.stability == "stable"
    assert (
        not setting.decide and not setting.added
    )  # measured and decided: a stable opt-out, no longer an experiment
    assert setting.default_source.startswith("measured:")

    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        query = mx.zeros((1, HI, 128, DIM), dtype=mx.bfloat16)
        keys = mx.zeros((1, 1, 4096, DIM), dtype=mx.bfloat16)
        assert qfs.zen_rows(query, keys, TOPK) == 128, "on by default"
        monkeypatch.setenv("YUNSHU_QSA_ZEN_SELECT", "0")
        assert qfs.zen_rows(query, keys, TOPK) == 0, "the opt-out runs the fp32 path"
        monkeypatch.setenv("YUNSHU_QSA_ZEN_SELECT", "1")
        assert qfs.zen_rows(mx.zeros((1, HI, 63, DIM), mx.bfloat16), keys, TOPK) == 0
        assert qfs.zen_rows(query, mx.zeros((1, 1, TOPK, DIM), mx.bfloat16), TOPK) == 0
        assert qfs.zen_rows(query.astype(mx.float32), keys, TOPK) == 0
    finally:
        mx.set_default_device(device)
