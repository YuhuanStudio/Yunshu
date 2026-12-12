"""The ZenQSA block indexer port picks exactly what ``qsa_fused_select.select_blocks`` picks: the same cut, exact
ties at the cut taken from the HIGHEST block index down, ascending with ``-1`` first.

The score kernel is judged against the fp32 matmul ``select_tiled`` runs (bf16 operands are exact in fp32 and a
bf16 x bf16 product is exact in fp32, so only the dot product's summation order differs); the select is fed the very
scores ``select_blocks`` would derive, so its picks must be identical, not close.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as qfs
from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="needs a Metal GPU"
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


def select_from_scores(scores, complete, blocks):
    """Kernel B (the 2-pass select) plus the ascending write, on fp32 ``scores`` ``[rows, blocks]`` and
    ``complete`` ``[rows]``: the picks ``[rows, top_k]`` int32."""
    rows = int(scores.shape[0])
    comp = mx.contiguous(mx.array(complete, dtype=mx.int32).reshape(-1))
    off = mx.array([0, rows, 0, 0, (blocks + 31) // 32], dtype=mx.int32)
    bits = qzs._kernel("select", TOPK)(
        inputs=[scores, comp, off],
        grid=(rows * qzs.SELECT_THREADS, 1, 1),
        threadgroup=(qzs.SELECT_THREADS, 1, 1),
        output_shapes=[(rows, (blocks + 31) // 32)],
        output_dtypes=[mx.uint32],
    )[0]
    return qzs._kernel("expand", TOPK)(
        inputs=[bits, comp, off],
        grid=(rows * qzs.SELECT_THREADS, 1, 1),
        threadgroup=(qzs.SELECT_THREADS, 1, 1),
        output_shapes=[(rows * TOPK,)],
        output_dtypes=[mx.int32],
    )[0].reshape(rows, TOPK)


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
@pytest.mark.parametrize("blocks", BLOCKS)
def test_select_picks_what_select_blocks_picks(blocks):
    """The same scores in, the same picks out: every pattern, including the ties at the cut and the cut bin that
    overflows the candidate gather."""
    rng = np.random.default_rng(blocks)
    rows = 64
    for complete in complete_cases(rows, blocks):
        comp = mx.array(np.array(complete, dtype=np.int32)[None])
        for name, raw_np in patterns(rng, rows, blocks):
            raw = mx.array(raw_np)
            want = qfs.select_blocks(raw, comp, TOPK, DIVISOR)
            got = select_from_scores(head_summed(raw), complete, blocks)
            mx.eval(want, got)
            want_np, got_np = np.array(want)[0], np.array(got)
            assert np.array_equal(want_np, got_np), (
                f"{name} blocks={blocks} complete[:4]={complete[:4]} "
                f"first differing row {int((want_np != got_np).any(axis=-1).argmax())}"
            )


@needs_metal
def test_score_kernel_matches_the_fp32_matmul():
    """Kernel A on bf16 operands (the dtype the real path carries) against ``select_tiled``'s fp32 matmul: the
    operands are the same numbers, so only the dot product's summation order differs."""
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

    row_tiles, block_tiles = rows // qzs.PREFILL_ROWS, (blocks + 31) // 32
    steps = min(
        qzs.MAX_STEPS, max(1, -(-row_tiles * block_tiles // qzs.MIN_SCORE_GROUPS))
    )
    scores = qzs._kernel("score", TOPK)(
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
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(scores)
    got = np.array(scores)

    scale = float(np.abs(want).max())
    max_abs = float(np.abs(want - got).max())
    rel = max_abs / scale if scale > 0 else max_abs
    print(
        f"qsa_zen score kernel: max abs {max_abs:.3e} against a largest score of {scale:.3f} "
        f"({rel:.3e} relative)"
    )
    assert rel <= 1e-5, (
        f"the score kernel differs from the fp32 matmul by {max_abs:.3e} absolute "
        f"({rel:.3e} relative to the largest score {scale:.3f}), over the 1e-5 bound"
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
    """The batching boundaries: at 256K blocks the 32 MiB score bound leaves 128-row chunks, so 256 rows per bank
    run as two chunks, and two banks make every chunk read its own rows' complete counts (offset by bank and by
    chunk). The boundary rows sit either side of the chunk split. Compared against select_tiled over the whole
    call, so a chunk or bank that reads another's complete counts fails loudly.

    The budget is pinned to the old 32 MiB bound: at the 1 GiB default this shape is ONE chunk and the
    two-chunk boundary coverage below would be lost (the new default's own batching is judged by
    test_score_budget_sizes_the_row_batches)."""
    from yunshu_engine import settings

    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "32")
    assert settings.get_int("YUNSHU_QSA_SCORE_BUDGET_MB") == 32
    rng = np.random.default_rng(23)
    rows, blocks = 256, 65536  # cache_rows = 128 at 65536 blocks: two chunks per bank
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
    into 128-row chunks -- the 256 MiB default keeps the whole prompt in ONE batch while the old
    bound splits it in two. A row's scores do not depend on the batch split, so both must pick exactly the
    same blocks (equality, not closeness), and both must match select_tiled within the near-tie bound.
    An unusable (0) budget falls back to the default."""
    from yunshu_engine import settings

    setting = settings.REGISTRY["YUNSHU_QSA_SCORE_BUDGET_MB"]
    assert setting.default == 256
    assert setting.stability == "stable"
    assert not setting.decide and not setting.added  # measured and decided: a stable knob
    assert setting.default_source.startswith("measured:")
    assert setting.applies == "reload"

    rows, blocks = 256, 65536  # 32 MiB -> cache_rows 128 (two chunks); 256 MiB -> 1024 (one chunk)
    assert qzs._cache_bytes() == 256 << 20
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "32")
    assert qzs._cache_bytes() == 32 << 20
    monkeypatch.setenv("YUNSHU_QSA_SCORE_BUDGET_MB", "0")
    assert qzs._cache_bytes() == 256 << 20, "an unusable budget falls back to the default"

    rng = np.random.default_rng(31)
    q = mx.array(rng.normal(size=(1, HI, rows, DIM)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.normal(size=(1, 1, blocks, DIM)).astype(np.float32)).astype(mx.bfloat16)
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
        assert n_diff <= 8, f"{name}: {n_diff} rows differ: more than near ties at the cut explain"
        for b, r in zip(*np.nonzero(differ), strict=True):
            swap = len(set(want_np[b, r].tolist()) ^ set(got_np[b, r].tolist()))
            assert swap <= 2, f"{name} row {r} differs in {swap} blocks, more than a near-tie flip"


def test_the_zen_path_is_on_by_default_and_gated_by_shape(monkeypatch):
    """``YUNSHU_QSA_ZEN_SELECT`` is on by default (the measured win; the opt-out stays for A/B and bisecting),
    and the gate needs 64 rows, more blocks than the top-k and bf16 operands (the ported geometry): everything
    else stays on the fp32 matmul path."""
    from yunshu_engine import settings

    setting = settings.REGISTRY["YUNSHU_QSA_ZEN_SELECT"]
    assert setting.default is True
    assert setting.stability == "stable"
    assert not setting.decide and not setting.added  # measured and decided: a stable opt-out, no longer an experiment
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
