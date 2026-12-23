"""The batched QSA decode attention launch (qsa_attn_slots.attend_slots; SPEC-27 lever e2).

The contract on Metal: every row's output is bit-identical to the per-row kernel on that row --
the segmented (prefix + tail) rows against ``attend_segments``, the plain post-merge rows against
``attend`` -- at widths 1 and 2, across a chunk boundary (7 rows: a 5 + a 2), with picks that
exercise the -1 / past-window masking, and tail blocks that straddle the segment split. The
orchestration that feeds it (qsa_rows' planned batches) is test_qsa_rows_selection.py's. The CPU
half here is the decline table (every contract miss returns None and counts) and the source
surgery's guards (the slot source derives from the segmented one: same body, per-slot pointers,
per-slot meta; the buffer budget: 4 non-contiguous pointers per slot x 2 buffers each x CHUNK +
5 other inputs + the output = 30, under Metal's 31-buffer cap).
"""

import pytest

from yunshu_engine import engagement
from yunshu_engine.kernels import select

mx = pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen4.kernels import qsa_attn_slots as slots  # noqa: E402
from yunshu_engine.arch.qwen4.kernels.qsa_decode_strided import (  # noqa: E402
    attend,
    attend_segments,
)
from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import SegmentedKV  # noqa: E402

Q_HEADS, KV_HEADS, D = 4, 2, 64
TOPK, BLOCK = 32, 4  # SELECTED_LENGTH = 128
SCALE = 0.125
from yunshu_engine.utils.hardware import is_paravirtual_metal  # noqa: E402

# the paravirtual runner caps a threadgroup at 896 threads; the slots kernel launches 1024 (0.1.9 release run)
METAL = mx.metal.is_available() and not is_paravirtual_metal()


def _declines(who: str) -> dict[str, int]:
    return {
        r: n
        for (op, impl, r), n in select.declines().items()
        if (op, impl) == ("qsa", who)
    }


def _rand(shape, seed):
    mx.random.seed(seed)
    return (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)


def _picks(key_len, width, seed):
    """Ascending picks with -1 first (the select_blocks contract -- the canonical order both arms
    read), sampled from the row's own block range so some land past the query end."""
    mx.random.seed(seed)
    out = []
    for _ in range(width):
        n_valid = max(1, min(TOPK, key_len // BLOCK))
        cand = mx.random.permutation(mx.arange(n_valid, dtype=mx.int32))
        row = mx.concatenate([mx.full((TOPK - n_valid,), -1, mx.int32), cand])
        out.append(mx.sort(row))
    return mx.stack(out)[None]  # [1, width, TOPK]


def _build(rows, width, seed):
    """One case. Each row: (key_len, prefix_len, tail_len) -- tail_len None is the plain
    post-merge row, else a segmented cache with a real tail. Every cache array is a SLICE VIEW of
    a larger buffer -- exactly how production's capacity patch hands them over (prefix and tail are
    ``[..., :n, :]`` slices of the cache's storage, qsa_index_capacity.py) -- because a standalone
    small array can land in a different Metal address space than its neighbours, and the kernels'
    pointer ternaries then do not type-match. Returns the stacked queries, the per-row key/value
    arrays (SegmentedKV or plain), the per-row ends [1, width] and the per-row picks."""
    queries = _rand((len(rows), Q_HEADS, width, D), seed)
    keys, values, ends, picks = [], [], [], []
    for b, (key_len, prefix_len, tail_len) in enumerate(rows):
        kb = _rand((1, KV_HEADS, key_len + 8, D), 1000 + b)
        vb = _rand((1, KV_HEADS, key_len + 8, D), 5000 + b)
        if tail_len is None:
            keys.append(kb[:, :, :key_len, :])
            values.append(vb[:, :, :key_len, :])
        else:
            ktb = _rand((1, KV_HEADS, tail_len + 8, D), 2000 + b)
            vtb = _rand((1, KV_HEADS, tail_len + 8, D), 6000 + b)
            keys.append(SegmentedKV(kb[:, :, :prefix_len, :], ktb[:, :, :tail_len, :]))
            values.append(
                SegmentedKV(vb[:, :, :prefix_len, :], vtb[:, :, :tail_len, :])
            )
        ends.append(mx.array([[key_len - (b % 3)] * width], dtype=mx.int32))
        picks.append(_picks(key_len, width, seed + 7 + b))
    return queries, keys, values, ends, picks


def _batched(queries, keys, values, ends, picks, width):
    block_indices = mx.contiguous(
        mx.stack([p[0] for p in picks])
        .reshape(len(keys) * width, TOPK)
        .astype(mx.int32)
    )
    query_ends = mx.concatenate(ends, axis=0).reshape(-1).astype(mx.int32)
    return slots.attend_slots(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        scale=SCALE,
        block_size=BLOCK,
    )


def _per_row(queries, keys, values, ends, picks, b, width):
    """The per-row arm on the row's own artifacts: attend_segments for a segmented cache,
    attend for a plain post-merge array. Both read the kernel's flat indexing, so the picks go
    as [1, width, TOPK] and the ends as the row's flat [width]."""
    bi = picks[b][0]  # [width, TOPK]
    qe = ends[b].reshape(-1).astype(mx.int32)
    fn = attend_segments if isinstance(keys[b], SegmentedKV) else attend
    return fn(
        queries[b : b + 1],
        keys[b],
        values[b],
        mx.contiguous(bi.astype(mx.int32))[None],
        mx.contiguous(qe),
        scale=SCALE,
        block_size=BLOCK,
    )


@pytest.mark.skipif(not METAL, reason="the batched attention kernel is Metal")
@pytest.mark.parametrize("width", [1, 2])
def test_slots_are_bit_identical_to_the_per_row_kernel(width):
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 7 rows across the chunk boundary (3 + 3 + 1): real tails that straddle the split, a
        # plain post-merge row, a long tail, a short prefix beside a long tail
        rows = [
            (37, 32, 5),
            (21, 18, 3),
            (13, 10, 3),
            (13, 13, None),
            (40, 8, 32),
            (25, 20, 5),
            (9, 5, 4),
        ]
        queries, keys, values, ends, picks = _build(rows, width, 31)
        calls_before, chunks_before = (
            engagement.value("qsa.attn_slots.calls"),
            engagement.value("qsa.attn_slots.chunks"),
        )
        got = _batched(queries, keys, values, ends, picks, width)
        assert got is not None
        mx.eval(got)
        assert engagement.value("qsa.attn_slots.calls") == calls_before + 1
        assert (
            engagement.value("qsa.attn_slots.chunks") == chunks_before + 3
        )  # 7 rows: chunks of 3, 3 and 1
        report = []
        for b in range(len(rows)):
            want = _per_row(queries, keys, values, ends, picks, b, width)
            mx.eval(want)
            same = bool(mx.array_equal(got[b : b + 1], want))
            diff = float(mx.max(mx.abs(got[b : b + 1] - want)))
            mx.eval(diff)
            report.append((b, same, diff))
        bad = [f"row {b} (max|diff| {d:.3e})" for b, same, d in report if not same]
        assert not bad, f"width {width} mismatched rows: {', '.join(bad)}"
    finally:
        mx.set_default_device(previous)


def test_declines_keep_the_caller_on_the_per_row_path():
    rows = [(19, 16, 3), (23, 20, 3)]
    queries, keys, values, ends, picks = _build(rows, 1, 91)
    bi = mx.contiguous(
        mx.stack([p[0] for p in picks]).reshape(2, TOPK).astype(mx.int32)
    )
    qe = mx.concatenate(ends, axis=0).reshape(-1).astype(mx.int32)

    def call(q=queries, k=keys, v=values, b=bi, e=qe, scale=SCALE, block=BLOCK):
        return slots.attend_slots(q, k, v, b, e, scale=scale, block_size=block)

    before = sum(_declines("attn_slots").values())
    assert call(q=queries.astype(mx.float32)) is None  # dtype
    assert call(k=keys + [keys[0]], v=values) is None  # slot count vs values
    assert call(b=bi[:1]) is None  # block_indices rows
    assert call(e=qe[:-1]) is None  # query_ends
    assert call(scale=SCALE, block=0) is None  # block_size
    assert call(q=queries[:1]) is None  # queries' row count
    wrong = _rand((1, KV_HEADS, 7, D), 9)  # a values array that disagrees with its keys
    assert call(v=[values[0], wrong]) is None
    empty = mx.zeros((1, KV_HEADS, 0, D), dtype=queries.dtype)
    assert (
        call(
            k=[SegmentedKV(empty, keys[0].tail)] + keys[1:],
            v=[SegmentedKV(empty, values[0].tail)] + values[1:],
        )
        is None
    )  # an empty prefix declines: a zero-element pointer would not bind
    assert sum(_declines("attn_slots").values()) > before
    # the device decline: off Metal nothing launches
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert call() is None
        assert _declines("attn_slots").get("device", 0) >= 1
    finally:
        mx.set_default_device(previous)


def test_an_empty_tail_normalizes_to_no_tail():
    """A zero-length tail binds as if there were no tail: the placeholder keeps the kernel's
    pointer ternaries in one address space, and split_at == key_length makes the tail branch
    unreachable -- bit-identical to what attend_segments computes for sizes [prefix + 0, prefix].
    Production never hands this state over (update_segments always appends >= 1 row), so the
    normalization is defense, and the reference arm cannot be asked to reproduce it."""
    kp = _rand((1, KV_HEADS, 5, D), 1)
    p, t = slots._seg_parts(SegmentedKV(kp, mx.zeros((1, KV_HEADS, 0, D), mx.bfloat16)))
    assert p is kp and t is None
    p, t = slots._seg_parts(SegmentedKV(kp, None))
    assert p is kp and t is None
    p, t = slots._seg_parts(kp)  # a plain array: its own prefix, no tail
    assert p is kp and t is None


def test_the_source_derives_from_the_segmented_body():
    src = slots._slots_source()
    assert "const int bb = batch_idx;" in src
    assert "k_meta[2 * bb]" in src and "k_meta[2 * bb + 1]" in src
    assert "k_size" not in src  # the per-slot meta replaced the size array
    assert "(pos) - split_at" in src  # the tail offset survives
    assert (
        "K2_strides[2]" in src and "VT0_strides[1]" in src
    )  # the slot selections expand
    assert src.count("#define SEG_keys(pos)") == 1
    assert src.count("#define SEG_values(pos)") == 1
    # MLX declares each input pointer in its buffer's address space; the explicit casts unify the
    # ternary branches (score_slots' P4 pattern) -- 2 per macro (prefix + tail selection)
    assert src.count("(const device T*)(") == 4
    # the buffer budget: every non-contiguous cache pointer costs a data and a stride buffer,
    # the other inputs and the output one each -- 4 x CHUNK x 2 + 5 + 1 = 30, under Metal's 31
    assert slots.CHUNK == 3 and 4 * slots.CHUNK * 2 + 5 + 1 == 30
