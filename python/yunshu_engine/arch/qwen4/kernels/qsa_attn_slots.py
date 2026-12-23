"""The batched QSA decode attention launch: one kernel attends every sparse row's selected
blocks against that row's OWN cache arrays (SPEC-27 lever e2).

``attend_segments`` (qsa_decode_strided) already takes rows as a batch axis -- but the decode
rows' caches are separate allocations, so no batch stride exists across them. This module gives
the same kernel body per-slot named pointers (the reference qsa_attn_dslots_grid's kq0..kq11 /
vq0..vq11 pattern, and our own qsa_score_slots' POOL0..POOL11 precedent): ``attend_slots``
derives its source from the segmented one -- the same loads in the same order into the same fp32
arithmetic, with the four K/V row addresses selecting the slot's prefix/tail pointer (and that
array's strides) by ``bb``, and ``key_length`` / ``split_at`` read from a per-slot meta -- so
every row's output is bit-identical to ``attend_segments`` on that row (the M3 contract test
compares them, including the plain-array post-merge row).

CHUNK rows per launch. Metal caps a kernel at 31 buffer arguments (0..30), and with
``ensure_row_contiguous=False`` every non-contiguous cache array costs two of them (its data and
its stride array -- the prefix and tail are slices of the capacity/segment buffers, so all four
per-slot pointers do): 4 pointers x CHUNK x 2 + queries + block_indices + query_ends + scale +
k_meta + out <= 31 gives CHUNK = 3 (30 buffers). Unused slots bind the chunk's first arrays
(score_slots' precedent). The picks' sortedness is the caller's contract -- select_blocks' output
is ascending with -1 first and the stacked reshape preserves it, so the kernel does not re-sort
(the per-row ``attend`` keeps its own ``is_sorted`` fallback); unsorted picks would change the
reduction order only, never validity (the -1 / out-of-range masking is positional).

A row whose ``_prepare`` hands back a plain array (the post-segment-merge state) joins as its own
prefix with no tail: the kernel reads the tail only at ``pos >= split_at``, which never happens.
``attend_slots`` returns None -- the caller keeps the per-row flow -- when anything is outside
the contract."""

from __future__ import annotations

import logging
from functools import cache, partial
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import gpu_probe, select

_C_QSA_ATTN_SLOTS_CALLS = engagement.cheap("qsa.attn_slots.calls")
_C_QSA_ATTN_SLOTS_CHUNKS = engagement.cheap("qsa.attn_slots.chunks")

logger = logging.getLogger(__name__)

CHUNK = 3  # slots per launch: 4 non-contiguous pointers x 2 buffers each + 5 inputs + out = 30, under Metal's 31
MAX_SLOTS = (
    12  # the plan's row cap (qsa_score_slots' named banks); (e3) raises both together
)


_decline = partial(select.count_decline, "qsa", "attn_slots")


def _seg_parts(kv: Any) -> tuple:
    """(prefix, tail-or-None) of one row's K or V as ``_prepare`` handed it: a ``SegmentedKV``,
    or a plain array (the post-segment-merge state) -- its own prefix with no tail. An EMPTY tail
    normalizes to None: MLX gives a zero-element array a constant buffer, which would not
    type-match the device pointers of the per-slot ternary, and the tail branch is unreachable
    once split_at == key_length -- bit-identical to what attend_segments computes for
    sizes [prefix + 0, prefix]."""
    from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import SegmentedKV

    if isinstance(kv, SegmentedKV):
        tail = kv.tail
        if tail is not None and tail.shape[2] == 0:
            tail = None
        return kv.prefix, tail
    return kv, None


def _sel(names: list[str]) -> str:
    """``(bb)==0 ? names[0] : ... : names[-1]`` -- the reference dslots grid's pointer selection."""
    expr = names[-1]
    for i in range(len(names) - 1, 0, -1):
        expr = f"((bb)=={i - 1} ? {names[i - 1]} : {expr})"
    return expr


def _strides(name: str, idx: int) -> str:
    """The per-slot selection of one stride element (MLX declares ``<input>_strides`` per input
    array -- the segmented kernel's keys_strides / keys_t_strides precedent)."""
    return _sel([f"{name}{i}_strides[{idx}]" for i in range(CHUNK)])


@cache
def _slots_source() -> str:
    """The segmented kernel's body with per-slot addressing: the SEG_keys / SEG_values macros are
    redefined (same names, same four call sites) over the slot pointers and their strides; the
    last-dimension stride terms keep the segmented kernel's prefix-array stride (bit-identity
    with the per-row kernel, which reads it the same way at all four sites); and
    key_length / split_at read the per-slot meta after batch_idx (= bb, the slot within the
    chunk) exists."""
    from yunshu_engine.arch.qwen4.kernels.qsa_decode_strided import _segmented_source

    src = _segmented_source()
    head = "int key_length = int(k_size[0]);\n    int split_at = int(k_size[1]);"
    assert src.count(head) == 1, "the segmented source moved its size reads"
    src = src.replace(head, "")
    anchor = "int batch_idx = batch_head_idx / NUM_Q_HEADS;"
    assert src.count(anchor) == 1, "the segmented source moved its batch index"
    src = src.replace(
        anchor,
        anchor
        + "\n    const int bb = batch_idx;"
        + "\n    int key_length = int(k_meta[2 * bb]);"
        + "\n    int split_at = int(k_meta[2 * bb + 1]);",
    )
    # MLX declares each input pointer in the address space its buffer lives in (a contiguous
    # array's declaration differs from a slice's), so a bare pointer ternary can mix
    # 'const device T*' with 'const constant T*' and fail to compile. The explicit cast to a
    # single address space is the proven pattern -- score_slots' P4 does exactly this over its
    # pool pointers. Strides index to plain ints, so their ternaries need no cast.
    keys_macro = (
        "#define SEG_keys(pos) ((pos) < split_at ? ((const device T*)("
        + _sel([f"K{i}" for i in range(CHUNK)])
        + ")) + (int64_t(kv_head_idx) * ("
        + _strides("K", 1)
        + ") + (pos) * ("
        + _strides("K", 2)
        + ")) : ((const device T*)("
        + _sel([f"KT{i}" for i in range(CHUNK)])
        + ")) + (int64_t(kv_head_idx) * ("
        + _strides("KT", 1)
        + ") + ((pos) - split_at) * ("
        + _strides("KT", 2)
        + ")))"
    )
    values_macro = (
        "#define SEG_values(pos) ((pos) < split_at ? ((const device T*)("
        + _sel([f"V{i}" for i in range(CHUNK)])
        + ")) + (int64_t(kv_head_idx) * ("
        + _strides("V", 1)
        + ") + (pos) * ("
        + _strides("V", 2)
        + ")) : ((const device T*)("
        + _sel([f"VT{i}" for i in range(CHUNK)])
        + ")) + (int64_t(kv_head_idx) * ("
        + _strides("VT", 1)
        + ") + ((pos) - split_at) * ("
        + _strides("VT", 2)
        + ")))"
    )
    lines = src.split("\n")
    replaced = 0
    for i, ln in enumerate(lines):
        if ln.startswith("#define SEG_keys(pos)"):
            lines[i] = keys_macro
            replaced += 1
        elif ln.startswith("#define SEG_values(pos)"):
            lines[i] = values_macro
            replaced += 1
    assert replaced == 2, f"redefined {replaced} of the 2 segment macros"
    src = "\n".join(lines)
    # the last-dimension stride terms (two per K / V site -- the pointer line and the inner dot
    # loop): the segmented kernel reads the PREFIX array's stride[3] at all four sites (both the
    # selected and the tail site), so the slot kernel selects the prefix stride per slot -- the
    # same value, bit-identically
    assert src.count("keys_strides[3]") == 4, (
        "the segmented source moved its K stride[3] terms"
    )
    assert src.count("values_strides[3]") == 4, (
        "the segmented source moved its V stride[3] terms"
    )
    src = src.replace("keys_strides[3]", f"({_strides('K', 3)})")
    src = src.replace("values_strides[3]", f"({_strides('V', 3)})")
    return src


@cache
def _kernel(
    dtype: Any,
    d_size: int,
    selected_length: int,
    block_size: int,
    topk: int,
    q_heads: int,
    kv_heads: int,
):
    name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            f"yunshu_qsa_slots_{name}_d{d_size}_s{selected_length}_b{block_size}"
            f"_k{topk}_qh{q_heads}_kh{kv_heads}"
        ),
        input_names=(
            ["queries"]
            + [f"K{i}" for i in range(CHUNK)]
            + [f"KT{i}" for i in range(CHUNK)]
            + [f"V{i}" for i in range(CHUNK)]
            + [f"VT{i}" for i in range(CHUNK)]
            + ["block_indices", "query_ends", "scale", "k_meta"]
        ),
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_slots_source(),
        ensure_row_contiguous=False,
    )


def attend_slots(
    queries: mx.array,
    keys: list,
    values: list,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
) -> mx.array | None:
    """``attend_segments`` for up to MAX_SLOTS rows in one launch per CHUNK rows: every row
    attends its own selected blocks against its own cache arrays (named pointers -- the caches
    are separate allocations, so no batch stride exists across them), the same loads in the same
    order into the same fp32 arithmetic, so each row's output is bit-identical to the per-row
    kernel on that row.

    ``queries`` ``[C, q_heads, width, d_size]``; ``keys`` / ``values`` one ``SegmentedKV`` (or a
    plain post-merge array -- its own prefix with no tail) per row; ``block_indices``
    ``[C * width, top_k]`` int32 ascending with -1 first (the select_blocks contract -- the
    caller's picks are sorted; this kernel does not re-sort); ``query_ends`` ``[C * width]``.
    Returns None -- the caller keeps the per-row flow -- when anything is outside the contract."""
    if gpu_probe.caps().threadgroup_capped:
        # The batched attend launches 1024 threads a row (g13/g14 cap at 896):
        # every row keeps the per-row flow (omlx e03190e3 parity).
        _decline("threadgroup cap")
        return None
    c = len(keys)
    if c == 0 or c > MAX_SLOTS or len(values) != c:
        _decline("slot count")
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        _decline("device")
        return None
    if (
        queries.ndim != 4
        or queries.shape[0] != c
        or queries.dtype not in (mx.bfloat16, mx.float16)
    ):
        _decline("queries")
        return None
    q_heads, width, d_size = (int(v) for v in queries.shape[1:])
    if width < 1 or d_size <= 0 or d_size % 32 != 0:
        _decline("queries shape")
        return None
    if block_indices.ndim != 2 or block_indices.shape[0] != c * width:
        _decline("block_indices")
        return None
    topk = int(block_indices.shape[1])
    if topk <= 0 or block_size <= 0 or (block_indices.dtype != mx.int32):
        _decline("topk")
        return None
    if query_ends.ndim != 1 or query_ends.shape[0] != c * width:
        _decline("query_ends")
        return None

    parts = []
    kv_heads = -1
    for b in range(c):
        kp, kt = _seg_parts(keys[b])
        vp, vt = _seg_parts(values[b])
        if (
            kp.ndim != 4
            or kp.shape[0] != 1
            or kp.shape[2]
            == 0  # a zero-element prefix would bind a constant-buffer pointer
            or kp.dtype != queries.dtype
            or vp.shape != kp.shape
            or vp.dtype != queries.dtype
        ):
            _decline("row arrays")
            return None
        for tail in (kt, vt):
            if tail is not None and (
                tail.ndim != 4
                or tail.shape[0] != 1
                or tail.shape[1] != kp.shape[1]
                or tail.shape[3] != d_size
                or tail.dtype != queries.dtype
            ):
                _decline("row tail")
                return None
        if kv_heads < 0:
            kv_heads = int(kp.shape[1])
        elif int(kp.shape[1]) != kv_heads:
            _decline("kv heads")
            return None
        if int(kp.shape[3]) != d_size:
            _decline("row head dim")
            return None
        parts.append((kp, kt, vp, vt))
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        _decline("heads")
        return None

    from yunshu_engine.arch.qwen4.kernels.qsa_decode_strided import _scale_array

    scale_array = _scale_array(float(scale))
    meta_rows: list[int] = []
    for kp, kt, _, _ in parts:
        meta_rows.extend(
            [
                int(kp.shape[2]) + (0 if kt is None else int(kt.shape[2])),
                int(kp.shape[2]),
            ]
        )
    meta = mx.array(meta_rows, dtype=mx.int32)
    bi = mx.contiguous(block_indices)
    qe = mx.contiguous(query_ends.astype(mx.int32))
    qs = mx.contiguous(queries)
    kernel = _kernel(
        queries.dtype, d_size, topk * block_size, block_size, topk, q_heads, kv_heads
    )
    outs = []
    for lo in range(0, c, CHUNK):
        hi = min(lo + CHUNK, c)
        n = hi - lo
        first = parts[lo]
        # each chunk binds ITS OWN rows' arrays (parts[lo + i]); unused slots bind
        # the chunk's first row — the kernel only selects pointers for bb < n
        rows = [parts[lo + i] if i < n else first for i in range(CHUNK)]
        kps = [r[0] for r in rows]
        kts = [r[1] if r[1] is not None else first[0] for r in rows]
        vps = [r[2] for r in rows]
        vts = [r[3] if r[3] is not None else first[2] for r in rows]
        outs.append(
            kernel(
                inputs=[
                    qs[lo:hi],
                    *kps,
                    *kts,
                    *vps,
                    *vts,
                    bi[lo * width : hi * width],
                    qe[lo * width : hi * width],
                    scale_array,
                    meta[2 * lo : 2 * hi],
                ],
                template=[
                    ("T", queries.dtype),
                    ("D_SIZE", d_size),
                    ("Q_LEN", width),
                    ("NUM_Q_HEADS", q_heads),
                    ("NUM_KV_HEADS", kv_heads),
                    ("GQA_FACTOR", q_heads // kv_heads),
                    ("BLOCK_SIZE", block_size),
                    ("TOPK_BLOCKS", topk),
                    ("SELECTED_LENGTH", topk * block_size),
                ],
                grid=(1024, n * q_heads * width, 1),
                threadgroup=(1024, 1, 1),
                output_shapes=[(n, q_heads, width, d_size)],
                output_dtypes=[queries.dtype],
            )[0]
        )
    _C_QSA_ATTN_SLOTS_CALLS[0] += 1
    _C_QSA_ATTN_SLOTS_CHUNKS[0] += len(outs)
    if _C_QSA_ATTN_SLOTS_CALLS[0] == 1:
        logger.info(
            "QSA sparse attention attends %d rows' selected blocks in one launch per %d slots",
            c,
            CHUNK,
        )
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
