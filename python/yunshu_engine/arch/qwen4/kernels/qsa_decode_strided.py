# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen4_exp/qsa_kernel.py qsa_sparse_attention (see vendor.json)
"""Indexed sparse QSA attention for decode and speculative verify, reading the KV cache where it lies.

Upstream's ``qsa_sparse_attention`` calls ``mx.contiguous`` on the keys and values, and the cache hands
them over as a ``[:, :, :offset, :]`` slice of its capacity buffer, so every full-attention layer copied the
whole K and V history (about 2 x 33 MB per layer at 32K) on every round before attending to the ~2K tokens
the indexer selected. ``_SOURCE`` is upstream's kernel with its K / V reads addressed through the arrays'
own strides (``ensure_row_contiguous=False``): the same loads, in the same order, into the same fp32
arithmetic, so the output is bit-identical and the copies are gone. The picked blocks from
``qsa_fused_select`` are already sorted, so that sort is skipped for them.

``install`` replaces ``qsa_kernel.qsa_sparse_attention`` and raises if its signature is not the one patched; the
upstream source's hash is tracked in vendor.json (``just vendor-check``).
"""

from __future__ import annotations

import inspect
import logging
from functools import cache
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import gpu_probe, install_registry
from yunshu_engine.kernels.patching import PatchSet

_C_QSA_STRIDED_CALLS = engagement.cheap("qsa.strided.calls")
_C_QSA_STRIDED_SEGMENTED = engagement.cheap("qsa.strided.segmented")

logger = logging.getLogger(__name__)
_PATCHES = PatchSet()
EXPECTED_PARAMETERS = (
    "queries",
    "keys",
    "values",
    "block_indices",
    "query_ends",
    "scale",
    "block_size",
    "allow_sparse_decode",
    "_plan",
)

_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    // The selected blocks are sorted by token position before launch. Each
    // SIMD group owns an interleaved subset and the final reduction combines
    // their independent online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (int64_t(batch_idx) * keys_strides[0] + int64_t(kv_head_idx) * keys_strides[1] + int64_t(key_pos) * keys_strides[2]) + int64_t(simd_lid) * qk_per_thread * keys_strides[3];
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j * keys_strides[3]]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (int64_t(batch_idx) * values_strides[0] + int64_t(kv_head_idx) * values_strides[1] + int64_t(key_pos) * values_strides[2]) + int64_t(simd_lid) * v_per_thread * values_strides[3];
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j * values_strides[3]]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    // QSA also attends the incomplete block immediately after the selected
    // complete blocks. It contains at most BLOCK_SIZE - 1 tokens.
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
        const device T* kptr =
            keys + (int64_t(batch_idx) * keys_strides[0] + int64_t(kv_head_idx) * keys_strides[1] + int64_t(tail_pos) * keys_strides[2]) + int64_t(simd_lid) * qk_per_thread * keys_strides[3];
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j * keys_strides[3]]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (int64_t(batch_idx) * values_strides[0] + int64_t(kv_head_idx) * values_strides[1] + int64_t(tail_pos) * values_strides[2]) + int64_t(simd_lid) * v_per_thread * values_strides[3];
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j * values_strides[3]]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


def _segmented_source() -> str:
    """``_SOURCE`` with each K / V row address picking the prefix or the tail pointer by token position: the same loads in
    the same order, so the output is bit-identical to the one-buffer kernel's."""
    import re

    out, count = re.subn(
        r"(keys|values) \+ \(int64_t\(batch_idx\) \* \1_strides\[0\] \+ int64_t\(kv_head_idx\) \* \1_strides\[1\] "
        r"\+ int64_t\((\w+)\) \* \1_strides\[2\]\)",
        lambda m: f"SEG_{m.group(1)}({m.group(2)})",
        _SOURCE,
    )
    if count != 4:
        raise RuntimeError(
            f"the strided QSA source has {count} K / V row addresses, expected 4"
        )
    out = out.replace(
        "int key_length = int(k_size[0]);",
        "int key_length = int(k_size[0]);\n    int split_at = int(k_size[1]);",
    )
    macros = (
        "#define SEG_keys(pos) ((pos) < split_at ? keys + (int64_t(batch_idx) * keys_strides[0] + int64_t(kv_head_idx) * keys_strides[1] + int64_t(pos) * keys_strides[2]) "
        ": keys_t + (int64_t(batch_idx) * keys_t_strides[0] + int64_t(kv_head_idx) * keys_t_strides[1] + int64_t((pos) - split_at) * keys_t_strides[2]))\n"
        "#define SEG_values(pos) ((pos) < split_at ? values + (int64_t(batch_idx) * values_strides[0] + int64_t(kv_head_idx) * values_strides[1] + int64_t(pos) * values_strides[2]) "
        ": values_t + (int64_t(batch_idx) * values_t_strides[0] + int64_t(kv_head_idx) * values_t_strides[1] + int64_t((pos) - split_at) * values_t_strides[2]))\n"
    )
    return macros + out


@cache
def _segmented_kernel(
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
        name=f"yunshu_qsa_seg_{name}_d{d_size}_s{selected_length}_b{block_size}_k{topk}_qh{q_heads}_kh{kv_heads}",
        input_names=[
            "queries",
            "keys",
            "values",
            "keys_t",
            "values_t",
            "block_indices",
            "query_ends",
            "scale",
            "k_size",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_segmented_source(),
        ensure_row_contiguous=False,
    )


def attend_segments(
    queries: mx.array,
    keys: Any,
    values: Any,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
) -> mx.array:
    """``attend`` over K / V held as a prefix and a tail (``SegmentedKV``): no concatenation."""
    from yunshu_engine.arch.qwen4.kernels.qsa_fused_select import is_sorted

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.prefix.shape[1]
    topk = block_indices.shape[-1]
    queries = mx.contiguous(queries)
    if not is_sorted(block_indices):
        block_indices = mx.sort(block_indices.astype(mx.int32), axis=-1)
    block_indices = mx.contiguous(block_indices)
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    split = int(keys.prefix.shape[2])
    scale_array = _scale_array(float(scale))
    sizes = mx.array([split + int(keys.tail.shape[2]), split], dtype=mx.int32)
    kernel = _segmented_kernel(
        queries.dtype,
        int(d_size),
        int(topk * block_size),
        int(block_size),
        int(topk),
        int(q_heads),
        int(kv_heads),
    )
    _C_QSA_STRIDED_CALLS[0] += 1
    _C_QSA_STRIDED_SEGMENTED[0] += 1
    if _C_QSA_STRIDED_SEGMENTED[0] == 1:
        logger.info(
            "QSA sparse attention reads the two-segment KV cache (prefix + tail)"
        )
    out: mx.array = kernel(
        inputs=[
            queries,
            keys.prefix,
            values.prefix,
            keys.tail,
            values.tail,
            block_indices,
            query_ends,
            scale_array,
            sizes,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk)),
            ("SELECTED_LENGTH", int(topk * block_size)),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
    return out


@cache
def _scale_array(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def dispatch_qsa_attention(queries, keys, values, block_indices, query_ends, **kwargs):
    """Upstream's dispatcher; ``SegmentedKV`` K / V go to the two-segment kernel when the plan is the indexed sparse one
    and are concatenated for any other plan."""
    from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import SegmentedKV

    original = _ORIGINAL_DISPATCH[0]
    if not isinstance(keys, SegmentedKV):
        return original(queries, keys, values, block_indices, query_ends, **kwargs)
    upstream = _upstream()
    plan = upstream.select_qsa_execution_plan(
        queries,
        keys.prefix,
        values.prefix,
        block_indices,
        query_ends,
        block_size=kwargs["block_size"],
        causal=kwargs["causal"],
        allow_sparse_decode=kwargs.get("allow_sparse_decode", False),
    )
    if plan is upstream.QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        if kwargs["causal"] and not kwargs.get("allow_sparse_decode"):
            from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill

            if qsa_sparse_prefill.eligible_segments(
                queries, keys, values, block_indices, kwargs["block_size"]
            ):
                # a warm suffix prefill over a shared prefix: the tensor-unit kernel reads both segments, no copy
                return qsa_sparse_prefill.attend_segments(
                    queries,
                    keys,
                    values,
                    block_indices,
                    query_ends,
                    float(kwargs["scale"]),
                )
        return attend_segments(
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale=kwargs["scale"],
            block_size=kwargs["block_size"],
        )
    return original(
        queries, keys.dense(), values.dense(), block_indices, query_ends, **kwargs
    )


_ORIGINAL_DISPATCH: list = [None]


def _upstream() -> Any:
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    module = qwen4_first_module("qsa_kernel")
    if module is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 qsa_kernel module")
    return module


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
        name=f"yunshu_qsa_strided_{name}_d{d_size}_s{selected_length}_b{block_size}_k{topk}_qh{q_heads}_kh{kv_heads}",
        input_names=[
            "queries",
            "keys",
            "values",
            "block_indices",
            "query_ends",
            "scale",
            "k_size",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def attend(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
) -> mx.array:
    """``qsa_kernel.qsa_sparse_attention`` without the K / V copies."""
    from yunshu_engine.arch.qwen4.kernels.qsa_fused_select import is_sorted

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk = block_indices.shape[-1]
    queries = mx.contiguous(queries)
    if not is_sorted(
        block_indices
    ):  # the fused selection writes the order the sort would give
        block_indices = mx.sort(block_indices.astype(mx.int32), axis=-1)
    block_indices = mx.contiguous(block_indices)
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = _upstream()._qsa_sparse_attention_scalars(
        float(scale), int(keys.shape[2])
    )
    kernel = _kernel(
        queries.dtype,
        int(d_size),
        int(topk * block_size),
        int(block_size),
        int(topk),
        int(q_heads),
        int(kv_heads),
    )
    _C_QSA_STRIDED_CALLS[0] += 1
    if _C_QSA_STRIDED_CALLS[0] == 1:
        logger.info(
            "QSA sparse attention reads the KV cache in place (no K / V copies)"
        )
    out: mx.array = kernel(
        inputs=[
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale_array,
            key_length_array,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk)),
            ("SELECTED_LENGTH", int(topk * block_size)),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
    return out


def qsa_sparse_attention(
    queries,
    keys,
    values,
    block_indices,
    query_ends,
    *,
    scale,
    block_size,
    allow_sparse_decode=False,
    _plan=None,
):
    """Upstream's function (same signature and plan check), reading K / V in place."""
    upstream = _upstream()
    plan = _plan or upstream.select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        allow_sparse_decode=allow_sparse_decode,
    )
    if plan is not upstream.QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(
            "The indexed QSA kernel was called for an incompatible execution "
            f"plan: {plan.value}."
        )
    return attend(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        scale=scale,
        block_size=block_size,
    )


def reads_segments(dispatch: Any) -> bool:
    """``dispatch`` is this module's dispatcher, or wraps it (a wrapper names what it wraps in ``_yunshu_inner``)."""
    while dispatch is not None:
        if dispatch is dispatch_qsa_attention:
            return True
        dispatch = getattr(dispatch, "_yunshu_inner", None)
    return False


def install() -> None:
    """Replace ``qsa_kernel.qsa_sparse_attention`` (the one ``dispatch_qsa_attention`` calls); raises if upstream's
    signature is not the one this was written against."""
    if gpu_probe.caps().threadgroup_capped:
        # g13/g14 cap threadgroups below the 1024 these kernels bake in; every row
        # keeps the upstream QSA path (omlx e03190e3 parity).
        logger.warning(
            "Qwen4 QSA: this GPU caps threadgroups below 1024 threads — keeping the "
            "upstream QSA kernels"
        )
        return
    module = _upstream()
    current = module.qsa_sparse_attention
    if getattr(current, "_yunshu_strided", False):
        return
    names = tuple(inspect.signature(current).parameters)
    if names != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"qsa_kernel.qsa_sparse_attention is {names}, patched as {EXPECTED_PARAMETERS}: "
            "review kernels/qsa_decode_strided.py against the new upstream source (just vendor-check)"
        )
    qsa_sparse_attention._yunshu_strided = True  # type: ignore[attr-defined]
    _PATCHES.setattr(module, "qsa_sparse_attention", qsa_sparse_attention)
    # the two-segment cache hands SegmentedKV K / V to the dispatcher (language.py imports it by name)
    language = _language_module()
    if not getattr(language.dispatch_qsa_attention, "_yunshu_segments", False):
        _ORIGINAL_DISPATCH[0] = language.dispatch_qsa_attention
        dispatch_qsa_attention._yunshu_segments = True  # type: ignore[attr-defined]
        _PATCHES.setattr(language, "dispatch_qsa_attention", dispatch_qsa_attention)


def _language_module() -> Any:
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    return qwen4_first_module("language")


def uninstall() -> None:
    """Put back upstream's ``qsa_sparse_attention`` and dispatcher."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.qsa_decode_strided", uninstall, patches=_PATCHES
)
