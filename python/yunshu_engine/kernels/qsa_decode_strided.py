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
from functools import lru_cache
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)
COUNTS = {"calls": 0}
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
            if (keys_strides[3] == 1) {
                for (int j = 0; j < qk_per_thread; ++j) {
                    score += q[j] * static_cast<U>(kptr[j]);
                }
            } else {
                for (int j = 0; j < qk_per_thread; ++j) {
                    score += q[j] * static_cast<U>(kptr[j * keys_strides[3]]);
                }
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
            if (values_strides[3] == 1) {
                for (int j = 0; j < v_per_thread; ++j) {
                    o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
                }
            } else {
                for (int j = 0; j < v_per_thread; ++j) {
                    o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j * values_strides[3]]);
                }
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
        if (keys_strides[3] == 1) {
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
        } else {
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j * keys_strides[3]]);
            }
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (int64_t(batch_idx) * values_strides[0] + int64_t(kv_head_idx) * values_strides[1] + int64_t(tail_pos) * values_strides[2]) + int64_t(simd_lid) * v_per_thread * values_strides[3];
        if (values_strides[3] == 1) {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j * values_strides[3]]);
            }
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


def _upstream() -> Any:
    from ..qwen4_family import qwen4_first_module

    module = qwen4_first_module("qsa_kernel")
    if module is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 qsa_kernel module")
    return module


@lru_cache(maxsize=None)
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
    from .qsa_fused_select import is_sorted

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk = block_indices.shape[-1]
    queries = mx.contiguous(queries)
    if not is_sorted(block_indices):  # the fused selection writes the order the sort would give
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
    COUNTS["calls"] += 1
    if COUNTS["calls"] == 1:
        logger.info("QSA sparse attention reads the KV cache in place (no K / V copies)")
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


def install() -> None:
    """Replace ``qsa_kernel.qsa_sparse_attention`` (the one ``dispatch_qsa_attention`` calls); raises if upstream's
    signature is not the one this was written against."""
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
    module.__dict__["qsa_sparse_attention"] = qsa_sparse_attention
