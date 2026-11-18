"""Test oracles of the int8 verify kernels: the contract of ``TILE_PARTIALS_Q8`` / ``TREE_ATTENTION_FUSED_Q8``, by dequantizing the
buffers in-graph and running the bf16 kernels. Slow (a full bf16 copy per call); never installed as a fallback. They lived in
``arch/qwen35/tree_verify.py`` (production code) until PU-4 I-1; the bodies are unchanged."""

from yunshu_engine.arch.qwen35.tree_verify import (
    _tile_partials,
    _tree_attention_fused,
    tree_attention,
)


def tile_partials_q8_reference(
    q_fused, keys, k_scales, values, v_scales, lengths, slots, scale, plan, t_tokens, nc
):
    """TEST ONLY: the contract of ``TILE_PARTIALS_Q8``, by dequantizing the whole buffer in-graph and running
    the bf16 tile kernel. Slow (a full bf16 copy per call); never installed as a fallback."""
    from yunshu_engine.kernels.int8_kv import dequantize_kv

    return _tile_partials(
        q_fused,
        dequantize_kv(keys, k_scales),
        dequantize_kv(values, v_scales),
        lengths,
        slots,
        scale,
        plan,
        t_tokens,
        nc,
    )


def tree_attention_fused_q8_reference(
    queries, keys, k_scales, values, v_scales, shape, rc, scale_arr, dims
):
    """TEST ONLY: the contract of ``TREE_ATTENTION_FUSED_Q8`` (dequantize in-graph, bf16 fused kernel)."""
    from yunshu_engine.kernels.int8_kv import dequantize_kv

    return _tree_attention_fused(
        queries,
        dequantize_kv(keys, k_scales),
        dequantize_kv(values, v_scales),
        shape,
        rc,
        scale_arr,
        dims,
    )


def tree_attention_int8_reference(queries, cache, scale, shape, n0, rc=None):
    """TEST ONLY: ``tree_attention`` over an int8 row cache computed as the bf16 kernel over the cache's
    dequantized buffers (``Int8KVCache.dequantized``). The int8 kernels must reproduce this bit for bit."""
    from types import SimpleNamespace

    keys, values = cache.dequantized()
    return tree_attention(
        queries, SimpleNamespace(keys=keys, values=values), scale, shape, n0, rc
    )
