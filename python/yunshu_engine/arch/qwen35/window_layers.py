"""The layer loop and the GDN mixer shared by the packed Qwen3.5 verify (``packed_verify.forward``) and the packed decode
step (``DecodeBatch.forward``): both run every row's window through the decoder with one projection / feed-forward call per
layer over the concatenated windows and a per-row mixer (the row's own GDN state or KV). They differ only in where a row's
KV and GDN state live and in what happens after a layer, so those are the two arguments; the arithmetic and the dispatch
order are one implementation (``tree_forward`` keeps its own loop: its fused residual add + RMSNorm is a different dispatch).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import mlx.core as mx

from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.blocks.mlp import DenseMLP, RoutedMoE, layer_mlps
from yunshu_engine.kernels import select
from yunshu_engine.kernels.group_sums import clear_group_sums


def _compiled_tail(
    layer: Any, block: DenseMLP | RoutedMoE, verifier: Any
) -> Callable[[mx.array, mx.array], mx.array]:
    """The layer's residual add + feed-forward as one ``mx.compile`` d function, kept on the block itself (it dies with the
    model; mx.compile keeps one trace per window width) and keyed by the verifier whose kernels it traced."""
    tails: dict[int, Callable[[mx.array, mx.array], mx.array]] = (
        block.__dict__.setdefault("_compiled_tails", {})
    )
    fn = tails.get(id(verifier))
    if fn is None:

        def tail(h: mx.array, r: mx.array) -> mx.array:
            h = h + r
            out = h + block.verified(verifier, layer.post_attention_layernorm(h))
            # the verify kernels' trace-time side table holds tracers: drop them
            clear_group_sums()
            return out

        fn = tails[id(verifier)] = mx.compile(tail)
    return fn


def decoder_loop(
    lm: Any,
    h: mx.array,
    verifier: Any,
    mix: Callable[[int, Any, mx.array], mx.array],
    after: Callable[[int, mx.array], None] | None = None,
) -> mx.array:
    """``h`` [1, N, D] through every layer; ``mix(i, layer, normed)`` is the layer's sequence mixer output (the
    out-projected residual branch); ``after(i, h)`` runs once the layer's output is built (capture, early submission).
    Returns the hidden state before the final norm.

    Without ``after`` a dense layer's residual add + feed-forward is one ``mx.compile`` d function per layer (the dispatch
    glue of a verify round is host-bound; the kernels and their bits are unchanged). The attention / GDN mixer stays eager:
    it writes slot buffers in place and takes python ints a trace would bake in."""
    layers = lm.model.layers
    blocks = layer_mlps(lm).current(layers)
    # the next layer's input norm, when the previous layer's fused add already made it
    normed = None
    for i, (layer, block) in enumerate(zip(layers, blocks, strict=True)):
        if normed is None:
            normed = layer.input_layernorm(h)
        r = mix(i, layer, normed)
        normed = None
        if after is None and (
            isinstance(block, DenseMLP)
            or (isinstance(block, RoutedMoE) and not block.streamed)
        ):
            h = _compiled_tail(layer, block, verifier)(h, r)
            continue
        # the fused residual add + RMSNorm of the tree verify (bit-exact to the separate ops): one dispatch for two
        post = layer.post_attention_layernorm
        if select.accepts(
            "verify.add_rms", "fused", h.shape, h.dtype, None, b=r, norm=post
        ):
            h, post_normed, _ = tv._add_rms(None, h, r, post)
        else:
            h = h + r
            post_normed = post(h)
        ff = block.verified(verifier, post_normed)
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else None
        if nxt is not None and select.accepts(
            "verify.add_rms", "fused", h.shape, h.dtype, None, b=ff, norm=nxt
        ):
            h, normed, _ = tv._add_rms(None, h, ff, nxt)
        else:
            h = h + ff
        if after is not None:
            after(i, h)
    return h


def gdn_rows(
    verifier: Any,
    g: Any,
    normed: mx.array,
    rows: Sequence[tuple[Any, Any, int, int]],
    on_record: Callable[[int, Any], None],
) -> mx.array:
    """One GDN layer over the rows' windows: the four input projections once over all of ``normed``, each row's
    recurrence through ``tree_verify._gdn_layer`` on its ``(cache, shape, start, end)`` span, the out projection once
    over the concatenated rows. ``on_record(row, record)`` is called as each row finishes (a later failure must still be
    able to undo the rows already advanced)."""
    projected = verifier._linears(
        (g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a), normed
    )
    mixed = []
    whole = len(rows) == 1 and rows[0][2] == 0 and rows[0][3] == int(normed.shape[1])
    for b, (cache, shape, s, e) in enumerate(rows):
        # one row spanning every position: the slices are the arrays themselves (a slice view costs a copy dispatch)
        out, rec = tv._gdn_layer(
            verifier,
            g,
            normed if whole else normed[:, s:e],
            cache,
            shape,
            projected=projected if whole else tuple(p[:, s:e] for p in projected),
            project_output=False,
        )
        on_record(b, rec)
        mixed.append(out)
    return cast(mx.array, verifier._linear(g.out_proj, mx.concatenate(mixed, axis=1)))
