# Upstream (inspired): Blaizzy/mlx-vlm (MIT) models/qwen4_exp/language.py, speculative/cache_state.py @ 92b31ad3
"""Packed lane projections with per-sequence tree attention and commit records.

This is a round-driver primitive, not a serving path. Each window owns its KV,
GDN state and tree. Only weight-bearing operations see the concatenated windows.
The caller accepts and commits each returned transaction with tree_commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.arch.qwen35 import window_layers as wl
from yunshu_engine.blocks import attn_chain
from yunshu_engine.blocks.speculative import DRIVER_MAX_ROWS, check_rows, window_spans


@dataclass
class Window:
    tokens: Any  # [1, W] int32
    shape: Any
    cache: list
    rope_delta: int = 0  # the row's mRoPE decode offset (media prompts); 0 for text


def forward(lm, windows: list[Window], capture_ids=(), *, verifier):
    """Verify all windows with one projection/MLP call per layer.

    ``verifier`` is the caller's speculative verifier (required; the caller names its family).
    At most 32 nodes total; no padding, no cross-sequence attention. The solo
    case delegates to the existing lane, retaining its fusion and submissions.
    Any failure before returning rolls back every appended attention window.
    """
    if not windows:
        return []
    check_rows([w.tokens for w in windows], [w.cache for w in windows], "packed verify")
    total = sum(w.shape.width for w in windows)
    if total > DRIVER_MAX_ROWS and len(windows) > 1:
        raise ValueError("packed verify exceeds the shared node budget")
    if any(w.tokens.shape != (1, w.shape.width) for w in windows):
        raise ValueError("packed verify tokens must match each window width")
    if len(windows) == 1:
        w = windows[0]
        return [
            tv.tree_forward(
                lm,
                w.tokens,
                w.shape,
                w.cache,
                capture_ids,
                verifier=verifier,
                rope_delta=w.rope_delta,
            )
        ]
    if not tv.lane_projections(lm):
        raise ValueError("packed verify requires row-invariant lane projections")
    model = lm.model
    h = model.embed_tokens(mx.concatenate([w.tokens for w in windows], axis=1))
    offsets = window_spans([w.shape.width for w in windows])
    results, contexts, positions = [], [], []
    for w, (s, e) in zip(windows, offsets, strict=True):
        n0 = tv.ragged_kv._lane_length(w.cache[model.fa_idx])
        if n0 is None:
            raise ValueError("packed verify needs single-row lane caches")
        base = n0 + w.rope_delta
        positions.append(
            mx.broadcast_to(
                (base + w.shape.depth_array())[None, None], (3, 1, w.shape.width)
            )
        )
        contexts.append(tv.RoundContext(w.shape, n0))
        results.append(tv.TreeResult(w.shape, n0, h[:, s:e]))
    capture = set(capture_ids)
    n_layers = len(model.layers)

    def mix(i, layer, normed):
        if layer.is_linear:

            def record(b, rec):
                results[b].records[i] = rec

            return wl.gdn_rows(
                verifier,
                layer.linear_attn,
                normed,
                [
                    (w.cache[i], w.shape, s, e)
                    for w, (s, e) in zip(windows, offsets, strict=True)
                ],
                record,
            )
        a = layer.self_attn
        q, k, v = verifier._linears((a.q_proj, a.k_proj, a.v_proj), normed)
        mixed = []
        for b, (w, res, (s, e)) in enumerate(
            zip(windows, results, offsets, strict=True)
        ):
            queries, _, _, gate, _ = attn_chain.prepare_qkv(
                a, q[:, s:e], k[:, s:e], v[:, s:e], w.cache[i], positions[b]
            )
            # Record immediately: a later mixer/submission failure must
            # undo this append even before its output projection exists.
            res.records[i] = ("kv",)
            out = tv.tree_attention(
                queries, w.cache[i], a.scale, w.shape, res.n0, contexts[b]
            )
            mixed.append(attn_chain.gated_output(out, gate))
        return verifier._linear(a.o_proj, mx.concatenate(mixed, axis=1))

    submits = tv.submit_points(n_layers)

    def after(i, h):
        if i in capture:
            for res, (s, e) in zip(results, offsets, strict=True):
                res.captured.append(h[:, s:e])
        if i in submits:
            mx.async_eval(h)

    try:
        h = wl.decoder_loop(lm, h, verifier, mix, after)
        h = model.norm(h)
        for res, (s, e) in zip(results, offsets, strict=True):
            res.hidden = h[:, s:e]
        return results
    except BaseException:
        for w, res in zip(windows, results, strict=True):
            tv.tree_abort(w.cache, res)
        raise
    finally:
        tv.vq.clear_group_sums()
