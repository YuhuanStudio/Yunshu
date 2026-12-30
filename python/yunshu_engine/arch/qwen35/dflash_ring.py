# Upstream (derived): ashhart/TensorFold (MIT) zig/src/families/qwen27/dflash/runtime_context.zig:137-183 @ v1.2.0
"""DFlash2 drafter context in fixed-width rings, so a round's draft needs no host numbers.

The vendor drafter appends each round's accepted target rows to a rotating KV cache whose
length, rope offsets and window crop are host integers: the next draft cannot be built until
the verify is read back. Here every layer keeps its context keys/values in a ring of ``CAP``
slots and a per-slot absolute position; a round writes a fixed ``W`` rows at the GPU-held
position, marks only the first ``count`` of them valid, and the proposal rows attend to the
ring through a mask built on the GPU (the last ``keep`` valid context rows, as the vendor's
sliding window keeps). With the accepted path, its count and the bonus token computed on the
GPU (``dflash_plan.walk_gpu``), the next round's draft can be queued behind the verify.

Drafts only propose (the target verifies every row), so this path changes which tokens are
proposed at most through rounding, never an emitted token.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.blocks.owned import unbound_class

INVALID = -(1 << 30)


class Ring:
    """Context keys/values of every drafter layer, ``cap`` slots each."""

    def __init__(self, drafter: Any, cap: int, keep: int):
        cfg = drafter.config
        kvh, hd = int(cfg.num_key_value_heads), int(cfg.head_dim)
        self.cap, self.keep = int(cap), int(keep)
        self.trained = int(cfg.block_size)
        if self.keep >= self.cap:
            raise ValueError("ring must hold more slots than the window it keeps")
        self.keys = [
            mx.zeros((1, kvh, self.cap, hd), dtype=mx.bfloat16) for _ in drafter.layers
        ]
        self.values = [
            mx.zeros((1, kvh, self.cap, hd), dtype=mx.bfloat16) for _ in drafter.layers
        ]
        self.slot_pos = mx.full((self.cap,), INVALID, dtype=mx.int32)
        self.pos = mx.zeros((1,), dtype=mx.int32)  # context rows appended so far
        self.empty = True  # the first append may fill every slot: no live row to keep

    def append(self, drafter: Any, target_hidden: mx.array, count: mx.array) -> None:
        """Append the first ``count`` of ``target_hidden``'s rows ([1, W, D]) as context."""
        width = int(target_hidden.shape[1])
        if width > (self.cap if self.empty else self.cap - self.keep):
            raise ValueError(f"{width} rows do not fit beside a {self.keep}-row window")
        self.empty = False
        h_ctx = drafter.hidden_norm(drafter.fc(target_hidden))
        slots, marks = _slots(self.pos, count, width, self.cap)
        projected = _context_kv(drafter, h_ctx)
        for i, layer in enumerate(drafter.layers):
            attn = layer.self_attn
            k, v = projected[i]
            k = attn.k_norm(k.reshape(1, width, attn.n_kv_heads, -1)).transpose(
                0, 2, 1, 3
            )
            v = v.reshape(1, width, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            k = drafter.rope(k, offset=self.pos.reshape(()))
            # rows past ``count`` land in slots no valid row holds yet; the next round
            # overwrites them from its own position
            self.keys[i][:, :, slots, :] = k.astype(mx.bfloat16)
            self.values[i][:, :, slots, :] = v.astype(mx.bfloat16)
        self.slot_pos[slots] = marks
        self.pos = self.pos + count.reshape(1).astype(mx.int32)

    def mask(self, rows: int) -> Any:
        """TF per-query sliding context and trained-block additive mask."""
        return _mask(self.slot_pos, self.pos, self.keep, rows, self.trained)


@mx.compile
def _slot_math(pos, count, offsets, cap):
    absolute = pos + offsets
    return absolute % cap, mx.where(offsets < count.reshape(()), absolute, INVALID)


def _slots(pos: mx.array, count: mx.array, width: int, cap: int):
    """Ring slots of the next ``width`` rows and the absolute position each slot then holds
    (INVALID past ``count``), fused."""
    offsets = mx.arange(width, dtype=mx.int32)
    return _slot_math(
        pos, count.astype(mx.int32), offsets, mx.array(cap, dtype=mx.int32)
    )


def block_mask(slot_pos, pos, rows, trained, window=None):
    """TensorFold 1.2.0 dflash/runtime_context.zig:137-146 (fillMask).

    Context slots may be ring-ordered. Window advances for each query, while
    the first trained queries cannot read proposal keys beyond training.
    """
    query = mx.arange(rows, dtype=mx.int32)[:, None]
    keys = mx.arange(rows, dtype=mx.int32)[None, :]
    return _block_mask_math(
        slot_pos,
        pos,
        query,
        keys,
        mx.array(trained, dtype=mx.int32),
        mx.array(window or 0, dtype=mx.int32),
    )


@mx.compile
def _block_mask_math(slot_pos, pos, query, keys, trained, window):
    live = (slot_pos[None, :] >= 0) & (slot_pos[None, :] < pos)
    live = live & ((window == 0) | (slot_pos[None, :] >= pos + query + 1 - window))
    props = (query >= trained) | (keys < trained)
    return mx.where(mx.concatenate([live, props], axis=1), 0.0, -mx.inf).astype(
        mx.bfloat16
    )[None, None]


def _mask(slot_pos: mx.array, pos: mx.array, keep: int, rows: int, trained: int):
    return block_mask(slot_pos, pos.reshape(()), rows, trained, keep + 1)


def _context_kv(drafter: Any, h_ctx: mx.array) -> list:
    """Every layer's context keys and values from one matmul: the layers project the same
    ``h_ctx`` (the vendor fuses this for float drafters only, and the served drafter is 8-bit
    with each layer's K|V already stacked by ``dflash_tree.stack_projections``)."""
    fused: Any = getattr(drafter, "_yunshu_ring_kv", None)
    if fused is None:
        fused = _fuse_context_kv(drafter) or False
        drafter._yunshu_ring_kv = fused
    if fused is False:
        return [layer.self_attn._project_kv(h_ctx) for layer in drafter.layers]
    project, widths = fused
    out = project(h_ctx)
    bounds, total = [], 0
    for w in widths:
        bounds += [total + w // 2, total + w]
        total += w
    chunks = mx.split(out, bounds[:-1], axis=-1)
    return list(zip(chunks[::2], chunks[1::2], strict=True))


def _layer_kv(attn: Any) -> list | None:
    """The linears whose outputs, concatenated, are this layer's K then V."""
    stacked = getattr(attn, "_stacked_kv", None)
    if stacked is not None:
        return [stacked]
    k, v = getattr(attn, "k_proj", None), getattr(attn, "v_proj", None)
    if k is None or v is None or k.weight.shape[0] != v.weight.shape[0]:
        return None
    return [k, v]


def _fuse_context_kv(drafter: Any):
    """(weight, scales, biases, quant config, K|V width per layer) of every layer's context
    projection stacked, or None unless all are bias-free plain or same-format affine
    quantized linears."""
    per_layer: list[list[Any]] = []
    for layer in drafter.layers:
        group = _layer_kv(layer.self_attn)
        if group is None:
            return None
        per_layer.append(group)
    projections = [p for group in per_layer for p in group]
    if any(getattr(p, "bias", None) is not None for p in projections):
        return None
    widths = [sum(int(p.weight.shape[0]) for p in group) for group in per_layer]
    if all(unbound_class(type(p)) is nn.Linear for p in projections):
        weight = mx.concatenate([p.weight for p in projections], axis=0)
        mx.eval(weight)
        return (lambda x: x @ weight.T), widths
    if not all(unbound_class(type(p)) is nn.QuantizedLinear for p in projections):
        return None
    first = projections[0]
    fmt = (first.group_size, first.bits, getattr(first, "mode", "affine"))
    if fmt[2] != "affine" or any(
        (p.group_size, p.bits, getattr(p, "mode", "affine")) != fmt for p in projections
    ):
        return None
    if any(p.get("biases") is None for p in projections):
        return None
    stacked = nn.QuantizedLinear(
        int(first.weight.shape[1]) * 32 // int(first.bits),
        1,
        bias=False,
        group_size=int(first.group_size),
        bits=int(first.bits),
    )
    stacked.weight = mx.concatenate([p.weight for p in projections], axis=0)
    stacked.scales = mx.concatenate([p.scales for p in projections], axis=0)
    stacked.biases = mx.concatenate([p.biases for p in projections], axis=0)
    mx.eval(stacked.parameters())
    # the fast tree's drafter projections run as split-K lane kernels (dflash_fast
    # .PrivateProjections); the stacked context projection reads the same way
    from yunshu_engine.arch.qwen35.dflash_fast import draft_split_k
    from yunshu_engine.blocks import linear as lane_linear

    if lane_linear.eligible(stacked):
        lane = lane_linear.LaneLinear.from_quantized(stacked)
        lane.sk = draft_split_k(lane)
        mx.eval(lane.parameters())
        # one call per kernel variant LaneLinear picks by row count (row block 16 above
        # 16 rows, split-K up to 32, neither above 48): the first round to meet a variant
        # otherwise pays its Metal compile (32K code, first run: draft 5.2 -> 9.3 ms/round)
        dims = int(first.weight.shape[1]) * 32 // int(first.bits)
        for rows in (1, 17, 33, 49):
            mx.eval(lane(mx.zeros((1, rows, dims), dtype=mx.bfloat16)))
        return lane, widths
    return stacked, widths


def _attend_projected(attn, q, pk, pv, keys, values, rope, pos, mask):
    """The vendor DFlashAttention for the proposal rows over the ring's context."""
    b, n, _ = q.shape
    q = attn.q_norm(q.reshape(b, n, attn.n_heads, -1)).transpose(0, 2, 1, 3)
    pk = attn.k_norm(pk.reshape(b, n, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    pv = pv.reshape(b, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q = rope(q, offset=pos)
    pk = rope(pk, offset=pos)
    k = mx.concatenate([keys, pk.astype(keys.dtype)], axis=2)
    v = mx.concatenate([values, pv.astype(values.dtype)], axis=2)
    o = mx.fast.scaled_dot_product_attention(
        q.astype(k.dtype),
        k,
        v,
        scale=attn.scale,
        mask=mask,
        sinks=attn.attention_sink_bias,
    )
    return o.transpose(0, 2, 1, 3).reshape(b, n, -1)


def _attend(attn: Any, x: mx.array, keys: mx.array, values: mx.array, rope, pos, mask):
    q = attn.q_proj(x)
    pk, pv = attn._project_kv(x)
    return attn.o_proj(
        _attend_projected(attn, q, pk, pv, keys, values, rope, pos, mask)
    )


def draft_hidden_batch(
    drafter: Any, rings: list[Ring], bonuses: mx.array, positions: int
):
    """One drafter forward for every row, with independent ring/RoPE context.

    Convolutions retain a batch axis (never concatenate sequences along time).
    Q/K/V and output projections run once per layer; attention reads each row's
    ring at its own position. The solo branch is exactly draft_hidden.
    """
    if not rings or bonuses.size != len(rings) or positions < 1:
        raise ValueError(
            "one bonus per nonempty ring batch and positive positions required"
        )
    if len(rings) == 1:
        return draft_hidden(drafter, rings[0], bonuses, positions)
    masks = mx.full(
        (len(rings), positions), int(drafter.config.mask_token_id), dtype=mx.int32
    )
    inputs = mx.concatenate([bonuses.reshape(-1, 1).astype(mx.int32), masks], axis=1)
    h = drafter._embed_input_tokens(inputs)

    def attend(attn, x, index):
        q = attn.q_proj(x)
        pk, pv = attn._project_kv(x)
        parts = [
            _attend_projected(
                attn,
                q[b : b + 1],
                pk[b : b + 1],
                pv[b : b + 1],
                ring.keys[index],
                ring.values[index],
                drafter.rope,
                ring.pos.reshape(()),
                ring.mask(positions + 1),
            )
            for b, ring in enumerate(rings)
        ]
        return attn.o_proj(mx.concatenate(parts, axis=0))

    for i, layer in enumerate(drafter.layers):
        compiled = getattr(layer, "_compiled", None)
        if compiled is not None:
            pre, mid, post = compiled()
            prepared, kernel = pre(h)
            attended = attend(layer.self_attn, prepared, i)
            h1, prepared2, kernel2 = mid(h, attended, kernel)
            h = post(h1, layer.mlp(prepared2), kernel2)
        else:
            prepared, kernel = layer.attention_conv.prepare(layer.input_layernorm(h))
            h = h + layer.attention_conv.finish(
                attend(layer.self_attn, prepared, i), kernel
            )
            prepared, kernel = layer.mlp_conv.prepare(layer.post_attention_layernorm(h))
            h = h + layer.mlp_conv.finish(layer.mlp(prepared), kernel)
    return drafter.norm(h)[:, 1:]


def draft_hidden(drafter: Any, ring: Ring, bonus: mx.array, positions: int) -> Any:
    """The proposal rows' hidden states ([1, positions, H]) after ``bonus`` ([1] token)."""
    cfg = drafter.config
    masks = mx.full((positions,), int(cfg.mask_token_id), dtype=mx.int32)
    inputs = mx.concatenate([bonus.reshape(1).astype(mx.int32), masks])[None]
    h = drafter._embed_input_tokens(inputs)
    rows = int(inputs.shape[1])
    pos = ring.pos.reshape(())
    mask = ring.mask(rows)
    for i, layer in enumerate(drafter.layers):
        h = _layer(layer, h, ring.keys[i], ring.values[i], drafter.rope, pos, mask)
    return drafter.norm(h)[:, 1:]


def _layer(layer, x, keys, values, rope, pos, mask):
    compiled = getattr(layer, "_compiled", None)
    if compiled is not None:  # dflash_tree.compiled_layer_class: compiled halves
        pre, mid, post = compiled()
        prepared, kernel = pre(x)
        attended = _attend(layer.self_attn, prepared, keys, values, rope, pos, mask)
        x1, prepared2, kernel2 = mid(x, attended, kernel)
        return post(x1, layer.mlp(prepared2), kernel2)
    residual = x
    prepared, kernel = layer.attention_conv.prepare(layer.input_layernorm(x))
    attended = _attend(layer.self_attn, prepared, keys, values, rope, pos, mask)
    x = residual + layer.attention_conv.finish(attended, kernel)
    residual = x
    prepared, kernel = layer.mlp_conv.prepare(layer.post_attention_layernorm(x))
    return residual + layer.mlp_conv.finish(layer.mlp(prepared), kernel)


def install_context_projection(drafter: Any) -> bool:
    """Give the vendor draft (``DFlashDraftModel._hidden``) the same one-matmul context
    projection: its own fusion skips quantized drafters, and after ``stack_projections`` it
    projects each layer separately. Drafts only propose. Idempotent; False when the
    projections cannot be stacked."""
    if getattr(drafter, "_yunshu_context_projection", False):
        return True
    fused = _fuse_context_kv(drafter)
    if fused is None:
        return False
    drafter._yunshu_ring_kv = fused

    def project_context(hidden: mx.array) -> list:
        return _context_kv(drafter, hidden)

    object.__setattr__(drafter, "_project_context_kv", project_context)
    object.__setattr__(drafter, "_yunshu_context_projection", True)
    return True
