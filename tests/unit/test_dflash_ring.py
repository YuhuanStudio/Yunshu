"""dflash_ring: the fixed-width ring drafter matches the vendor drafter's proposal hidden states."""

import mlx.core as mx
import mlx.nn as nn
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config  # noqa: E402
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel  # noqa: E402

from yunshu_engine.arch.qwen35 import dflash_ring  # noqa: E402

H, D_TARGET = 128, 2 * 128


def _drafter(window):
    mx.random.seed(5)
    cfg = DFlash2Config(
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=1000,
        mask_token_id=7,
        max_position_embeddings=8192,
        block_size=8,
        num_target_layers=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        layer_types=["sliding_attention"] * 2,
        sliding_window=window,
        target_layer_ids=[1, 2],
    )
    d = DFlash2DraftModel(cfg)
    d.embed_tokens = nn.Embedding(1000, H)
    mx.eval(d.parameters())
    d.set_dtype(mx.bfloat16)
    return d


def _vendor_rounds(d, rounds, positions):
    from yunshu_engine.arch.qwen35.dflash_context import _install_context_window

    _install_context_window()
    cache = d.make_cache()
    outs = []
    for hidden, count, bonus in rounds:
        masks = [7] * positions
        inputs = mx.array([[bonus] + masks], dtype=mx.int32)
        outs.append(d._hidden(inputs, hidden[:, :count], cache)[:, 1:])
    return outs


def _ring_rounds(d, rounds, positions, cap):
    keep = int(d.config.sliding_window) - 1
    ring = dflash_ring.Ring(d, cap, keep)
    outs = []
    for hidden, count, bonus in rounds:
        ring.append(d, hidden, mx.array([count], dtype=mx.int32))
        outs.append(
            dflash_ring.draft_hidden(
                d, ring, mx.array([bonus], dtype=mx.int32), positions
            )
        )
    return outs


def _rounds(width, counts, first=9):
    mx.random.seed(9)
    rounds = [(mx.random.normal((1, first, D_TARGET)).astype(mx.bfloat16), first, 11)]
    for i, c in enumerate(counts):
        h = mx.random.normal((1, width, D_TARGET)).astype(mx.bfloat16)
        rounds.append((h, c, 100 + i))
    return rounds


def test_ring_matches_vendor_while_the_window_holds_everything():
    d = _drafter(window=4096)
    rounds = _rounds(16, [1, 5, 16, 3, 2, 9])
    want = _vendor_rounds(d, rounds, 15)
    # the first round appends 9 rows: the ring's width per append is the array's width
    got = _ring_rounds(d, rounds, 15, cap=4096 + 64)
    for w, g in zip(want, got, strict=True):
        assert w.shape == g.shape
        err = mx.abs(w.astype(mx.float32) - g.astype(mx.float32)).max().item()
        scale = mx.abs(w.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale, (err, scale)


def test_ring_keeps_only_the_last_window_rows():
    keep = 12
    d = _drafter(window=keep + 1)
    ring = dflash_ring.Ring(d, 64, keep)
    for c in (9, 4, 16, 2):
        ring.append(
            d,
            mx.zeros((1, 16, D_TARGET), dtype=mx.bfloat16),
            mx.array([c], dtype=mx.int32),
        )
    total = 9 + 4 + 16 + 2
    assert ring.pos.item() == total
    live = (ring.mask(3)[0, 0, 0, : ring.cap] == 0).sum().item()
    assert live == keep


def test_lattice_runs_outside_profiling_and_from_the_ring():
    # 33cb10b4 split the lattice tail off and left t0 unset outside profile mode: every
    # fast-tree round raised UnboundLocalError (no unit test ran the real lattice)
    from yunshu_engine.arch.qwen35 import dflash_tree as dt

    d = _drafter(window=4096)
    d.lm_head = d.embed_tokens.as_linear
    cache = d.make_cache()
    hidden = mx.random.normal((1, 9, D_TARGET)).astype(mx.bfloat16)
    lat = dt.compute_lattice_gpu(d, 11, hidden, cache, 15)
    mx.eval(lat.cands, lat.unary, lat.anchor)
    assert lat.cands.shape == (15, d.candidate_selector.top_k)
    ring = dflash_ring.Ring(d, 4096 + 64, 4095)
    ring.append(d, hidden, mx.array([9], dtype=mx.int32))
    anchor = mx.array([11], dtype=mx.int32)
    lat2 = dt.lattice_from_hidden(
        d, dflash_ring.draft_hidden(d, ring, anchor, 15), anchor
    )
    mx.eval(lat2.cands)
    assert lat2.cands.shape == lat.cands.shape


def test_a_tight_ring_drafts_as_a_roomy_one_after_the_window_drops_rows():
    # the served ring has keep + 64 slots: the first append fills the window at once and
    # later appends overwrite only rows the window has already dropped. (The ring keeps the
    # last ``keep`` rows; the vendor's rotating cache keeps keep - 1 older rows plus the
    # round's own, one row apart at keep = 2047; drafts only propose.)
    window = 25
    d = _drafter(window=window)
    keep = window - 1
    rounds = _rounds(16, [3, 16, 5, 9, 16, 2, 7], first=keep)
    rings = [dflash_ring.Ring(d, cap, keep) for cap in (2 * keep + 64, keep + 16)]
    for hidden, count, bonus in rounds:
        contexts, proposals = [], []
        for ring in rings:
            ring.append(d, hidden, mx.array([count], dtype=mx.int32))
            pos = int(ring.pos.item())
            live = sorted(
                (mark, slot)
                for slot, mark in enumerate(ring.slot_pos.tolist())
                if pos - keep <= mark < pos
            )
            assert [mark for mark, _ in live] == list(range(pos - keep, pos))
            slots = mx.array([slot for _, slot in live], dtype=mx.int32)
            mask_slots = mx.concatenate([slots, ring.cap + mx.arange(16)])
            contexts.append(
                [a[:, :, slots, :] for a in ring.keys + ring.values]
                + [ring.mask(16)[:, :, :, mask_slots]]
            )
            proposals.append(dflash_ring.draft_hidden(d, ring, mx.array([bonus]), 15))
        # Wrapping must preserve every live KV element and each query's visibility.
        for roomy, tight in zip(*contexts, strict=True):
            assert mx.array_equal(roomy, tight).item()
        # Capacity changes the attention reduction width/order. BF16 proposals can
        # round differently despite identical live context; the vendor comparison
        # above uses this same bound. The target verifier decides emitted tokens.
        roomy, tight = proposals
        err = mx.abs(roomy.astype(mx.float32) - tight.astype(mx.float32)).max().item()
        scale = mx.abs(roomy.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale, (err, scale)


def test_only_the_first_append_may_fill_past_the_window():
    keep = 12
    d = _drafter(window=keep + 1)
    ring = dflash_ring.Ring(d, keep + 16, keep)
    ring.append(
        d, mx.zeros((1, keep + 16, D_TARGET), dtype=mx.bfloat16), mx.array([keep])
    )
    with pytest.raises(ValueError):
        ring.append(d, mx.zeros((1, 17, D_TARGET), dtype=mx.bfloat16), mx.array([1]))


@pytest.mark.parametrize(
    ("bits", "stacked"), [(None, False), (8, False), (None, True), (8, True)]
)
def test_fused_context_projection_matches_each_layers_own(bits, stacked):
    if bits is not None:
        from yunshu_engine.kernels.tensorfold.lane_qmm import ready

        if not ready():
            pytest.skip(
                "quantized ring projections run as lane kernels: lane self-test failed on this GPU"
            )
    # the served drafter is 8-bit with each layer's K|V stacked (dflash_tree
    # .stack_projections sets k_proj / v_proj to None; 04932a8f read their weights and
    # failed every served ring request): every layer's projection becomes one matmul
    d = _drafter(window=4096)
    if bits:
        nn.quantize(
            d,
            group_size=64,  # the served drafter's: its stacked projection runs as a lane kernel
            bits=bits,
            class_predicate=lambda _, m: (
                isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0
            ),
        )
    if stacked:
        from yunshu_engine.arch.qwen35.dflash_tree import stack_projections

        stack_projections(d)
        assert d.layers[0].self_attn.k_proj is None
    rounds = _rounds(16, [1, 5, 16, 3])
    fused = _ring_rounds(d, rounds, 15, cap=4096 + 64)
    assert d._yunshu_ring_kv is not False
    if bits:
        assert type(d._yunshu_ring_kv[0]).__name__ == "LaneLinear"
    d._yunshu_ring_kv = False
    split = _ring_rounds(d, rounds, 15, cap=4096 + 64)
    for f, s in zip(fused, split, strict=True):
        err = mx.abs(f.astype(mx.float32) - s.astype(mx.float32)).max().item()
        scale = mx.abs(s.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale, (err, scale)


def test_vendor_draft_reads_the_installed_context_projection():
    from yunshu_engine.arch.qwen35.dflash_tree import stack_projections

    d = _drafter(window=4096)
    nn.quantize(
        d,
        group_size=64,
        bits=8,
        class_predicate=lambda _, m: (
            isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0
        ),
    )
    stack_projections(d)
    rounds = _rounds(16, [1, 5, 16, 3])
    want = _vendor_rounds(d, rounds, 15)
    assert dflash_ring.install_context_projection(d)
    assert dflash_ring.install_context_projection(d)  # idempotent
    calls = []
    project = d._project_context_kv
    d._project_context_kv = lambda h: calls.append(1) or project(h)
    got = _vendor_rounds(d, rounds, 15)
    assert len(calls) == len(rounds)
    for w, g in zip(want, got, strict=True):
        err = mx.abs(w.astype(mx.float32) - g.astype(mx.float32)).max().item()
        scale = mx.abs(w.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale, (err, scale)


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_batched_ring_draft_preserves_each_rows_context(rows):
    d = _drafter(window=13)
    rings = [dflash_ring.Ring(d, 40, 12) for _ in range(rows)]
    bonuses = mx.array([11 + b for b in range(rows)], dtype=mx.int32)
    for b, ring in enumerate(rings):
        # Distinct offsets, ring wrap and distinct context values. A shared
        # RoPE offset or convolution crossing row boundaries changes proposals.
        for turn in range(3 + b):
            hidden = mx.full((1, 16, D_TARGET), (turn + b) / 10, dtype=mx.bfloat16)
            ring.append(d, hidden, mx.array([8 + b], dtype=mx.int32))
    saved = [(r.pos, r.slot_pos, *r.keys, *r.values) for r in rings]
    want = mx.concatenate(
        [
            dflash_ring.draft_hidden(d, r, bonuses[b : b + 1], 7)
            for b, r in enumerate(rings)
        ],
        axis=0,
    )
    got = dflash_ring.draft_hidden_batch(d, rings, bonuses, 7)
    # Proposal projections may use another matmul variant at the packed width;
    # emitted tokens are still decided by the row-invariant target verifier.
    assert mx.allclose(got, want, atol=0.025, rtol=0.025).item()
    for r, before in zip(rings, saved, strict=True):
        assert all(
            mx.array_equal(x, y).item()
            for x, y in zip(
                (r.pos, r.slot_pos, *r.keys, *r.values), before, strict=True
            )
        )
    if rows == 1:
        assert mx.array_equal(got, want).item()


def test_batched_ring_draft_requires_one_bonus_per_row():
    with pytest.raises(ValueError, match="bonus"):
        dflash_ring.draft_hidden_batch(None, [], mx.array([], dtype=mx.int32), 7)


@pytest.mark.parametrize("context", [0, 1, 63, 2047])
@pytest.mark.parametrize("queries", [8, 16])
@pytest.mark.parametrize("trained", [4, 8, 16])
def test_tensorfold_fill_mask(context, queries, trained):
    # TF 1.2.0 dflash/runtime_context.zig:148-183, including both sliding tests.
    window = 2048 if context == 2047 else 64
    slots = mx.arange(context, dtype=mx.int32)
    mask = dflash_ring.block_mask(slots, mx.array(context), queries, trained, window)
    visible = (mask[0, 0] == 0).tolist()
    for query in range(queries):
        for key in range(context + queries):
            hidden = min(context, max(0, context + query + 1 - window))
            late = query < trained and key >= context + trained
            assert visible[query][key] == (key >= hidden and not late)
    ring_mask = dflash_ring._mask(
        slots, mx.array([context]), window - 1, queries, trained
    )
    assert mx.array_equal(mask, ring_mask)


def test_non_ring_single_context_append_uses_temporal_key_order():
    d = _drafter(window=25)
    rounds = _rounds(16, [1] * 30, first=24)
    # Single-row context updates wrap the vendor RotatingKVCache in-place.
    vendor = _vendor_rounds(d, rounds, 15)
    ring = _ring_rounds(d, rounds, 15, cap=88)
    for want, got in zip(vendor, ring, strict=True):
        err = mx.abs(want.astype(mx.float32) - got.astype(mx.float32)).max().item()
        scale = mx.abs(want.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale, (err, scale)
