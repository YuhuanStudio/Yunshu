"""Shrink-only ratchet on duplicated execution paths (modularization v2, census PATHS.md).

PATHS.md classifies every mechanism-level split in the round driver, blocks, arch and kernels as (a) a real
structural difference, (b) the same math or contract coded separately, or (c) a legacy or dead path. This file
holds the (b) and (c) items as code: ``DUPLICATES`` maps "python-relative file::qualname" to (mechanism, class,
unification candidate, reason). A nested function or method is covered by its enclosing entry unless it is listed
on its own. The census lists some modules with no concrete symbol; those are not entries (see the report of the
census run), so they are not counted here.

Rules enforced:
- every entry still exists in the code (delete the entry when you delete the duplicate);
- ``len(DUPLICATES) == BUDGET`` and the per-mechanism counts equal ``BUDGET_BY_MECHANISM``: the budget only goes
  down. Lower both when you delete; a new duplicate needs the lead's decision;
- every module under ``yunshu_engine/kernels/``, ``yunshu_engine/blocks/`` and ``yunshu_engine/arch/*/kernels/``
  is in ``KNOWN_KERNEL_MODULES`` with the mechanism it implements, so a new parallel kernel is caught when it lands.

Static inspection only (ast): no MLX import, no GPU.
"""

from __future__ import annotations

import ast
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "python"
ENGINE = PY / "yunshu_engine"

MECHANISMS = {
    "1 attention",
    "2 gdn",
    "3 moe",
    "4 linear",
    "5 kv",
    "6 prefill",
    "7 speculative",
    "8 sampling",
    "9 hooks",
    "10 thresholds",
    "other",
}
PU_IDS = {
    "PU-0": "anything else",
    "PU-1": "dead lanes",
    "PU-2": "omlx vs omlx_q4",
    "PU-3": "GDN replay/recurrence",
    "PU-4": "attention/int8/verify-attn",
    "PU-5": "MTP head",
    "PU-6": "row-exact linear",
    "PU-7": "prefill split",
    "PU-8": "MoE expert block",
    "PU-9": "row KV batch classes",
    "PU-10": "speculative verify forward",
    "PU-11": "logprob reduction",
}

# python-relative "file::qualname" -> (mechanism, class, PU id, one-line reason)
# class "b" = duplicate of the same math or contract; "c" = legacy or dead (no runtime caller).
DUPLICATES: dict[str, tuple[str, str, str, str]] = {}

# Class (a) of PATHS.md: entries that were counted as duplicates and are real, reasoned differences. They leave DUPLICATES (and the budget)
# when a pin test proves the stated difference and fails if the code converges or the difference disappears. key -> (mechanism, reason, pin test file).
REAL_DIFFERENCES: dict[str, tuple[str, str, str]] = {
    "yunshu_engine/kernels/gdn_prefill.py::fused_conv_silu": (
        "2 gdn",
        "the fused conv + SiLU prefill kernel is the stock conv1d + silu composition as ONE launch reading the carried rows directly (no concatenate), bit-equal to MLX on every row count and cut-invariant (test_gdn_conv_fused); stock conv1d stays as upstream's own call, which the split-invariant segment cannot use without the extra concatenate",
        "tests/unit/test_gdn_conv_fused.py",
    ),
    "yunshu_engine/blocks/linear.py::head_linear": (
        "4 linear",
        "the tied head read as a stock-layout linear that SHARES the embedding table (row_exact bits); the lane head would need its own tiled copy (+175 MB on qwen2.5-3b, 0 decode gain, measured 2026-11-24 b30i-3b), so the two heads differ in bits and memory by design (test_head_embedding_as_linear)",
        "tests/unit/test_head_embedding_as_linear.py",
    ),
    "yunshu_engine/kernels/hc_rows.py::RowInvariantHyperConnection": (
        "other",
        "the hyper-connection of a 2..8-position decode window as the decode path's own per-position calls (DeepSeek-V4 / GLM-5.3): a Python composition with no Metal source, because upstream's fused window kernel rounds differently from the one-token path",
        "tests/unit/test_hc_kernels_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/hc.py::hc_norm": (
        "other",
        "Flash-Next's fused hyper-connection kernel: writes the block's branch back into the streams and sums the squares for the next norm in one launch, with its own bf16 rounding; not interchangeable with the row-invariant composition above",
        "tests/unit/test_hc_kernels_differ.py",
    ),
    "yunshu_engine/kernels/omlx/gdn_prework.py::gdn_prework_fused": (
        "2 gdn",
        "the launcher of the Qwen3.5 snapshot's own Metal kernel: its source is rendered with the project's gdn_qk_eps (the omlx_q4 tree dispatches a kernel with the fixed eps); the dispatch itself is gdn_msl.launch_prework, these two names only bind each tree's kernel (test_gdn_prework_trees::test_the_fused_prework_launchers_dispatch_different_kernel_sources)",
        "tests/unit/test_gdn_prework_trees.py",
    ),
    "yunshu_engine/kernels/omlx_q4/gdn_prework.py::gdn_prework_fused": (
        "2 gdn",
        "the launcher of the Flash-Next snapshot's own Metal kernel (fixed eps, no gdn_qk_eps render); same pin as the omlx launcher (test_gdn_prework_trees::test_the_fused_prework_launchers_dispatch_different_kernel_sources)",
        "tests/unit/test_gdn_prework_trees.py",
    ),
    "yunshu_engine/blocks/linear.py::row_exact": (
        "4 linear",
        "the row-exact quantized projection: each row equals the stock one-row matmul bit for bit (decode and verify rows) (test_quantized_row_kernels_contracts)",
        "tests/unit/test_quantized_row_kernels_contracts.py",
    ),
    "yunshu_engine/blocks/linear.py::lane_head": (
        "4 linear",
        "the lane head: lane_qmm bits, row-invariant, not the stock one-row bits, faster than row_exact from 4 rows (test_quantized_row_kernels_contracts)",
        "tests/unit/test_quantized_row_kernels_contracts.py",
    ),
    "yunshu_engine/kernels/lane_virtual.py::grouped_linears": (
        "4 linear",
        "grouped QKV/gate lanes on lane_qmm: row-invariant, not stock bits, fastest from 4 rows (test_quantized_row_kernels_contracts)",
        "tests/unit/test_quantized_row_kernels_contracts.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::router": (
        "3 moe",
        "the grouped-expert router logits kernel feeding the in-kernel top-k (test_moe_expert_plans_differ)",
        "tests/unit/test_moe_expert_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::picks": (
        "3 moe",
        "the top-k ids the fused gate-up kernel picks in-kernel (simd_topk), not indices handed in (test_moe_expert_plans_differ)",
        "tests/unit/test_moe_expert_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::expert_gateup": (
        "3 moe",
        "gate-up with the expert top-k selected inside the kernel (simd_topk) from router logits; the Qwen3.5 gather reads given indices (test_moe_expert_plans_differ)",
        "tests/unit/test_moe_expert_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::expert_down_y": (
        "3 moe",
        "down projection indexed by the in-kernel picks; the Qwen3.5 gather reads given indices (test_moe_expert_plans_differ)",
        "tests/unit/test_moe_expert_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py::gated_delta": (
        "2 gdn",
        "the Flash-Next verify window runs the fused _qwen4_verify plan (q4 prework), not gdn_replay.window (test_gdn_verify_plans_differ)",
        "tests/unit/test_gdn_verify_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py::gated_delta_rows": (
        "2 gdn",
        "the packed rows run _qwen4_verify_step per row on the fused plan, not gdn_replay.window (test_gdn_verify_plans_differ)",
        "tests/unit/test_gdn_verify_plans_differ.py",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_gdn_layer": (
        "2 gdn",
        "the Qwen3.5 window GDN runs gdn_replay.window (replay records for tree commit), not the fused _qwen4_verify plan (test_gdn_verify_plans_differ)",
        "tests/unit/test_gdn_verify_plans_differ.py",
    ),
    "yunshu_engine/blocks/attn_chain.py::qk_norm_rope": (
        "1 attention",
        "the Qwen3.5 fused QK-norm + RoPE prologue: RMS reduced inside the kernel (simd_sum, threadgroup reduce, precise::rsqrt(acc / D + eps)); a different arithmetic plan from Flash-Next's, sharing only the rope tail (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/blocks/attn_chain.py::prepare_qkv": (
        "1 attention",
        "the Qwen3.5 QKV prologue: in-kernel RMS reduction; a different arithmetic plan from Flash-Next, not mergeable (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/blocks/attn_chain.py::_prologue_kernel": (
        "1 attention",
        "the Metal prologue kernel of the Qwen3.5 plan; shares only the rope tail with qwen4_attn_prologue, which the test pins (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::qk_norm_rope": (
        "1 attention",
        "the Flash-Next fused QK-norm + RoPE prologue: the mean of squares comes from MLX (qm / km), the norm weight is 1 + w, the rsqrt variant matches upstream bit for bit; a different arithmetic plan from the Qwen3.5 prologue (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::prepare_projected_qkv": (
        "1 attention",
        "the Flash-Next QKV prologue: MLX mean-of-squares + 1+w, a different arithmetic plan from Qwen3.5, not mergeable (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::_kernel": (
        "1 attention",
        "the Metal prologue kernel of the Flash-Next plan; shares only the rope tail with blocks/attn_chain, which the test pins (test_prologue_kernels_differ)",
        "tests/unit/test_prologue_kernels_differ.py",
    ),
    "yunshu_engine/kernels/sdpa_chunk.py::install": (
        "1 attention",
        "a platform plan: chunked prefill SDPA for pre-NAX GPUs (M1-M4) that runs the unfused fallback's ops on bounded row chunks: bit-exact for array masks but about one bf16 ulp on causal masks (settings.py YUNSHU_SDPA_CHUNK, opt-in; oMLX's force_fused would change every M1-M4 prefill); not installed on M5; wraps stock sdpa (test_sdpa_chunk)",
        "tests/unit/test_sdpa_chunk.py",
    ),
    "yunshu_engine/kernels/int8_tile.py::_kernel": (
        "1 attention",
        "the int8 tile kernel's source is DERIVED from the bf16 tile source by four text substitutions (_source), not a second copy; the test fails when the bf16 source moves under the patterns (test_int8_tile_kernel::test_the_tile_rewrite_still_matches_the_bf16_kernel_source)",
        "tests/unit/test_int8_tile_kernel.py",
    ),
    "yunshu_engine/kernels/int8_tile.py::tile_partials_q8": (
        "1 attention",
        "the int8 tile kernel behind tree_verify.TILE_PARTIALS_Q8 (after PU-4 I-2 the only int8 implementation; the dequantizing oracle lives in tests/support/int8_oracles.py); bit-equal to the oracle (test_int8_tile_kernel)",
        "tests/unit/test_int8_tile_kernel.py",
    ),
    "yunshu_engine/kernels/int8_tile.py::tree_attention_fused_q8": (
        "1 attention",
        "the int8 fused tree attention behind tree_verify.TREE_ATTENTION_FUSED_Q8, bit-equal to its dequantize-then-bf16-fused oracle (test_int8_tile_kernel)",
        "tests/unit/test_int8_tile_kernel.py",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::tree_attention": (
        "1 attention",
        "unfused tree verify attention: live on every non-fast shape (MTP chains and trees) and past FUSED_ROWS; not dead and not an oracle; the fused one is bit-equal to it on the shape grid (test_tree_attention_fused_parity)",
        "tests/unit/test_tree_attention_fused_parity.py",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_tree_attention_fused": (
        "1 attention",
        "the fused tree verify attention on a shared plan, the DFlash fast-tree path (fast_glue shapes up to FUSED_ROWS); bit-equal to the unfused attention on the shape grid (test_tree_attention_fused_parity)",
        "tests/unit/test_tree_attention_fused_parity.py",
    ),
    "yunshu_engine/blocks/kv.py::slot_attention": (
        "1 attention",
        "dense-layer rows on Slots: bf16 is stock sdpa per window position (a position's bits equal a lone decode), int8 is the ragged per_head kernel; two bit contracts selected by KV format (test_slot_attention_routes)",
        "tests/unit/test_slot_attention_routes.py",
    ),
    "yunshu_engine/round_driver/batch.py::attend": (
        "1 attention",
        "packed Qwen3.5 rows on Slots: the ragged tile family (G<=8, tile_ready) for bf16 and int8, a masked stock sdpa only for fp16/fp32 heads; a different contract from slot_attention's per-position sdpa (test_slot_attention_routes)",
        "tests/unit/test_slot_attention_routes.py",
    ),
    "yunshu_engine/blocks/kv.py::_attention": (
        "1 attention",
        "the patch of upstream's attention for a one-row dense-lane KVCache (B==1, L <= window): hands off to dense_lane_attention or the stock path; a dispatch on cache type, not a kernel (test_slot_attention_routes)",
        "tests/unit/test_slot_attention_routes.py",
    ),
    "yunshu_engine/blocks/kv.py::dense_lane_attention": (
        "1 attention",
        "the ragged kernel over a one-row KVCache: tile when D==256, G<=8 and tile_ready, else the key-parallel / auto implementation; its selection rule is the one-row KVCache's, distinct from the slot pools' (test_slot_attention_routes)",
        "tests/unit/test_slot_attention_routes.py",
    ),
    "yunshu_engine/kernels/ragged_attention.py::ragged_decode_attention": (
        "1 attention",
        "the ragged kernel family entry: T<=8 direct, wider windows in groups of 8 with impl='tile'; the implementation selection (key_parallel / per_head / tile) is the one place the callers' rules land (test_slot_attention_routes)",
        "tests/unit/test_slot_attention_routes.py",
    ),
    "yunshu_engine/round_driver/mtp_head.py::MtpHead": (
        "7 speculative",
        "the generic layer's head: one row's HeadSession fed through the family's declared upstream drafter module (feed), no packed slots; the packed Qwen3.5 head runs several rows' caches in one _forward (test_mtp_head_classes)",
        "tests/unit/test_mtp_head_classes.py",
    ),
    "yunshu_engine/round_driver/mtp_head.py::MtpDrafter": (
        "7 speculative",
        "the NgramDrafter adapter that proposes the generic head's chain into the generic layer's window loop (rollback by trim or a cache transaction); the packed head is driven by DecodeBatch instead, not by a drafter object (test_mtp_head_classes)",
        "tests/unit/test_mtp_head_classes.py",
    ),
    "yunshu_engine/arch/qwen35/mlxvlm_mtp.py::_load_drafter_in_memory": (
        "7 speculative",
        "the Qwen3.5 loader: mlx-vlm's Qwen3_5MTPDraftModel with quantization read from the config (an error without it); the Flash-Next loader infers the geometry from tensor shapes and the generic one loads the family's declared module with a one-layer and memory-room check; none calls another (test_mtp_head_classes)",
        "tests/unit/test_mtp_head_classes.py",
    ),
    "yunshu_engine/round_driver/dflash_row.py::DFlashDrafter": (
        "7 speculative",
        "a block drafter of the generic layer (an NgramDrafter proposing into the layer's own window loop): no verify, no step, no window contract; the Qwen3.5 DFlash rows are a decode set that owns all three (test_dflash_row_classes)",
        "tests/unit/test_dflash_row_classes.py",
    ),
    "yunshu_engine/arch/qwen35/dflash.py::DFlashBatch": (
        "7 speculative",
        "the Qwen3.5 decode set for DFlash rows: window contract, lane tree verify (tree_forward), fair node budget, copy rounds; the base of the Flash-Next class, not a parallel one (test_dflash_row_classes)",
        "tests/unit/test_dflash_row_classes.py",
    ),
    "yunshu_engine/arch/qwen4/flashnext_dflash.py::FlashNextDFlash": (
        "7 speculative",
        "a subclass of DFlashBatch that overrides only what Flash-Next changes (chain windows through chain_forward, its commit / abort, join, step, chain construction, copy eligibility); the shared ring, budgets and stats are inherited (test_dflash_row_classes)",
        "tests/unit/test_dflash_row_classes.py",
    ),
    "yunshu_engine/kernels/omlx/gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        "9 hooks",
        "patch of the Qwen3.5 oMLX snapshot: feature toggles from OMLX_* environment variables, the project's gdn_qk_eps; one of two vendored trees about 470 lines apart, both registered in vendor.json (test_gdn_prework_trees)",
        "tests/unit/test_gdn_prework_trees.py",
    ),
    "yunshu_engine/kernels/omlx_q4/gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        "9 hooks",
        "patch of the snapshot the Flash-Next GDN layer runs on: fixed constants, mlx-lm's normalize_qk eps, Qwen4 prefill / decode / verify plans, 16-row verify windows; not a copy of the Qwen3.5 patch (test_gdn_prework_trees)",
        "tests/unit/test_gdn_prework_trees.py",
    ),
    "yunshu_engine/arch/qwen35/dflash_plan.py::reorder": (
        "10 thresholds",
        "the width == 1 return is the identity the kernel would compute for one row, taken without a launch; widths 1..8 are checked against the general last-use-order kernel (test_gdn_tree_order)",
        "tests/unit/test_gdn_tree_order.py",
    ),
    "yunshu_engine/arch/qwen4/flashnext_dflash.py::walk_on_device": (
        "7 speculative",
        "the accept rule of blocks.speculative.accepted_length computed on the device so the next round can be queued before the host reads the verify back (_queue_next); 300 random windows of width 1..9 equal the host rule and accept() bit for bit (test_walk_on_device_parity); a host round trip here would defeat its purpose",
        "tests/unit/test_walk_on_device_parity.py",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::chain_forward": (
        "7 speculative",
        "the ONE Flash-Next verify dispatch point (H-4 deleted chain_forward_capture): it chooses among three bit plans (fused-kernel loop, per-row upstream verifier, upstream layer loop with shared dense projections) and nowhere else; the other entries are those plans, pinned as reachable only through it (test_verify_plans)",
        "tests/unit/test_verify_plans.py",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::_row_verify": (
        "7 speculative",
        "the per-row bit plan chain_forward selects for media / unfused DFlash rows (a row on its own cache through the upstream verifier); distinct arithmetic from the packed plans, called only from chain_forward (test_verify_plans)",
        "tests/unit/test_verify_plans.py",
    ),
    "yunshu_engine/arch/qwen35/packed_verify.py::forward": (
        "7 speculative",
        "the Qwen3.5 packed window forward (tree / chain over Slots, tree_verify kernels); Flash-Next never reaches it (its verify is chain_forward), so it is a different family's verify, not a copy (test_verify_plans)",
        "tests/unit/test_verify_plans.py",
    ),
    "yunshu_engine/arch/qwen4/native_chain.py::native_chain_forward": (
        "7 speculative",
        "the upstream-layer-loop bit plan with shared dense projections that chain_forward selects for plain (no capture, no media) Flash-Next windows; called only from chain_forward in the Flash-Next path (test_verify_plans)",
        "tests/unit/test_verify_plans.py",
    ),
    "yunshu_engine/round_driver/dense.py::DenseBatch": (
        "5 kv",
        "implements the shared WindowTransaction contract (the DecodeSet base holds admit / drop / join / leave) over optimistic slot-buffer appends: begin / abort are no-ops and commit is length bookkeeping, unlike the other classes' cache operations (test_window_contract_classes)",
        "tests/unit/test_window_contract_classes.py",
    ),
    "yunshu_engine/round_driver/generic.py::GenericBatch": (
        "5 kv",
        "the same contract over the row's own upstream cache: begin opens a speculative-cache transaction (sliding window, pooled KV, recurrent state) or marks a trim, commit trims or commits the transaction (test_window_contract_classes)",
        "tests/unit/test_window_contract_classes.py",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::FlashNextBatch": (
        "5 kv",
        "the same contract over the transaction of the Flash-Next chain forward's result for the row (QSA indexer state and PLE history advance optimistically): commit / abort go through _open_for(row) (test_window_contract_classes)",
        "tests/unit/test_window_contract_classes.py",
    ),
    "yunshu_engine/kernels/int8_kv.py::Int8KVCache": (
        "5 kv",
        "a row-cache container (codes + scales per row) over the one codec ragged_attention.quantize_kv_pair, not a second codec: every int8 store, the slot pool included, calls that quantizer (test_int8_one_codec); the container differs from Slots because a row cache is a KVCache subclass with its own growth and extract/state contract",
        "tests/unit/test_int8_codec_edges.py",
    ),
    "yunshu_engine/kernels/int8_kv.py::to_bf16_cache": (
        "5 kv",
        "an adapter over Int8KVCache.dequantized (the one dequantize_kv): the standing-cache follow-up needs a bf16 KVCache for the suffix prefill; the round trip to_bf16_cache -> from_kv returns the same codes and scales (test_int8_codec_edges)",
        "tests/unit/test_int8_codec_edges.py",
    ),
    "yunshu_engine/arch/qwen35/dflash.py::DFlashBatch._quantize_cache": (
        "5 kv",
        "a loop that calls Int8KVCache.from_kv (the one codec) for each bf16 attention cache of a joining row; Slots.write_codes stores existing codes as they are and never quantizes (test_int8_one_codec)",
        "tests/unit/test_int8_codec_edges.py",
    ),
}

# A hardware variant pair is ONE mechanism, not a duplicate: the nax and simd implementations of one op (kernels/variants.py OPS), selected once at load
# by DeviceCaps. op -> (nax impl, simd impl) for the ops where both sides are ours; the table must equal the one in variants.py.
VARIANT_PAIRS: dict[str, tuple[str, str]] = {
    "linear.rows": (
        "yunshu_engine/kernels/tensorfold/lane_qmm.py::lane_matmul",
        "yunshu_engine/kernels/tensorfold/lane_qmm.py::lane_matmul",
    ),
    "attention.prefill": (
        "yunshu_engine/kernels/attn_prefill.py::attend",
        "yunshu_engine/kernels/sdpa_chunk.py::install",
    ),
    "attention.verify": (
        "yunshu_engine/kernels/ragged_attention.py::ragged_decode_attention",
        "yunshu_engine/kernels/ragged_attention.py::ragged_decode_attention",
    ),
    "gdn.chunk": (
        "yunshu_engine/kernels/gdn_prefill.py::chunked_padded",
        "yunshu_engine/kernels/gdn_prefill.py::step_kernel",
    ),
    "packed.linear": (
        "yunshu_engine/kernels/omlx/packed_linear.py::PackedLinear",
        "yunshu_engine/kernels/omlx/row_exact_qmv.py::rows_qmv",
    ),
}

BUDGET = 0
BUDGET_BY_MECHANISM: dict[str, int] = {}

# Every kernel module under yunshu_engine/kernels/, yunshu_engine/blocks/ and yunshu_engine/arch/*/kernels/,
# with the mechanism it implements ("other" = not a census mechanism: infrastructure, probes, vendored caches).
KNOWN_KERNEL_MODULES: dict[str, str] = {
    "yunshu_engine/blocks/mlp_experts.py": "3 moe",
    "yunshu_engine/arch/qwen4/kernels/omlx_decode.py": "3 moe",  # oMLX routed-decode + HC v2 decode (Qwen4 plain decode, YUNSHU_QWEN4_OMLX_DECODE); shares its MoE Metal header with kernels/omlx/moe_verify_gather.py (COPIES)
    "yunshu_engine/arch/qwen4/kernels/qwen4_moe_prefill.py": "3 moe",  # Rapid-MLX-derived counting-sort MoE prefill installed on the served Qwen4 block call (qwen4_moe_prefill_fused)
    "yunshu_engine/kernels/moe_grouped_gemm.py": "3 moe",  # the M5 grouped GEMM of that feature, shared by every routed module
    "yunshu_engine/kernels/moe_prefill.py": "3 moe",  # its counting sort, admission and load-time self-test (moe_prefill_grouped)
    "yunshu_engine/arch/qwen4/kernels/omlx_counters.py": "other",  # engagement counters of the oMLX decode path (infrastructure, no kernel)
    "yunshu_engine/kernels/group_sums.py": "other",  # clear_group_sums: verify-kernel scratch reset (no arithmetic)
    "yunshu_engine/kernels/select.py": "other",  # kernel selector: eligibility predicates behind one door with counted decline reasons (MODM B1, no arithmetic)
    "yunshu_engine/kernels/gdn_flavor.py": "other",  # registry the arch fills with its GDN class names (infrastructure; kernels name no family class)
    "yunshu_engine/blocks/protocol.py": "other",  # block protocol types (data, no arithmetic)
    "yunshu_engine/blocks/catalog.py": "other",  # block catalog data (structure, invariance, status)
    "yunshu_engine/blocks/gdn_split.py": "2 gdn",  # the GDN layer's owned split-prefill body (fused conv + norm-scale kernels called from the block, no installs)
    "yunshu_engine/blocks/owned.py": "other",  # in-place owned-module class swap (infrastructure, no arithmetic)
    "yunshu_engine/kernels/patching.py": "other",  # PatchSet: scoped monkeypatching with restore (infrastructure)
    "yunshu_engine/kernels/install_registry.py": "other",  # install order + restore_all over every PatchSet module (infrastructure)
    "yunshu_engine/blocks/window_store.py": "other",  # DFlash drafter-window LRU + disk store (infrastructure; moved from arch/qwen35)
    "yunshu_engine/blocks/rows.py": "other",  # the per-row argument carrier of a stacked decoder-layer call (stdlib only; no arithmetic)
    "yunshu_engine/kernels/_variant.py": "other",
    "yunshu_engine/kernels/gdn_replay.py": "2 gdn",
    "yunshu_engine/kernels/omlx/module_cache.py": "other",
    "yunshu_engine/kernels/omlx/moe_verify_gather.py": "3 moe",
    "yunshu_engine/kernels/omlx/gdn_prework.py": "2 gdn",
    "yunshu_engine/kernels/omlx/gdn_verify_fused.py": "2 gdn",
    "yunshu_engine/kernels/omlx/packed_linear.py": "4 linear",
    "yunshu_engine/kernels/omlx/verify_linear.py": "4 linear",
    "yunshu_engine/kernels/omlx/verify_qmm.py": "4 linear",
    "yunshu_engine/kernels/omlx/verify_sdpa_split.py": "1 attention",
    "yunshu_engine/kernels/omlx/row_exact_qmv.py": "4 linear",
    "yunshu_engine/kernels/omlx_q4/module_cache.py": "other",
    "yunshu_engine/kernels/omlx_q4/hc_prefill_nax.py": "other",
    "yunshu_engine/arch/qwen4/kernels/hc_prefill.py": "other",
    "yunshu_engine/kernels/omlx_q4/moe_verify_gather.py": "3 moe",
    "yunshu_engine/kernels/omlx_q4/gdn_prework.py": "2 gdn",
    "yunshu_engine/kernels/omlx_q4/gdn_verify_fused.py": "2 gdn",
    "yunshu_engine/kernels/omlx_q4/verify_qmm.py": "4 linear",
    "yunshu_engine/kernels/omlx_q4/row_exact_qmv.py": "4 linear",
    "yunshu_engine/arch/qwen4/kernels/qsa_decode_strided.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qsa_fused_select.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qsa_split_select.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qsa_zen_select.py": "1 attention",  # ZenQSA-Metal port of the indexer prefill score + select (YUNSHU_QSA_ZEN_SELECT); duplicates "1 attention" against qsa_fused_select.py::select_tiled, the path it replaces behind the flag
    "yunshu_engine/arch/qwen4/kernels/qsa_score_slots.py": "1 attention",  # the per-slot batched indexer scoring of SPEC-27 lever (e1): one launch scores every concurrent decode row against its own bf16 bank read in place — duplicates "1 attention" against the per-row f32 score matmul inside qsa_fused_select.py::select_tiled, the path it batches (the per-row path stays for every decline and for prefill)
    "yunshu_engine/arch/qwen4/kernels/qsa_attn_slots.py": "1 attention",  # the batched decode attention of SPEC-27 lever (e2): one launch per chunk of rows attends each row's selected blocks against its own cache read through named pointers — duplicates "1 attention" against qsa_decode_strided.py::attend_segments, the per-row path it batches (the per-row path stays for every decline, for a lone row and for prefill)
    "yunshu_engine/arch/qwen4/kernels/qsa_index_capacity.py": "other",
    "yunshu_engine/arch/qwen4/kernels/qsa_sparse_prefill.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_epilogue.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/fused_rms_norm.py": "other",  # Qwen4ExpRMSNorm.__call__: the family's general centered-weight norm (attention q/k, indexer q/k, hc_norm, PLE norms) as ONE mx.fast.rms_norm over a cached fp32 1+weight scale -- the same math as upstream's decomposed graph, bit-identical (quality gate, 765fb4d88); it spans census mechanisms, so "other"
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py": "2 gdn",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/base.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py": "3 moe",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/hc.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/inputs.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/threads.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_hc_forward.py": "other",
    "yunshu_engine/blocks/attn_chain.py": "1 attention",
    "yunshu_engine/blocks/copy_draft.py": "7 speculative",  # CopyRows: the one prompt-copy proposer for every layer kind (replaces flashnext_copy / dflash_copy / feed_copier; test_optimization_declared one-implementation test)
    "yunshu_engine/blocks/draft_chain.py": "7 speculative",  # the one greedy draft chain of the per-row MTP heads (MODM-A s3)
    "yunshu_engine/blocks/attn_mla.py": "1 attention",  # MLAAttention (MODM M-6, not yet wired)
    "yunshu_engine/blocks/attn_plain.py": "1 attention",  # PlainGQA over slot_attention (MODM M-6, not yet wired)
    "yunshu_engine/blocks/attn_stages.py": "1 attention",  # StagedGQA / SharedKVAttention: the stages families add to plain GQA (gate, post-rope norms, v_norm, no rope, shared KV), per-row native call
    "yunshu_engine/blocks/stage_names.py": "other",  # the module child names the staged block computes (stdlib vocabulary of the probe and the block)
    "yunshu_engine/blocks/attn_qk_norm.py": "1 attention",  # QKNormGQA (MODM M-6, not yet wired)
    "yunshu_engine/blocks/dense_math.py": "other",  # shared head / rotary / gated-FFN expressions of the AR plain block and the non-AR engines (MS-072)
    "yunshu_engine/blocks/attn_window.py": "1 attention",  # SlidingWindowAttention (MODM M-8, not yet wired)
    "yunshu_engine/blocks/declare.py": "other",  # per-layer block / served / native declaration: data and reporting, no arithmetic
    "yunshu_engine/blocks/decoder.py": "other",  # the shared decoder walk: infrastructure, no arithmetic
    "yunshu_engine/blocks/native.py": "1 attention",  # BlockedAttention: the model call convention reaching a bound block (MODM A1)
    "yunshu_engine/blocks/bind.py": "other",  # the per-layer bind point: infrastructure, no arithmetic (MODM A0)
    "yunshu_engine/blocks/gdn_window.py": "2 gdn",  # GDNWindowRecurrence (MODM PU-3, not yet wired)
    "yunshu_engine/blocks/kv_compressed.py": "1 attention",  # KVCompressor (MODM M-6, not yet wired)
    "yunshu_engine/blocks/kv_indexed.py": "1 attention",  # LatentIndexer (MODM M-6, not yet wired)
    "yunshu_engine/blocks/mlp_routed.py": "3 moe",  # RoutedMoEBlock (MODM M-6, not yet wired)
    "yunshu_engine/blocks/registry.py": "other",  # executable block registry (infrastructure, no arithmetic)
    "yunshu_engine/blocks/head.py": "8 sampling",
    "yunshu_engine/blocks/kv.py": "1 attention",
    "yunshu_engine/blocks/linear.py": "4 linear",
    "yunshu_engine/blocks/mlp.py": "3 moe",
    "yunshu_engine/blocks/span.py": "6 prefill",
    "yunshu_engine/blocks/rewind.py": "6 prefill",  # ArraysCache.update_window records the window at an interior checkpoint
    "yunshu_engine/blocks/speculative.py": "7 speculative",
    "yunshu_engine/kernels/attn_prefill.py": "1 attention",
    "yunshu_engine/kernels/batch_invariant.py": "4 linear",
    "yunshu_engine/kernels/arming.py": "other",
    "yunshu_engine/kernels/scope.py": "other",
    "yunshu_engine/kernels/buffer_cache.py": "other",
    "yunshu_engine/kernels/cache_restore.py": "5 kv",
    "yunshu_engine/kernels/gdn_prefill.py": "2 gdn",
    "yunshu_engine/kernels/gdn_qk_eps.py": "2 gdn",
    "yunshu_engine/kernels/gdn_msl.py": "2 gdn",
    "yunshu_engine/kernels/gpu_probe.py": "other",
    "yunshu_engine/kernels/variants.py": "other",
    "yunshu_engine/kernels/hc_rows.py": "other",
    "yunshu_engine/kernels/hc_tap.py": "other",
    "yunshu_engine/kernels/int8_kv.py": "5 kv",
    "yunshu_engine/kernels/int8_tile.py": "1 attention",
    "yunshu_engine/kernels/int_code_linear.py": "4 linear",
    "yunshu_engine/kernels/lane_virtual.py": "4 linear",
    "yunshu_engine/kernels/nax_prefill.py": "6 prefill",
    "yunshu_engine/kernels/norm_dtype.py": "other",  # a dtype cast on the output of an fp32-weight norm
    "yunshu_engine/kernels/preempt.py": "other",
    "yunshu_engine/kernels/qmv_compat.py": "4 linear",
    "yunshu_engine/kernels/quant_kv.py": "5 kv",
    "yunshu_engine/kernels/ragged_attention.py": "1 attention",
    "yunshu_engine/kernels/sdpa_chunk.py": "1 attention",
    "yunshu_engine/kernels/sgate_rowwise.py": "other",
    "yunshu_engine/kernels/swiglu_xsum.py": "3 moe",
    "yunshu_engine/kernels/tensorfold/inputs.py": "other",
    "yunshu_engine/kernels/tensorfold/lane_m5.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_qmm.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_widen.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_widen_m5.py": "4 linear",
    "yunshu_engine/kernels/row_lockstep.py": "4 linear",
    "yunshu_engine/kernels/router_fp32.py": "other",  # the MoE router's matvec widened to fp32 (class swaps); picks and experts stay their mechanisms'
    "yunshu_engine/kernels/moe_rows.py": "other",  # the stacked sparse-MoE block of lockstep rows: a call-structure wrapper (park, stack on the batch axis, split); every projection / gather inside it is the row_lockstep / window_rows arithmetic, no kernel of its own (MODM MS-047)
    "yunshu_engine/kernels/layer_rows.py": "other",  # the stacked decoder layer of lockstep rows: a call-structure wrapper (park at the layer, stack the rows on the batch axis, split); the projections, norms and the per-row attention inside it are the model's own (native_rows blocks)
    "yunshu_engine/kernels/prefill_window.py": "other",  # bounded in-flight prompt spans (two decoder layers submitted at once): a scheduling wrapper, no arithmetic
    "yunshu_engine/kernels/window_rows.py": "4 linear",
    "yunshu_engine/kernels/window_ssm.py": "2 gdn",
}


def _rel(path: Path) -> str:
    return path.relative_to(PY).as_posix()


@cache
def _qualnames(file_rel: str) -> frozenset[str]:
    """Dotted qualnames of every class and function in a file, nested ones included."""
    names: set[str] = set()

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                q = prefix + child.name
                names.add(q)
                walk(child, q + ".")
            else:
                walk(child, prefix)

    walk(ast.parse((PY / file_rel).read_text()), "")
    return frozenset(names)


def _split(key: str) -> tuple[str, str]:
    file_rel, _, qual = key.partition("::")
    return file_rel, qual


def _kernel_modules() -> set[str]:
    mods: set[str] = set()
    for base in (ENGINE / "kernels", ENGINE / "blocks"):
        mods |= {_rel(p) for p in base.rglob("*.py") if p.name != "__init__.py"}
    for p in (ENGINE / "arch").glob("*/kernels"):
        mods |= {_rel(q) for q in p.rglob("*.py") if q.name != "__init__.py"}
    return mods


def _budget_message(what: str) -> str:
    return (
        f"{what}. The duplicate budget only goes down: when you delete a duplicate, remove its DUPLICATES entry "
        "and lower BUDGET and BUDGET_BY_MECHANISM in the same commit. A new duplicate needs the lead's decision."
    )


def test_entries_are_well_formed() -> None:
    for key, (mech, cls, pu, reason) in DUPLICATES.items():
        assert "::" in key and key.startswith("yunshu_engine/"), (
            f"not a python-relative key: {key}"
        )
        assert mech in MECHANISMS, f"{key}: unknown mechanism {mech!r}"
        assert cls in ("b", "c"), f"{key}: class must be 'b' or 'c', not {cls!r}"
        assert pu in PU_IDS, f"{key}: unknown unification candidate {pu!r}"
        assert reason.strip() and "\n" not in reason, (
            f"{key}: reason must be one non-empty line"
        )


def test_every_duplicate_still_exists() -> None:
    missing = []
    for key in DUPLICATES:
        file_rel, qual = _split(key)
        if not (PY / file_rel).exists() or qual not in _qualnames(file_rel):
            missing.append(key)
    assert not missing, (
        "DUPLICATES entries that no longer exist in the code (the duplicate was deleted or renamed): delete the "
        f"entry and lower BUDGET and BUDGET_BY_MECHANISM in the same commit: {missing}"
    )


def test_no_duplicate_keys_in_the_literal() -> None:
    """A repeated key in a dict literal silently overwrites the earlier one; count them in the source."""
    tree = ast.parse(Path(__file__).read_text())
    keys: list[str] = []
    found = False
    for node in tree.body:
        if isinstance(node, ast.AnnAssign | ast.Assign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id == "DUPLICATES"
                and isinstance(node.value, ast.Dict)
            ):
                found = True
                keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    assert found, "DUPLICATES literal not found"
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    assert not repeated, (
        f"DUPLICATES has repeated keys (later ones overwrite earlier ones): {repeated}"
    )


def test_duplicate_budget_is_the_entry_count() -> None:
    assert len(DUPLICATES) == BUDGET, _budget_message(
        f"DUPLICATES has {len(DUPLICATES)} entries but BUDGET is {BUDGET}"
    )


def test_duplicate_budget_by_mechanism() -> None:
    actual = Counter(mech for mech, _cls, _pu, _why in DUPLICATES.values())
    assert dict(actual) == BUDGET_BY_MECHANISM, _budget_message(
        f"per-mechanism counts are {dict(sorted(actual.items()))} but BUDGET_BY_MECHANISM is "
        f"{dict(sorted(BUDGET_BY_MECHANISM.items()))}"
    )
    assert sum(BUDGET_BY_MECHANISM.values()) == BUDGET, (
        "BUDGET_BY_MECHANISM does not sum to BUDGET"
    )


def test_every_kernel_module_is_registered() -> None:
    found = _kernel_modules()
    new = sorted(found - set(KNOWN_KERNEL_MODULES))
    assert not new, (
        "new kernel module(s) not in KNOWN_KERNEL_MODULES. A new kernel is a parallel implementation until proven "
        "otherwise: register it with the mechanism it implements (or 'other' for infrastructure), and say in the "
        f"review which census mechanism it duplicates: {new}"
    )


def test_registered_kernel_modules_exist_and_have_a_mechanism() -> None:
    stale = sorted(set(KNOWN_KERNEL_MODULES) - _kernel_modules())
    assert not stale, (
        f"KNOWN_KERNEL_MODULES entries with no file (delete them): {stale}"
    )
    bad = {k: v for k, v in KNOWN_KERNEL_MODULES.items() if v not in MECHANISMS}
    assert not bad, f"unknown mechanism for kernel module: {bad}"


def test_real_differences_exist_are_not_duplicates_and_have_a_pin() -> None:
    for key, (mech, reason, pin) in REAL_DIFFERENCES.items():
        file_rel, qual = _split(key)
        assert (PY / file_rel).exists() and qual in _qualnames(file_rel), (
            f"{key} no longer exists: drop it from REAL_DIFFERENCES"
        )
        assert key not in DUPLICATES, f"{key} is both a duplicate and a real difference"
        assert mech in MECHANISMS and reason.strip() and "\n" not in reason, key
        assert (ROOT / pin).is_file(), f"{key}: pin test {pin} does not exist"


def test_variant_pairs_match_the_variant_table_exist_and_are_not_duplicates() -> None:
    from yunshu_engine.kernels.variants import OPS, Variant

    derived = {
        name: (op.nax.impl, op.simd.impl)
        for name, op in OPS.items()
        if op.nax.impl and isinstance(op.simd, Variant) and op.simd.impl
    }
    assert derived == VARIANT_PAIRS, (
        "VARIANT_PAIRS must list exactly the ops of kernels/variants.py whose two sides are both our code"
    )
    for op, (nax, simd) in VARIANT_PAIRS.items():
        for key in (nax, simd):
            file_rel, qual = _split(key)
            assert (PY / file_rel).exists() and qual in _qualnames(file_rel), (
                f"{op}: {key} no longer exists"
            )
            assert key not in DUPLICATES, (
                f"{op}: {key} is a variant, not a duplicate: drop it from DUPLICATES"
            )


# ---------------------------------------------------------------------------------------------------------------------
# Whole-file / large line-level copies (VERIFY2 F14, 11-24 audit): the qualname census above only sees what DUPLICATES lists,
# so a copied file (omlx_q4/gdn_prework.py vs omlx/gdn_prework.py: 592 identical code lines, one template in kernels/gdn_msl.py since MS-057) was invisible. This test compares
# every pair of engine files by their normalised code lines (30+ characters, no comments or docstring delimiters, whitespace
# collapsed) and fails on a pair with at least COPY_MIN shared lines, or at least COPY_MIN_SMALL shared lines making up half
# of the smaller file, unless the pair is in COPIES with a reason; each entry's count may only go down.
COPY_MIN = 40
COPY_MIN_SMALL = 20
COPIES: dict[tuple[str, str], tuple[int, str]] = {
    ("arch/qwen4/kernels/omlx_decode.py", "kernels/omlx/moe_verify_gather.py"): (
        89,
        "TRACKED: arch/qwen4/kernels/omlx_decode.py is the verbatim oMLX routed-decode header (_QMV-style Metal source) copied for the stage-1 Flash-Next wire (flag YUNSHU_QWEN4_OMLX_DECODE, experimental); unify behind one module if the flag wins, delete both copies if it loses",
    ),
    ("arch/qwen4/kernels/omlx_decode.py", "kernels/omlx_q4/hc_prefill_nax.py"): (
        60,
        "TRACKED: both are verbatim oMLX hc_fused Metal sources (the decode v2 kernels and the NAX prefill kernels share the HC header and rinv helpers); unify behind one header module once the decode stack is the default",
    ),
    ("kernels/omlx/gdn_prework.py", "kernels/omlx_q4/gdn_prework.py"): (
        76,
        "TRACKED: the Metal prework source is one template since MS-057 (kernels/gdn_msl.prework_source); what remains shared is the Python around it (the Qwen3.5 decode / verify patch bodies the Flash-Next tree keeps its own copy of); the two trees' patch plans differ in kind (test_gdn_prework_trees)",
    ),
    ("arch/qwen35/dflash.py", "arch/qwen4/flashnext_dflash.py"): (
        42,
        "TRACKED: the Qwen3.5 and Flash-Next DFlash drafters share their draft-step scaffolding; F12 audit decides the shared helper (48 -> 43: the grammar mask of the tree draw moved into driver.tree_targets; 50 -> 48: merged with the shared window store of one-path-2; 52 -> 50: B-009, the tree target draw of both is driver.tree_targets; 54 -> 52: SPEC-39 replaced the Flash-Next selector with depth_table.py; 49 -> 54: the Flash-Next lane's plain-or-lane mode and its ring catch-up keep the same segment / profile marks and join / leave bodies as the Qwen3.5 batch, C40; 53 -> 49: the copy block (blocks/copy_draft.py) replaced both drafters' copy code; 63 -> 53 by main's own edits, measured by the scan at modm12; 57 -> 63: the Flash-Next step names its host segments in the GPU window / round profile with the Qwen3.5 batch's own mark lines, 3158b590c; temporary: the duplicate goes away with the shared speculative block, MS-182)",
    ),
    ("kernels/tensorfold/lane_widen.py", "kernels/tensorfold/lane_widen_m5.py"): (
        50,
        "TRACKED: the M5 variant of the lane widening kernel re-states the shared prologue; fold into one module with a device switch (49 -> 50 with the gdn_prework half deletions: one prologue line that sat in 7 files, over the scan's 6-file cap, now sits in 6 and is counted; neither lane_widen file changed)",
    ),
    ("kernels/tensorfold/lane_m5.py", "kernels/tensorfold/lane_qmm.py"): (
        48,
        "TRACKED: two lane qmm entry points sharing launch plumbing; fold the plumbing",
    ),
}


def _code_lines(text: str) -> set[str]:
    out = set()
    for raw in text.split("\n"):
        t = raw.strip()
        if len(t) < 30 or t.startswith("#") or t.startswith(('"""', "'''")):
            continue
        out.add(" ".join(t.split()))
    return out


def _copy_pairs(files: dict[str, str]) -> dict[tuple[str, str], int]:
    lines = {k: _code_lines(v) for k, v in files.items()}
    inv: dict[str, list[str]] = {}
    for k, s in lines.items():
        for t in s:
            inv.setdefault(t, []).append(k)
    shared: dict[tuple[str, str], int] = {}
    for ks in inv.values():
        if 1 < len(ks) <= 6:
            for i, a in enumerate(sorted(ks)):
                for b in sorted(ks)[i + 1 :]:
                    shared[(a, b)] = shared.get((a, b), 0) + 1
    return {
        pair: n
        for pair, n in shared.items()
        if n >= COPY_MIN
        or (
            n >= COPY_MIN_SMALL
            and n >= 0.5 * min(len(lines[pair[0]]), len(lines[pair[1]]))
        )
    }


def _engine_sources() -> dict[str, str]:
    return {
        p.relative_to(ENGINE).as_posix(): p.read_text()
        for p in ENGINE.rglob("*.py")
        if "_vendor" not in p.parts
    }


def test_large_copies_between_engine_files_are_listed_and_only_shrink() -> None:
    found = _copy_pairs(_engine_sources())
    new = {k: n for k, n in found.items() if n > COPIES.get(k, (0, ""))[0]}
    stale = {k: v[0] for k, v in COPIES.items() if found.get(k, 0) < v[0]}
    assert not new, (
        "two engine files share a large block of code lines (a copied file or function): unify them behind one "
        f"parametrised implementation, or add a reasoned COPIES entry with the lead's decision: {new}"
    )
    assert not stale, (
        f"COPIES entries that shrank or vanished (lower or delete them): {stale}"
    )
    assert all(r.strip() for _, r in COPIES.values())


def test_copy_detection_catches_a_copied_file_and_a_half_copy() -> None:
    body = "\n".join(
        f"    value_{i} = compute_something_long({i}) + other_long_name"
        for i in range(60)
    )
    files = {
        "a.py": body,
        "b.py": body + "\nx = 1",
        "c.py": "\n".join(body.split("\n")[:30])
        + "\n"
        + "\n".join(
            f"    unrelated_statement_{i} = call_function_name({i})" for i in range(30)
        ),
    }
    pairs = _copy_pairs(files)
    assert ("a.py", "b.py") in pairs and pairs[("a.py", "b.py")] == 60
    assert ("a.py", "c.py") in pairs  # 30 shared lines = half of the smaller file
    assert (
        _copy_pairs(
            {
                "a.py": body,
                "d.py": "\n".join(
                    f"    other_{i} = totally_different_expression({i})"
                    for i in range(60)
                ),
            }
        )
        == {}
    )


def test_the_lane_linear_route_tables_share_one_body_per_kernel() -> None:
    """LaneLinear.__call__ and LaneLinear.prefill are two route tables (different inputs) over ONE body per kernel:
    the NAX atom, the NAX tail and the stock quantized matmul are each called from a single method."""
    src = (ENGINE / "blocks" / "linear.py").read_text()
    cls = src[src.index("class LaneLinear") : src.index("\ndef embedding_as_linear")]
    assert cls.count("nax_prefill.matmul(") == 1
    assert cls.count("nax_prefill.tail_matmul(") == 1
    assert cls.count("mx.quantized_matmul(") == 1
