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
}

# python-relative "file::qualname" -> (mechanism, class, PU id, one-line reason)
# class "b" = duplicate of the same math or contract; "c" = legacy or dead (no runtime caller).
DUPLICATES: dict[str, tuple[str, str, str, str]] = {
    # 1 attention
    "yunshu_engine/arch/qwen35/forward.py::_attention_mix": (
        "1 attention",
        "b",
        "PU-4",
        "T==1 packed sdpa duplicates the block-grid causal path",
    ),
    "yunshu_engine/blocks/kv.py::slot_attention": (
        "1 attention",
        "b",
        "PU-4",
        "slot attention: T>1 ragged kernel and T==1 per-row sdpa loop",
    ),
    "yunshu_engine/round_driver/batch.py::attend": (
        "1 attention",
        "b",
        "PU-4",
        "DecodeBatch slot attention with its own int8 and bf16 branches",
    ),
    "yunshu_engine/blocks/kv.py::RaggedKVCache.attend": (
        "1 attention",
        "b",
        "PU-4",
        "ragged-cache attention, same contract as slot attention",
    ),
    "yunshu_engine/blocks/kv.py::_attention": (
        "1 attention",
        "b",
        "PU-4",
        "upstream attention patch dispatch (ragged / one-row / stock)",
    ),
    "yunshu_engine/blocks/kv.py::dense_lane_attention": (
        "1 attention",
        "b",
        "PU-4",
        "one-row lane attention, separate tile/auto impl selection",
    ),
    "yunshu_engine/kernels/ragged_attention.py::ragged_decode_attention": (
        "1 attention",
        "b",
        "PU-4",
        "ragged kernel impl selection (key_parallel / per_head / tile)",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::tree_attention": (
        "1 attention",
        "b",
        "PU-4",
        "unfused tree verify attention",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_tree_attention_fused": (
        "1 attention",
        "b",
        "PU-4",
        "fused tree verify attention on a shared plan",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::tile_partials_q8_reference": (
        "1 attention",
        "b",
        "PU-4",
        "int8 verify reference, same math as the q8 kernel",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::tree_attention_fused_q8_reference": (
        "1 attention",
        "b",
        "PU-4",
        "int8 fused verify reference, same math as the q8 kernel",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::tree_attention_int8_reference": (
        "1 attention",
        "b",
        "PU-4",
        "int8 verify reference, same math as the int8 kernel",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_tile_partials_q8": (
        "1 attention",
        "b",
        "PU-4",
        "int8 tile partials, duplicate of kernels/int8_tile",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_tree_attention_fused_q8": (
        "1 attention",
        "b",
        "PU-4",
        "int8 fused tree attention, duplicate of kernels/int8_tile",
    ),
    "yunshu_engine/kernels/int8_tile.py::_kernel": (
        "1 attention",
        "b",
        "PU-4",
        "int8 verify kernel source, second copy of tree_verify q8 path",
    ),
    "yunshu_engine/kernels/int8_tile.py::tile_partials_q8": (
        "1 attention",
        "b",
        "PU-4",
        "int8 tile partials, same math as tree_verify._tile_partials_q8",
    ),
    "yunshu_engine/kernels/int8_tile.py::tree_attention_fused_q8": (
        "1 attention",
        "b",
        "PU-4",
        "int8 fused tree attention, same math as tree_verify",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_sdpa_split.py::install_chain_attention": (
        "1 attention",
        "b",
        "PU-4",
        "verify chain SDPA split patch, parallel to the packed verify attention",
    ),
    "yunshu_engine/kernels/sdpa_chunk.py::install": (
        "1 attention",
        "b",
        "PU-4",
        "chunked prefill SDPA wrapper for pre-NAX GPUs, wraps stock sdpa",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_qsa/attention.py::padded_sparse_attention": (
        "1 attention",
        "c",
        "PU-1",
        "padded batched QSA attention, no caller; kept for the batched-QSA follow-up",
    ),
    "yunshu_engine/blocks/attn_chain.py::qk_norm_rope": (
        "1 attention",
        "b",
        "PU-4",
        "fused QK-norm + RoPE prologue (Qwen3.5)",
    ),
    "yunshu_engine/blocks/attn_chain.py::prepare_qkv": (
        "1 attention",
        "b",
        "PU-4",
        "QKV prologue (Qwen3.5), same math as the Flash-Next prologue",
    ),
    "yunshu_engine/blocks/attn_chain.py::_prologue_kernel": (
        "1 attention",
        "b",
        "PU-4",
        "Metal prologue kernel, second copy in qwen4_attn_prologue",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::qk_norm_rope": (
        "1 attention",
        "b",
        "PU-4",
        "fused QK-norm + RoPE prologue (Flash-Next), same math as blocks/attn_chain",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::prepare_projected_qkv": (
        "1 attention",
        "b",
        "PU-4",
        "QKV prologue (Flash-Next), same math as blocks/attn_chain.prepare_qkv",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py::_kernel": (
        "1 attention",
        "b",
        "PU-4",
        "Metal prologue kernel, second copy of blocks/attn_chain",
    ),
    # 2 gdn
    "yunshu_engine/kernels/gdn_prefill.py::fused_conv_silu": (
        "2 gdn",
        "b",
        "PU-0",
        "fused conv + SiLU prefill kernel, stock conv1d is the same math",
    ),
    "yunshu_engine/kernels/gdn_prefill.py::install_fused_conv": (
        "2 gdn",
        "b",
        "PU-0",
        "installs the fused conv over the upstream GDN conv",
    ),
    "yunshu_engine/kernels/gdn_prefill.py::install_norm_scale": (
        "2 gdn",
        "b",
        "PU-0",
        "norm-scale replacement, same math as the stock q/k norm",
    ),
    "yunshu_engine/kernels/gdn_prefill.py::install": (
        "2 gdn",
        "b",
        "PU-3",
        "replaces gated_delta_kernel (monkeypatch) with a split-aware copy",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_gdn_layer": (
        "2 gdn",
        "b",
        "PU-3",
        "per-row window GDN for verify windows and DecodeBatch rows",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_gdn_kernel": (
        "2 gdn",
        "b",
        "PU-3",
        "Metal recurrence used by _gdn_layer, third recurrence copy",
    ),
    "yunshu_engine/blocks/recurrent.py::_kernel": (
        "2 gdn",
        "c",
        "PU-1",
        "per-row GDN recurrence kernel, no runtime caller",
    ),
    "yunshu_engine/blocks/recurrent.py::_source": (
        "2 gdn",
        "c",
        "PU-1",
        "source of the dead gated_delta_rows kernel",
    ),
    "yunshu_engine/blocks/recurrent.py::gated_delta_rows": (
        "2 gdn",
        "c",
        "PU-1",
        "per-row GDN recurrence with history, no runtime caller",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py::gated_delta": (
        "2 gdn",
        "b",
        "PU-3",
        "Flash-Next GDN recurrence, same kernel as the Qwen3.5 path",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py::gated_delta_rows": (
        "2 gdn",
        "b",
        "PU-3",
        "Flash-Next per-row GDN, same recurrence as tree_verify._gdn_layer",
    ),
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py::install_cache_patch": (
        "2 gdn",
        "b",
        "PU-3",
        "Flash-Next GDN cache patch, parallel to the Qwen3.5 replay patch",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_hc_forward.py::install_qwen4_gdn": (
        "2 gdn",
        "b",
        "PU-3",
        "patches Flash-Next GDN with qwen4_gdn kernels",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::gdn_forward": (
        "2 gdn",
        "b",
        "PU-3",
        "DFlash shape-plan GDN window, delegates to the same recurrence",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::_kernel": (
        "2 gdn",
        "b",
        "PU-2",
        "fused verify GDN kernel, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_verify_fused.py::_kernel": (
        "2 gdn",
        "b",
        "PU-2",
        "fused verify GDN kernel, omlx_q4 copy (vendored 125ca681)",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_prework.py::gdn_prework_fused": (
        "2 gdn",
        "b",
        "PU-2",
        "GDN prework fused, oMLX copy (2084 lines)",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_prework.py::gdn_prework_fused": (
        "2 gdn",
        "b",
        "PU-2",
        "GDN prework fused, omlx_q4 copy (2346 lines)",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::_replay_kernel": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept replay recurrence, DFlash copy",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::_replay_tail_kernel": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept tail replay, DFlash copy",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::GateRows.replay": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept replay over gate rows, DFlash copy",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::GateRows.replay_tail": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept tail replay over gate rows, DFlash copy",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_replay_kernel": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept replay recurrence, tree-verify copy",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::_replay_tail_kernel": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept tail replay, tree-verify copy",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::replay_path": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept replay along a tree path, same recurrence",
    ),
    "yunshu_engine/arch/qwen35/tree_verify.py::replay_path_tail": (
        "2 gdn",
        "b",
        "PU-3",
        "partial-accept tail replay along a tree path, same recurrence",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::replay_state": (
        "2 gdn",
        "b",
        "PU-2",
        "verify replay state, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::apply_arrays_cache_replay_patch": (
        "2 gdn",
        "b",
        "PU-2",
        "verify-cache replay patch, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_verify_fused.py::replay_state": (
        "2 gdn",
        "b",
        "PU-2",
        "verify replay state, omlx_q4 copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_verify_fused.py::apply_arrays_cache_replay_patch": (
        "2 gdn",
        "b",
        "PU-2",
        "verify-cache replay patch, omlx_q4 copy",
    ),
    # 3 moe
    "yunshu_engine/arch/qwen35/kernels/omlx/moe_verify_gather.py::fused_switch": (
        "3 moe",
        "b",
        "PU-2",
        "verify expert gather QMV, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/moe_verify_gather.py::gather_qmv": (
        "3 moe",
        "b",
        "PU-2",
        "verify expert gather QMV, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/moe_verify_gather.py::fused_switch": (
        "3 moe",
        "b",
        "PU-2",
        "verify expert gather QMV, omlx_q4 copy (40 diff lines)",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/moe_verify_gather.py::gather_qmv": (
        "3 moe",
        "b",
        "PU-2",
        "verify expert gather QMV, omlx_q4 copy",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::router": (
        "3 moe",
        "b",
        "PU-0",
        "Flash-Next grouped-expert router, separate from the Qwen3.5 gather",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::picks": (
        "3 moe",
        "b",
        "PU-0",
        "Flash-Next expert picks, same routing as router",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::expert_gateup": (
        "3 moe",
        "b",
        "PU-0",
        "Flash-Next gate-up expert matmul, parallel to the Qwen3.5 gather",
    ),
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py::expert_down_y": (
        "3 moe",
        "b",
        "PU-0",
        "Flash-Next down expert matmul, parallel to the Qwen3.5 gather",
    ),
    # 4 linear
    "yunshu_engine/blocks/linear.py::row_exact": (
        "4 linear",
        "b",
        "PU-6",
        "row-exact linear (per-row reduction) for decode and verify rows",
    ),
    "yunshu_engine/blocks/linear.py::head_linear": (
        "4 linear",
        "b",
        "PU-6",
        "row-exact head linear, one of five row-exact routes",
    ),
    "yunshu_engine/blocks/linear.py::lane_head": (
        "4 linear",
        "b",
        "PU-6",
        "lane head linear, parallel row-exact route",
    ),
    "yunshu_engine/kernels/batch_invariant.py::invariant_linear": (
        "4 linear",
        "b",
        "PU-6",
        "batch-invariant linear closures installed on Qwen3.5",
    ),
    "yunshu_engine/kernels/window_rows.py::install": (
        "4 linear",
        "b",
        "PU-6",
        "window row-exact call sites for generic windows (closures nested)",
    ),
    "yunshu_engine/kernels/lane_virtual.py::grouped_linears": (
        "4 linear",
        "b",
        "PU-6",
        "grouped QKV/gate lanes for verify; same contract as row-exact linear",
    ),
    "yunshu_engine/blocks/mlp.py::DenseMLP.rows": (
        "4 linear",
        "b",
        "PU-6",
        "dense SwiGLU on decode rows via row-exact linear",
    ),
    "yunshu_engine/blocks/mlp.py::DenseMLP.packed": (
        "4 linear",
        "b",
        "PU-6",
        "dense SwiGLU on prefill via the lane linear, same math as rows",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py::quantized_linear": (
        "4 linear",
        "b",
        "PU-2",
        "oMLX row-exact QMV, copy of omlx_q4",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py::quantized_linears": (
        "4 linear",
        "b",
        "PU-2",
        "oMLX row-exact QMV batch, copy of omlx_q4",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py::rows_qmv": (
        "4 linear",
        "b",
        "PU-2",
        "oMLX row-exact QMV over rows, copy of omlx_q4",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py::one_row_qmv": (
        "4 linear",
        "b",
        "PU-2",
        "oMLX one-row QMV, copy of omlx_q4",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/row_exact_qmv.py::quantized_linear": (
        "4 linear",
        "b",
        "PU-2",
        "omlx_q4 row-exact QMV (329 diff lines from oMLX)",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/row_exact_qmv.py::quantized_linears": (
        "4 linear",
        "b",
        "PU-2",
        "omlx_q4 row-exact QMV batch",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/row_exact_qmv.py::rows_qmv": (
        "4 linear",
        "b",
        "PU-2",
        "omlx_q4 row-exact QMV over rows",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/row_exact_qmv.py::one_row_qmv": (
        "4 linear",
        "b",
        "PU-2",
        "omlx_q4 one-row QMV",
    ),
    "yunshu_engine/kernels/verify_select.py::install": (
        "4 linear",
        "c",
        "PU-1",
        "exact-kernel verify select (test-only); MTP row-exact path deleted",
    ),
    # 5 kv
    "yunshu_engine/round_driver/dense.py::DenseBatch": (
        "5 kv",
        "b",
        "PU-0",
        "dense window contract over the same Slots and slot_attention",
    ),
    "yunshu_engine/round_driver/generic.py::GenericBatch": (
        "5 kv",
        "b",
        "PU-0",
        "generic window contract (begin/commit/abort) parallel to DecodeBatch",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::FlashNextBatch": (
        "5 kv",
        "b",
        "PU-0",
        "Flash-Next window contract parallel to DecodeBatch",
    ),
    "yunshu_engine/kernels/int8_kv.py::Int8KVCache": (
        "5 kv",
        "b",
        "PU-4",
        "third int8 KV store (batch, dense, generic, dflash, tree use different ones)",
    ),
    "yunshu_engine/kernels/int8_kv.py::to_bf16_cache": (
        "5 kv",
        "b",
        "PU-4",
        "int8 to bf16 cache conversion, parallel codec",
    ),
    "yunshu_engine/arch/qwen35/dflash.py::DFlashBatch._quantize_cache": (
        "5 kv",
        "b",
        "PU-4",
        "DFlash draft KV int8 quantization, parallel to Slots.write_codes",
    ),
    # 6 prefill
    "yunshu_engine/arch/qwen35/forward.py::lane_forward": (
        "6 prefill",
        "b",
        "PU-0",
        "single-row lane prefill duplicates the packed prefill math",
    ),
    "yunshu_engine/blocks/span.py::grid_cut": (
        "6 prefill",
        "b",
        "PU-7",
        "span cut on the block grid, coded separately per layer family",
    ),
    "yunshu_engine/blocks/span.py::aligned_cut": (
        "6 prefill",
        "b",
        "PU-7",
        "span cut on 64-aligned checkpoints, coded separately per family",
    ),
    "yunshu_engine/blocks/span.py::aligned_run": (
        "6 prefill",
        "b",
        "PU-7",
        "aligned run split, coded separately per family",
    ),
    "yunshu_engine/round_driver/layer.py::PackedLayer.cut": (
        "6 prefill",
        "b",
        "PU-7",
        "packed layer cut, parallel to span_end rules",
    ),
    "yunshu_engine/round_driver/layer.py::PackedLayer.span_end": (
        "6 prefill",
        "b",
        "PU-7",
        "span end rule for the Qwen3.5 packed layer",
    ),
    "yunshu_engine/round_driver/layer.py::FlashNextLayer.span_end": (
        "6 prefill",
        "b",
        "PU-7",
        "span end rule for Flash-Next, separate from the packed layer",
    ),
    "yunshu_engine/round_driver/layer.py::GenericLayer.span_end": (
        "6 prefill",
        "b",
        "PU-7",
        "span end rule for the generic layer, separate from the packed layer",
    ),
    "yunshu_engine/blocks/linear.py::prefill_kernel_id": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard on the prefill kernel choice",
    ),
    "yunshu_engine/blocks/linear.py::LaneLinear.__call__": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard in the lane linear call",
    ),
    "yunshu_engine/kernels/attn_prefill.py::eligible": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard in the D=256 prefill kernel gate",
    ),
    "yunshu_engine/kernels/attn_prefill.py::skip_reason": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard, returns the stock path on split",
    ),
    "yunshu_engine/kernels/gdn_prefill.py::kernel_id": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard on the GDN prefill kernel id",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::Verifier._swiglu_down": (
        "6 prefill",
        "b",
        "PU-7",
        "split-invariant guard on the dense verify SwiGLU",
    ),
    # 7 speculative
    "yunshu_engine/round_driver/mtp_head.py::MtpHead": (
        "7 speculative",
        "b",
        "PU-5",
        "MTP head for generic and dense rows, parallel to arch/qwen35/mtp.MTPHead",
    ),
    "yunshu_engine/round_driver/mtp_head.py::MtpDrafter": (
        "7 speculative",
        "b",
        "PU-5",
        "MTP drafter for generic rows, parallel to the packed MTP drafter",
    ),
    "yunshu_engine/arch/qwen35/mlxvlm_mtp.py::_load_drafter_in_memory": (
        "7 speculative",
        "b",
        "PU-5",
        "MTP loader for the mlx-vlm drafter, third MTP loader",
    ),
    "yunshu_engine/round_driver/dflash_row.py::DFlashDrafter": (
        "7 speculative",
        "b",
        "PU-0",
        "DFlash row drafter of the generic layer, parallel to the Qwen3.5 DFlash rows",
    ),
    "yunshu_engine/arch/qwen35/dflash.py::DFlashBatch": (
        "7 speculative",
        "b",
        "PU-0",
        "DFlash rows for Qwen3.5, parallel window contract and step loop",
    ),
    "yunshu_engine/arch/qwen4/flashnext_dflash.py::FlashNextDFlash": (
        "7 speculative",
        "b",
        "PU-0",
        "DFlash rows for Flash-Next, parallel window contract and step loop",
    ),
    "yunshu_engine/arch/qwen4/flashnext_dflash.py::walk_on_device": (
        "7 speculative",
        "b",
        "PU-0",
        "inline accept-length walk, parallel to speculative.accept",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::chain_forward": (
        "7 speculative",
        "b",
        "PU-0",
        "Flash-Next chain verify, parallel to the native chain forward",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::chain_forward_capture": (
        "7 speculative",
        "b",
        "PU-0",
        "Flash-Next chain verify with capture, parallel to native_chain_forward",
    ),
    "yunshu_engine/arch/qwen4/flashnext.py::_row_verify": (
        "7 speculative",
        "b",
        "PU-0",
        "Flash-Next per-row verify, parallel to the packed verify",
    ),
    "yunshu_engine/round_driver/verify.py::forward": (
        "7 speculative",
        "b",
        "PU-0",
        "chain verify forward, parallel to native_chain_forward",
    ),
    "yunshu_engine/round_driver/verify.py::native_chain_forward": (
        "7 speculative",
        "b",
        "PU-0",
        "packed native chain verify, parallel to chain_forward",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::rounds": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-request DFlash lane, no runtime caller",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::first_round": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-request DFlash first round, no runtime caller",
    ),
    "yunshu_engine/arch/qwen35/dflash_fast.py::eligible": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-request DFlash eligibility, no runtime caller",
    ),
    "yunshu_engine/arch/qwen35/mtp_lane.py::rounds": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-request MTP lane (chain, plan_copy nested), no runtime caller",
    ),
    "yunshu_engine/arch/qwen35/dflash_tree.py::dflash_tree_rounds": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-request tree lane, test and research only",
    ),
    "yunshu_engine/constrained_spec.py::dflash_rounds": (
        "7 speculative",
        "c",
        "PU-1",
        "legacy single-row DFlash rounds, test-only",
    ),
    "yunshu_engine/copy_graft.py::verify_graft": (
        "7 speculative",
        "c",
        "PU-1",
        "graft verify, reached only from the legacy mtp_lane.rounds",
    ),
    "yunshu_engine/arch/qwen35/dflash_conv.py::grouped_conv": (
        "7 speculative",
        "c",
        "PU-1",
        "one-dispatch DFlash convolution candidate, unit test only",
    ),
    "yunshu_engine/arch/qwen35/dflash_conv.py::install": (
        "7 speculative",
        "c",
        "PU-1",
        "installs the grouped conv, no runtime importer",
    ),
    # 8 sampling
    "yunshu_engine/blocks/head.py::top_logprobs": (
        "8 sampling",
        "b",
        "PU-0",
        "host top-k logprobs; device variant selects the same tokens",
    ),
    "yunshu_engine/blocks/head.py::top_logprobs_rows": (
        "8 sampling",
        "b",
        "PU-0",
        "per-row host top-k logprobs",
    ),
    "yunshu_engine/blocks/head.py::top_logprobs_device": (
        "8 sampling",
        "b",
        "PU-0",
        "device top-k logprobs, same selection as the host path",
    ),
    "yunshu_engine/round_driver/driver.py::row_logprobs": (
        "8 sampling",
        "b",
        "PU-0",
        "per-row log-softmax for verify windows, same rule as constrained_spec",
    ),
    # 9 hooks
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        "9 hooks",
        "b",
        "PU-2",
        "GDN prework patch on upstream classes, oMLX copy",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        "9 hooks",
        "b",
        "PU-2",
        "GDN prework patch on upstream classes, omlx_q4 copy",
    ),
    # 10 thresholds
    "yunshu_engine/arch/qwen35/forward.py::_gdn_mix": (
        "10 thresholds",
        "b",
        "PU-3",
        "fused conv for S>=3 and fused norm for D==128 vs the stock path",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_qmm.py::_sg8_geometry": (
        "10 thresholds",
        "b",
        "PU-2",
        "K>=16384 split limit, copied in both omlx trees",
    ),
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_verify_qmm.py::_sg8_geometry": (
        "10 thresholds",
        "b",
        "PU-2",
        "K>=16384 split limit, copied in both omlx trees",
    ),
    "yunshu_engine/arch/qwen35/dflash_plan.py::reorder": (
        "10 thresholds",
        "b",
        "PU-0",
        "width==1 DFlash shape, parallel to walk_on_device",
    ),
}

BUDGET = 132
BUDGET_BY_MECHANISM: dict[str, int] = {
    "1 attention": 26,
    "2 gdn": 30,
    "3 moe": 8,
    "4 linear": 17,
    "5 kv": 6,
    "6 prefill": 14,
    "7 speculative": 21,
    "8 sampling": 4,
    "9 hooks": 2,
    "10 thresholds": 4,
}

# Every kernel module under yunshu_engine/kernels/, yunshu_engine/blocks/ and yunshu_engine/arch/*/kernels/,
# with the mechanism it implements ("other" = not a census mechanism: infrastructure, probes, vendored caches).
KNOWN_KERNEL_MODULES: dict[str, str] = {
    "yunshu_engine/arch/qwen35/kernels/omlx/module_cache.py": "other",
    "yunshu_engine/arch/qwen35/kernels/omlx/moe_verify_gather.py": "3 moe",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_prework.py": "2 gdn",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py": "2 gdn",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_packed_linear.py": "4 linear",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_linear.py": "4 linear",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_qmm.py": "4 linear",
    "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_sdpa_split.py": "1 attention",
    "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py": "4 linear",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/module_cache.py": "other",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/moe_verify_gather.py": "3 moe",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_prework.py": "2 gdn",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_gdn_verify_fused.py": "2 gdn",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/qwen35_verify_qmm.py": "4 linear",
    "yunshu_engine/arch/qwen35/kernels/omlx_q4/row_exact_qmv.py": "4 linear",
    "yunshu_engine/arch/qwen4/kernels/qsa_decode_strided.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qsa_fused_select.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qsa_sparse_prefill.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_epilogue.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_attn_prologue.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py": "2 gdn",
    "yunshu_engine/arch/qwen4/kernels/qwen4_qsa/attention.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/qwen4_qsa/source.py": "1 attention",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/base.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/experts.py": "3 moe",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/hc.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/inputs.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/threads.py": "other",
    "yunshu_engine/arch/qwen4/kernels/tf_hc_forward.py": "other",
    "yunshu_engine/blocks/attn_chain.py": "1 attention",
    "yunshu_engine/blocks/head.py": "8 sampling",
    "yunshu_engine/blocks/kv.py": "1 attention",
    "yunshu_engine/blocks/linear.py": "4 linear",
    "yunshu_engine/blocks/mlp.py": "3 moe",
    "yunshu_engine/blocks/recurrent.py": "2 gdn",
    "yunshu_engine/blocks/span.py": "6 prefill",
    "yunshu_engine/blocks/speculative.py": "7 speculative",
    "yunshu_engine/kernels/attn_prefill.py": "1 attention",
    "yunshu_engine/kernels/batch_invariant.py": "4 linear",
    "yunshu_engine/kernels/buffer_cache.py": "other",
    "yunshu_engine/kernels/cache_restore.py": "5 kv",
    "yunshu_engine/kernels/gdn_prefill.py": "2 gdn",
    "yunshu_engine/kernels/gdn_qk_eps.py": "2 gdn",
    "yunshu_engine/kernels/gdn_rows.py": "2 gdn",
    "yunshu_engine/kernels/gpu_probe.py": "other",
    "yunshu_engine/kernels/hc_rows.py": "other",
    "yunshu_engine/kernels/hc_tap.py": "other",
    "yunshu_engine/kernels/int8_kv.py": "5 kv",
    "yunshu_engine/kernels/int8_tile.py": "1 attention",
    "yunshu_engine/kernels/int_code_linear.py": "4 linear",
    "yunshu_engine/kernels/lane_layers.py": "other",
    "yunshu_engine/kernels/lane_linear.py": "4 linear",
    "yunshu_engine/kernels/lane_virtual.py": "4 linear",
    "yunshu_engine/kernels/nax_prefill.py": "6 prefill",
    "yunshu_engine/kernels/preempt.py": "other",
    "yunshu_engine/kernels/qmv_compat.py": "4 linear",
    "yunshu_engine/kernels/quant_kv.py": "5 kv",
    "yunshu_engine/kernels/ragged_attention.py": "1 attention",
    "yunshu_engine/kernels/ragged_kv.py": "5 kv",
    "yunshu_engine/kernels/sdpa_chunk.py": "1 attention",
    "yunshu_engine/kernels/sgate_rowwise.py": "other",
    "yunshu_engine/kernels/swiglu_xsum.py": "3 moe",
    "yunshu_engine/kernels/tensorfold/inputs.py": "other",
    "yunshu_engine/kernels/tensorfold/lane_m5.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_qmm.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_widen.py": "4 linear",
    "yunshu_engine/kernels/tensorfold/lane_widen_m5.py": "4 linear",
    "yunshu_engine/kernels/verify_select.py": "4 linear",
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
    for node in tree.body:
        if isinstance(node, ast.AnnAssign | ast.Assign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id == "DUPLICATES"
                and isinstance(node.value, ast.Dict)
            ):
                keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    assert keys, "DUPLICATES literal not found"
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
