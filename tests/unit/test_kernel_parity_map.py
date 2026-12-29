"""MS-143: every Metal kernel module has a named output-parity test, or a stated reason it has none (no mlx needed).

The map is checked against the source: a new module that builds ``mx.fast.metal_kernel`` must be added here, with the test
file that runs it against a reference op (the files run on the M3 only)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "yunshu_engine"
TESTS = ROOT / "tests" / "unit"

PARITY = {
    "arch/inkling2/attn_relbias.py": ["test_inkling2_attention.py"],
    "arch/inkling2/attn_residual.py": ["test_inkling2_attention.py"],
    "arch/inkling2/moe_decode.py": ["test_inkling2_attention.py"],
    "keyed_sampling.py": ["test_keyed_noise_kernel.py", "test_keyed_sampling.py"],
    "blocks/attn_chain.py": ["test_attn_chain.py"],
    "blocks/mlp_experts.py": ["test_mlp_experts.py"],
    "kernels/gdn_prefill.py": ["test_block_gdn_window.py", "test_gdn_conv_fused.py"],
    "kernels/gdn_replay.py": ["test_gdn_window.py", "test_commit_fused_tail.py"],
    "kernels/nax_prefill.py": ["test_nax_prefill.py", "test_lane_linear.py"],
    "kernels/attn_prefill.py": ["test_attn_split.py"],
    "kernels/int8_tile.py": ["test_int8_tile_kernel.py"],
    "kernels/ragged_attention.py": ["test_int8_key_parallel_invariance.py"],
    "kernels/_variant.py": ["test_apc_variant_identity.py"],
    "kernels/row_lockstep.py": ["test_row_lockstep.py"],
    "kernels/lane_qmv.py": ["test_lane_qmv.py"],
    "kernels/swiglu_xsum.py": ["test_swiglu_xsum.py"],
    "kernels/omlx/gdn_verify_fused.py": ["test_gdn_norm_gate_fused.py"],
    "kernels/omlx/verify_sdpa_split.py": ["test_omlx_row_exact.py"],
    "kernels/omlx/row_exact_qmv.py": ["test_omlx_row_exact.py"],
    "kernels/omlx/gdn_prework.py": ["test_gdn_qk_eps.py"],
    "kernels/omlx/moe_verify_gather.py": ["test_omlx_row_exact.py"],
    "kernels/omlx/verify_qmm.py": ["test_verify_qmm_output_parity.py"],
    "kernels/omlx/packed_linear.py": [
        "test_packed_linear.py",
        "test_int_code_linear.py",
    ],
    "kernels/omlx_q4/gdn_prework.py": ["test_gdn_qk_eps.py"],
    "kernels/omlx_q4/hc_prefill_nax.py": ["test_hc_prefill.py"],
    "kernels/tensorfold/lane_qmm.py": [
        "test_lane_linear.py",
        "test_int_code_linear.py",
    ],
    "arch/qwen35/tree_verify.py": ["test_fast_tree_wide.py"],
    "arch/qwen35/tree_glue.py": ["test_tree_glue.py"],
    "arch/qwen35/dflash_fast.py": ["test_dflash_partial_accept.py"],
    "arch/qwen35/dflash_plan.py": ["test_plan_tree.py"],
    "arch/qwen4/kernels/qsa_fused_select.py": [
        "test_qsa_fused_select.py",
        "test_qsa_rows_selection.py",
    ],
    "arch/qwen4/kernels/qsa_split_select.py": ["test_qsa_fused_select.py"],
    "arch/qwen4/kernels/qsa_zen_select.py": ["test_qsa_zen_select.py"],
    "arch/qwen4/kernels/qsa_score_slots.py": ["test_qsa_score_slots.py"],
    "arch/qwen4/kernels/qsa_attn_slots.py": ["test_qsa_attn_slots.py"],
    "arch/qwen4/kernels/qsa_decode_strided.py": ["test_qsa_decode_strided.py"],
    "arch/qwen4/kernels/qsa_sparse_prefill.py": ["test_qsa_sparse_prefill.py"],
    "arch/qwen4/kernels/omlx_decode.py": ["test_qwen4_omlx_decode.py"],
    "arch/qwen4/kernels/qwen4_moe_prefill.py": ["test_qwen4_moe_prefill.py"],
    "kernels/moe_grouped_gemm.py": ["test_qwen4_moe_prefill.py"],
    "kernels/moe_prefill.py": [
        "test_qwen4_moe_prefill.py",
        "test_moe_prefill_shared.py",
    ],
    "arch/qwen4/kernels/qwen4_attn_prologue.py": ["test_qwen4_attn_prologue.py"],
    "arch/qwen4/kernels/tf_flash_next/base.py": ["test_attn_chain.py"],
}
NO_PARITY = {
    "ane/ffn_kernels.py": "ANE (CoreML) kernels, not Metal; covered by the ANE probes, not an MLX op parity",
}


def _kernel_modules():
    out = set()
    for p in SRC.rglob("*.py"):
        if "metal_kernel(" in p.read_text(encoding="utf-8", errors="replace"):
            out.add(p.relative_to(SRC).as_posix())
    return out


def test_every_metal_kernel_module_is_mapped():
    found = _kernel_modules()
    mapped = set(PARITY) | set(NO_PARITY)
    assert found == mapped, (
        f"unmapped: {sorted(found - mapped)}; stale: {sorted(mapped - found)}"
    )


def test_mapped_tests_exist_and_import_the_module():
    for module, files in PARITY.items():
        stem = Path(module).stem
        for name in files:
            path = TESTS / name
            assert path.is_file(), f"{module}: {name} missing"
            text = path.read_text(encoding="utf-8", errors="replace")
            assert stem in text, f"{module}: {name} never names {stem}"


def test_a_module_without_parity_states_why():
    for module, reason in NO_PARITY.items():
        assert len(reason) > 30, module
        assert not (set(PARITY) & {module})
