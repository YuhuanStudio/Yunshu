"""Isolation registry: every class-level patch of a shared object (``isolation_scan``) with its dispatch rule.

"open" sites can change another family's arithmetic in the same process (docs/research/modv2/ISOLATION.md rows A*); the number only
goes down (a fix per-instance or with an explicit family dispatch moves the site to GATED with the rule and a test).
A new patch must be added here with a rule, or test_isolation_registry fails.
"""

OPEN: dict[str, str] = {}

GATED: dict[str, str] = {
    "kernels/batch_invariant.py::install": "A5/A6: every patched entry returns the original unless _STATE['active']; every family load sets it False and nothing in production turns it on (test_batch_invariant_never_activated)",
    "blocks/kv.py::install": "A13: dense_lane is set and restored around the qwen35 forward itself (arch/qwen35/forward.py _dense_lane_tail), never left on across families",
    "kernels/gdn_prefill.py::install_split_hooks": "A3: gated by the per-family split switch read through the family scope (test_family_scope)",
    "kernels/gdn_prefill.py::install_norm_scale": "A1: gated by the per-family split switch read through the family scope (test_family_scope)",
    "kernels/gdn_prefill.py::install_fused_conv": "A2: gated by the per-family split switch read through the family scope (test_family_scope)",
    "kernels/gdn_prefill.py::install": "A4: split / apc_aligned / chunked are per-family state read through the family scope (a family's install no longer rewrites another's); ScopedExecutor puts every engine job in its scope; test_family_scope",
    "arch/qwen35/kernels/omlx/qwen35_verify_sdpa_split.py::apply_qwen35_verify_sdpa_split_patch": "A11: the row-exact flag is per family (kernels/scope.py: set_model_row_exact(family=) at load, read through the engine's family scope); test_family_scope",
    "arch/qwen35/kernels/omlx/qwen35_verify_qmm.py::apply_verify_qmm_patch": "A7: acts only inside the armed window (is_row_exact_armed / _is_armed) the qwen35 / qwen4 speculative verify wrappers open around their own "
    "target forward; single MLX thread, so no other family forward runs inside it; outside the window orig_call (test_spec_verify_families)",
    "arch/qwen35/kernels/omlx/qwen35_gdn_prework.py::apply_qwen35_gdn_prework_patch": "A18: decode acts only on exact Qwen3_5GatedDeltaNet (type is, _qwen35_decode_eligible) or a Qwen4 plan, every other module "
    "falls through to the original; verify runs from a speculative forward (test_spec_verify_families); matrix + test_round_driver_flashnext_then_qwen35 show no cross-family change",
    "arch/qwen35/kernels/omlx/__init__.py::apply": "A9; arms the mlx_vlm speculative verify functions; the row-exact request is process state written only by constrained_spec: reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "arch/qwen35/kernels/omlx/qwen35_verify_qmm.py::_patch_verify_swiglu": "A8; also dormant (_is_armed never True in production): reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "arch/qwen35/kernels/omlx/qwen35_verify_qmm.py::_patch_verify_grouped_linears": "A8; also dormant (_is_armed never True in production): reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "arch/qwen35/kernels/omlx/qwen35_verify_linear.py::apply": "ops.linear verify helpers run only from a speculative forward and only qwen35 / qwen4 declare a drafter "
    "(test_spec_verify_families); gemma4 / nemotron_h never reach them in the round driver (no stock speculative runner)",
    "kernels/attn_prefill.py::_install": "shape-gated (bf16, batch 1, causal, plain KV, D=256, no sinks) and bit-identical to stock outside split mode "
    "(tests/unit + scripts/research/prefillspeed_attn_identity.py), the same geometry for Qwen3.5 and Flash-Next by design; the split-mode switch it reads is gdn_prefill state (row A4)",
    "arch/qwen35/dflash_context.py::_install_context_window": "drafter-only classes (mlx_vlm DFlashDraftModel / SpeculativePrefill): drafts may differ by rounding, "
    "the target verifies every draft so no family's output depends on them (spec on == spec off, identity gates)",
    "kernels/sdpa_chunk.py::install": "output-preserving by construction: row chunks of the stock fallback, bitwise equal to stock for every family "
    "(test_sdpa_chunk: causal / array masks / sinks); default off (YUNSHU_SDPA_CHUNK), pre-NAX GPUs only, so no family sees different arithmetic",
    "kernels/gdn_qk_eps.py::install_lossless_default": "one call, at round-driver start; replaces mlx_vlm Qwen3_5GatedDeltaNet._normalize_qk "
    "(shared by Qwen3.5 / 27B and Flash-Next) with the pre-upgrade eps form = Yunshu's pinned arithmetic for every family on that class; "
    "render / qk_norm_kind never install (test_gdn_qk_eps_no_side_effect); isolation matrix qwen35 / flashnext pairwise bit-identical",
    "ane/ffn_program.py::allocate": "ANE program instance state",
    "arch/qwen35/dflash_tree.py::share_masks": "per-instance tree layer state",
    "arch/qwen35/kernels/_variant.py::load_variant": "loads a variant of yunshu's own module",
    "arch/qwen35/kernels/omlx/qwen35_gdn_prework.py::configure_qwen4_decode": "per-instance mark on Qwen4 GDN modules only",
    "arch/qwen35/kernels/omlx_q4/qwen35_gdn_prework.py::configure_qwen4_decode": "per-instance mark on Qwen4 GDN modules only",
    "arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::_commit_replay": "cache instance state",
    "arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::record_block": "cache instance state",
    "expert_stream.py::__init__": "expert-stream instance weights",
    "expert_stream.py::_on_stack": "expert-stream instance weights",
    "expert_stream.py::attach": "expert-stream instance weights",
    "image_processor_fixes.py::install": "gemma4 / embedding_gemma2 image processor modules only, non-arithmetic",
    "kernels/batch_invariant.py::mark_target": "per-instance _yunshu_invariant mark",
    "kernels/cache_restore.py::install": "exact KV restore, falls through to the original",
    "kernels/lane_layers.py::install": "Qwen3.5 verifier methods only; Qwen4 overrides both",
    "kernels/nax_raw.py::install": "per-instance class swap on the lm passed",
    "kernels/nax_gather.py::install": "per-instance class swap on the lm passed",
    "kernels/split_stock.py::install": "per-instance class swap on the lm passed; acts only inside a prefill scope",
    "kernels/split_ops.py::install_tiles": "replaces the name in model modules with a wrapper that is the original outside a prefill scope",
    "kernels/split_attn.py::install": "replaces the name in model modules with a wrapper that is the original outside a prefill scope",
    "kernels/window_rows.py::mark": "per-instance mark",
    "kernels/window_ssm.py::mark": "per-instance mark",
    "moe_optimization.py::apply_moe_top_k": "per-instance top_k, a lossy user option",
    "spec_metrics.py::install": "counters only",
    "ane_ffn_runtime.py::_patch_mlp_class": "per-instance _ane_index mark; unmarked MLPs fall through",
    "arch/qwen35/dflash_context.py::install": "adds a missing method only when the class lacks it",
    "arch/qwen35/kernels/omlx/qwen35_gdn_verify_fused.py::apply_arrays_cache_replay_patch": "cache bookkeeping, harmless stacking",
    "arch/qwen35/kernels/omlx/qwen35_packed_linear.py::apply": "acts only on PackedLinear tuples",
    "arch/qwen35/kernels/omlx/qwen35_verify_qmm.py::_patch_verify_layer_flush": "Qwen4 overrides both; thread-local armed flag, dormant",
    "arch/qwen35/kernels/omlx_q4/qwen35_gdn_prework.py::apply_qwen35_gdn_prework_patch": "first line: non-Qwen4 module/layer -> previously installed implementation (test_q4_gdn_patch_leaves_qwen35_alone)",
    "arch/qwen4/dflash.py::install": "Qwen4-only classes",
    "arch/qwen4/kernels/qsa_fused_select.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/qwen4_attn_epilogue.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/qwen4_attn_prologue.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/tf_hc_forward.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/tf_hc_forward.py::install_qwen4_gdn": "Qwen4-only class, falls through via super()",
    "arch/qwen4/kernels/tf_hc_forward.py::uninstall": "restores the Qwen4-only class",
    "arch/qwen4/ple_parallel.py::install": "Qwen4 storage class only",
    "audio_patches.py::patch_kokoro_local_voices": "audio only",
    "audio_patches.py::patch_qwen3_asr_chunk_language": "audio only",
    "audio_patches.py::patch_whisper_no_speech": "audio only",
    "checkpoint_keys.py::lenient_extras_load": "scoped context manager, load time",
    "deltanet_inversion.py::register_hooks": "research observer, per-instance",
    "deltanet_inversion.py::unregister_hooks": "restores the observer",
    "kernels/batch_invariant.py::_install_packed": "PackedLinear instances only, latent",
    "kernels/hc_rows.py::install": "DeepSeek-V4/GLM hyper-connection class only",
    "kernels/lane_virtual.py::install_qwen4": "Qwen4 subclass-owned attribute",
    "kernels/preempt.py::install": "scheduling wrapper, arithmetic untouched",
    "kernels/window_rows.py::install": "generic layer: per-instance mark plus window depth",
    "kernels/window_rows.py::uninstall": "restores window_rows",
    "kernels/window_ssm.py::_patch": "per-instance mark plus window depth",
    "kernels/window_ssm.py::uninstall": "restores window_ssm",
    "model_registry.py::__new__": "singleton, not an upstream patch",
    "penalty_context.py::install": "sampler input only, family-neutral",
    "request.py::<module>": "yunshu's own enum",
    "engine_load.py::_quantize_shape_safety_patch": "scoped context manager",
}

OPEN_BUDGET = 0
