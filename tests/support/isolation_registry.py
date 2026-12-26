"""Isolation registry: every class-level patch of a shared object (``isolation_scan``) with its dispatch rule.

"open" sites can change another family's arithmetic in the same process (docs/research/modv2/ISOLATION.md rows A*); the number only
goes down (a fix per-instance or with an explicit family dispatch moves the site to GATED with the rule and a test).
A new patch must be added here with a rule, or test_isolation_registry fails.
"""

OPEN: dict[str, str] = {}

GATED: dict[str, str] = {
    "kernels/vision_head_pad.py::install": "rebinds the helper of the loaded vision modules: a head other than 72 / 80, fp32 and a short sequence go to the upstream function",
    "arch/inkling2/attention.py::fuse_projections": "owned-module install on the Inkling-2 attention modules only (arch/inkling2 hooks, family-scoped load hook); the swap is per instance and the fused path is gated by the call shape (one token row, bf16), every other call runs the upstream body",
    "arch/inkling2/residual.py::install": "owned-module install on the Inkling-2 AttentionResidual instances only (family load hook); gated by the call shape (rows <= 8, fp32), every other call runs the upstream body",
    "arch/inkling2/moe.py::install": "owned-module install on the Inkling-2 SparseMoE instances only; built and tested but not installed by the family hook today (kld_ref_decode top-1); when installed it is gated by the call shape (one token row, NVFP4 experts)",
    "blocks/kv.py::patch_qwen35_attention": "A13: dense_lane is set and restored around the qwen35 forward itself (arch/qwen35/forward.py _dense_lane_tail), never left on across families",
    "kernels/gdn_prefill.py::install_split_hooks": "A3: gated by the per-family split switch read through the family scope (test_family_scope)",
    "kernels/gdn_prefill.py::_patch_kernel": "A4: split / chunked are per-family state read through the family scope (a family's install no longer rewrites another's); ScopedExecutor puts every engine job in its scope; test_family_scope",
    "kernels/omlx/verify_sdpa_split.py::apply_qwen35_verify_sdpa_split_patch": "A11: the row-exact flag is per family (kernels/scope.py: set_model_row_exact(family=) at load, read through the engine's family scope); test_family_scope",
    "kernels/omlx/verify_qmm.py::apply_verify_qmm_patch": "A7: acts only inside the armed window (is_row_exact_armed / _is_armed) the qwen35 / qwen4 speculative verify wrappers open around their own "
    "target forward; single MLX thread, so no other family forward runs inside it; outside the window orig_call (test_spec_verify_families)",
    "kernels/omlx/gdn_prework.py::apply_qwen35_gdn_prework_patch": "A18: decode acts only on exact Qwen3_5GatedDeltaNet (type is, _qwen35_decode_eligible), every other module "
    "falls through to the original; verify runs from a speculative forward (test_spec_verify_families); matrix + test_round_driver_flashnext_then_qwen35 show no cross-family change",
    "kernels/omlx/__init__.py::apply": "A9; arms the mlx_vlm speculative verify functions; the row-exact request is process state written only by constrained_spec: reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "kernels/omlx/verify_qmm.py::_patch_verify_swiglu": "A8; also dormant (_is_armed never True in production): reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "kernels/omlx/verify_qmm.py::_patch_verify_grouped_linears": "A8; also dormant (_is_armed never True in production): reachable only from a speculative forward, and only qwen35 / qwen4 declare a drafter (test_spec_verify_families)",
    "kernels/omlx/verify_linear.py::apply": "ops.linear verify helpers run only from a speculative forward and only qwen35 / qwen4 declare a drafter "
    "(test_spec_verify_families); gemma4 / nemotron_h never reach them in the round driver (no stock speculative runner)",
    "kernels/attn_prefill.py::_install": "shape-gated (bf16, batch 1, causal, plain KV, D=256, no sinks) and bit-identical to stock outside split mode "
    "(tests/unit + scripts/research/prefillspeed_attn_identity.py), the same geometry for Qwen3.5 and Flash-Next by design; the split-mode switch it reads is gdn_prefill state (row A4)",
    "arch/qwen35/dflash_context.py::_install_context_window": "drafter-only classes (mlx_vlm DFlashDraftModel / SpeculativePrefill): drafts may differ by rounding, "
    "the target verifies every draft so no family's output depends on them (spec on == spec off, identity gates)",
    "kernels/sdpa_chunk.py::install": "output-preserving by construction: row chunks of the stock fallback, bitwise equal to stock for every family "
    "(test_sdpa_chunk: causal / array masks / sinks); default off (YUNSHU_SDPA_CHUNK), pre-NAX GPUs only, so no family sees different arithmetic",
    "upstream_fixes.py::install": "five mlx-vlm text classes (gemma3 LanguageModel.sanitize, qwen3_next / kimi_linear / lfm2_moe / minicpm3 forwards) patched to the text-library arithmetic: each class is used only by its own family, "
    "so no other family's arithmetic changes; sweep judges them bitwise against the reference (test_upstream_fixes, test_text_family_sweep)",
    "kernels/gdn_qk_eps.py::install_lossless_default": "one call, at round-driver start; replaces mlx_vlm Qwen3_5GatedDeltaNet._normalize_qk "
    "(shared by Qwen3.5 / 27B and Flash-Next) with the pre-upgrade eps form = Yunshu's pinned arithmetic for every family on that class; "
    "render / qk_norm_kind never install (test_gdn_qk_eps_no_side_effect); isolation matrix qwen35 / flashnext pairwise bit-identical",
    "ane/ffn_program.py::allocate": "ANE program instance state",
    "arch/qwen35/dflash_tree.py::share_masks": "per-instance tree layer state",
    "kernels/_variant.py::load_variant": "loads a variant of yunshu's own module",
    "kernels/omlx_q4/gdn_prework.py::configure_qwen4_decode": "per-instance mark on Qwen4 GDN modules only",
    "kernels/omlx/gdn_verify_fused.py::_commit_replay": "cache instance state",
    "kernels/omlx/gdn_verify_fused.py::record_block": "cache instance state",
    "upstream_fixes.py::install_indexer_topk": "replaces a module-level function only the hy_v4 indexer calls, installed when a hy_v4 checkpoint loads; the same arithmetic without the stale compiled partition position (test_hy_v4_indexer_topk)",
    "upstream_fixes.py::install_gemma4_video_placeholders": "Gemma4Processor.apply_chat_template only (gemma4 checkpoints): a text-only render of a message with sourceless video parts gets one empty source per video so the template keeps <|video|>; no arithmetic, every other call falls through unchanged (test_gemma4_video_placeholders)",
    "expert_stream.py::__init__": "expert-stream instance weights",
    "expert_stream.py::_on_stack": "expert-stream instance weights",
    "expert_stream.py::attach": "expert-stream instance weights",
    "image_processor_fixes.py::install": "gemma4 / embedding_gemma2 image processor modules only, non-arithmetic",
    "kernels/cache_restore.py::install": "exact KV restore, falls through to the original",
    "blocks/rewind.py::install": "ArraysCache.update_window records the window only inside a rewind scope (an interior prompt checkpoint); otherwise the upstream call, unchanged",
    "blocks/owned.py::swap": "per-instance class swap on the module passed (every in-place swap goes through ClassSwaps: hc_tap, dflash_tree, ple_scale, owned); restore puts it back, registered with install_registry",
    "blocks/owned.py::restore": "per-instance class restore of the modules this tracker swapped",
    "blocks/owned.py::disown": "per-instance class restore on the module passed",
    "kernels/window_rows.py::mark": "per-instance mark",
    "kernels/norm_dtype.py::keep_input_dtype": "per-instance mark on the fp32 norms of a draft head, or of a target when YUNSHU_BF16_ACTIVATIONS asks",
    "kernels/window_ssm.py::mark": "per-instance mark",
    "moe_optimization.py::apply_moe_top_k": "per-instance top_k, a lossy user option",
    "spec_metrics.py::install": "counters only",
    "arch/qwen35/dflash_context.py::install": "adds a missing method only when the class lacks it",
    "kernels/omlx/gdn_verify_fused.py::apply_arrays_cache_replay_patch": "cache bookkeeping, harmless stacking",
    "kernels/omlx/packed_linear.py::apply": "acts only on PackedLinear tuples",
    "kernels/omlx/verify_qmm.py::_patch_verify_layer_flush": "Qwen4 overrides both; thread-local armed flag, dormant",
    "kernels/omlx_q4/gdn_prework.py::apply_qwen35_gdn_prework_patch": "first line: non-Qwen4 module/layer -> previously installed implementation (test_q4_gdn_patch_leaves_qwen35_alone)",
    "arch/qwen4/dflash.py::install": "Qwen4-only classes",
    "arch/qwen4/kernels/qsa_decode_strided.py::install": "Qwen4-only qsa_kernel module and language dispatcher",
    "arch/qwen4/kernels/qsa_fused_select.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/qsa_index_capacity.py::install": "Qwen4-only QSAKVCache class",
    "arch/qwen4/kernels/qwen4_attn_epilogue.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/qwen4_attn_prologue.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/fused_rms_norm.py::install": "Qwen4-only class; upstream's decomposed norm graph as ONE mx.fast.rms_norm over a cached fp32 1+weight scale -- the same math (fp32 accumulate, one final rounding), bit-identical on the quality gate's nine paths (765fb4d88); EXPECTED_SIGNATURE guard, uninstall puts upstream back",
    "arch/qwen4/kernels/tf_hc_forward.py::install": "Qwen4-only class",
    "arch/qwen4/kernels/hc_prefill.py::install": "Qwen4-only class; falls through to the original for every call it does not take",
    "arch/qwen4/kernels/qwen4_moe_prefill.py::install": "Qwen4-only class (Qwen4ExpSparseMoeBlock); every declined call — decode rows, windows at or below DECODE_BLOCK_SIZE, any shape or hardware the grouped-GEMM admission refuses — runs the original stock block call byte for byte",
    "arch/qwen4/kernels/hc_prefill.py::uninstall": "puts the original back",
    "arch/qwen4/kernels/tf_hc_forward.py::_point_gated_delta": "Qwen4-only class, falls through via super()",
    "arch/qwen4/kernels/tf_hc_forward.py::uninstall": "restores the Qwen4-only class",
    "arch/qwen4/ple_parallel.py::install": "Qwen4 storage class only",
    "arch/qwen4/ple_device.py::install": "Qwen4 ShardedEmbedding only: a table is looked up on the device only after stack() built its stacked tables (a per-instance mark); every other table falls through to the original implementation (tests/unit/test_ple_device.py)",
    "audio_patches.py::patch_kokoro_local_voices": "audio only",
    "audio_patches.py::patch_kokoro_english_model": "audio only: checks that the English data is there, then the original",
    "audio_patches.py::patch_qwen3_asr_chunk_language": "audio only",
    "audio_patches.py::patch_whisper_no_speech": "audio only",
    "checkpoint_keys.py::lenient_extras_load": "scoped context manager, load time",
    "deltanet_inversion.py::register_hooks": "research observer, per-instance",
    "deltanet_inversion.py::unregister_hooks": "restores the observer",
    "kernels/lane_virtual.py::install_qwen4": "Qwen4 subclass-owned attribute",
    "kernels/preempt.py::install": "scheduling wrapper, arithmetic untouched",
    "kernels/window_rows.py::install": "generic layer: per-instance mark plus window depth",
    "kernels/window_ssm.py::_patch": "per-instance mark plus window depth",
    "kernels/window_ssm.py::uninstall": "restores window_ssm",
    "model_registry.py::__new__": "singleton, not an upstream patch",
    "penalty_context.py::install": "sampler input only, family-neutral",
    "request.py::<module>": "yunshu's own enum",
    "engine_load.py::_quantize_shape_safety_patch": "scoped context manager",
    "remote_code.py::install": "transformers dynamic_module_utils: every import of checkpoint code asks YUNSHU_TRUST_REMOTE_CODE at call time, otherwise the previously installed function; no family or model state (test_trust_remote_code)",
    "remote_code.py::_gate_decision": "transformers resolve_trust_remote_code: with the setting off the caller's choice reads as False, otherwise passed through to the previously installed function; no family or model state (test_trust_remote_code)",
    "power.py::_take": "instance attributes of SleepGuard (the calls a test can replace), not a patch of a shared object",
    "power.py::_give": "instance attributes of SleepGuard (the calls a test can replace), not a patch of a shared object",
    "template_limit.py::install": "transformers chat-template compile: the previously installed one, wrapped so a render has a deadline; rendered text is unchanged for every model (test_template_time_limit)",
}

OPEN_BUDGET = 0

# MS-059: how each GATED site composes with a second model in the same process. "instance": the site acts on the modules / caches
# of the one model it was given (per-model composition; nothing process-wide). "stateless": a process-wide shim that is the same
# for every model and carries no state two loads could disagree on. "global": a process-wide patch of a shared upstream symbol
# that stays, with the reason it cannot be per-model yet (the dispatch rule in GATED is what keeps another model's arithmetic
# unchanged). A site that can be made per-model is converted (hc_rows, ane_ffn_runtime: blocks.owned) and leaves this file.
INSTANCE = "instance"
STATELESS = "stateless"
GLOBAL = "global"

_B5 = "until B5 (blocks/ owns the module class: SplitPrefill mixins, MODM-A); one mixin per module (blocks.owned.own refuses a second)"
_VERIFIER = "the speculative verifier mlx-vlm keeps as ONE module-level singleton (_EXACT_SPECULATIVE_VERIFIER): no per-model instance to own"
_QWEN4 = "Flash-Next (qwen4_exp) class patch: acts only on that family's classes, whose state is family-scoped (kernels/scope.py); per-model ownership waits for B5"

COMPOSITION: dict[str, tuple[str, str]] = {
    "kernels/vision_head_pad.py::install": (
        STATELESS,
        "rebinds ensure_fused_sdpa in vision modules; stateless in the shapes it gets, a second load rebinds nothing",
    ),
    "arch/inkling2/attention.py::fuse_projections": (
        INSTANCE,
        "swaps the class of each Inkling-2 attention module instance (blocks.owned) and rewrites that instance's projection weights as slices of one buffer; no module-level state",
    ),
    "arch/inkling2/residual.py::install": (
        INSTANCE,
        "swaps the class of each Inkling-2 AttentionResidual instance (blocks.owned); the fp32 query copy lives on the instance",
    ),
    "arch/inkling2/moe.py::install": (
        INSTANCE,
        "swaps the class of each Inkling-2 SparseMoE instance (blocks.owned); the fp32 router weight and the expert scales live on the instance",
    ),
    "blocks/kv.py::patch_qwen35_attention": (GLOBAL, _B5),
    "kernels/gdn_prefill.py::install_split_hooks": (
        GLOBAL,
        _B5 + "; the per-model half (lm hook, owned GDN) already is per instance",
    ),
    "kernels/gdn_prefill.py::_patch_kernel": (
        GLOBAL,
        "mlx_vlm.models.qwen3_5.gated_delta.gated_delta_kernel is a module-level function every Qwen3.5-family GDN module calls; per-model needs the owned GDN body (B5)",
    ),
    "kernels/omlx/verify_sdpa_split.py::apply_qwen35_verify_sdpa_split_patch": (
        GLOBAL,
        _VERIFIER,
    ),
    "kernels/omlx/verify_qmm.py::apply_verify_qmm_patch": (GLOBAL, _VERIFIER),
    "kernels/omlx/gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        GLOBAL,
        _VERIFIER + "; decode half acts on exact GDN type only",
    ),
    "kernels/omlx/__init__.py::apply": (GLOBAL, _VERIFIER),
    "kernels/omlx/verify_qmm.py::_patch_verify_swiglu": (GLOBAL, _VERIFIER),
    "kernels/omlx/verify_qmm.py::_patch_verify_grouped_linears": (GLOBAL, _VERIFIER),
    "kernels/omlx/verify_linear.py::apply": (GLOBAL, _VERIFIER),
    "kernels/omlx/packed_linear.py::apply": (GLOBAL, _VERIFIER),
    "kernels/omlx/verify_qmm.py::_patch_verify_layer_flush": (GLOBAL, _VERIFIER),
    "kernels/attn_prefill.py::_install": (
        GLOBAL,
        "mlx_vlm.models.qwen3_5.language.scaled_dot_product_attention is a module-level function; shape-gated and bit-identical to stock outside split mode",
    ),
    "upstream_fixes.py::install": (
        STATELESS,
        "class-level patches of five upstream mlx-vlm classes, each used only by its own family and carrying no state two loads could disagree on (vendor.json tracks them)",
    ),
    "kernels/gdn_qk_eps.py::install_lossless_default": (
        GLOBAL,
        "deliberate: Yunshu's pinned q/k epsilon for every family on the class; the fused kernels measure the installed function (a per-instance form would silently change their constants)",
    ),
    "kernels/sdpa_chunk.py::install": (
        STATELESS,
        "output-preserving row chunks of the stock fallback; default off",
    ),
    "kernels/window_rows.py::install": (
        GLOBAL,
        "patches nn.Linear / QuantizedLinear / Embedding.as_linear / mx.fast.scaled_dot_product_attention, shared by every model in the process; a pass-through outside a window scope and for unmarked modules (per-instance mark), so it cannot be instance-composed",
    ),
    "kernels/window_ssm.py::_patch": (
        GLOBAL,
        "NemotronH mixer class: pass-through for unmarked modules (per-instance mark + window depth)",
    ),
    "kernels/window_ssm.py::uninstall": (GLOBAL, "restores window_ssm"),
    "kernels/window_rows.py::mark": (INSTANCE, "per-instance mark"),
    "kernels/norm_dtype.py::keep_input_dtype": (
        INSTANCE,
        "per-instance mark on the fp32 norms of a draft head, or of a target when YUNSHU_BF16_ACTIVATIONS asks",
    ),
    "kernels/window_ssm.py::mark": (INSTANCE, "per-instance mark"),
    "kernels/lane_virtual.py::install_qwen4": (GLOBAL, _QWEN4),
    "kernels/omlx_q4/gdn_prework.py::apply_qwen35_gdn_prework_patch": (
        GLOBAL,
        _QWEN4
        + "; chains to the previously installed implementation for non-Qwen4 modules",
    ),
    "kernels/omlx_q4/gdn_prework.py::configure_qwen4_decode": (
        INSTANCE,
        "per-instance mark on Qwen4 GDN modules",
    ),
    "arch/qwen4/dflash.py::install": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/qsa_decode_strided.py::install": (
        STATELESS,
        "replaces Qwen4 qsa_kernel / language functions that act on Qwen4 arrays only; idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/qsa_fused_select.py::install": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/qsa_index_capacity.py::install": (
        STATELESS,
        "QSAKVCache (Qwen4 family only): the storage layout lives in each cache instance; the install is idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/qwen4_attn_epilogue.py::install": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/qwen4_attn_prologue.py::install": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/fused_rms_norm.py::install": (
        STATELESS,
        "Qwen4ExpRMSNorm (Qwen4 family only): the fp32 scale cache lives on each norm module (per weight identity; a reload assigns a new array and rebuilds), the install is idempotent, so a second Qwen4 load adds nothing; vendor.json pins the patched method",
    ),
    "arch/qwen4/kernels/tf_hc_forward.py::install": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/hc_prefill.py::install": (
        STATELESS,
        "Qwen4ExpModel (Qwen4 family only): per-call routing from the arguments and the model's own layers; the install is idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/qwen4_moe_prefill.py::install": (
        STATELESS,
        "Qwen4ExpSparseMoeBlock (Qwen4 family only): per-call routing from the arguments (shape, the grouped-GEMM admission); the install is idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/hc_prefill.py::uninstall": (
        STATELESS,
        "puts the original Qwen4ExpModel.__call__ back",
    ),
    "arch/qwen4/kernels/tf_hc_forward.py::_point_gated_delta": (GLOBAL, _QWEN4),
    "arch/qwen4/kernels/tf_hc_forward.py::uninstall": (GLOBAL, _QWEN4),
    "arch/qwen4/ple_parallel.py::install": (
        GLOBAL,
        "Flash-Next PLE storage class (the loader reads it once per model through a module-level reader); "
        + _QWEN4,
    ),
    "arch/qwen4/ple_device.py::install": (
        STATELESS,
        "class-level lookup shim that reads only the per-instance stacked-table mark (_yunshu_device) and falls through to the original lookup for every other table; installed when a resident table is stacked at load",
    ),
    "arch/qwen35/dflash_context.py::_install_context_window": (
        STATELESS,
        "drafter-only classes: the target verifies every draft",
    ),
    "arch/qwen35/dflash_context.py::install": (
        STATELESS,
        "adds a missing method only when the class lacks it",
    ),
    "arch/qwen35/dflash_tree.py::share_masks": (
        INSTANCE,
        "per-instance tree layer state",
    ),
    "kernels/omlx/gdn_verify_fused.py::apply_arrays_cache_replay_patch": (
        STATELESS,
        "cache bookkeeping on the cache class, harmless stacking",
    ),
    "kernels/omlx/gdn_verify_fused.py::_commit_replay": (
        INSTANCE,
        "cache instance state",
    ),
    "kernels/omlx/gdn_verify_fused.py::record_block": (
        INSTANCE,
        "cache instance state",
    ),
    "kernels/cache_restore.py::install": (
        STATELESS,
        "exact KV restore on mlx_vlm.apc_adapters.clone_cache_entry; falls through to the original for every other cache",
    ),
    "blocks/rewind.py::install": (
        STATELESS,
        "records a window only inside a rewind scope (ContextVar, single MLX thread); the upstream call otherwise",
    ),
    "kernels/preempt.py::install": (
        STATELESS,
        "scheduling wrapper, a no-op outside the scope one runner job sets (single MLX thread, ContextVar)",
    ),
    "spec_metrics.py::install": (STATELESS, "counters only"),
    "penalty_context.py::install": (STATELESS, "sampler input only, family-neutral"),
    "image_processor_fixes.py::install": (
        STATELESS,
        "upstream image-processor bug fixes, non-arithmetic",
    ),
    "audio_patches.py::patch_kokoro_english_model": (
        STATELESS,
        "a check before the original constructor",
    ),
    "audio_patches.py::patch_kokoro_local_voices": (
        STATELESS,
        "upstream audio bug fix",
    ),
    "audio_patches.py::patch_qwen3_asr_chunk_language": (
        STATELESS,
        "upstream audio bug fix",
    ),
    "audio_patches.py::patch_whisper_no_speech": (STATELESS, "upstream audio bug fix"),
    "blocks/owned.py::swap": (INSTANCE, "per-instance class swap"),
    "blocks/owned.py::restore": (INSTANCE, "per-instance class restore"),
    "blocks/owned.py::disown": (INSTANCE, "per-instance class restore"),
    "ane/ffn_program.py::allocate": (INSTANCE, "ANE program instance state"),
    "upstream_fixes.py::install_indexer_topk": (
        STATELESS,
        "a pure function of its arguments that only the hy_v4 indexer calls; no state, nothing another family reaches",
    ),
    "upstream_fixes.py::install_gemma4_video_placeholders": (
        STATELESS,
        "a wrapper on the gemma4 processor class only: adds placeholder video sources on text-only renders, otherwise calls the original; no state",
    ),
    "expert_stream.py::__init__": (INSTANCE, "expert-stream instance weights"),
    "expert_stream.py::_on_stack": (INSTANCE, "expert-stream instance weights"),
    "expert_stream.py::attach": (INSTANCE, "expert-stream instance weights"),
    "moe_optimization.py::apply_moe_top_k": (
        INSTANCE,
        "per-instance top_k, a lossy user option",
    ),
    "deltanet_inversion.py::register_hooks": (
        INSTANCE,
        "research observer, per-instance",
    ),
    "deltanet_inversion.py::unregister_hooks": (
        INSTANCE,
        "research observer, per-instance",
    ),
    "checkpoint_keys.py::lenient_extras_load": (
        INSTANCE,
        "scoped context manager at load time",
    ),
    "engine_load.py::_quantize_shape_safety_patch": (
        INSTANCE,
        "scoped context manager at load time",
    ),
    "kernels/_variant.py::load_variant": (
        INSTANCE,
        "loads a variant of yunshu's own module",
    ),
    "model_registry.py::__new__": (INSTANCE, "singleton, not an upstream patch"),
    "request.py::<module>": (INSTANCE, "yunshu's own enum"),
    "remote_code.py::install": (
        STATELESS,
        "settings or a per-thread deadline only: nothing two loads could disagree on",
    ),
    "remote_code.py::_gate_decision": (
        STATELESS,
        "settings or a per-thread deadline only: nothing two loads could disagree on",
    ),
    "power.py::_take": (STATELESS, "instance attributes, nothing shared"),
    "power.py::_give": (STATELESS, "instance attributes, nothing shared"),
    "template_limit.py::install": (
        STATELESS,
        "settings or a per-thread deadline only: nothing two loads could disagree on",
    ),
}

GLOBAL_BUDGET = 27  # the number only goes down
