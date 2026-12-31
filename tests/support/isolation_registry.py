"""Isolation registry: every class-level patch of a shared object (``isolation_scan``) with its dispatch rule.

"open" sites can change another family's arithmetic in the same process (docs/research/modv2/ISOLATION.md rows A*); the number only
goes down (a fix per-instance or with an explicit family dispatch moves the site to GATED with the rule and a test).
A new patch must be added here with a rule, or test_isolation_registry fails.
"""

OPEN: dict[str, str] = {}

GATED: dict[str, str] = {
    "blocks/owned.py::instance_class": "A private method table for exactly one supplied module; no upstream class mutation.",
    "kernels/vision_head_pad.py::install": "rebinds the helper of the loaded vision modules: a head other than 72 / 80, fp32 and a short sequence go to the upstream function",
    "arch/inkling2/attention.py::fuse_projections": "owned-module install on the Inkling-2 attention modules only (arch/inkling2 hooks, family-scoped load hook); the swap is per instance and the fused path is gated by the call shape (one token row, bf16), every other call runs the upstream body",
    "arch/inkling2/residual.py::install": "owned-module install on the Inkling-2 AttentionResidual instances only (family load hook); gated by the call shape (rows <= 8, fp32), every other call runs the upstream body",
    "arch/inkling2/moe.py::install": "owned-module install on the Inkling-2 SparseMoE instances only; built and tested but not installed by the family hook today (kld_ref_decode top-1); when installed it is gated by the call shape (one token row, NVFP4 experts)",
    "kernels/omlx/__init__.py::apply": "Projection/verifier installs are per model; the remaining MTP/DFlash entry wrappers only arm the current synchronous verify call and restore its flag in finally; they capture no model, dtype or settings.",
    "kernels/omlx/verify_qmm.py::_patch_verify_swiglu": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "kernels/omlx/verify_qmm.py::_patch_verify_grouped_linears": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "kernels/omlx/verify_linear.py::apply": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "arch/qwen35/dflash_context.py::_install_context_window": "drafter-only classes (mlx_vlm DFlashDraftModel / SpeculativePrefill): drafts may differ by rounding, "
    "the target verifies every draft so no family's output depends on them (spec on == spec off, identity gates)",
    "kernels/sdpa_chunk.py::install": "output-preserving by construction: row chunks of the stock fallback, bitwise equal to stock for every family "
    "(test_sdpa_chunk: causal / array masks / sinks); default off (YUNSHU_SDPA_CHUNK), pre-NAX GPUs only, so no family sees different arithmetic",
    "upstream_fixes.py::install": "five mlx-vlm text classes (gemma3 LanguageModel.sanitize, qwen3_next / kimi_linear / lfm2_moe / minicpm3 forwards) patched to the text-library arithmetic: each class is used only by its own family, "
    "so no other family's arithmetic changes; sweep judges them bitwise against the reference (test_upstream_fixes, test_text_family_sweep)",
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
    "blocks/owned.py::bind_globals": "writes only to classes it made itself, each for one module; upstream classes and functions unchanged, "
    "and binding what is bound does nothing (test_owned_release_scope)",
    "kernels/window_rows.py::mark": "per-instance mark",
    "kernels/norm_dtype.py::keep_input_dtype": "per-instance mark on the fp32 norms of a draft head, or of a target when YUNSHU_BF16_ACTIVATIONS asks",
    "kernels/window_ssm.py::mark": "per-instance mark",
    "moe_optimization.py::apply_moe_top_k": "per-instance top_k, a lossy user option",
    "spec_metrics.py::install": "counters only",
    "arch/qwen35/dflash_context.py::install": "adds a missing method only when the class lacks it",
    "kernels/omlx/gdn_verify_fused.py::apply_arrays_cache_replay_patch": "cache bookkeeping, harmless stacking",
    "kernels/omlx/packed_linear.py::apply": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "kernels/omlx/verify_qmm.py::_patch_verify_layer_flush": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "arch/qwen4/kernels/qsa_decode_strided.py::install": "Qwen4-only qsa_kernel module and language dispatcher",
    "arch/qwen4/kernels/qsa_index_capacity.py::install": "Qwen4-only QSAKVCache class",
    "arch/qwen4/kernels/qwen4_attn_epilogue.py::install": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "arch/qwen4/kernels/tf_hc_forward.py::install": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "arch/qwen4/kernels/hc_prefill.py::install": "Qwen4-only class; falls through to the original for every call it does not take",
    "arch/qwen4/kernels/qwen4_moe_prefill.py::install": "Qwen4-only class (Qwen4ExpSparseMoeBlock); every declined call — decode rows, windows at or below DECODE_BLOCK_SIZE, any shape or hardware the grouped-GEMM admission refuses — runs the original stock block call byte for byte",
    "arch/qwen4/kernels/hc_prefill.py::uninstall": "puts the original back",
    "arch/qwen4/kernels/tf_hc_forward.py::_point_gated_delta": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "arch/qwen4/ple_device.py::install": "Qwen4 ShardedEmbedding only: a table is looked up on the device only after stack() built its stacked tables (a per-instance mark); every other table falls through to the original implementation (tests/unit/test_ple_device.py)",
    "audio_patches.py::patch_kokoro_local_voices": "audio only",
    "audio_patches.py::patch_kokoro_english_model": "audio only: checks that the English data is there, then the original",
    "audio_patches.py::patch_qwen3_asr_chunk_language": "audio only",
    "audio_patches.py::patch_whisper_no_speech": "audio only",
    "checkpoint_keys.py::lenient_extras_load": "scoped context manager, load time",
    "deltanet_inversion.py::register_hooks": "research observer, per-instance",
    "deltanet_inversion.py::unregister_hooks": "restores the observer",
    "kernels/lane_virtual.py::install_qwen4": "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    "kernels/preempt.py::install": "scheduling wrapper, arithmetic untouched",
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


COMPOSITION: dict[str, tuple[str, str]] = {
    "blocks/owned.py::instance_class": (
        INSTANCE,
        "Instance-only subclass; weak undo records do not retain unloaded weights.",
    ),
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
    "kernels/omlx/__init__.py::apply": (
        STATELESS,
        "Projection/verifier installs are per model; the remaining MTP/DFlash entry wrappers only arm the current synchronous verify call and restore its flag in finally; they capture no model, dtype or settings.",
    ),
    "kernels/omlx/verify_qmm.py::_patch_verify_swiglu": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "kernels/omlx/verify_qmm.py::_patch_verify_grouped_linears": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "kernels/omlx/verify_linear.py::apply": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "kernels/omlx/packed_linear.py::apply": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "kernels/omlx/verify_qmm.py::_patch_verify_layer_flush": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "upstream_fixes.py::install": (
        STATELESS,
        "class-level patches of five upstream mlx-vlm classes, each used only by its own family and carrying no state two loads could disagree on (vendor.json tracks them)",
    ),
    "kernels/sdpa_chunk.py::install": (
        STATELESS,
        "output-preserving row chunks of the stock fallback; default off",
    ),
    "kernels/window_rows.py::mark": (INSTANCE, "per-instance mark"),
    "kernels/norm_dtype.py::keep_input_dtype": (
        INSTANCE,
        "per-instance mark on the fp32 norms of a draft head, or of a target when YUNSHU_BF16_ACTIVATIONS asks",
    ),
    "kernels/window_ssm.py::mark": (INSTANCE, "per-instance mark"),
    "kernels/lane_virtual.py::install_qwen4": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "kernels/omlx_q4/gdn_prework.py::configure_qwen4_decode": (
        INSTANCE,
        "per-instance mark on Qwen4 GDN modules",
    ),
    "arch/qwen4/kernels/qsa_decode_strided.py::install": (
        STATELESS,
        "replaces Qwen4 qsa_kernel / language functions that act on Qwen4 arrays only; idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/qsa_index_capacity.py::install": (
        STATELESS,
        "QSAKVCache (Qwen4 family only): the storage layout lives in each cache instance; the install is idempotent, so a second Qwen4 load adds nothing",
    ),
    "arch/qwen4/kernels/qwen4_attn_epilogue.py::install": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
    "arch/qwen4/kernels/tf_hc_forward.py::install": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
    ),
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
    "arch/qwen4/kernels/tf_hc_forward.py::_point_gated_delta": (
        INSTANCE,
        "Private method table / helper namespace owned by the supplied model; upstream classes and singletons unchanged (test_instance_model_bindings).",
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
    "blocks/owned.py::bind_globals": (
        INSTANCE,
        "a private class per module; another loaded model's classes are never written",
    ),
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

GLOBAL_BUDGET = 0  # the number only goes down
