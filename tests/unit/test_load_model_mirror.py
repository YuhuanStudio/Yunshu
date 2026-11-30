"""Engine._load_vision_model mirrors mlx_vlm.utils.load_model / load_model_weights. A step upstream adds and the mirror misses is silent:
Inkling-2-Mini served garbage because the mirror never called replace_scaled_quantized_linears (NVFP4 outer scales dropped).

The guard walks the upstream functions' calls (installed mlx-vlm) and fails when one is neither called by the engine loader nor listed in
SKIPPED with the reason the engine does it differently or not at all. A new upstream step fails here until someone decides."""

import ast
import builtins
import inspect

import pytest

pytest.importorskip("mlx_vlm")

# upstream call -> why the engine's loader need not make it (shrink-only: delete a row when the engine starts calling it)
SKIPPED: dict[str, str] = {
    "LoadingProgress": "progress reporting of mlx_vlm.load; the engine reports through its own load log",
    "report": "the LoadingProgress callback",
    # Verdict per upstream step the engine's loader does not call by name: (a) not applicable to how the engine loads, with the reason;
    # (b) intentionally replaced by an engine step, named; a step that is missing is ported (the guard then no longer lists it).
    "apply_generation_config_defaults": "(b) the engine reads generation_config.json itself (sampling defaults, eos ids, suppress tokens)",
    "evaluate_model": "(b) weight_residency.eval_set (the engine keeps vision tensors lazy under memory pressure)",
    "load_model_weights": "(b) the engine installs weights in its own sequence: hooks.prepare_weights, native / derived quantization, nn.quantize, replace_scaled_quantized_linears, the dropped-scale refusal, load_weights (strict), expert streaming",
    "_load_safetensors": "(a) upstream retries a failed mx.load by patching the checkpoint FILE's header (F8_E8M0 -> U8) in place and restoring it: the engine never rewrites model files; a checkpoint mx.load rejects fails loudly at load (the real Inkling checkpoint's F8_E4M3 loads)",
    "merge_quantization_configs": "(a) only follows the fp8 transform, which the engine does not offer; an fp8 checkpoint's weight_scale_inv tensors refuse the load (scale_tensors_dropped)",
    "_language_model_quantization_config": "(b) the same lookup inline in engine_load._native_quantization (ModelOpt MXFP8)",
    "replace_one_bit_modules": "(a) 1-bit layers: no served checkpoint; stock MLX rejects bits=1 so such a checkpoint fails loudly at nn.quantize",
    "quantize_activations": "(a) activation quantization is an mlx_vlm.load kwarg the engine does not offer",
    "_quantization_for_module_path": "(b) engine_load._vlm_module_quantization (per-module dict and alias lookup)",
    "_quantization_for_path": "(b) engine_load._vlm_module_quantization",
    "_has_quantized_weights": "(a) legacy skip_vision handling of old multimodal quants: the engine's predicate quantizes a module only when its .scales tensor exists, which is the same effect",
    "skip_multimodal_module": "(a) as _has_quantized_weights",
    "_drop_modules_without_weights": "(b) pending: engine_load.drop_absent_towers on line-fix-path-1128 (c4e96277a); until it merges a text-only checkpoint of a vision-language class fails the strict load loudly",
}


def _calls(source: str) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            name = (
                f.id
                if isinstance(f, ast.Name)
                else f.attr
                if isinstance(f, ast.Attribute)
                else None
            )
            if name:
                out.add(name)
    return out


def _upstream_steps() -> set[str]:
    import mlx_vlm.utils as utils

    names = set()
    for fn in (utils.load_model, utils.load_model_weights):
        names |= _calls(inspect.getsource(fn))
    defined_upstream = {
        n
        for n, v in vars(utils).items()
        if callable(v) and getattr(v, "__module__", "").startswith("mlx_vlm")
    }
    # only helpers mlx-vlm itself defines (module functions and classes), not builtins or methods of arrays / dicts
    return {n for n in names if n in defined_upstream and not hasattr(builtins, n)}


def test_every_upstream_load_step_is_called_by_the_engine_loader_or_skipped_with_a_reason():
    import yunshu_engine.engine_load as engine_load

    ours = _calls(inspect.getsource(engine_load))
    missing = sorted(_upstream_steps() - ours - set(SKIPPED))
    assert not missing, (
        "mlx_vlm.utils.load_model / load_model_weights calls steps the engine's _load_vision_model does not: "
        f"{missing}. Call them, or add them to SKIPPED with the reason."
    )
    stale = sorted(n for n in SKIPPED if n in ours)
    assert not stale, f"SKIPPED lists steps the engine now calls: {stale}"
