"""CPU load/admission census; random weights, no kernel execution or performance claims.

Run via scripts/dev/cputest: python -m tests.support.model_variant_census OUTPUT.json.
The constructors and config shrinker are shared with the zero-adaptation census. Each variant
is serialized and loaded strictly, then passed to the registry and actual load admission gates.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
from pathlib import Path

FAMILIES = (
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "gemma4",
    "gemma3",
    "glm5_next",
    "deepseek_v4",
)
VARIANTS = (
    "base",
    "hidden_size",
    "heads",
    "head_dim",
    "experts",
    "layer_order",
    "bits",
    "group_size",
    "model_type",
)


def config_for(family: str, variant: str) -> dict:
    from tests.support.zeroadapt_census import tiny_vlm_config

    if family == "qwen4_exp":
        from scripts.research.qwen4_mtp_probe import tiny_config

        cfg = {"model_type": family, "text_config": tiny_config()}
        cfg["text_config"].update(
            hidden_size=64, moe_intermediate_size=64, shared_expert_intermediate_size=64
        )
    else:
        _, cfg = tiny_vlm_config(family)
    cfg = copy.deepcopy(cfg)
    seed = json.loads(
        (Path(__file__).parents[1] / "fixtures/model_variant_configs.json").read_text()
    )[family]
    small = cfg.get("text_config", cfg)
    text = copy.deepcopy(seed["text_config"])
    text.update(small)
    # Per-layer lists follow the tiny depth. Config-only source metadata is retained in the report.
    layers = text["num_hidden_layers"]
    for key in ("layer_types", "indexer_types", "mlp_layer_types", "compress_ratios"):
        if isinstance(text.get(key), list):
            text[key] = text[key][:layers]
    for key in ("ple_layer_ids", "dspark_target_layer_ids"):
        if isinstance(text.get(key), list):
            text[key] = [i for i in text[key] if i < layers]
    if family == "deepseek_v4":
        text["num_hidden_layers"] = 4
        text["compress_ratios"] = seed["text_config"]["compress_ratios"][:4]
    if family == "gemma3":
        text["num_hidden_layers"] = 6  # one full layer after five sliding layers
    cfg = {"model_type": family.removesuffix("_text"), "text_config": text}
    # No tokenizer or forward is needed: all vocabulary-indexed tables stay small.
    text["vocab_size"] = 256
    if "vocab_size_per_layer_input" in text:
        text["vocab_size_per_layer_input"] = 256
    if variant == "hidden_size":
        text["hidden_size"] *= 2
    elif variant == "heads":
        text["num_attention_heads"] *= 2
        if family == "glm5_next":
            text["num_key_value_heads"] = text["num_attention_heads"]
    elif variant == "head_dim":
        text["head_dim"] = text.get("head_dim", 16) * 2
    elif variant == "experts":
        key = "n_routed_experts" if "n_routed_experts" in text else "num_experts"
        if key in text:
            text[key] *= 2
    elif variant == "layer_order":
        if "layer_types" in text:
            text["layer_types"] = list(reversed(text["layer_types"]))
            if "ple_layer_ids" in text:
                text["ple_layer_ids"] = [
                    len(text["layer_types"]) + 1 - i for i in text["ple_layer_ids"]
                ]
        elif "compress_ratios" in text:
            text["compress_ratios"] = list(reversed(text["compress_ratios"]))
        elif "sliding_window_pattern" in text:
            text["sliding_window_pattern"] = 1
    cfg["quantization"] = {
        "bits": 8 if variant == "bits" else 4,
        "group_size": 64 if variant == "group_size" else 32,
    }
    return cfg


def construct(family: str, cfg: dict):
    mod = importlib.import_module(f"mlx_vlm.models.{family}.language")
    configs = importlib.import_module(f"mlx_vlm.models.{family}.config")
    if family == "qwen4_exp":
        full = configs.ModelConfig.from_dict(cfg)
        return mod.LanguageModel(full.text_config, full)
    cls = getattr(configs, "TextConfig", configs.ModelConfig)
    return mod.LanguageModel(cls.from_dict(cfg.get("text_config", cfg)))


def audit(family: str, variant: str, directory: Path) -> dict:
    from unittest.mock import patch

    from yunshu_engine.kernels.tensorfold import lane_qmm

    # GPU certification executes Metal even when the default device is CPU. This census
    # explicitly denies that hardware prerequisite; shape gates and all weights remain real.
    with patch.object(lane_qmm, "ready", return_value=False):
        return _audit(family, variant, directory)


def _audit(family: str, variant: str, directory: Path) -> dict:
    from unittest.mock import patch

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from yunshu_engine import engagement, fallbacks, serving_kernels
    from yunshu_engine.arch import registry
    from yunshu_engine.arch.manifest import Feature
    from yunshu_engine.blocks import linear, mlp_experts
    from yunshu_engine.kernels import moe_prefill
    from yunshu_engine.kernels.tensorfold import lane_qmm

    assert mx.default_device() == mx.cpu, "run through scripts/dev/cputest"
    cfg = config_for(family, variant)
    quant = cfg["quantization"]

    def make():
        lm = construct(family, cfg)
        lm.set_dtype(mx.bfloat16)
        # Modules narrower than a quant group remain floating point, as in mixed checkpoints.
        nn.quantize(
            lm,
            **quant,
            class_predicate=lambda _p, m: (
                hasattr(m, "to_quantized")
                and m.weight.shape[-1] % quant["group_size"] == 0
            ),
        )
        return lm

    mx.random.seed(125)
    original = make()
    weights = dict(tree_flatten(original.parameters()))
    nbytes = sum(v.nbytes for v in weights.values())
    assert nbytes < 200 * 1024**2
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "weights.safetensors"
    mx.save_safetensors(str(path), weights)
    lm = make()
    lm.load_weights(str(path), strict=True)
    mx.eval(lm.parameters())
    del original, weights
    if variant == "model_type":
        cfg["model_type"] = "future_architecture"
        if "text_config" in cfg:
            cfg["text_config"]["model_type"] = "future_architecture_text"
    (directory / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    engagement.reset()
    fallbacks.reset()
    hooks = registry.load_hooks(cfg)
    hooks.before_load(cfg)
    wrapper = nn.Module()  # the hooks walk the loaded model's modules
    wrapper.language_model = lm
    hooks.after_load(wrapper)
    from types import SimpleNamespace

    from yunshu_engine.engine_load import LoadMixin

    LoadMixin._note_generic_family(SimpleNamespace(), cfg, hooks)
    candidate = registry.select_adapter(lm).arch
    packed = hooks.wants_round_driver(lm)
    use_packed = registry.is_spec_model_type(cfg["model_type"]) and packed
    chosen = candidate if use_packed else "generic"
    serving = serving_kernels.serving_plan(hooks.own_forward, False, use_packed)
    lanes = linear.convert(lm)
    grouped = moe_prefill.certify_model(lm)
    short_experts = serving is serving_kernels.ServingPlan.NONE
    experts = mlp_experts.install(lm, short=short_experts)
    routed = list(moe_prefill.routed_modules(lm))
    decisions = []

    def row(opt, engaged, reason="", **extra):
        assert engaged or reason, (family, variant, opt)
        decisions.append(
            {
                "optimisation": opt,
                "status": "engaged" if engaged else "refused",
                "reason": "" if engaged else reason,
                **extra,
            }
        )

    # These are admission/install outcomes, not evidence of a Metal kernel executing on CPU.
    packed_refusals = [
        str(value["first"])
        for key, value in fallbacks.counts().items()
        if key
        in ("lane_selftest_failed", "packed_layer_dtype", "qwen35_packed_structure")
    ]
    if hooks.family == "qwen35" and not use_packed:
        assert packed_refusals, "packed load gate refused silently"
    packed_reason = (
        "; ".join(packed_refusals)
        if packed_refusals
        else f"model_type={cfg['model_type']}, hooks family={hooks.family}: no packed driver declaration"
    )
    row("packed_layer", use_packed, packed_reason)
    if hooks.family == "qwen35":
        with patch.object(lane_qmm, "ready", return_value=True):
            qualified_packed = hooks.wants_round_driver(lm)
        row(
            "packed_layer_device_qualified",
            qualified_packed,
            packed_reason,
            phase="device-qualified admission",
        )
    row(
        "lane_conversion",
        use_packed and not hooks.own_forward and bool(lanes["converted"]),
        f"runner use_driver={use_packed} own_forward={hooks.own_forward}; "
        "no lane conversion selected or no eligible projections",
    )
    modules = dict(lm.named_modules())
    for name in lanes["skipped"]:
        row(
            "lane_projection:" + name,
            False,
            linear.unsupported_reason(modules[name]),
            phase="direct conversion admission probe, independent of selected runner",
        )
    assert (
        not short_experts
        or experts["fused_experts"]
        or not routed
        or experts["refused"]
    ), "fused expert install refused silently"
    assert grouped["certified"] or not routed or grouped["refused"], (
        "grouped expert certification refused silently"
    )
    row(
        "fused_experts_install",
        bool(experts["fused_experts"]),
        "no routed experts"
        if not routed
        else str(experts["refused"])
        if short_experts
        else f"serving plan={serving.value}: short=False, family owns expert kernels",
    )
    row(
        "moe_prefill_grouped",
        bool(grouped["certified"]),
        "no routed experts" if not routed else str(grouped["refused"]),
    )
    if family == "qwen4_exp":
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

        hc_ok = tf_hc_forward.eligible(lm.model)
        hc_reason = fallbacks.counts().get("tf_hc_plan", {}).get("first", "")
        assert hc_ok or hc_reason, "fused HC plan refused silently"
        row("qwen4_fused_hc", hc_ok, str(hc_reason))
    from yunshu_engine.blocks.owned import unbound_class

    # Ask the unchanged shape gate separately with the device prerequisite satisfied.
    # This records prospective admission, never kernel execution or a GPU certification.
    with patch.object(lane_qmm, "ready", return_value=True):
        for name, module in modules.items():
            if unbound_class(type(module)) is nn.QuantizedLinear:
                reason = linear.unsupported_reason(module)
                row(
                    "lane_layout:" + name,
                    reason is None,
                    reason or "",
                    phase="device-qualified admission",
                )
    # The shared selector is the production source of truth for shape refusals; it
    # already emits both decline counters and a property/shape fallback log.
    from yunshu_engine.kernels import attn_prefill, nax_prefill, select

    for module_name in ("int_code_linear", "omlx.packed_linear"):
        importlib.import_module(f"yunshu_engine.kernels.{module_name}")

    def selection(op, shape, quantization, *, label="", **extra):
        implementation, reason = select.select(
            op, shape, mx.bfloat16, quantization, **extra
        )
        row(
            f"selector:{op}:{label}",
            implementation != "stock",
            f"{reason}: shape={shape}, quantization={quantization}",
            implementation=implementation,
            phase="direct selector admission, not execution",
        )

    for name, module in modules.items():
        if unbound_class(type(module)) is nn.QuantizedLinear:
            bits, group = int(module.bits), int(module.group_size)
            n = int(module.weight.shape[0])
            k = int(module.weight.shape[1]) * 32 // bits
            for op in ("linear.int_code", "linear.packed"):
                selection(op, (1, k, n), (bits, group), linear=module, label=name)
            selection(
                "nax.lane",
                (1024, k, n),
                (bits, group),
                label=name,
                tiled=n % lane_qmm.NT == 0,
            )
    text = cfg["text_config"]
    heads = text["num_attention_heads"]
    kv_heads = text.get("num_key_value_heads", heads)
    dim = text.get("head_dim", text["hidden_size"] // heads)
    selection(
        "attn.prefill",
        (
            (1, heads, attn_prefill.MIN_ROWS, dim),
            (1, kv_heads, attn_prefill.MIN_ROWS, dim),
        ),
        dim**-0.5,
    )
    row(
        "verify_stack",
        serving is serving_kernels.ServingPlan.VERIFY_STACK,
        f"serving plan={serving.value}, family={hooks.family}, spec_family={use_packed}, drafter absent",
    )
    row(
        "own_forward_setup",
        serving is serving_kernels.ServingPlan.OWN_FORWARD,
        f"own_forward={hooks.own_forward}, family={hooks.family}",
    )
    if hooks.family == "qwen4":
        # As for lane_qmm, explicitly deny a Metal qualification on this CPU-only run.
        with patch.object(nax_prefill, "enable", return_value=False):
            split_label = hooks.install_split_prefill(lm)
        detail = fallbacks.counts().get("qwen4_split_prefill_refused", {})
        assert split_label or detail.get("first"), "split prefill refused silently"
        row("split_invariant_prefill", bool(split_label), str(detail.get("first", "")))
    else:
        split_reason = (
            registry.load(chosen).MANIFEST[Feature.SPLIT_INVARIANT_PREFILL].reason
        )
        row("split_invariant_prefill", False, split_reason or packed_reason)

    # The same structural probes the engine uses at load: record each block choice,
    # including unsupported properties, rather than inferring kernels from family names.
    from yunshu_engine.arch import plan_build

    block_plan = plan_build.build_plan(lm, cfg["text_config"])
    plan_build.log_plan(block_plan, logging.getLogger(__name__))
    for layer in block_plan.layers:
        for name, choice in layer.blocks():
            row(
                f"plan:{layer.index}:{name}:{choice.kind}",
                not choice.unsupported,
                choice.unsupported or "",
                phase="structural plan admission, not execution",
            )
    manifest = registry.load(chosen).MANIFEST
    declarations = {
        feature.value: {
            "supported": support.supported,
            "reason": support.reason,
            "detail": support.detail,
        }
        for feature, support in manifest.items()
    }
    matrix = json.loads(
        (
            Path(__file__).parents[2] / "python/yunshu_engine/path_matrix.json"
        ).read_text()
    )
    coverage = {
        name: feature["layers"][chosen] for name, feature in matrix["features"].items()
    }
    result = {
        "path_matrix_declarations_only": coverage,
        "candidate": candidate,
        "config": cfg,
        "hardware": "CPU: lane_qmm.ready explicitly denied; no GPU certification",
        "family": family,
        "variant": variant,
        "layer": chosen,
        "hooks": hooks.family,
        "bytes": nbytes,
        "phase": "load/admission only, no inference kernels executed",
        "decisions": decisions,
        "capabilities": declarations,
        "counters": engagement.snapshot(),
        "fallbacks": fallbacks.counts(),
    }
    mlp_experts.uninstall()
    return result


def main():
    import sys
    import tempfile

    import mlx.core as mx

    from tests.support import cpu_only

    assert cpu_only.activate(), "run via scripts/dev/cputest"
    mx.set_default_device(mx.cpu)
    results = []
    with tempfile.TemporaryDirectory() as root:
        for family in FAMILIES:
            for variant in VARIANTS:
                try:
                    result = audit(family, variant, Path(root) / family / variant)
                    results.append(result)
                    print(f"{family}/{variant}: {result['layer']}", flush=True)
                except Exception as exc:
                    results.append(
                        {"family": family, "variant": variant, "error": repr(exc)}
                    )
                    print(f"{family}/{variant}: {exc!r}", flush=True)
    output = Path(sys.argv[1])
    output.write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "# SPEC-125 CPU checkpoint load/admission census",
        "",
        "Random tiny weights; strict reload; no inference or GPU certification. "
        "Engaged means the named load/admission gate accepted, not measured kernel execution. "
        "Device prerequisites are explicitly denied. Device-qualified layout rows only ask the real shape gate.",
        "",
        "| Family | Variant | Layer | Optimisation | Outcome | Property/reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        for decision in result.get("decisions", []):
            cells = [
                result["family"],
                result["variant"],
                result["layer"],
                decision["optimisation"],
                decision["status"],
                decision["reason"],
            ]
            lines.append(
                "| "
                + " | ".join(
                    str(c).replace("|", "\\|").replace("\n", " ") for c in cells
                )
                + " |"
            )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
