# Upstream (derived): Blaizzy/mlx-vlm (MIT), encoder_loader.py at 3d87e884
"""Prefer mlx-vlm's maintained loader; bridge its unreleased Gemma 2 port.

Fallback derived from mlx-vlm encoder_loader.py at 3d87e884 (MIT). No global
registry patch: other encoder loaders keep their normal model resolution.
"""

from importlib import import_module
from pathlib import Path


def load_published_model(model_path: Path, *, lazy: bool = False):
    try:
        import_module("mlx_vlm.models.embedding_gemma2")
    except ModuleNotFoundError as exc:
        if exc.name != "mlx_vlm.models.embedding_gemma2":
            raise
    else:
        from mlx_vlm.embedding_loader import load_embedding_model

        return load_embedding_model(model_path, strict=True, lazy=lazy)
    return _load_derived(model_path, lazy=lazy)


def _gemma2_quantize_predicate(quantization, model, weights):
    """Per-module quantization predicate for the derived loader.

    Upstream c3342fb7 parity ("Load quantized per-head embeddings with odd
    row counts"): with the manifest in hand, scales presence is the whole
    decision — the old ``weight.size % 64 != 0`` early skip silently kept bf16
    a quantized module whose odd row count made the total element count
    indivisible by 64, even with its scales on disk.
    """
    from mlx_vlm.utils import _quantization_for_module_path

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        per_module = _quantization_for_module_path(quantization, path, model)
        if per_module is not None:
            return per_module
        return f"{path}.scales" in weights

    return predicate


def _load_derived(model_path: Path, *, lazy: bool = False):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.encoder_loader import _weight_files
    from mlx_vlm.utils import _load_safetensors, load_config

    from ._vendor.embedding_gemma2.config import ModelConfig
    from ._vendor.embedding_gemma2.model import Model

    config = load_config(model_path)
    files = _weight_files(model_path)
    if not files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")
    weights = {}
    for file in files:
        weights.update(_load_safetensors(file))
    model = Model(ModelConfig.from_dict(config))
    weights = model.sanitize(weights)
    quantization = config.get("quantization") or config.get("quantization_config")
    if quantization is not None:
        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=_gemma2_quantize_predicate(quantization, model, weights),
        )
    model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(model.parameters())
    model.model_path = model_path
    model.eval()
    return model
