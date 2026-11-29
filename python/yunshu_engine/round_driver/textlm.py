"""Text-only mlx-lm checkpoints as round driver targets on the generic layer (T7 of the text-engine plan).

A text checkpoint (``mlx_lm.models.*``) has no vision tower and no mlx-vlm wrapper. The round driver's generic
layer reads three things from its target: ``language_model`` (the call: ``lm(ids, cache=..., inputs_embeds=...)``,
logits back), ``make_cache`` (through ``generic.new_cache``), and ``get_input_embeddings(ids, None, mask=None)``
(the prompt features, ``.to_dict()`` -> ``{"inputs_embeds": [1, L, D]}``). This module supplies exactly that
surface around an unmodified mlx-lm model and nothing else: the arithmetic is the model's own forward.

Not routed yet: no engine selects this adapter (T11 does). Nothing here changes a served request.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement

logger = logging.getLogger(__name__)


class TextFeatures:
    """The prompt features of a text prompt: the embedding of every prompt token."""

    def __init__(self, embeds: mx.array):
        self.embeds = embeds  # [1, L, D]

    def to_dict(self) -> dict:
        return {"inputs_embeds": self.embeds}


class TextLM:
    """The language-model call the generic layer makes, over an mlx-lm model.

    ``__call__`` takes the mlx-vlm keyword surface the generic layer uses. ``inputs_embeds`` is handed to the
    model as ``input_embeddings`` when its ``__call__`` takes that keyword (mlx-lm does, for every family that
    shares the embedding with a VLM wrapper), else the model embeds the token ids itself: the same arithmetic.
    ``logits_to_keep`` keeps the last rows of the logits. ``n_to_process`` is mlx-vlm's chunk-size hint and is
    ignored. Any other keyword is an error, never dropped silently.

    Attributes the layer reads that the model defines (``args``, ``layers``, ...) are delegated to the model."""

    _KNOWN = frozenset({"inputs_embeds", "n_to_process", "logits_to_keep"})

    def __init__(self, model: Any):
        self.__dict__["model"] = model
        self.__dict__["row_adapters"] = (
            None  # a ``lora.RowLoRABank`` once the engine installs one
        )
        self.__dict__["_takes_embeddings"] = (
            "input_embeddings" in inspect.signature(type(model).__call__).parameters
        )

    def __getattr__(self, name: str) -> Any:
        model = self.__dict__.get("model")
        if model is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(model, name)

    def make_cache(self) -> list:
        """The row's prompt cache: the model's own, with every plain mlx-lm ``KVCache`` and ``RotatingKVCache`` swapped
        for mlx-vlm's class of the same name (same arrays, same ``update_and_fetch`` / ``make_mask`` contract the
        mlx-lm attention calls), because the prefix cache (APC) restores those classes and has no contract for
        mlx-lm's (mlx-lm's ``RotatingKVCache`` has no ``meta_state``: gemma3 text could not store a checkpoint).
        Hybrid layers keep mlx-lm's classes."""
        from mlx_lm.models.cache import KVCache as LmKVCache
        from mlx_lm.models.cache import RotatingKVCache as LmRotatingKVCache
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_vlm.models.cache import KVCache, RotatingKVCache

        def own(c: Any) -> Any:
            if type(c) is LmKVCache:
                return KVCache()
            if type(c) is LmRotatingKVCache:
                return RotatingKVCache(max_size=c.max_size, keep=c.keep)
            return c

        return [own(c) for c in make_prompt_cache(self.model)]

    def __call__(
        self, inputs: mx.array, cache: list | None = None, **kwargs: Any
    ) -> mx.array:
        unknown = sorted(set(kwargs) - self._KNOWN)
        if unknown:
            raise ValueError(
                f"text round driver row: model call kwargs {unknown} are not carried"
            )
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None and self._takes_embeddings:
            logits = self.model(inputs, cache=cache, input_embeddings=embeds)
        else:
            logits = self.model(inputs, cache=cache)
        keep = kwargs.get("logits_to_keep")
        if keep is not None:
            logits = logits[:, -int(keep) :]
        return cast(mx.array, logits)


class TextModelAdapter:
    """A loaded mlx-lm model in the surface the round driver's generic layer takes from a target."""

    def __init__(self, model: Any):
        if not (
            hasattr(model, "layers") or hasattr(getattr(model, "model", None), "layers")
        ):
            raise ValueError("text round driver: not an mlx-lm language model")
        inner = getattr(model, "model", model)
        if getattr(inner, "embed_tokens", None) is None:
            raise ValueError(
                f"text round driver: {type(model).__module__} has no token embedding (embed_tokens): the round driver cannot "
                "build prompt features for it"
            )
        self.model = model
        self.language_model = TextLM(model)

    def get_input_embeddings(
        self,
        input_ids: mx.array,
        pixel_values: Any = None,
        mask: Any = None,
        **kwargs: Any,
    ) -> TextFeatures:
        """The prompt features of ``input_ids`` ([1, L] ints): the model's token embedding, nothing else."""
        if pixel_values is not None or kwargs:
            raise ValueError("text checkpoints take no media inputs (no vision tower)")
        inner = getattr(self.model, "model", self.model)
        embed = getattr(inner, "embed_tokens", None)
        if embed is None:
            raise ValueError("text round driver: the model has no embed_tokens")
        return TextFeatures(embed(input_ids))


def refuse_mlx_lm_only(path: str | Path) -> None:
    """Yunshu loads and generates through mlx-vlm only (mlx-lm is a helper library): an architecture only mlx-lm implements is
    refused at load, with the reason, instead of being served through a path nothing else runs."""
    import importlib.util
    import json

    from yunshu_engine.arch.formats import engine_kind

    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return
    model_type = engine_kind.remap(str(config.get("model_type", "")).lower().replace("-", "_"))
    if model_type and importlib.util.find_spec(f"mlx_vlm.models.{model_type}") is None:
        raise RuntimeError(
            f"model_type {model_type!r} is implemented only in mlx-lm. Yunshu loads and generates through mlx-vlm only, so this "
            f"architecture is not served; it needs an mlx-vlm model implementation (mlx_vlm.models.{model_type})."
        )


def load_text_model(
    path: str | Path, quantization: dict | None = None
) -> TextModelAdapter:
    """Load an mlx-lm checkpoint directory (config.json + safetensors) into a ``TextModelAdapter``.

    Weights are materialized (``lazy=False``), as the engine's load path does; quantized checkpoints load as
    quantized. The tokenizer is not loaded here (the engine's tokenizer path owns it)."""
    from mlx_lm.utils import load_model

    refuse_mlx_lm_only(path)
    # ``quantization`` ({"bits": .., "group_size": ..}) overrides the checkpoint's config.json value
    # (YUNSHU_QUANT_CONFIG), the contract of mlx-lm's ``model_config``
    model_config = {"quantization": quantization} if quantization else {}
    try:
        model, _config = load_model(Path(path), lazy=False, model_config=model_config)
    except ValueError as exc:
        # A checkpoint can ship weights its model class intentionally omits (Gemma-4 KV-shared layers store
        # vestigial k/v/k_norm): retry strict=False for that extras-only error, never for missing parameters.
        if "not in model" not in str(exc):
            raise
        logger.warning(
            "checkpoint has extra params not in the model class; loading with strict=False (%s)",
            str(exc)[:100],
        )
        model, _config = load_model(
            Path(path), lazy=False, strict=False, model_config=model_config
        )
        _reload_dropped_weights(model, Path(path))
    return TextModelAdapter(model)


def _reload_dropped_weights(model: Any, root: Path) -> None:
    """After a strict=False load, load the checkpoint tensors the lenient load dropped because of a naming
    difference (bare-backbone checkpoints lack the ``model.`` prefix)."""
    import glob

    from mlx.utils import tree_flatten

    from ..checkpoint_keys import key_rename

    weights: dict = {}
    for f in sorted(glob.glob(str(root / "*.safetensors"))):
        weights.update(mx.load(f))  # type: ignore[arg-type]
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    renames = key_rename(weights, [kv[0] for kv in tree_flatten(model.parameters())])
    if renames:
        logger.warning(
            "checkpoint tensor names lack the model prefix; renaming %d tensors",
            len(renames),
        )
        weights = {renames.get(k, k): v for k, v in weights.items()}
        if hasattr(model, "sanitize"):
            weights = model.sanitize(weights)
        model.load_weights(list(weights.items()), strict=False)
        mx.eval(model.parameters())


_QUANT_DEFAULTS = {
    "affine": (64, 4),
    "mxfp4": (32, 4),
    "nvfp4": (16, 4),
    "mxfp8": (32, 8),
}


def quantize_on_load(model: Any, mode: str) -> int:
    """Quantize a loaded model's weights in memory (``YUNSHU_QUANT_MODE``: affine / mxfp4 / nvfp4 / mxfp8) and
    return how many layers were quantized.

    Layers without ``to_quantized`` or with a width the group does not divide are skipped, so an already
    quantized checkpoint quantizes nothing: that is counted as the fallback ``weight_quant_noop`` (never as an
    engaged ``weight_quant_on_load``). A mode that is not one of the four raises (a typo is never served
    silently as bf16)."""
    import mlx.nn as nn

    if mode not in _QUANT_DEFAULTS:
        raise ValueError(f"unknown YUNSHU_QUANT_MODE {mode!r}")
    group_size, bits = _QUANT_DEFAULTS[mode]

    def _pred(path, module):
        weight = getattr(module, "weight", None)
        return (
            hasattr(module, "to_quantized")
            and weight is not None
            and weight.shape[-1] % group_size == 0
        )

    layers = sum(1 for _, m in model.named_modules() if _pred("", m))
    if not layers:
        from .. import fallbacks

        fallbacks.record(
            "weight_quant_noop",
            f"YUNSHU_QUANT_MODE={mode}: no layer is left to quantize (the checkpoint is already quantized)",
        )
        return 0
    nn.quantize(model, group_size, bits, mode=mode, class_predicate=_pred)
    engagement.count("weight_quant_on_load")
    return layers


def text_driver_supported(model_path: str | Path) -> bool:
    """True when ``model_path`` is a local text-only checkpoint (no vision tower) that mlx-lm can load."""
    import json

    config_file = Path(model_path) / "config.json"
    if not config_file.is_file():
        return False
    try:
        config = json.loads(config_file.read_text())
        if config.get("vision_config") or (config.get("thinker_config") or {}).get(
            "vision_config"
        ):
            return False
        from mlx_lm.utils import _get_classes

        _get_classes(config)
    except Exception:
        return False
    return True


def text_driver_blockers(model_path: str | Path) -> list[str]:
    """Why ``model_path`` cannot be served by the round driver (empty: it can). Every text-only checkpoint mlx-lm
    can load runs on the driver; anything else is refused with these reasons."""
    if not text_driver_supported(model_path):
        return [
            "not a local text-only checkpoint mlx-lm can load (no config.json, or it has a vision tower)"
        ]
    return []


__all__ = [
    "TextFeatures",
    "TextLM",
    "TextModelAdapter",
    "load_text_model",
    "quantize_on_load",
    "text_driver_blockers",
    "text_driver_supported",
]
