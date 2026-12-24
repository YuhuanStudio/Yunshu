"""Per-request LoRA / LoKr on mflux's Qwen-Image-2.1 transformer: all of a file is applied or nothing is.

mflux's loader reads the key names (PEFT, diffusers, ComfyUI) and wraps the layers; here a file with a key it would
only warn about is refused first, and the wrapped layers are put back after the picture.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def restore_modules(root: Any, before: dict[str, Any]) -> None:
    """Put back every module of ``root`` that is no longer the object ``before`` (dotted name -> module) holds."""
    for name in sorted(before, key=lambda n: n.count(".")):
        if not name:
            continue
        *parents, leaf = name.split(".")
        obj = root
        for part in parents:
            obj = obj[int(part)] if isinstance(obj, list) else getattr(obj, part)
        current = obj[int(leaf)] if isinstance(obj, list) else getattr(obj, leaf)
        if current is before[name]:
            continue
        if isinstance(obj, list):
            obj[int(leaf)] = before[name]
        else:
            setattr(obj, leaf, before[name])


def unmatched_keys(keys: list[str], mapping: Any) -> list[str]:
    """The keys of an adapter file that no target of ``mapping`` reads."""
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    patterns = LoRALoader._build_pattern_mappings(mapping)
    return [
        key
        for key in keys
        if not any(
            LoRALoader._match_pattern(key, p.source_pattern) is not None
            for p in patterns
        )
    ]


def apply_lora(transformer: Any, files: list[tuple[str, float]]) -> Callable[[], None]:
    """Wrap ``transformer`` with each ``(path, strength)``; returns the call that undoes it. ValueError when a file
    does not fit the model, and then nothing stays applied."""
    import mlx.core as mx
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader
    from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping

    mapping = Qwen21LoRAMapping.get_mapping()
    for path, _ in files:
        loaded: Any = mx.load(path)
        unknown = unmatched_keys(list(loaded), mapping)
        if unknown:
            raise ValueError(
                f"the adapter does not fit this model: {len(unknown)} of {len(loaded)} keys in "
                f"{path.rsplit('/', 1)[-1]} name no layer (e.g. {', '.join(sorted(unknown)[:3])})"
            )
    before = dict(transformer.named_modules())

    def restore() -> None:
        restore_modules(transformer, before)

    try:
        LoRALoader.load_and_apply_lora(
            mapping,
            transformer,
            [path for path, _ in files],
            [strength for _, strength in files],
            bake_lora=False,
        )
    except BaseException as exc:
        restore()
        if isinstance(exc, ValueError):
            raise ValueError(f"the adapter does not fit this model: {exc}") from exc
        raise
    return restore
