from __future__ import annotations

"""Picture pipeline metadata and driver selection from the shared family declarations.

Historic placeholder entries describe upstream architectures, not a promise they load.
Supported variant metadata is taken from the same declaration as its serving engine.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)


class PipelineType(StrEnum):
    """Supported diffusion pipeline architectures."""

    Z_IMAGE = "z_image"
    FLUX = "flux"
    FLUX2 = "flux2"
    QWEN_IMAGE = "qwen_image"
    MFLUX = "mflux"
    UNKNOWN = "unknown"


@dataclass
class PipelineInfo:
    """Metadata about a registered pipeline."""

    pipeline_type: PipelineType
    name: str
    description: str
    supported_features: list[str] = field(default_factory=list)
    default_steps: int = 4
    default_size: tuple[int, int] = (1024, 1024)
    latent_channels: int = 16
    vae_scale: int = 8


# ── Pipeline registry ──


_PIPELINE_REGISTRY: dict[str, PipelineInfo] = {}


def register_pipeline(name: str, info: PipelineInfo) -> None:
    _PIPELINE_REGISTRY[name.lower()] = info


def get_pipeline_info(name: str) -> PipelineInfo | None:
    return _PIPELINE_REGISTRY.get(name.lower())


def list_pipelines() -> dict[str, PipelineInfo]:
    return dict(_PIPELINE_REGISTRY)


# Register known pipelines
register_pipeline(
    "z-image-turbo-mflux-4bit",
    PipelineInfo(
        pipeline_type=PipelineType.Z_IMAGE,
        name="Z-Image-Turbo-mflux-4bit",
        description="Z-Image Turbo 4-bit quantized, MLX native",
        supported_features=[
            "text2img",
            "img2img",
            "inpaint",
            "controlnet",
            "depth",
            "lora",
            "tiling",
        ],
        default_steps=4,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "z-image-turbo",
    PipelineInfo(
        pipeline_type=PipelineType.Z_IMAGE,
        name="Z-Image-Turbo",
        description="Z-Image Turbo, full precision",
        supported_features=[
            "text2img",
            "img2img",
            "inpaint",
            "controlnet",
            "depth",
            "lora",
            "tiling",
        ],
        default_steps=4,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "z-image-dev",
    PipelineInfo(
        pipeline_type=PipelineType.Z_IMAGE,
        name="Z-Image-Dev",
        description="Z-Image Dev, full precision",
        supported_features=[
            "text2img",
            "img2img",
            "inpaint",
            "controlnet",
            "depth",
            "lora",
            "tiling",
        ],
        default_steps=28,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "flux-dev",
    PipelineInfo(
        pipeline_type=PipelineType.FLUX,
        name="FLUX.1-dev",
        description="FLUX.1 Dev, dual-stream DiT (placeholder)",
        supported_features=["text2img", "controlnet", "depth", "lora"],
        default_steps=28,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "flux-schnell",
    PipelineInfo(
        pipeline_type=PipelineType.FLUX,
        name="FLUX.1-schnell",
        description="FLUX.1 Schnell, dual-stream DiT (placeholder)",
        supported_features=["text2img", "lora"],
        default_steps=4,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "flux2-klein",
    PipelineInfo(
        pipeline_type=PipelineType.FLUX2,
        name="Flux2Klein",
        description="Flux2 Klein, next-gen dual-stream DiT (placeholder)",
        supported_features=["text2img", "inpaint", "controlnet", "depth", "lora"],
        default_steps=28,
        latent_channels=16,
        vae_scale=8,
    ),
)

register_pipeline(
    "qwen-image",
    PipelineInfo(
        pipeline_type=PipelineType.QWEN_IMAGE,
        name="Qwen-Image",
        description="Qwen-Image, Qwen-based DiT (placeholder)",
        supported_features=["text2img", "inpaint", "lora"],
        default_steps=28,
        latent_channels=16,
        vae_scale=8,
    ),
)


# ── Auto-detection ──


def _declared_info(family) -> PipelineInfo:
    features = (
        ["upscale"]
        if family.operation == "upscale"
        else (["text2img"] if not family.minimum_references else [])
    )
    if family.references and family.operation != "upscale":
        features += [
            "img2img" if family.driver == "zimage" else "instruction_edit",
            "references",
        ]
    features += [
        name
        for name, enabled in {
            "inpaint": family.mask,
            "controlnet": family.control,
            "lora": family.lora,
            "transparency": family.transparency,
            "preview": family.streaming,
            "enhance_prompt": family.enhance_prompt,
        }.items()
        if enabled
    ]
    return PipelineInfo(
        PipelineType(family.pipeline_kind),
        family.title,
        family.source,
        features,
        family.steps,
        family.default_size,
        family.latent_channels,
        family.vae_scale,
    )


from .arch.formats.picture_families import FAMILIES  # noqa: E402

for _key, _family in FAMILIES.items():
    register_pipeline(_key, _declared_info(_family))


def detect_pipeline_type(model_path: str) -> PipelineType:
    """Auto-detect pipeline type from model directory structure.

    Detection strategy:
    1. Check for known model name patterns
    2. Check directory structure (transformer/, vae/, text_encoder/)
    3. Check transformer config.json for architecture hints
    """
    path_lower = model_path.lower()
    path = Path(model_path)
    from .arch.formats.picture_families import family_for_path

    family = family_for_path(model_path)
    if family is not None:
        return PipelineType(family.pipeline_kind)

    # Name-based detection
    path_lower = path_lower.replace("mflux", "")  # the packing, not a FLUX model
    if "flux2" in path_lower or "klein" in path_lower:
        return PipelineType.FLUX2
    if "flux" in path_lower:
        return PipelineType.FLUX
    if "qwen-image" in path_lower or "qwen_image" in path_lower:
        return PipelineType.QWEN_IMAGE
    if "z-image" in path_lower or "zimage" in path_lower:
        return PipelineType.Z_IMAGE

    # Directory-based detection
    if (path / "transformer" / "config.json").exists():
        try:
            import json

            config = json.loads((path / "transformer" / "config.json").read_text())
            arch = config.get("_class_name", "").lower()
            model_type = config.get("model_type", "").lower()

            if "flux2" in arch or "flux2" in model_type:
                return PipelineType.FLUX2
            if "flux" in arch or "flux" in model_type:
                return PipelineType.FLUX
            if "qwen" in arch or "qwen" in model_type:
                return PipelineType.QWEN_IMAGE
        except Exception:
            logger.debug("transformer config.json read failed", exc_info=True)

    # Default to Z-Image if it has the right directory structure
    if all((path / d).is_dir() for d in ("transformer", "vae", "text_encoder")):
        return PipelineType.Z_IMAGE

    return PipelineType.UNKNOWN


def get_pipeline_info_for_path(model_path: str) -> PipelineInfo:
    """Get pipeline info for a model path, creating a default if not registered."""
    info = get_pipeline_info(Path(model_path).name)
    if info is not None:
        return info
    from .arch.formats.picture_families import family_for_path

    family = family_for_path(model_path)
    if family is not None:
        return _declared_info(family)
    pipeline_type = detect_pipeline_type(model_path)

    # Try to find a registered pipeline matching the path
    path_name = Path(model_path).name.lower()
    info = get_pipeline_info(path_name)
    if info is not None:
        return info

    # Try matching by pipeline type
    for _name, info in _PIPELINE_REGISTRY.items():
        if info.pipeline_type == pipeline_type:
            return info

    # Default
    return PipelineInfo(
        pipeline_type=pipeline_type,
        name=Path(model_path).name,
        description=f"Auto-detected {pipeline_type.value} pipeline",
        supported_features=["text2img"],
        default_steps=4,
        latent_channels=16,
        vae_scale=8,
    )


def create_pipeline_for_path(model_path: str, config=None):
    """Build the declared family, with the same quantization choice as the image engines."""
    return image_engine_class(model_path)(
        model_path, config, quantize=image_quantize_bits(model_path)
    )


def image_quantize_bits(model_path: str) -> int | None:
    """Bits a picture checkpoint is quantized to as it loads: the checkpoint's own ``model_settings.json``, else
    ``YUNSHU_IMAGE_QUANTIZE``, else None (as it stands on disk). Lossy, so nothing turns it on by itself."""
    from . import settings
    from .model_settings import load_model_settings

    per_model = load_model_settings(model_path, Path(model_path).name).quantize
    bits = int(per_model or settings.get("YUNSHU_IMAGE_QUANTIZE") or 0)
    return bits or None


def image_engine_class(model_path: str):
    """Choose a declared driver; never feed another architecture's weights to Z-Image."""
    from .arch.formats.picture_families import family_for_path, known_picture_name

    family = family_for_path(model_path)
    if family is not None and family.driver == "native":
        from .mflux_image_engine import MfluxImageEngine

        return MfluxImageEngine
    if family is not None and family.driver == "qwen21":
        from .qwen21_image_engine import Qwen21ImageEngine

        return Qwen21ImageEngine
    if family is None and (
        known_picture_name(model_path)
        or detect_pipeline_type(model_path)
        in (
            PipelineType.FLUX,
            PipelineType.FLUX2,
            PipelineType.QWEN_IMAGE,
        )
    ):
        raise ValueError(f"model: no declared mflux family for {model_path}")
    from .image_engine import ImageGenEngine

    return ImageGenEngine
