"""Picture families, independent of MLX imports. Adding a native mflux call is a declaration.

The two older drivers retain their stepping and arithmetic. New families use the same
native-call driver; argument spellings, capabilities and defaults live here, not in engines.
Sources name mflux 0.24.0 paths (main inspected at 17410b1d).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PictureWorkspace:
    """A real-checkpoint peak above resident weights, at a square output and reference bound.

    All Klein reference measurements use four 1024px inputs (upstream's maximum
    conditioning area). A point covers smaller rectangles/counts, never larger ones.
    """

    side: int
    references: int
    nbytes: int
    source: str

    def __post_init__(self) -> None:
        if (
            self.side < 64
            or self.references < 0
            or self.nbytes <= 0
            or not self.source.strip()
        ):
            raise ValueError(
                "workspace: a measurement needs a valid side, reference count, positive bytes and source"
            )

    @property
    def reservation(self) -> int:
        # Ten percent spare, rounded UP to MiB; no interpolation/extrapolation.
        mib = 1 << 20
        return ((self.nbytes * 110 + 100 * mib - 1) // (100 * mib)) * mib


@dataclass(frozen=True)
class PictureFamily:
    key: str
    title: str
    repository: str
    model_class: str
    config_factory: str
    driver: str
    steps: int
    dimension_multiple: int
    source: str
    references: int = 0
    minimum_references: int = 0
    mask: bool = False
    control: bool = False
    lora: bool = False
    transparency: bool = False
    guidance: bool = False
    negative_prompt: bool = False
    streaming: bool = False
    enhance_prompt: bool = False
    guidance_default: float = 1.0
    reference_argument: str = "image_paths"
    max_side: int = 2048
    default_size: tuple[int, int] = (1024, 1024)
    # Checkpoint download sizes, not resident/peak measurements. None means no public quantized copy.
    disk_bytes_4: int | None = None
    disk_bytes_8: int | None = None
    operation: str = "generate"
    encoding_method: str | None = None
    reference_model_class: str | None = None
    components: tuple[str, ...] = ("text_encoder", "transformer", "vae")
    tokenizer: str | None = "tokenizer"
    flat_weights: tuple[str, ...] = ()
    pipeline_kind: str = "mflux"
    latent_channels: int = 16
    vae_scale: int = 8
    control_family: str = "z-image"
    workspace: tuple[PictureWorkspace, ...] = ()

    def workspace_bytes(self, width: int, height: int, references: int) -> int:
        """The smallest measured envelope, or a named refusal before any GPU work."""
        side = max(width, height)
        if (
            min(width, height) < 64
            or side > self.max_side
            or width % self.dimension_multiple
            or height % self.dimension_multiple
        ):
            raise ValueError(
                f"size: {self.title} draws sides of 64..{self.max_side}, "
                f"multiples of {self.dimension_multiple}"
            )
        for point in sorted(self.workspace, key=lambda p: (p.side, p.references)):
            if side <= point.side and references <= point.references:
                return point.reservation
        largest = max(
            (p.side for p in self.workspace if references <= p.references), default=0
        )
        if not largest:
            raise ValueError(
                f"size: {self.title} has no measured workspace for {references} references; "
                "serving requires a real-weight memory measurement first"
            )
        raise ValueError(
            f"size: {self.title} has measured workspace only up to {largest}x{largest} "
            f"with {references} references; larger sides are not served"
        )

    def complete(self, root: Path) -> tuple[bool, str]:
        """All declared local parts, including every indexed shard, before discovery offers a download."""
        partial = root / ".cache/huggingface/download"
        if partial.is_dir() and any(partial.rglob("*.incomplete")):
            return False, "interrupted download"
        if self.flat_weights and not all((root / c).is_dir() for c in self.components):
            missing = [
                name for name in self.flat_weights if not (root / name).is_file()
            ]
            return (
                (False, f"missing {', '.join(missing)}")
                if missing
                else (True, "complete")
            )
        for component in self.components:
            folder = root / component
            indexes = list(folder.glob("*.safetensors.index.json"))
            for index in indexes:
                try:
                    shards = set(json.loads(index.read_text())["weight_map"].values())
                except (OSError, ValueError, KeyError, AttributeError, TypeError):
                    return False, f"unreadable {component}/{index.name}"
                if not shards or any(
                    not isinstance(s, str) or not (folder / s).is_file() for s in shards
                ):
                    return False, f"missing weight shards in {component}/"
            if not indexes and not any(folder.glob("*.safetensors")):
                return False, f"no weights in {component}/"
        if self.tokenizer and not (root / self.tokenizer / "tokenizer.json").is_file():
            return False, f"no {self.tokenizer}/tokenizer.json"
        return True, "complete"

    def for_references(self, model: Any, has_references: bool) -> Any:
        """An upstream edit view sharing all loaded components; no second weight load."""
        if not has_references or self.reference_model_class is None:
            return model
        from yunshu_engine.mflux_layer import shared_model

        module, name = self.reference_model_class.rsplit(".", 1)
        return shared_model(model, getattr(importlib.import_module(module), name))

    def load(self, model_path: str, quantize: int | None) -> Any:
        module, name = self.model_class.rsplit(".", 1)
        cls = getattr(importlib.import_module(module), name)
        # Preserve the historic import locations too: tests and third-party integrations use them.
        config_module = (
            "mflux.models.common.config.model_config"
            if self.driver == "zimage"
            else "mflux.models.common.config"
        )
        config = importlib.import_module(config_module).ModelConfig
        return cls(
            model_path=model_path,
            model_config=getattr(config, self.config_factory)(),
            quantize=quantize,
        )

    def configure(self, engine: Any) -> None:
        for name, value in {
            "default_steps": self.steps,
            "max_side": self.max_side,
            "max_references": self.references,
            "supports_mask": self.mask,
            "supports_control": self.control,
            "control_family": self.control_family,
            "supports_lora": self.lora,
            "supports_transparency": self.transparency,
            "supports_guidance": self.guidance,
            "supports_negative_prompt": self.negative_prompt,
            "supports_streaming": self.streaming,
            "supports_prompt_enhancement": self.enhance_prompt,
            "edit_mode": "upscale"
            if self.operation == "upscale"
            else "instruction"
            if self.references and self.driver != "zimage"
            else "image_to_image",
        }.items():
            setattr(engine, name, value)


Z_TURBO = PictureFamily(
    "z-image-turbo",
    "Z-Image-Turbo",
    "Tongyi-MAI/Z-Image-Turbo",
    "mflux.models.z_image.variants.z_image.ZImage",
    "z_image_turbo",
    "zimage",
    4,
    16,
    "Yunshu existing default (4); mflux/models/z_image/README.md (dimensions)",
    references=1,
    mask=True,
    control=True,
    lora=True,
    streaming=True,
    disk_bytes_4=5902988435,
    disk_bytes_8=10992105290,
    pipeline_kind="z_image",
)
Z_BASE = PictureFamily(
    "z-image",
    "Z-Image",
    "Tongyi-MAI/Z-Image",
    Z_TURBO.model_class,
    "z_image",
    "zimage",
    28,
    16,
    "Yunshu existing default (28); mflux/models/z_image/README.md",
    references=1,
    mask=True,
    control=True,
    lora=True,
    guidance=True,
    negative_prompt=True,
    streaming=True,
    guidance_default=4.0,
    disk_bytes_4=5902988438,
    disk_bytes_8=10992105215,
    pipeline_kind="z_image",
)
QWEN21 = PictureFamily(
    "qwen-image-2.1",
    "Qwen-Image-2.1",
    "Qwen/Qwen-Image-2.1",
    "mflux.models.qwen21.variants.edit.qwen_image_21_edit.QwenImage21Edit",
    "qwen_image_21",
    "qwen21",
    40,
    32,
    "Yunshu existing default (40); mflux/models/qwen21/README.md",
    references=10,
    mask=True,
    control=True,
    lora=True,
    transparency=True,
    guidance=True,
    negative_prompt=True,
    streaming=True,
    enhance_prompt=True,
    pipeline_kind="qwen_image",
    latent_channels=64,
    vae_scale=16,
    control_family="qwen",
)
QWEN21_TURBO = PictureFamily(
    "qwen-image-2.1-turbo",
    "Qwen-Image-2.1-Turbo",
    "Qwen/Qwen-Image-2.1-Turbo",
    QWEN21.model_class,
    "qwen_image_21_turbo",
    "qwen21",
    8,
    32,
    "model_index.json sample_sigmas; Yunshu existing default (8)",
    references=10,
    mask=True,
    control=True,
    lora=True,
    transparency=True,
    streaming=True,
    enhance_prompt=True,
    pipeline_kind="qwen_image",
    latent_channels=64,
    vae_scale=16,
    control_family="qwen",
)
KLEIN = PictureFamily(
    "flux2-klein-4b",
    "FLUX.2-klein-4B",
    "black-forest-labs/FLUX.2-klein-4B",
    "mflux.models.flux2.variants.txt2img.flux2_klein.Flux2Klein",
    "flux2_klein_4b",
    "native",
    4,
    16,
    "mflux/models/flux2/variants/edit/flux2_klein_edit.py:generate_image; README.md",
    references=4,  # server bound; upstream accepts a list without imposing a count
    disk_bytes_4=4619704206,
    disk_bytes_8=8569657503,
    encoding_method="_encode_prompt_pair",
    reference_model_class="mflux.models.flux2.variants.edit.flux2_klein_edit.Flux2KleinEdit",
    pipeline_kind="flux2",
    latent_channels=32,
    max_side=2048,
    # q4 checkpoint, mflux 0.24 native graph: max(peak-active_before, peak-weights).
    # Reference points use 4 x 1024px (upstream caps EACH reference at 1024**2).
    # gpuq 1230-161417-00-codex180-refmatrix independently varied count (1/2/4)
    # and reference side (512/1024): both affect the peak. All edits reserve the
    # maximum four-reference envelope, including smaller/fewer references.
    # No area extrapolation: reserve the next measured output/count envelope +10%.
    workspace=(
        PictureWorkspace(
            512, 0, 1177193964, "gpuq 1229-084311-00-codex180-ws-klein512"
        ),
        PictureWorkspace(
            512, 4, 10838506316, "gpuq 1229-084311-00-codex180-ws-klein512"
        ),
        PictureWorkspace(1024, 0, 1457074264, "gpuq 1229-164848-00-lead180-klein1024b"),
        PictureWorkspace(
            1024, 4, 10838506316, "gpuq 1229-164848-00-lead180-klein1024b"
        ),
        PictureWorkspace(
            2048, 0, 5391218988, "gpuq 1230-161427-00-codex180-ws-klein2048"
        ),
        PictureWorkspace(
            2048,
            4,
            10838506460,
            "gpuq 1230-161427-00-codex180-ws-klein2048; maximum with 1230-161417-00-codex180-refmatrix",
        ),
    ),
)
SEEDVR2 = PictureFamily(
    "seedvr2-3b",
    "SeedVR2-3B",
    "numz/SeedVR2_comfyUI",
    "mflux.models.seedvr2.variants.upscale.seedvr2.SeedVR2",
    "seedvr2_3b",
    "native",
    1,
    2,
    "mflux/models/seedvr2/variants/upscale/seedvr2.py:generate_image; README.md",
    references=1,
    minimum_references=1,
    reference_argument="image_path",
    operation="upscale",
    components=("transformer", "vae"),
    tokenizer=None,
    flat_weights=("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors"),
    # Original 3B/FP16 VAE; inputs resize to the output before VAE encoding.
    # Max of peak above active baseline / counted parameters (which overcounts aliases).
    # Native decode fits at this measured max_side; no Z/Qwen VAE walker is applied.
    max_side=2048,
    workspace=(
        PictureWorkspace(
            1024, 1, 2742308954, "gpuq 1229-084313-00-codex180-ws-seed1024"
        ),
        PictureWorkspace(2048, 1, 3698292000, "gpuq 1229-164855-00-lead180-seed2048b"),
    ),
)
QWEN_EDIT = PictureFamily(
    "qwen-image-edit-2511",
    "Qwen-Image-Edit-2511",
    "Qwen/Qwen-Image-Edit-2511",
    "mflux.models.qwen.variants.edit.qwen_image_edit.QwenImageEdit",
    "qwen_image_edit_2511",
    "native",
    20,
    16,
    "mflux/cli/defaults/defaults.py MODEL_INFERENCE_STEPS (20), GUIDANCE_SCALE_KONTEXT (2.5)",
    references=3,
    minimum_references=1,
    guidance=True,
    negative_prompt=True,
    guidance_default=2.5,
    disk_bytes_4=28958989673,
    disk_bytes_8=37472705986,
    encoding_method="_encode_prompts_with_images",
    pipeline_kind="qwen_image",
)
MING = PictureFamily(
    "ming-image-design",
    "Ming-Image-0.1-Design",
    "inclusionAI/Ming-Image-0.1-Design",
    "mflux.models.ming_image.variants.ming_image.MingImage",
    "ming_image_design",
    "native",
    12,
    16,
    "mflux/models/ming_image/README.md; variants/ming_image.py:generate_image",
    transparency=True,
    guidance=True,
    encoding_method="encode_prompt",
    components=("mllm", "connector", "mlp", "transformer", "vae"),
    tokenizer="mllm",
)

FAMILIES = {
    f.key: f
    for f in (Z_TURBO, Z_BASE, QWEN21, QWEN21_TURBO, KLEIN, SEEDVR2, QWEN_EDIT, MING)
}


def _checkpoint_name(root: Path) -> str:
    # HF snapshots have opaque hash basenames. Their repository directory is the
    # authoritative name; no network/cache lookup or credential read is needed.
    name = root.name
    if root.parent.name == "snapshots" and root.parent.parent.name.startswith(
        "models--"
    ):
        name = root.parent.parent.name.split("--")[-1]
    return name.lower().replace("_", "-")


def known_picture_name(model_path: str | Path) -> bool:
    """A known image family with an undeclared variant must never fall through to Z-Image."""
    name = _checkpoint_name(Path(model_path)).replace("mflux", "")
    return any(
        marker in name
        for marker in ("flux", "klein", "qwen-image", "seedvr2", "ming-image")
    )


def family_for_path(model_path: str | Path) -> PictureFamily | None:
    """Identify the supported variant, refusing to guess a 9B/base Klein is the 4B distilled one.

    An optional ``yunshu_image_family`` in model_index.json identifies renamed mflux-save
    folders (the upstream saver writes only components, with no pipeline index).
    """
    root = Path(model_path)
    try:
        index = json.loads((root / "model_index.json").read_text())
    except (OSError, ValueError):
        index = {}
    if not isinstance(index, dict):
        index = {}
    if "yunshu_image_family" in index:
        key = index["yunshu_image_family"]
        if not isinstance(key, str) or key not in FAMILIES:
            raise ValueError(f"yunshu_image_family: unknown family {key!r}")
        return FAMILIES[key]
    if index.get("_class_name") == "QwenImage21Pipeline":
        return QWEN21_TURBO if "sample_sigmas" in index else QWEN21
    name = _checkpoint_name(root)
    if index.get("_class_name") == "ZImagePipeline":
        return Z_TURBO if "turbo" in name else Z_BASE
    if (
        "klein" in name
        and "4b" in name
        and "base" not in name
        and (
            any(marker in name for marker in ("flux2", "flux.2", "flux-2"))
            or name.startswith("klein-")
        )
    ):
        return KLEIN
    if "seedvr2" in name and "7b" not in name:
        return SEEDVR2
    if "qwen-image-edit-2511" in name:
        return QWEN_EDIT
    if (
        "ming-image-design" in name
        or "ming-image-0.1-design" in name
        or name.startswith("ming-image-q")
    ):
        return MING
    if "z-image" in name or "zimage" in name:
        return Z_TURBO if "turbo" in name else Z_BASE
    return None
