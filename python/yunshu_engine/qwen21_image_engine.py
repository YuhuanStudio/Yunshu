from __future__ import annotations

"""Qwen-Image-2.1 and -2.1-Turbo image engine: text-to-image, reference edits (up to 10 images), RGBA output,
mask inpainting, img2img strength, negative prompt and guidance (not Turbo), inline and loaded LoRA / LoKr.

Backend decision (SPEC-37, ``docs/IMAGE.md``): the model code is upstream's, not ours. mflux
(``mflux.models.qwen21``, an optional ``imagegen`` extra) owns the 7.1B block-causal transformer, the 64-channel
RGBA VAE and the Qwen3-VL text/vision encoder; this module only drives it. What we add is the part mflux does not
have: one engine task per denoise step (``run_stepped``), so a decode round of the main LLM runs between two steps,
cancellation at a step boundary, the engine lifecycle (load / release / memory ledger) and the HTTP contract.

Stepping without forking mflux: ``QwenImage21Edit.generate_image`` runs inside a greenlet and its in-loop callback
switches back to the driver after every step. The arithmetic is exactly mflux's own call (same code path, same
seed), so a fixed-seed image is bit-identical to ``mflux-generate-qwen-2.1-edit``.
"""

import contextlib
import io
import logging
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from yunshu_common.extras import install_hint

from . import mflux_layer
from .active_tracking import tracks_active
from .diffusion_adapters import (
    model_file_dirs,
    resolve_controlnet_file,
    resolve_lora_file,
)
from .diffusion_features import parse_lora_tags
from .exceptions import ModelLoadError
from .image_engine import (
    ImageGenEngine,
    _seed_or_random,
    picture_steps,
    quantize_stats,
    say_bits_what_runs,
)
from .image_metadata import recipe_of
from .types import EngineConfig

logger = logging.getLogger(__name__)

QWEN21_PIPELINE_CLASS = "QwenImage21Pipeline"
MAX_REFERENCES = 10
DEFAULT_STEPS = 40
TURBO_STEPS = 8
#: guidance for a negative prompt sent without ``guidance_scale`` (the value the model card uses for CFG)
DEFAULT_GUIDANCE = 4.0
RGBA_PROMPT_PREFIX = (
    "This is an RGBA image with transparency. {prompt} "
    "The image has alpha channel and the background is transparent."
)
LICENSE_NOTE = (
    "Qwen-Image-2.1 is under the Qwen Research License: personal and research use; commercial use needs a "
    "separate licence from Alibaba."
)


def is_qwen21_checkpoint(model_path: str | Path) -> bool:
    """True for a diffusers-layout Qwen-Image-2.1 checkpoint (``model_index.json`` names ``QwenImage21Pipeline``)."""
    import json

    index = Path(model_path) / "model_index.json"
    try:
        return bool(
            json.loads(index.read_text()).get("_class_name") == QWEN21_PIPELINE_CLASS
        )
    except (OSError, ValueError):
        return False


def is_qwen21_turbo(model_path: str | Path) -> bool:
    """The Turbo checkpoint saves its 8 sigma nodes as ``sample_sigmas`` in ``model_index.json``."""
    import json

    try:
        return "sample_sigmas" in json.loads(
            (Path(model_path) / "model_index.json").read_text()
        )
    except (OSError, ValueError):
        return False


def guidance_args(
    guidance_scale: float | None, negative_prompt: str | None
) -> dict[str, Any]:
    """mflux's ``guidance`` / ``negative_prompt`` for one request; {} when it runs without guidance."""
    guidance = float(guidance_scale or 0.0)
    if guidance == 0.0:
        guidance = DEFAULT_GUIDANCE if negative_prompt else 1.0
    if guidance < 1:
        raise ValueError(f"guidance_scale must be at least 1, got {guidance_scale}")
    if guidance == 1:
        if negative_prompt:
            raise ValueError("negative_prompt needs guidance_scale above 1")
        return {}
    return {"guidance": guidance, "negative_prompt": negative_prompt or ""}


def mask_from_alpha(mask: bytes) -> Any:
    """OpenAI's mask (transparent = edit) as mflux's (white = repaint)."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(mask)) as im:
        im = ImageOps.exif_transpose(im)
        if "A" not in im.getbands() and "transparency" not in im.info:
            raise ValueError(
                "mask needs transparency: its transparent areas are the ones to edit"
            )
        return ImageOps.invert(im.convert("RGBA").getchannel("A"))


def share_components(base: Any, cls: type) -> Any:
    """An instance of ``cls`` (an mflux model class) over every component and attribute ``base`` holds. Key by key:
    ``Module.update`` refuses what is not a parameter (the prompt cache)."""
    return mflux_layer.shared_model(base, cls)


def drive_stepped(
    call: Callable[[], Any],
    register: Callable[[Any], None],
    unregister: Callable[[Any], None],
    on_step: Callable[[int, Any], None] | None = None,
):
    """Generator that runs ``call()`` in a greenlet and yields once per denoise step (the value is the step index).

    ``register`` / ``unregister`` attach / detach an mflux in-loop callback object whose ``call_in_loop`` switches
    back to this driver. The generator's return value is ``call()``'s. Closing it before the end unwinds the
    greenlet on this thread (its ``finally`` blocks run), so cancelling leaves no half-run model call behind."""
    from greenlet import getcurrent, greenlet

    class _Pause:
        def call_in_loop(self, t, latents=None, **_kw):
            if on_step is not None:
                if latents is not None:
                    mx.eval(latents)
                on_step(t, latents)
            getcurrent().parent.switch(t)

    pause = _Pause()
    worker = greenlet(call)
    register(pause)
    try:
        out = worker.switch()
        while not worker.dead:
            yield out
            out = worker.switch()
        return out
    finally:
        unregister(pause)
        if not worker.dead:
            with contextlib.suppress(
                BaseException
            ):  # the unwind is the point; its exception is the cancel itself
                worker.throw(_stop_exception()("cancelled"))


def _stop_exception() -> type[BaseException]:
    try:
        from mflux.utils.exceptions import StopImageGenerationException
    except ImportError:  # a driver test without mflux
        return RuntimeError
    return cast("type[BaseException]", StopImageGenerationException)


def _load_reference_images(blobs: list[bytes]) -> list[Any]:
    from PIL import Image, ImageOps

    images = []
    for blob in blobs:
        with Image.open(io.BytesIO(blob)) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGBA"))
    return images


def encode_png(
    image: Any, *, transparent: bool, recipe: dict[str, Any] | None = None
) -> bytes:
    """PNG bytes of a generated image: RGBA kept when ``transparent`` is asked for, else flattened onto white (the
    model's alpha is ~255 for an opaque prompt, so this only drops a constant channel). ``recipe`` is written into the
    file when there is one (off by default: ``image_metadata``)."""
    from PIL import Image

    from .image_metadata import png_info

    rgba = image.convert("RGBA")
    if not transparent:
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        rgba = flat
    buf = io.BytesIO()
    rgba.save(buf, format="PNG", pnginfo=png_info(recipe))
    return buf.getvalue()


class Qwen21ImageEngine(ImageGenEngine):
    """``ImageGenEngine`` interface over mflux's Qwen-Image-2.1 (none of the Z-Image weights)."""

    modality = "image"
    default_steps = DEFAULT_STEPS
    supports_mask = True
    supports_transparency = True
    max_references = MAX_REFERENCES
    edit_mode = "instruction"
    supports_control = True
    supports_lora = True
    control_family = "qwen"
    supports_streaming = True
    supports_guidance = True
    supports_negative_prompt = True
    supports_prompt_enhancement = True

    def __init__(
        self,
        model_path: str,
        config: EngineConfig | None = None,
        *,
        quantize: int | None = None,
    ) -> None:
        super().__init__(model_path, config)
        self._model: Any = None
        self._controlled: Any = None  # the same weights with the ControlNet branch beside them (built on first use)
        self._quantize = quantize
        self.turbo = is_qwen21_turbo(model_path)
        from .arch.formats.picture_families import QWEN21, QWEN21_TURBO

        self._family = QWEN21_TURBO if self.turbo else QWEN21
        self._family.configure(self)
        self._loaded_loras: list[
            tuple[str, float]
        ] = []  # load_lora_adapter: applied to every picture

    # -- lifecycle -------------------------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        if not is_qwen21_checkpoint(self._model_path):
            raise ModelLoadError(
                f"'{self._model_path}' is not a Qwen-Image-2.1 checkpoint (model_index.json _class_name "
                f"{QWEN21_PIPELINE_CLASS}).",
                model_name=Path(self._model_path).name,
            )
        logger.info(
            "Loading Qwen-Image-2.1 (%s), quantize=%s. %s",
            self._model_path,
            self._quantize,
            LICENSE_NOTE,
        )
        try:
            self._model = self._family.load(self._model_path, self._quantize)
        except ImportError as exc:
            raise ModelLoadError(
                "Qwen-Image-2.1 needs the mflux package. Install the extra: "
                + install_hint("imagegen"),
                model_name=Path(self._model_path).name,
            ) from exc
        # mflux maps the weights lazily: read them now, so the first request is not one 15-20 s engine task that
        # stalls the main LLM's decode rounds while the checkpoint is paged in.
        mx.eval(self._model.parameters())
        say_bits_what_runs(Path(self._model_path).name, self._quantize, self._model)

    def _release(self) -> None:
        self._model = None
        self._controlled = None

    def _controlnet_model(self) -> Any:
        """mflux's ControlNet class over the loaded components (no second copy of them); only the branch is read."""
        if self._controlled is not None:
            return self._controlled
        from mflux.models.qwen21.qwen_image21_initializer import QwenImage21Initializer
        from mflux.models.qwen21.variants.controlnet.qwen_image21_controlnet_transformer import (
            QwenImage21ControlNet,
        )
        from mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet import (
            QwenImage21Controlnet,
        )

        dirs = model_file_dirs(self._model_path, "controlnet", "ControlNet")
        path = resolve_controlnet_file(dirs, "qwen")
        base = self._model
        model = share_components(base, QwenImage21Controlnet)
        model.controlnet = QwenImage21ControlNet(
            model._component_configs["transformer"]
        )
        QwenImage21Initializer._load_original_controlnet(model, str(path))
        mx.eval(model.controlnet.parameters())
        self._controlled = model
        return model

    def _release_idle(self) -> int:
        return 0

    def workspace_bytes(self, entry: str, params: dict) -> int:
        return 0  # not measured for this family: the ledger falls back to its no-estimate path

    def get_stats(self) -> dict:
        return {
            "model": self.model_name,
            "family": "qwen-image-2.1",
            **quantize_stats(self._quantize, self._model),
        }

    # -- generation ------------------------------------------------------------------------------------------

    def _steps(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        seed: int,
        references: list[Any],
        transparent: bool,
        loras: list[tuple[str, float]],
        extra: dict[str, Any],
        recipe: dict[str, Any] | None = None,
        on_step: Callable[[int, Any], None] | None = None,
    ) -> Generator[int, None, bytes]:
        model = self._model
        if model is None:
            raise RuntimeError("Engine not started")
        if transparent:
            prompt = RGBA_PROMPT_PREFIX.format(prompt=prompt.strip())

        control = extra.pop("control", None)
        controlled = self._controlnet_model() if control is not None else None

        def _call():
            if controlled is not None:
                return controlled.generate_image(
                    seed=seed,
                    prompt=prompt,
                    controlnet_image_path=control[0],
                    controlnet_strength=control[1],
                    num_inference_steps=num_inference_steps,
                    height=height,
                    width=width,
                    **extra,
                )
            return model.generate_image(
                seed=seed,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                height=height,
                width=width,
                image_paths=references or None,
                **extra,
            )

        registry = (controlled or model).callbacks

        def _unregister(
            cb,
        ):  # CallbackRegistry has no unregister: drop it from the in-loop list
            if cb in registry.in_loop:
                registry.in_loop.remove(cb)

        restore = None
        if loras:
            from mflux.models.qwen21.weights.qwen21_lora_mapping import (
                Qwen21LoRAMapping,
            )

            restore = mflux_layer.apply_adapters(
                model.transformer, Qwen21LoRAMapping.get_mapping(), loras
            )
        # a long step pauses between its blocks; mflux evaluates them one by one, with ControlNet out of its
        # own loop over the same lists
        modules = [model.transformer]
        if controlled is not None:
            modules.append(controlled.controlnet)
        pauses = (
            mflux_layer.pausing_blocks(*modules)
            if height * width > mflux_layer.SLICE_ABOVE_PIXELS
            else contextlib.nullcontext()
        )
        try:
            # the decode in parts above a megapixel: whole, 2048 px peaked at 98 GB and held a chat for 8 s
            with (
                pauses,
                mflux_layer.large_decode(controlled or model, width, height),
                mflux_layer.prompt_reply_slices(model)
                if extra.get("enhance_prompt")
                else contextlib.nullcontext(),
            ):
                generated = yield from drive_stepped(
                    _call, registry.register, _unregister, on_step
                )
        finally:
            if restore is not None:
                restore()
        if recipe is not None and extra.get("enhance_prompt"):
            recipe = recipe | {
                "original_prompt": recipe["prompt"],
                "prompt": generated.prompt,
            }
        png: bytes = encode_png(generated.image, transparent=transparent, recipe=recipe)
        return png

    def _validate(self, width: int, height: int, steps: int) -> None:
        if width < 64 or height < 64 or width > self.max_side or height > self.max_side:
            raise ValueError(
                f"Qwen-Image-2.1 draws sides of 64 to {self.max_side} px, got {width}x{height}"
            )
        if width % 32 or height % 32:
            raise ValueError(
                f"Qwen-Image-2.1 dimensions must be multiples of 32, got {width}x{height}"
            )
        if steps < 1 or steps > 100:
            raise ValueError(f"num_inference_steps must be 1..100, got {steps}")

    @tracks_active
    async def generate_image(  # type: ignore[override]
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> bytes:
        """Text-to-image (or, with ``images=[bytes, ...]``, an edit). ``background='transparent'`` returns RGBA."""
        if self._model is None:
            raise RuntimeError("Engine not started")
        images: list[bytes] = list(kwargs.get("images") or [])
        if len(images) > MAX_REFERENCES:
            raise ValueError(
                f"Qwen-Image-2.1 supports at most {MAX_REFERENCES} reference images."
            )
        steps = int(num_inference_steps or self.default_steps)
        self._validate(width, height, steps)
        extra: dict[str, Any] = {}
        if kwargs.get("enhance_prompt"):
            if not getattr(
                getattr(self._model, "text_encoder", None), "has_generation_head", True
            ):
                raise ValueError(
                    "enhance_prompt: this saved encoder has no generation head; re-save from the original weights"
                )
            extra["enhance_prompt"] = True
        if self.turbo:
            if negative_prompt or (guidance_scale or 0) > 1:
                raise ValueError(
                    "Qwen-Image-2.1-Turbo runs without guidance: omit guidance_scale and negative_prompt"
                )
        else:
            extra |= guidance_args(guidance_scale, negative_prompt)
        mask = kwargs.get("mask")
        strength = kwargs.get("strength")
        if (mask is not None or strength is not None) and not images:
            raise ValueError("mask and denoise_strength need a source image")
        if mask is not None:
            if len(images) > 1:
                raise ValueError("mask edits one image: send no reference images")
            extra["mask_image"] = mask_from_alpha(mask)
        if strength is not None:
            if not 0 < strength <= 1:
                raise ValueError(f"denoise_strength must be in (0, 1], got {strength}")
            extra["strength"] = float(strength)
        control = kwargs.get("control_image")
        if control is not None:
            if kwargs.get("enhance_prompt"):
                raise ValueError("enhance_prompt: not supported with control_image")
            if images:
                raise ValueError(
                    "control_image guides text-to-image: send no reference images"
                )
            extra["control"] = (
                _load_reference_images([control])[0],
                float(kwargs.get("control_scale", 0.8)),
            )
        prompt, tags = parse_lora_tags(prompt)
        dirs = (
            model_file_dirs(self._model_path, "loras", "lora", "Lora") if tags else []
        )
        loras = self._loaded_loras + [
            (str(resolve_lora_file(name, dirs)), weight) for name, weight in tags
        ]
        transparent = kwargs.get("background") == "transparent"
        # drawn once: the recipe and the picture must name the same seed
        seed = _seed_or_random(seed)
        recipe = (
            recipe_of(
                prompt=prompt,
                negative_prompt=extra.get("negative_prompt"),
                seed=seed,
                steps=steps,
                guidance=extra.get("guidance"),
                width=width,
                height=height,
                model=self.model_name,
                loras=loras,
            )
            if self._embed_asked(kwargs)
            else None
        )
        refs = _load_reference_images(images)
        cancel_event = kwargs.get("cancel_event")
        t0 = time.monotonic()

        from .engine_work import run_stepped

        # one picture at a time: a request's LoRA is wrapped into the shared transformer for all of its steps
        on_step = kwargs.get("on_step")
        async with self._picture_lock:
            png: bytes = await run_stepped(
                self,
                lambda: picture_steps(
                    self._steps(
                        prompt=prompt,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        seed=seed,
                        references=refs,
                        transparent=transparent,
                        loras=loras,
                        extra=extra,
                        recipe=recipe,
                        **({"on_step": on_step} if on_step is not None else {}),
                    )
                ),
                cancel_event=cancel_event,
            )
        logger.info(
            "Qwen-Image-2.1: %.2fs, %d bytes, %d refs",
            time.monotonic() - t0,
            len(png),
            len(refs),
        )
        return png

    async def generate(  # type: ignore[override]
        self,
        prompt: str = "",
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        image: bytes | None = None,
        denoise_strength: float | None = None,
        **kwargs,
    ) -> list[bytes]:
        """``/v1/images/edits``: ``image`` (and ``images``) are reference images, edited by the prompt."""
        refs = list(kwargs.pop("images", None) or [])
        if image is not None:
            refs.insert(0, image)
        png = await self.generate_image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            mask=kwargs.get("mask"),
            strength=denoise_strength,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            images=refs,
            background=kwargs.get("background"),
            cancel_event=kwargs.get("cancel_event"),
            enhance_prompt=kwargs.get("enhance_prompt", False),
            embed_metadata=kwargs.get("embed_metadata"),
        )
        return [png]

    async def generate_controlled_image(  # type: ignore[override]
        self,
        prompt: str,
        control_image: bytes,
        *,
        control_scale: float = 0.8,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> bytes:
        """Text-to-image steered by a control image (canny, depth, pose, ...; the Fun ControlNet-Union weights)."""
        png: bytes = await self.generate_image(
            prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            control_image=control_image,
            control_scale=control_scale,
            **kwargs,
        )
        return png

    async def generate_image_stream(
        self, *a, preview_interval=0, cancel_event=None, **kw
    ):  # type: ignore[override]
        from .image_stream import picture_stream

        total = int(kw.get("num_inference_steps") or self.default_steps)
        width, height = kw.get("width", 1024), kw.get("height", 1024)

        async def produce(on_step):
            return await self.generate_image(
                *a, **kw, cancel_event=cancel_event, on_step=on_step
            )

        def preview(latents):
            from mflux.models.common.vae.vae_util import VAEUtil
            from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import (
                QwenImage21LatentCreator,
            )
            from mflux.utils.image_util import ImageUtil

            unpacked = QwenImage21LatentCreator.unpack_latents(
                latents, height, width
            ).astype(mx.float32)
            decoded = VAEUtil.decode(
                self._model.vae, unpacked, self._model.tiling_config
            )
            mx.eval(decoded)
            return encode_png(
                ImageUtil.to_pil(decoded),
                transparent=kw.get("background") == "transparent",
            )

        async for event in picture_stream(
            produce, preview, total, preview_interval, cancel_event
        ):
            yield event

    async def inpaint(self, *a, **kw):  # type: ignore[override]
        raise NotImplementedError(
            "Qwen-Image-2.1 inpaints through images/edits with a mask."
        )

    def load_lora_adapter(self, adapter_path: str, scale: float = 1.0) -> bool:
        """Apply a LoRA / LoKr ``.safetensors`` file to every following picture at ``scale`` (its keys are checked by
        the first).

        There is no ``rank`` here: a file-based adapter carries its own rank in the shapes it stores, and nothing that
        is read later can be told to use another. The argument was accepted and dropped, so a caller who asked for a
        strength got 1.0 and no way to see it."""
        if not Path(adapter_path).is_file():
            return False
        self._loaded_loras = [(adapter_path, float(scale))]
        return True

    def unload_lora_adapter(self) -> bool:
        had = bool(self._loaded_loras)
        self._loaded_loras = []
        return had
