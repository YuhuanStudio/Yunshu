"""Z-Image engine: text to picture, picture to picture, mask inpainting, ControlNet, LoRA / LoKr, previews.

The model code is mflux's (``mflux.models.z_image``, the ``imagegen`` extra); this module is what a server needs around
it, through ``mflux_layer``: a picture is one engine task per part (text encoding, each denoise step, the VAE), so a
decode round of the chat model runs in between; files are found in the models directory or refused; adapters and the
ControlNet branch stay loaded for the next request that asks for them.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import queue
import secrets
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from yunshu_common.extras import install_hint

from .active_tracking import tracks_active, tracks_active_gen
from .diffusion_adapters import (
    model_file_dirs,
    resolve_controlnet_file,
    resolve_lora_file,
)
from .diffusion_features import parse_lora_tags
from .exceptions import ModelLoadError
from .modality_engine import ModalityEngine
from .model_offer import REASONS, packed_by_yunshu
from .serving.one_at_a_time import OneAtATime
from .types import EngineConfig

logger = logging.getLogger(__name__)

#: MLX buffer cache kept while a picture step runs: freed work buffers past this go back to the system
PICTURE_CACHE_LIMIT = 2 << 30


def preview_due(step: int, total: int, interval: int) -> bool:
    """Whether the streaming generator decodes a preview after ``step`` of ``total``: every ``interval``
    steps and always on the last one; never when ``interval`` is 0 or less."""
    if interval <= 0:
        return False
    return step == total or step % interval == 0


def _seed_or_random(seed: int | None) -> int:
    """The caller's seed (0 included), else a fresh random one: an unseeded request must not return the same image
    every time."""
    return seed if seed is not None else secrets.randbits(31)


def picture_steps(steps):
    """The shared layer every picture runs through (all models, all routes): ``steps`` with a bounded MLX buffer cache,
    the cache emptied between two steps, and the picture's peak written to the log. Without it what a step frees
    (text encoder and VAE work buffers above all) stays in the process: 72 GB held for 26 GB in use."""
    mx.reset_peak_memory()
    try:
        while True:
            previous = mx.set_cache_limit(PICTURE_CACHE_LIMIT)
            try:
                value = next(steps)
            except StopIteration as stop:
                return stop.value
            finally:
                mx.set_cache_limit(previous)
            mx.clear_cache()
            yield value
    finally:
        steps.close()
        logger.info(
            "picture: MLX peak %.1f GB, %.1f GB in use after it (whole process)",
            mx.get_peak_memory() / 1e9,
            mx.get_active_memory() / 1e9,
        )
        mx.clear_cache()


def put_terminal(q, item) -> None:
    """Put the stream's terminal event without ever waiting on the consumer (this runs on the MLX thread).

    The queue holds droppable preview frames; when it is full, the oldest frame makes room."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                q.get_nowait()


def png_bytes(picture: Any, recipe: dict[str, Any] | None = None) -> bytes:
    """The picture as PNG, with ``recipe`` written into it when there is one (off by default: see
    ``image_metadata``). One pass either way — the chunks ride along with the encode, so nothing is re-encoded."""
    from .image_metadata import png_info

    buf = io.BytesIO()
    picture.convert("RGB").save(buf, format="PNG", pnginfo=png_info(recipe))
    return buf.getvalue()


def picture_of(data: bytes) -> Any:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def repaint_mask(data: bytes) -> Any:
    """OpenAI's mask (transparent = edit, partly transparent blends) as L, 255 = paint anew. ValueError without
    transparency."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        if "A" not in im.getbands() and "transparency" not in im.info:
            raise ValueError(
                "mask needs an alpha channel: its transparent areas are the ones to edit (a PNG with transparency)"
            )
        return ImageOps.invert(im.convert("RGBA").getchannel("A"))


_DTYPE_BITS = {"bfloat16": 16, "float16": 16, "float32": 32, "float64": 64}


def _leaf_bits(leaf: Any) -> int | None:
    """The bit width one leaf module runs at: the bits a quantized leaf carries, else the width of its dtype."""
    bits = getattr(leaf, "bits", None)
    if isinstance(bits, int):
        return bits
    dtype = getattr(getattr(leaf, "weight", None), "dtype", None)
    if dtype is None:
        return None
    # str(mx.float32) is "mlx.core.float32", not "float32"
    return _DTYPE_BITS.get(str(dtype).rsplit(".", 1)[-1])


def _widths_label(widths: dict[int, int]) -> str:
    return "/".join(f"{bits} bits" for bits in sorted(widths))


def bits_each_part_runs_at(model: Any) -> dict[str, dict[int, int]]:
    """What each part of a loaded picture model really runs at, read off the modules mflux built:
    ``{part: {bits: leaves}}``, the part being the model's own top-level attribute (``vae``, ``transformer``,
    ``text_encoder``).

    ``model.bits`` is not this. It is the level mflux's *resolution* settled on, and that resolution reads the
    stored level off the **first** component whose file carries quantization metadata
    (``weight_loader.WeightLoader.load`` keeps the first one it sees and applies it to the whole model). On a
    mixed checkpoint — an 8-bit VAE beside a full-precision transformer — it therefore names a width the
    transformer does not run at, and the stored predicate quantizes nothing there because those files hold no
    scales. The modules do not guess: a quantized leaf carries its bits, an unquantized one its dtype.
    """
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return {}
    parts: dict[str, dict[int, int]] = {}
    for path, module in named_modules():
        part = path.split(".", 1)[0] if path else ""
        if not part:
            continue  # the model itself: no weights of its own to read
        bits = _leaf_bits(module)
        if bits is None:
            continue  # an intermediate container: nothing to weight
        widths = parts.setdefault(part, {})
        widths[bits] = widths.get(bits, 0) + 1
    return parts


def say_bits_what_runs(name: str, asked: int | None, model: Any) -> None:
    """What the weights really run at, said out loud. Three numbers, and only the last is a measurement: what was
    asked (``YUNSHU_IMAGE_QUANTIZE``, or the checkpoint's own ``model_settings.json``), what mflux's resolution
    settled on (``model.bits``), and what each part's modules run at (``bits_each_part_runs_at``)."""
    parts = bits_each_part_runs_at(model)
    claimed = getattr(model, "bits", None)
    if not parts:
        if claimed:
            logger.info(
                "%s: runs at %d bits, the number mflux reports; the model has no leaves here to read",
                name,
                claimed,
            )
        else:
            logger.info(
                "%s: the model reports no bit width, so %s is what was asked, not what runs",
                name,
                asked if asked else "nothing",
            )
        return

    ran = "; ".join(
        f"{part}: {_widths_label(widths)}" for part, widths in sorted(parts.items())
    )
    if not asked:
        logger.info(
            "%s: runs at %s, the checkpoint's own; nothing was asked for smaller",
            name,
            ran,
        )
        return
    off = [
        f"{part} runs at {_widths_label(parts[part])}"
        for part in sorted(parts)
        if asked not in parts[part]
    ]
    if not off:
        # WeightApplier._quantize with no stored level: the file is read at its own width and made smaller after,
        # so a load peaks at the file's width and what stays resident is the smaller one
        logger.info(
            "%s: every part runs at %d bits as asked (%s); mflux read the file at its own width and made it "
            "smaller after, so the load peaked at that width",
            name,
            asked,
            ran,
        )
        return
    logger.warning(
        "%s: asked for %d bits, but %s — mflux keeps what each file carries, so the request did not reach them. "
        "mflux's own report is %s, the level it settled on and not a measurement of every part",
        name,
        asked,
        "; ".join(off),
        claimed if claimed is not None else "none",
    )


def quantize_stats(asked: int | None, model: Any) -> dict:
    """The ``quantize`` field of a picture engine's stats: what the weights **run** at, read off the modules and not
    off the request (``bits_each_part_runs_at``). One number when every part is that width, else each part by name
    (a list when one part is quantized inside itself). A part count is a measurement, so nothing is measured before
    a load and the field is then ``None``; with no leaves to read, mflux's own ``model.bits`` is all there is.

    ``quantize_asked`` comes beside it only when the two differ: a person who asked for 8 of a file that was made at
    4 reads their 4 and sees the 8 they asked for, so a request that reached nothing is visible instead of hidden
    behind one wrong number."""
    parts = bits_each_part_runs_at(model)
    ran: int | list[int] | dict[str, int | list[int]] | None
    if parts:
        widths = {bits for group in parts.values() for bits in group}
        if len(widths) == 1:
            ran = next(iter(widths))
        else:
            ran = {
                part: (sorted(group)[0] if len(group) == 1 else sorted(group))
                for part, group in sorted(parts.items())
            }
    else:
        ran = getattr(model, "bits", None)
    stats: dict[str, object] = {"quantize": ran}
    if asked is not None and asked != ran:
        stats["quantize_asked"] = asked
    return stats


class ImageGenEngine(ModalityEngine):
    """Z-Image on mflux's model code."""

    modality = "image"
    #: ``/v1/images/edits`` takes a ``mask``
    supports_mask = True
    #: background="transparent" gives an alpha channel
    supports_transparency = False
    #: pictures an edit takes
    max_references = 1
    #: what ``/v1/images/edits`` does with the prompt: "image_to_image" redraws the source (``denoise_strength``), it
    #: does not follow an instruction; "instruction" edits what the prompt says
    edit_mode = "image_to_image"
    supports_control = True
    supports_lora = True
    supports_streaming = True
    #: classifier-free guidance and a negative prompt change the picture
    supports_guidance = False
    #: denoise steps a request without ``num_inference_steps`` gets (Z-Image Turbo: 4; Qwen-Image-2.1: 40, Turbo 8)
    default_steps = 4
    #: the largest side with a good picture: the model card's 512 x 512 to 2048 x 2048 (far beyond, mostly noise)
    max_side = 2048
    turbo = True
    #: which family's ControlNet weights (the file name says it)
    control_family = "z-image"

    def __init__(
        self,
        model_path: str,
        config: EngineConfig | None = None,
        *,
        quantize: int | None = None,
    ) -> None:
        super().__init__(model_path)
        self.turbo = "turbo" in Path(model_path).name.lower()
        #: bits the weights are quantized to as they load (None/0: the checkpoint's own). LOSSY, off by default
        self._quantize = int(quantize) if quantize else None
        #: classifier-free guidance and a negative prompt change the picture
        self.supports_guidance = not self.turbo
        if not self.turbo:
            self.default_steps = 28
        self._model: Any = None
        self._controlled: Any = (
            None  # the same weights with the ControlNet branch, built on first use
        )
        self._adapters: list[
            tuple
        ] = []  # on the transformer now: (path, weight, mtime, size)
        self._restore_adapters: Callable[[], None] | None = None
        self._loaded_loras: list[
            tuple[str, float]
        ] = []  # load_lora_adapter: every picture

    # -- lifecycle -------------------------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        name = Path(self._model_path).name
        if packed_by_yunshu(self._model_path):
            raise ModelLoadError(
                f"'{name}' is {REASONS['former_packing']}.", model_name=name
            )
        try:
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.z_image.variants.z_image import ZImage
        except ImportError as exc:
            raise ModelLoadError(
                "Z-Image needs the mflux package. Install the extra: "
                + install_hint("imagegen"),
                model_name=name,
            ) from exc
        model = ZImage(
            model_path=self._model_path,
            model_config=ModelConfig.z_image_turbo()
            if self.turbo
            else ModelConfig.z_image(),
            quantize=self._quantize,
        )
        # mflux maps the weights lazily: read them now, not in the first request's engine task
        mx.eval(model.parameters())
        self._model = model
        say_bits_what_runs(name, self._quantize, model)

    def _release(self) -> None:
        self._model = self._controlled = None
        self._adapters, self._restore_adapters = [], None

    def _release_idle(self) -> int:
        """The ControlNet branch is read by the next controlled request: dropped when idle."""
        controlled, self._controlled = self._controlled, None
        if controlled is None:
            return 0
        from .idle_memory import model_parameter_bytes

        return model_parameter_bytes(controlled.controlnet)

    def resolve_model_id(self, model_id: str) -> bool:
        return model_id in {
            self.model_name,
            self._model_path,
            self.model_name.lower(),
            self._model_path.lower(),
        }

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """Text-to-image working set as measured by ``workspace_estimates``; with a source or a control picture the
        encoders are not measured: no estimate."""
        if entry in ("generate_controlled_image", "inpaint") or params.get("image"):
            return 0
        from .workspace_estimates import image_bytes

        return image_bytes(params.get("width") or 1024, params.get("height") or 1024)

    def get_stats(self) -> dict:
        return {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
            **quantize_stats(self._quantize, self._model),
        }

    # -- adapters --------------------------------------------------------------------------------------------

    def load_lora_adapter(self, adapter_path: str, scale: float = 1.0) -> bool:
        """Put a LoRA / LoKr ``.safetensors`` file on every following picture at ``scale`` (its keys are checked by
        the first).

        There is no ``rank`` here: a file-based adapter carries its own rank in the shapes it stores, and nothing that
        is read later can be told to use another. The argument was accepted and dropped, so a caller who asked for a
        strength got 1.0 and no way to see it."""
        if self._model is None or not Path(adapter_path).is_file():
            return False
        self._loaded_loras = [(str(adapter_path), float(scale))]
        return True

    def unload_lora_adapter(self) -> bool:
        had = bool(self._loaded_loras)
        self._loaded_loras = []
        return had

    def _requested_adapters(self, prompt: str) -> tuple[str, list[tuple[str, float]]]:
        """The prompt without its ``<lora:name:scale>`` tags and every file the picture needs; ValueError when a
        name is not found."""
        clean, tags = parse_lora_tags(prompt)
        dirs = (
            model_file_dirs(self._model_path, "loras", "lora", "Lora") if tags else []
        )
        return clean, self._loaded_loras + [
            (str(resolve_lora_file(n, dirs)), w) for n, w in tags
        ]

    def _put_on(self, files: list[tuple[str, float]]) -> Generator[str]:
        """Make the transformer wear exactly ``files``. What it wears stays for the next request that wants it (a file
        written again under its name is read again)."""
        wanted = [
            (path, weight, os.stat(path).st_mtime_ns, os.stat(path).st_size)
            for path, weight in files
        ]
        if wanted == self._adapters:
            return
        from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping

        from .mflux_layer import apply_adapters

        if self._restore_adapters is not None:
            self._restore_adapters()
            self._adapters, self._restore_adapters = [], None
        if files:
            restore = apply_adapters(
                self._model.transformer, ZImageLoRAMapping.get_mapping(), files
            )
            try:
                mx.eval(self._model.transformer.parameters())
            except BaseException:
                restore()  # not put on: the next request reads it again
                raise
            self._restore_adapters, self._adapters = restore, wanted
            yield "adapters"

    # -- the picture -----------------------------------------------------------------------------------------

    def _parts(
        self,
        *,
        prompt: str,
        files: list[tuple[str, float]],
        control: tuple[Any, float] | None = None,
        on_step: Callable[[int, Any], None] | None = None,
        recipe: dict[str, Any] | None = None,
        **kw: Any,
    ) -> Generator[Any, None, bytes]:
        from . import mflux_layer

        if self._model is None:
            raise RuntimeError("Engine not started")
        yield from self._put_on(files)
        if control is None:
            picture = yield from mflux_layer.zimage_steps(
                self._model, prompt=prompt, on_step=on_step, **kw
            )
        else:
            controlled = self._controlled
            if controlled is None:
                dirs = model_file_dirs(self._model_path, "controlnet", "ControlNet")
                controlled = mflux_layer.zimage_controlnet(
                    self._model, resolve_controlnet_file(dirs)
                )
                mx.eval(controlled.controlnet.parameters())
                self._controlled = controlled
                yield "controlnet"
            picture = yield from mflux_layer.zimage_control_steps(
                controlled,
                prompt=prompt,
                control=control[0],
                scale=control[1],
                on_step=on_step,
                **kw,
            )
        return png_bytes(picture, recipe)

    @property
    def _picture_lock(self) -> OneAtATime:
        """One picture at a time: the adapters are wrapped into the shared transformer for a whole picture, and a
        stepped picture lets another engine task in between two steps. The chat model still gets its turns."""
        lock = self.__dict__.get("_picture_lock_")
        if lock is None:
            lock = self.__dict__["_picture_lock_"] = OneAtATime()
        return lock

    async def _run(
        self, make_steps: Callable[[], Generator], cancel_event: Any = None
    ) -> bytes:
        from .engine_work import run_stepped

        async with self._picture_lock:
            return cast(
                bytes,
                await run_stepped(
                    self, lambda: picture_steps(make_steps()), cancel_event=cancel_event
                ),
            )

    def _request(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int,
        height: int,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        seed: int | None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        """The arguments every picture shares, checked before anything runs."""
        if self._model is None:
            raise RuntimeError("Engine not started")
        steps = int(num_inference_steps or self.default_steps)
        if width < 64 or height < 64 or width > self.max_side or height > self.max_side:
            raise ValueError(
                f"Z-Image draws sides of 64 to {self.max_side} px, got {width}x{height}"
            )
        if width % 16 or height % 16:
            raise ValueError(
                f"Z-Image dimensions must be multiples of 16, got {width}x{height}"
            )
        if not 1 <= steps <= 100:
            raise ValueError(f"num_inference_steps must be 1..100, got {steps}")
        guidance = float(guidance_scale or 0.0)
        if self.turbo and (negative_prompt or guidance > 1):
            raise ValueError(
                "Z-Image-Turbo runs without guidance: omit guidance_scale and negative_prompt"
            )
        clean, files = self._requested_adapters(prompt)
        out: dict[str, Any] = {
            "prompt": clean,
            "files": files,
            "width": width,
            "height": height,
            "steps": steps,
            "seed": _seed_or_random(seed),
        }
        if not self.turbo:
            out |= {
                "guidance": guidance or 4.0,
                "negative_prompt": negative_prompt or None,
            }
        return out

    def _embed_asked(self, kwargs: dict[str, Any]) -> bool:
        """Whether this picture carries its recipe: ``embed_metadata`` of the request, else the setting. Off by
        default: a prompt inside a picture somebody shares is told to everybody who opens it, so the person sharing
        it is the one who wants that."""
        asked = kwargs.get("embed_metadata")
        if asked is None:
            from . import settings

            asked = settings.get("YUNSHU_IMAGE_METADATA")
        return bool(asked)

    def _sign(self, args: dict[str, Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        """``args`` with the recipe the picture is written with, when it was asked for."""
        if not self._embed_asked(kwargs):
            return args
        from .image_metadata import recipe_of

        return args | {
            "recipe": recipe_of(
                prompt=args["prompt"],
                negative_prompt=args.get("negative_prompt"),
                seed=args["seed"],
                steps=args["steps"],
                guidance=args.get("guidance"),
                width=args["width"],
                height=args["height"],
                model=self.model_name,
                loras=args["files"],
            )
        }

    def _make(
        self,
        args: dict[str, Any],
        cancel_event: Any = None,
        on_step: Any = None,
        **extra: Any,
    ):
        def step(t: int, latents: Any) -> None:
            # without slicing (YUNSHU_AUX_SLICE_MS 0) nothing else looks at the event before the end
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("image generation cancelled")
            if on_step is not None:
                on_step(t, latents)

        return lambda: self._parts(on_step=step, **args, **extra)

    @tracks_active
    async def generate_image(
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
        """Text to picture, as PNG bytes."""
        cancel_event = kwargs.get("cancel_event")
        args = self._request(
            prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        args = self._sign(args, kwargs)
        t0 = time.monotonic()
        png = await self._run(self._make(args, cancel_event), cancel_event)
        logger.info("Z-Image: %.2fs, %d bytes", time.monotonic() - t0, len(png))
        return png

    @tracks_active
    async def generate(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        image: bytes | None = None,
        denoise_strength: float = 0.8,
        **kwargs,
    ) -> list[bytes]:
        """``/v1/images/edits`` and ``/variations``: from ``image``; with ``mask`` only its transparent areas."""
        if image is None:
            return [
                await self.generate_image(
                    prompt,
                    negative_prompt,
                    width,
                    height,
                    num_inference_steps,
                    guidance_scale,
                    seed,
                    **kwargs,
                )
            ]
        cancel_event = kwargs.get("cancel_event")
        args = self._request(
            prompt or "A variation of the provided image, high quality, detailed",
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        args = self._sign(args, kwargs)
        mask = kwargs.get("mask")
        extra: dict[str, Any] = {
            "source": picture_of(image),
            "strength": denoise_strength,
        }
        if mask is not None:
            extra["mask"] = repaint_mask(mask)
        return [await self._run(self._make(args, cancel_event, **extra), cancel_event)]

    @tracks_active
    async def inpaint(
        self,
        prompt: str,
        image: bytes,
        mask: bytes,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        denoise_strength: float = 1.0,
        cancel_event: Any = None,
    ) -> bytes:
        """The transparent areas of ``mask`` painted anew from the prompt."""
        pictures = await self.generate(
            prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            image=image,
            mask=mask,
            denoise_strength=denoise_strength,
            cancel_event=cancel_event,
        )
        return pictures[0]

    @tracks_active
    async def generate_controlled_image(
        self,
        prompt: str,
        control_image: bytes,
        *,
        control_scale: float | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = 8,
        seed: int | None = None,
        cancel_event: Any = None,
        **kwargs,
    ) -> bytes:
        """Text to picture steered by a control map (edges, depth, pose), used as it is."""
        args = self._request(
            prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=None,
            seed=seed,
        )
        args = self._sign(
            {k: v for k, v in args.items() if k not in ("guidance", "negative_prompt")},
            kwargs,
        )
        # 0.9: what the official Turbo example of the Union 2.1 weights uses (the model card: 0.65 to 1.00)
        control = (
            picture_of(control_image),
            0.9 if control_scale is None else float(control_scale),
        )
        return await self._run(
            self._make(args, cancel_event, control=control), cancel_event
        )

    def _preview(self, latents: Any, width: int, height: int) -> bytes:
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.z_image.latent_creator.z_image_latent_creator import (
            ZImageLatentCreator,
        )
        from mflux.utils.image_util import ImageUtil

        unpacked = ZImageLatentCreator.unpack_latents(latents, height, width)
        decoded = VAEUtil.decode(
            vae=self._model.vae,
            latent=unpacked,
            tiling_config=self._model.tiling_config,
        )
        mx.eval(decoded)
        return png_bytes(
            ImageUtil._numpy_to_pil(
                ImageUtil._to_numpy(ImageUtil._denormalize(decoded))
            )
        )

    @tracks_active_gen
    async def generate_image_stream(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        preview_interval: int = 0,
        cancel_event: Any = None,
        **kwargs,
    ):
        """``generate_image`` with a dict per step (``step``, ``total_steps``, ``progress``, ``image``: a preview every
        ``preview_interval`` steps or None, ``is_final``), the last one holding the picture."""
        args = self._request(
            prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        args = self._sign(args, kwargs)
        total = args["steps"]
        events: queue.Queue = queue.Queue(maxsize=64)

        def on_step(t: int, latents: Any) -> None:
            step = t + 1
            image = (
                self._preview(latents, width, height)
                if preview_due(step, total, preview_interval)
                else None
            )
            try:
                events.put_nowait(
                    {
                        "step": step,
                        "total_steps": total,
                        "progress": step / total,
                        "image": image,
                        "is_final": False,
                    }
                )
            except queue.Full:
                logger.warning("Image stream queue full; dropping a progress event")

        async def produce() -> None:
            try:
                png = await self._run(
                    self._make(args, cancel_event, on_step=on_step), cancel_event
                )
            except asyncio.CancelledError:
                put_terminal(events, None)
                return
            except Exception as exc:  # noqa: BLE001 - raised to the caller: an empty stream is not success
                logger.error("Image stream error: %s", exc, exc_info=True)
                put_terminal(events, exc)
                return
            put_terminal(
                events,
                {
                    "step": total,
                    "total_steps": total,
                    "progress": 1.0,
                    "image": png,
                    "is_final": True,
                },
            )

        task = asyncio.ensure_future(produce())
        try:
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    if task.done() and events.empty():
                        break
                    await asyncio.sleep(0.01)
                    continue
                if event is None:
                    break
                if isinstance(event, BaseException):
                    raise event
                yield event
                if event.get("is_final"):
                    break
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
