"""One native-call engine for declared mflux families; the models own all arithmetic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from yunshu_common.extras import install_hint

from .active_tracking import tracks_active
from .arch.formats.picture_families import PictureFamily, family_for_path
from .exceptions import ModelLoadError
from .image_engine import (
    ImageGenEngine,
    _seed_or_random,
    picture_of,
    say_bits_what_runs,
)


class MfluxImageEngine(ImageGenEngine):
    """Lifecycle, admission and cancellation shared with the existing picture engine."""

    def __init__(
        self, model_path: str, config=None, *, quantize: int | None = None
    ) -> None:
        super().__init__(model_path, config, quantize=quantize)
        family = family_for_path(model_path)
        if family is None or family.driver != "native":
            raise ValueError(f"model: no declared native mflux family for {model_path}")
        self._family: PictureFamily = family
        family.configure(self)

    def _load_sync(self) -> None:
        complete, reason = self._family.complete(Path(self._model_path))
        if not complete:
            raise ModelLoadError(
                f"{self._family.title}: {reason}; finish the local download first",
                model_name=self.model_name,
            )
        try:
            model = self._family.load(self._model_path, self._quantize)
        except ImportError as exc:
            raise ModelLoadError(
                f"{self._family.title} needs mflux (imagegen extra): {install_hint('imagegen')}",
                model_name=Path(self._model_path).name,
            ) from exc
        mx.eval(model.parameters())
        self._model = model
        say_bits_what_runs(self.model_name, self._quantize, model)

    def workspace_bytes(self, entry: str, params: dict) -> int:
        # inspect.signature binds **kwargs as a nested dict. Account for references in
        # both that real entry-point shape and direct estimate callers.
        options = dict(params.get("kwargs") or {}) | params
        refs = list(options.get("images") or [])
        if options.get("image") is not None:
            refs.insert(0, options["image"])
        if not self._family.minimum_references <= len(refs) <= self._family.references:
            raise ValueError(
                f"images: {self._family.title} needs "
                f"{self._family.minimum_references}..{self._family.references} source/reference images"
            )
        return self._family.workspace_bytes(
            int(options.get("width", 1024)), int(options.get("height", 1024)), len(refs)
        )

    def get_stats(self) -> dict:
        return super().get_stats() | {"family": self._family.key}

    def _refuse(self, name: str) -> None:
        raise ValueError(
            f"{name}: {self._family.title} does not support this parameter"
        )

    def _arguments(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int | None,
        guidance: float | None,
        seed: int | None,
        kw: dict[str, Any],
    ) -> tuple[dict[str, Any], list[bytes]]:
        f = self._family
        if self._model is None:
            raise RuntimeError("Engine not started")
        for name, value in kw.items():
            if (
                name
                not in {
                    "images",
                    "background",
                    "cancel_event",
                    "embed_metadata",
                    "softness",
                }
                and value is not None
            ):
                self._refuse(name)
        if "<lora:" in prompt:
            self._refuse("lora")
        refs = list(kw.get("images") or [])
        for blob in refs:
            try:
                picture_of(blob)
            except (OSError, ValueError) as exc:
                raise ValueError("images: invalid source/reference image") from exc
        if not f.minimum_references <= len(refs) <= f.references:
            raise ValueError(
                f"images: {f.title} needs {f.minimum_references}..{f.references} source/reference images"
            )
        steps = f.steps if steps is None else int(steps)
        if not 1 <= steps <= 100:
            raise ValueError("num_inference_steps: must be 1..100")
        if (
            not 64 <= width <= f.max_side
            or not 64 <= height <= f.max_side
            or width % f.dimension_multiple
            or height % f.dimension_multiple
        ):
            raise ValueError(
                f"size: {f.title} draws sides of 64..{f.max_side}, multiples of {f.dimension_multiple}"
            )
        background = kw.get("background", "auto")
        if background not in {None, "auto", "opaque", "transparent"}:
            raise ValueError("background: expected auto, opaque or transparent")
        if background == "transparent" and not f.transparency:
            self._refuse("background=transparent")
        if negative_prompt and not f.negative_prompt:
            self._refuse("negative_prompt")
        if guidance is not None and not f.guidance and guidance != 1:
            self._refuse("guidance_scale")
        if guidance is not None and guidance < 1:
            raise ValueError("guidance_scale: must be at least 1")
        args: dict[str, Any] = {"seed": _seed_or_random(seed)}
        if f.operation == "upscale":
            if guidance is not None:
                self._refuse("guidance_scale")
            if prompt:
                self._refuse("prompt")
            if steps != 1:
                self._refuse("num_inference_steps (only 1)")
            source = picture_of(refs[0])
            resolution = min(width, height)
            scale = resolution / min(source.size)
            actual = tuple(int(side * scale) // 2 * 2 for side in source.size)
            if actual != (width, height):
                raise ValueError(
                    f"size: upscaling preserves aspect ratio; request {actual[0]}x{actual[1]}"
                )
            softness = kw.get("softness") or 0.0
            if not 0 <= softness <= 1:
                raise ValueError("softness: must be in [0, 1]")
            args |= {"resolution": resolution, "softness": float(softness)}
        else:
            if kw.get("softness") is not None:
                self._refuse("softness")
            if not prompt.strip():
                raise ValueError("prompt: must not be empty")
            args |= {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
            }
            if f.guidance:
                args["guidance"] = (
                    f.guidance_default if guidance is None else float(guidance)
                )
            if negative_prompt:
                args["negative_prompt"] = negative_prompt
        return args, refs

    @tracks_active
    async def generate_image(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> bytes:
        from . import mflux_layer
        from .image_metadata import recipe_of

        args, refs = self._arguments(
            prompt,
            negative_prompt,
            width,
            height,
            num_inference_steps,
            guidance_scale,
            seed,
            kwargs,
        )
        cancel = kwargs.get("cancel_event")
        recipe = (
            recipe_of(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=args["seed"],
                steps=num_inference_steps or self.default_steps,
                guidance=args.get("guidance"),
                width=width,
                height=height,
                model=self.model_name,
                loras=[],
            )
            if self._embed_asked(kwargs)
            else None
        )

        def on_step(_t, _latents):
            if cancel is not None and cancel.is_set():
                import asyncio

                raise asyncio.CancelledError("image generation cancelled")

        def parts():
            generated = yield from mflux_layer.native_steps(
                self._family.for_references(self._model, bool(refs)),
                args,
                refs,
                self._family.reference_argument,
                on_step,
                self._family.encoding_method,
            )
            from .qwen21_image_engine import encode_png

            return encode_png(
                generated.image,
                transparent=kwargs.get("background") == "transparent",
                recipe=recipe,
            )

        return await self._run(parts, cancel)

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
        denoise_strength: float | None = None,
        **kwargs,
    ) -> list[bytes]:
        if denoise_strength is not None:
            self._refuse("denoise_strength")
        refs = list(kwargs.pop("images", None) or [])
        if image is not None:
            refs.insert(0, image)
        return [
            await self.generate_image(
                prompt,
                negative_prompt,
                width,
                height,
                num_inference_steps,
                guidance_scale,
                seed,
                images=refs,
                **kwargs,
            )
        ]

    async def generate_controlled_image(self, *a, **kw):
        self._refuse("control_image")

    async def inpaint(self, *a, **kw):
        self._refuse("mask")

    async def generate_image_stream(self, *a, **kw):
        raise NotImplementedError(
            f"stream: {self._family.title} has no halfway-picture decoder"
        )
        yield  # pragma: no cover

    def load_lora_adapter(
        self, adapter_path: str, rank: int = 8, scale: float = 1.0
    ) -> bool:
        self._refuse("lora")
        return False  # pragma: no cover
