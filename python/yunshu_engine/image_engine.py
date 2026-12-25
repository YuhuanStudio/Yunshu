from __future__ import annotations

"""Yunshu Image Generation Engine — MLX-native Z-Image diffusion pipeline.

Self-implemented Z-Image/Flux-family diffusion pipeline.

All Metal GPU computation via MLX — no PyTorch or external package dependency.

Architecture (Z-Image-Turbo, 4-bit quantized):
  Text Encoder: Qwen3-based, 2560-dim, 36 layers, GQA (32 Q / 8 KV), head_dim=128
  Transformer:  Z-Image DiT, 3840-dim, 30 main + 2 noise refiner + 2 context refiner
               adaLN-modulated, SwiGLU FFN, 3D RoPE (32+48+48=128=head_dim)
  VAE:         AutoencoderKL, 16 latent channels, 512-ch decoder, 8x spatial upsample
  Scheduler:   Linear flow-matching with resolution-dependent mu-shift

Weight format (andrevp/Z-Image-Turbo-MLX-4bit):
  - Transformer/TextEncoder: 4-bit quantized (.weight + .scales + .biases)
  - VAE: fp16, OIHW conv format (no transpose needed)
  - Text encoder weights prefixed with 'model.' in safetensors
  - Transformer final layer adaLN: weight index is .1. in safetensors, maps to .0. in model
"""


import asyncio
import base64
import contextlib
import gc
import io
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import settings
from .arch.formats import engine_kind
from .exceptions import ModelLoadError
from .types import EngineConfig
from .zimage_model import TextEncoder, ZImageTransformer
from .zimage_vae import VAE, VAEDecoder, VAEEncoder
from .zimage_weights import (
    dequantize_weights,
    load_component_weights,
    load_weights_into,
    quantize_model,
    remap_text_encoder_weights,
    remap_transformer_weights,
    remap_vae_weights,
)

logger = logging.getLogger(__name__)

# Model-agnostic diffusion feature machinery lives in the shared modules; this module keeps only the thin Z-Image
# adapter (module resolution, key remap, tokenize).
from .diffusion_adapters import load_diffusion_lora as _df_load_diffusion_lora
from .diffusion_adapters import (
    model_file_dirs,
    resolve_controlnet_file,
    resolve_lora_file,
)
from .diffusion_features import apply_prompt_weights as _apply_prompt_weights
from .diffusion_features import build_token_weights as _build_token_weights
from .diffusion_features import parse_lora_tags as _parse_lora_tags
from .diffusion_features import parse_prompt_attention as _parse_prompt_attention


def preview_due(step: int, total: int, interval: int) -> bool:
    """Whether the streaming generator decodes a preview after ``step`` of ``total``: every ``interval``
    steps and always on the last one; never when ``interval`` is 0 or less."""
    if interval <= 0:
        return False
    return step == total or step % interval == 0


def _drain_steps(gen) -> bytes:
    """Run a step generator to its end in the calling thread and return its value."""
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return cast(bytes, stop.value)


def _seed_or_random(seed: int | None) -> int:
    """The caller's seed (0 included), else a fresh random one: an unseeded request must not return the same image
    every time (the gateway routes pass their own; direct callers such as the MCP tool did not)."""
    return seed if seed is not None else secrets.randbits(31)


def _compute_sigmas(
    num_steps: int,
    width: int = 1024,
    height: int = 1024,
    sigma_base_shift: float = 0.5,
    sigma_max_shift: float = 1.15,
    sigma_base_seq_len: int = 256,
    sigma_max_seq_len: int = 4096,
    requires_sigma_shift: bool = True,
) -> mx.array:
    """Compute sigma schedule for flow-matching Euler.

    For Turbo models: linear spacing with resolution-dependent mu-shift.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    sigmas = mx.linspace(1.0, 1.0 / num_steps, num_steps).astype(mx.float32)

    if requires_sigma_shift:
        m = (sigma_max_shift - sigma_base_shift) / (
            sigma_max_seq_len - sigma_base_seq_len
        )
        b = sigma_base_shift - m * sigma_base_seq_len
        mu = m * width * height / 256 + b
        mu = mx.array(mu)
        shifted = mx.exp(mu) / (mx.exp(mu) + (1.0 / sigmas - 1.0))
        sigmas = shifted

    return mx.concatenate([sigmas, mx.zeros(1)])


# ═══════════════════════════════════════════════════════════════════════════════
# Image Engine — full pipeline
# ═══════════════════════════════════════════════════════════════════════════════


from .active_tracking import tracks_active, tracks_active_gen
from .modality_engine import ModalityEngine
from .serving.one_at_a_time import OneAtATime


def put_terminal(q, item) -> None:
    """Put the stream's terminal event without ever waiting on the consumer (this runs on the MLX thread).

    The queue holds droppable preview frames; when it is full, the oldest frame makes room."""
    import queue

    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                q.get_nowait()


@dataclass
class DenoiseRow:
    """One image in flight: the latents, the schedule and the hooks that carry it from its start step to the
    last. ``ImageGenEngine._init_row`` builds it, ``_step`` advances it by one Euler step, ``_finish`` turns
    its latents into pixels; ``_denoise`` is the loop over ``_step``."""

    latents: Any
    sigmas: Any
    cap_feats: Any
    num_steps: int
    step: int = 0
    cancel_flag: Any = None
    after_step: Any = None
    on_step: Any = None
    transformer_kwargs: dict = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.step >= self.num_steps


def denoise_start_step(num_steps: int, denoise_strength: float) -> int:
    """The step img2img / inpaint start denoising at, ``num_steps * (1 - strength)`` with two corrections.

    Strength <= 0 keeps the source: ``num_steps`` leaves the loop empty and ``sigmas[num_steps]`` is the trailing 0
    (one step less would re-render it). Below strength 1 the start is at least 1: at the 4-step Turbo default ``int()``
    floors 0.8 to 0, whose sigma is pure noise, so the source would be discarded.
    """
    if denoise_strength <= 0.0:
        return num_steps
    start = max(0, min(int(num_steps * (1.0 - denoise_strength)), num_steps - 1))
    if denoise_strength < 1.0 and num_steps >= 2:
        start = max(1, start)
    return start


#: MLX buffer cache kept while a picture step runs: freed work buffers past this go back to the system
PICTURE_CACHE_LIMIT = 2 << 30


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


class ImageGenEngine(ModalityEngine):
    """MLX-native image generation engine.

    Pipeline stages (all MLX-native):
    1. Tokenize prompt → token IDs (transformers tokenizer)
    2. Text encoder → cap_feats embedding (Qwen3, second-to-last layer)
    3. Flow-matching noise schedule → latent timesteps
    4. Transformer denoising loop → clean latents
    5. VAE decode → pixel image
    """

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
    #: denoise steps a request without ``num_inference_steps`` gets (Z-Image Turbo: 4; Qwen-Image-2.1: 40)
    default_steps = 4

    _zimage_controlnet = None  # cached ControlNet, built on first controlled request

    def __init__(self, model_path: str, config: EngineConfig | None = None) -> None:
        super().__init__(model_path)
        self._text_encoder: TextEncoder | None = None
        self._transformer: ZImageTransformer | None = None
        self._vae: VAE | None = None
        self._tokenizer = None
        self._tf_config: dict = {}

        # 'euler' swaps in DiffusionScheduler's Karras-spaced sigmas (SNR-mapped to the flow-matching
        # range, see _resolve_sigmas); '' keeps the pipeline's own schedule. Any other value is refused
        # by the settings registry (the other samplers are not implemented).
        from .diffusion_infra import SchedulerType

        self._diffusion_scheduler_type: SchedulerType | None = (
            SchedulerType.EULER
            if settings.get("YUNSHU_DIFFUSION_SCHEDULER") == "euler"
            else None
        )

        self._original_modules: dict[
            str, object
        ] = {}  # name→original Linear before LoRA wrap
        self._lora_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._transformer is not None

    def _load_sync(self) -> None:
        """Load all pipeline components (on the MLX executor)."""
        model_path = Path(self._model_path)

        # Lance / Wan flat layouts are classified IMAGE_GEN but only the Z-Image layout loads: refuse here, never
        # register an engine that cannot generate.
        blocker = engine_kind.image_layout_blocker(model_path)
        if blocker:
            raise ModelLoadError(blocker, model_name=model_path.name)

        # Load configs
        tf_config = json.loads((model_path / "transformer" / "config.json").read_text())
        te_config = json.loads(
            (model_path / "text_encoder" / "config.json").read_text()
        )
        json.loads((model_path / "vae" / "config.json").read_text())
        self._tf_config = tf_config

        # 1. Text Encoder — quantize model, then load pre-quantized weights
        logger.info("Loading text encoder...")
        text_encoder = TextEncoder(
            vocab_size=te_config.get("vocab_size", 151936),
            hidden_size=te_config.get("hidden_size", 2560),
            num_layers=te_config.get("num_hidden_layers", 36),
            num_heads=te_config.get("num_attention_heads", 32),
            num_kv_heads=te_config.get("num_key_value_heads", 8),
            intermediate_size=te_config.get("intermediate_size", 9728),
            head_dim=te_config.get("head_dim", 128),
            rope_theta=te_config.get("rope_theta", 1000000.0),
            eps=te_config.get("rms_norm_eps", 1e-6),
        )
        te_weights = load_component_weights(model_path, "text_encoder")
        te_quant = te_config.get("quantization", {})
        if te_quant:
            quantize_model(
                text_encoder,
                te_quant,
                set(dict(remap_text_encoder_weights(te_weights)).keys()),
            )
        text_encoder.load_weights(remap_text_encoder_weights(te_weights), strict=False)
        mx.eval(text_encoder.parameters())
        text_encoder.eval()
        self._text_encoder = text_encoder
        logger.info(f"Text encoder loaded: {len(te_weights)} tensors")

        # 2. Transformer — quantized layers stay quantized
        logger.info("Loading transformer...")
        transformer = ZImageTransformer(
            patch_size=tf_config.get("all_patch_size", [2])[0],
            f_patch_size=tf_config.get("all_f_patch_size", [1])[0],
            in_channels=tf_config.get("in_channels", 16),
            dim=tf_config.get("dim", 3840),
            n_layers=tf_config.get("n_layers", 30),
            n_refiner_layers=tf_config.get("n_refiner_layers", 2),
            n_heads=tf_config.get("n_heads", 30),
            norm_eps=tf_config.get("norm_eps", 1e-5),
            qk_norm=tf_config.get("qk_norm", True),
            cap_feat_dim=tf_config.get("cap_feat_dim", 2560),
            rope_theta=tf_config.get("rope_theta", 256.0),
            t_scale=tf_config.get("t_scale", 1000.0),
            axes_dims=tf_config.get("axes_dims"),
            axes_lens=tf_config.get("axes_lens"),
        )
        tf_weights = load_component_weights(model_path, "transformer")
        remapped = remap_transformer_weights(tf_weights)
        # Keep the published 4-bit layers quantized (QuantizedLinear): the old dequantize-to-float16 load
        # held 15.3 GB resident for a 4-bit checkpoint. A layer the quantizer cannot take (size not a
        # multiple of the group) is still dequantized so its triplet loads.
        tf_quant = tf_config.get("quantization", {})
        if tf_quant:
            quantize_model(transformer, tf_quant, {k for k, _ in remapped})
            kept = {
                path
                for path, m in transformer.named_modules()
                if isinstance(m, nn.QuantizedLinear)
            }
            remapped = dequantize_weights(
                remapped,
                group_size=tf_quant.get("group_size", 64),
                bits=tf_quant.get("bits", 4),
                keep_quantized=kept,
            )
        else:
            remapped = dequantize_weights(remapped)
        load_weights_into(transformer, remapped)
        # Handle pad tokens
        for token_name in ("x_pad_token", "cap_pad_token"):
            if token_name in tf_weights:
                packed = tf_weights[token_name]
                scales = tf_weights.get(f"{token_name}.scales")
                biases = tf_weights.get(f"{token_name}.biases")
                if scales is not None and packed.dtype == mx.uint32:
                    deq = mx.dequantize(packed, scales, biases, 64, 4)
                    setattr(transformer, token_name, deq.reshape(1, -1))
                else:
                    setattr(transformer, token_name, packed)
        mx.eval(transformer.parameters())
        transformer.eval()
        self._transformer = transformer
        logger.info(f"Transformer loaded: {len(tf_weights)} tensors")

        # 3. VAE Decoder + Encoder (no quantization per quantize_config.json)
        logger.info("Loading VAE decoder + encoder...")
        vae_decoder = VAEDecoder()
        vae_weights = load_component_weights(model_path, "vae")
        load_weights_into(vae_decoder, remap_vae_weights(vae_weights, "decoder"))
        vae_decoder.eval()

        # Load VAE encoder (present in Z-Image safetensors as encoder.* keys)
        vae_encoder = VAEEncoder()
        load_weights_into(vae_encoder, remap_vae_weights(vae_weights, "encoder"))
        vae_encoder.eval()

        self._vae = VAE(vae_decoder, vae_encoder)
        logger.info(f"VAE loaded (decoder + encoder): {len(vae_weights)} tensors")

        # 4. Tokenizer
        # SECURITY: trust_remote_code=True executes any *.py shipped in the
        # model dir at load (arbitrary code execution from a downloaded model). The
        # tokenizers we load use standard tokenizer.json — default OFF; opt back in
        # via YUNSHU_TRUST_REMOTE_CODE=1 for a vetted repo that genuinely needs it.

        _trc = settings.get_bool("YUNSHU_TRUST_REMOTE_CODE")
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_path / "tokenizer"), trust_remote_code=_trc
        )

        logger.info("Image gen pipeline fully loaded")

    def _release(self) -> None:
        self._text_encoder = None
        self._transformer = None
        self._vae = None
        self._tokenizer = None
        # Cached ControlNet weights are bound to the (now-cleared) transformer's dim;
        # drop them too or they leak GPU memory and a reload would return a stale
        # controlnet built for the previous model.
        self._zimage_controlnet = None
        # LoRA wrappers keep the original Linear modules (the base weights) reachable: a stopped engine holds none.
        self._original_modules.clear()
        self._diff_lora_restore: list[Any] = []

    def _release_idle(self) -> int:
        """The Z-Image ControlNet is built on the first controlled request and reloaded by the next one: dropped when idle."""
        cn, self._zimage_controlnet = self._zimage_controlnet, None
        if cn is None:
            return 0
        try:
            from .idle_memory import model_parameter_bytes

            return model_parameter_bytes(cn)
        except Exception:  # noqa: BLE001
            return 0

    def resolve_model_id(self, model_id: str) -> bool:
        return model_id in {
            self.model_name,
            self._model_path,
            self.model_name.lower(),
            self._model_path.lower(),
        }

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """Text-to-image working set, a measured function of the pixel count (``workspace_estimates.image_bytes``: the
        untiled VAE decode up to 1 MP, the tiled one above). Image conditioning, inpainting and ControlNet add
        encoders that are not measured: no estimate."""
        if entry in ("generate_controlled_image", "inpaint") or params.get("image"):
            return 0
        from .workspace_estimates import image_bytes

        return image_bytes(params.get("width") or 1024, params.get("height") or 1024)

    @tracks_active
    async def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,  # Turbo: no guidance
        seed: int | None = None,
        **kwargs,
    ) -> bytes:
        """Generate an image from a text prompt, returns PNG bytes."""
        if self._transformer is None:
            if not self._running:
                raise RuntimeError("Engine not started")

        # Validate dimensions. The real constraint is multiple-of-16,
        # NOT 8: the VAE downsamples by 8 AND the transformer patchifies the latent
        # by patch_size=2, so a %8-but-not-%16 size (e.g. 1080x1080) passed this
        # gate then crashed deep inside _patchify with an opaque MLX reshape error.
        # (The HTTP gateway already clamps to multiples of 64; this guards direct
        # engine calls.)
        if width < 16 or height < 16:
            raise ValueError(f"Dimensions too small: {width}x{height} (minimum 16x16)")
        if width > 8192 or height > 8192:
            raise ValueError(
                f"Dimensions too large: {width}x{height} (maximum 8192x8192)"
            )
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(
                f"Dimensions must be multiples of 16, got {width}x{height}"
            )

        t0 = time.monotonic()

        # Inline LoRA: <lora:NAME:WEIGHT> in the prompt → load the named adapter(s)
        # for this request, strip the tags, generate, unload. The remaining clean
        # prompt still gets (word:weight) emphasis inside _encode_prompt.
        _clean_prompt, _lora_tags = _parse_lora_tags(prompt)

        def _generate_steps():
            _applied = self._apply_inline_loras(_lora_tags)
            try:
                return (
                    yield from self._pipeline_steps(
                        prompt=_clean_prompt,
                        width=width,
                        height=height,
                        num_steps=num_inference_steps,
                        seed=_seed_or_random(seed),
                    )
                )
            finally:
                if _applied:
                    self.unload_diffusion_lora()

        from .engine_work import run_stepped

        try:
            loop = asyncio.get_running_loop()
            # one engine task per denoise step (YUNSHU_AUX_SLICE_MS > 0): a decode round of the main LLM runs between steps
            async with self._picture_lock:
                png_bytes = await run_stepped(
                    self,
                    lambda: picture_steps(_generate_steps()),
                    cancel_event=kwargs.get("cancel_event"),
                )
        except MemoryError as e:
            # Clean up GPU memory before re-raising
            gc.collect()
            from .mlx_executor import sync_and_clear_cache

            await loop.run_in_executor(self._executor, sync_and_clear_cache)
            raise MemoryError(f"GPU OOM during image generation: {e}") from e

        elapsed = time.monotonic() - t0
        logger.info(
            f"Image gen: {elapsed:.2f}s, {len(png_bytes)} bytes, prompt='{prompt[:50]}...'"
        )
        return cast(bytes, png_bytes)

    @property
    def _picture_lock(self) -> OneAtATime:
        """One picture at a time: a request's LoRA is wrapped into the shared transformer for its whole picture, and
        a stepped picture lets another engine task in between two steps. Held only around the picture, so the chat
        model still gets its turns between the steps."""
        lock = self.__dict__.get("_picture_lock_")
        if lock is None:
            lock = self.__dict__["_picture_lock_"] = OneAtATime()
        return lock

    async def _run_steps_cancellable(self, make_steps, cancel_event=None):
        """``run_stepped`` for a pipeline that polls a thread-safe ``cancel_flag``: ``make_steps(flag)`` returns the step
        generator; a set ``cancel_event`` stops before the next step, cancelling the task also sets the flag."""
        from .engine_work import run_stepped

        flag = threading.Event()
        if cancel_event is not None and cancel_event.is_set():
            flag.set()

        async def _watch():  # a late disconnect reaches the step that is already running
            while not flag.is_set():
                if cancel_event.is_set():
                    flag.set()
                    return
                await asyncio.sleep(0.02)

        watcher = (
            asyncio.get_running_loop().create_task(_watch())
            if cancel_event is not None
            else None
        )
        try:
            async with self._picture_lock:
                return await run_stepped(
                    self,
                    lambda: picture_steps(make_steps(flag)),
                    cancel_event=cancel_event,
                )
        except asyncio.CancelledError:
            flag.set()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()

    @tracks_active
    async def generate(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        seed: int | None = None,
        image: bytes | None = None,
        denoise_strength: float = 0.8,
        mask: bytes | None = None,
        **kwargs,
    ) -> list[bytes]:
        """Unified generate interface for text-to-image and image conditioning.

        Returns a list of PNG byte strings.

        For img2img: the `image` parameter provides a source image.
        The source image is encoded to latents, partially noised, and
        partially denoised to produce an output that preserves the source
        structure. `denoise_strength` controls how much the output deviates
        from the source (0.0=identical, 1.0=ignore source).
        """
        if self._transformer is None:
            raise RuntimeError("Engine not started")

        if image is not None and mask is not None:
            return [
                await self.inpaint(
                    prompt=prompt,
                    image=image,
                    mask=mask,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    seed=seed,
                    denoise_strength=denoise_strength,
                    cancel_event=kwargs.get("cancel_event"),
                )
            ]

        if image is not None:
            return await self._generate_variation(
                source_image=image,
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                seed=seed,
                denoise_strength=denoise_strength,
                # generate() swallowed cancel_event in **kwargs, so the router's
                # "honors cancel_event mid-diffusion" contract was false — img2img ran to
                # completion after a client disconnect. Thread it through to the denoise loop.
                cancel_event=kwargs.get("cancel_event"),
            )

        png = await self.generate_image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            cancel_event=kwargs.get("cancel_event"),
        )
        return [png]

    async def _generate_variation(
        self,
        source_image: bytes,
        prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        seed: int | None = None,
        denoise_strength: float = 0.8,
        cancel_event=None,
    ) -> list[bytes]:
        """Generate a variation of a source image using img2img pipeline.

        Encodes the source image to latent space via the VAE encoder,
        adds partial noise (controlled by denoise_strength), then runs
        partial denoising to produce a variation that preserves the
        source image structure.

        Args:
            source_image: Source image bytes (PNG/JPEG).
            prompt: Optional text prompt for conditioning.
            width: Output width.
            height: Output height.
            num_inference_steps: Number of denoising steps.
            seed: Random seed.
            denoise_strength: How much to re-denoise (0.0=keep source, 1.0=full noise).

        Returns:
            List of PNG byte strings.
        """
        if self._transformer is None:
            raise RuntimeError("Engine not started")

        if prompt:
            gen_prompt = prompt
        else:
            gen_prompt = "A variation of the provided image, high quality, detailed"

        # Inline <lora:NAME:WEIGHT> tags were silently dropped on /variations: the
        # img2img pipeline's _encode_prompt only STRIPS them, never loads the adapter.
        # Parse → apply on the executor thread → unload in finally, mirroring
        # generate_image, so inline LoRA actually applies here too.
        _clean_prompt, _lora_tags = _parse_lora_tags(gen_prompt)

        # Mirror the asyncio cancel_event into a thread-safe flag the executor
        # thread can poll (asyncio.Event.is_set() is not safe off the loop), like the
        # streaming path does.
        _cancel = threading.Event()
        if (
            cancel_event is not None
            and getattr(cancel_event, "is_set", None)
            and cancel_event.is_set()
        ):
            _cancel.set()

        def _variation_steps():
            _applied = self._apply_inline_loras(_lora_tags)
            try:
                return (
                    yield from self._img2img_steps(
                        prompt=_clean_prompt,
                        image_data=source_image,
                        width=width,
                        height=height,
                        num_steps=num_inference_steps,
                        seed=_seed_or_random(seed),
                        denoise_strength=denoise_strength,
                        cancel_flag=_cancel,
                    )
                )
            finally:
                if _applied:
                    self.unload_diffusion_lora()

        async def _watch_cancel():
            # Propagate a late disconnect into the thread flag while the executor runs.
            try:
                while cancel_event is not None and not _cancel.is_set():
                    if cancel_event.is_set():
                        _cancel.set()
                        return
                    await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                pass

        t0 = time.monotonic()
        loop = asyncio.get_running_loop()
        _watcher = (
            loop.create_task(_watch_cancel()) if cancel_event is not None else None
        )
        try:
            from .engine_work import run_stepped

            # one engine task per denoise step (YUNSHU_AUX_SLICE_MS > 0)
            async with self._picture_lock:
                png_bytes = await run_stepped(
                    self,
                    lambda: picture_steps(_variation_steps()),
                    cancel_event=cancel_event,
                )
        finally:
            if _watcher is not None:
                _watcher.cancel()
        elapsed = time.monotonic() - t0
        logger.info(f"Image variation: {elapsed:.2f}s, prompt='{gen_prompt[:50]}...'")
        return [png_bytes]

    @tracks_active
    async def generate_controlled_image(
        self,
        prompt: str,
        control_image: bytes,
        *,
        control_scale: float = 0.8,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 8,
        seed: int | None = None,
        controlnet_path: str | None = None,
        cancel_event=None,
    ) -> bytes:
        """Generate an image whose structure follows `control_image` (a canny/depth/
        pose/edge map, PNG/JPEG bytes) via the Z-Image-Fun-Controlnet-Union model.
        control_scale ~0.65–1.0 (higher = stricter control)."""
        if self._transformer is None:
            raise RuntimeError("engine not started")

        clean_prompt, lora_tags = _parse_lora_tags(prompt)

        def _make(cancel_flag):  # honor cancel_event mid-diffusion
            # control_image here is already a preprocessed control map (the caller
            # supplies the canny/depth/edge map directly on /generations).
            def _steps():
                applied = self._apply_inline_loras(lora_tags)
                try:
                    return (
                        yield from self._controlnet_steps(
                            prompt=clean_prompt,
                            control_map_bytes=control_image,
                            control_scale=control_scale,
                            width=width,
                            height=height,
                            num_steps=num_inference_steps,
                            seed=_seed_or_random(seed),
                            controlnet_path=controlnet_path,
                            cancel_flag=cancel_flag,
                        )
                    )
                finally:
                    if applied:
                        self.unload_diffusion_lora()

            return _steps()

        return cast(bytes, await self._run_steps_cancellable(_make, cancel_event))

    @tracks_active_gen
    async def generate_image_stream(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        seed: int | None = None,
        preview_interval: int = 0,
        cancel_event: Any = None,
        **kwargs,
    ):
        """Stream image generation progress, yielding step-by-step updates.

        Each yielded dict has:
        - "step": Current step number
        - "total_steps": Total number of steps
        - "progress": 0.0 to 1.0
        - "image": PNG bytes of current latent (decoded preview) or None
        - "is_final": True for the last chunk

        preview_interval: decode and emit intermediate preview images every N steps.
            0 = no intermediate previews (default), final image only.
            1 = preview at every step, 2 = every other step, etc.

        cancel_event: Optional asyncio.Event — when set, aborts the diffusion loop.
        """
        if self._transformer is None:
            raise RuntimeError("Engine not started")

        import queue as _queue_mod

        _thread_queue: _queue_mod.Queue[dict | None] = _queue_mod.Queue(maxsize=64)

        # Thread-safe cancel flag for the executor thread.
        # asyncio.Event.is_set() is not safe to call from non-event-loop
        # threads; mirror into a threading.Event instead.
        _cancel = threading.Event()
        if cancel_event is not None and cancel_event.is_set():
            _cancel.set()

        def _should_preview(step: int, total: int) -> bool:
            return preview_due(step, total, preview_interval)

        # Inline <lora:NAME:WEIGHT> tags were silently DROPPED on the streaming
        # endpoint — _encode_prompt strips the tags but never loads the adapter, so a
        # streaming request produced a different (base-model) image than the identical
        # non-streaming request, which applies the LoRA via _apply_inline_loras. Parse +
        # apply the same way here, unloading in the finally.
        _clean_prompt, _lora_tags = _parse_lora_tags(prompt)

        def _decode(lat):
            return self._decode_latents(lat, width, height)

        def _put_terminal(item):
            put_terminal(_thread_queue, item)

        def _preview(latents, t):
            step_num = t + 1
            preview_png = None
            if _should_preview(step_num, num_inference_steps):
                image = _decode(latents)
                mx.eval(image)
                preview_png = self._to_png(image)
            try:
                _thread_queue.put_nowait(
                    {
                        "step": step_num,
                        "total_steps": num_inference_steps,
                        "progress": step_num / num_inference_steps,
                        "image": preview_png,
                        "is_final": False,
                    }
                )
            except _queue_mod.Full:
                logger.warning("Image stream queue full — dropping preview chunk")

        def _stream_steps():
            _applied = False
            try:
                _applied = self._apply_inline_loras(_lora_tags)
                return (
                    yield from self._pipeline_steps(
                        prompt=_clean_prompt,
                        width=width,
                        height=height,
                        num_steps=num_inference_steps,
                        # `seed or 42` treats seed=0 as falsy → 42, so the streaming path produced a DIFFERENT
                        # image than the non-streaming path for seed=0. Honor 0.
                        seed=_seed_or_random(seed),
                        cancel_flag=_cancel,
                        on_step=_preview,
                    )
                )
            finally:
                if _applied:
                    self.unload_diffusion_lora()

        async def _produce():
            from .engine_work import run_stepped

            try:
                # one engine task per denoise step, as generate_image: the chat's decode rounds run between steps
                async with self._picture_lock:
                    png = await run_stepped(
                        self,
                        lambda: picture_steps(_stream_steps()),
                        cancel_event=cancel_event,
                    )
            except asyncio.CancelledError:
                logger.info("Image stream cancelled")
                with contextlib.suppress(_queue_mod.Full):
                    _thread_queue.put_nowait(None)
                return
            except Exception as e:
                logger.error(f"Image stream error: {e}", exc_info=True)
                _put_terminal(e)  # raised to the caller: an empty stream is not success
                return
            _put_terminal(
                {
                    "step": num_inference_steps,
                    "total_steps": num_inference_steps,
                    "progress": 1.0,
                    "image": png,
                    "is_final": True,
                }
            )

        stream_task = asyncio.ensure_future(_produce())

        try:
            while True:
                # Propagate cancel_event to the thread-safe flag
                if cancel_event is not None and cancel_event.is_set():
                    _cancel.set()
                try:
                    chunk = _thread_queue.get_nowait()
                except _queue_mod.Empty:
                    if stream_task.done():
                        # Producer finished without a terminal event: end the
                        # stream instead of polling forever.
                        try:
                            chunk = _thread_queue.get_nowait()
                        except _queue_mod.Empty:
                            break
                    else:
                        await asyncio.sleep(0.01)
                        continue
                if chunk is None:
                    break
                if isinstance(chunk, BaseException):
                    raise chunk
                yield chunk
                if chunk.get("is_final"):
                    break
        finally:
            # Signal the executor thread to stop
            _cancel.set()
            if not stream_task.done():
                stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stream_task
            # Drain remaining queue items to unblock the executor thread
            while True:
                try:
                    _thread_queue.get_nowait()
                except _queue_mod.Empty:
                    break

    def _resolve_sigmas(
        self,
        num_steps: int,
        width: int,
        height: int,
    ) -> mx.array:
        """Resolve the sigma schedule, using DiffusionScheduler when opt-in env var is set.

        Default path: _compute_sigmas() with resolution-dependent mu-shift for FLUX models.
        Opt-in path (YUNSHU_DIFFUSION_SCHEDULER set): DiffusionScheduler.sigmas converted
        to mx.array.  The scheduler is re-created with the request's num_steps so the
        sigma count matches the denoising loop.
        """
        if self._diffusion_scheduler_type is not None:
            from .diffusion_infra import DiffusionScheduler

            scheduler = DiffusionScheduler(
                num_inference_steps=num_steps,
                scheduler_type=self._diffusion_scheduler_type,
            )
            karras_sigmas = scheduler.sigmas  # list[float] — DDPM/Karras convention
            # DiffusionScheduler emits Karras/DDPM sigmas sqrt((1-abar)/abar) in
            # range ~[0.03, 14.6] (signal scale 1, noise std = sigma). The denoise loop here
            # is FLOW-MATCHING (x_t = (1-s)*x0 + s*eps, s in [0,1], timestep = 1 - s). Feeding
            # the raw Karras sigmas made timestep = 1 - 14.6 = -13.6 (garbage embedding) and
            # s=14.6 wildly off-manifold for the Z-Image transformer → noise output. Convert
            # by matching the noise-to-signal ratio: flow-matching ratio is s/(1-s), Karras is
            # sigma_k, so s = sigma_k / (1 + sigma_k) maps [0,inf)->[0,1) preserving SNR and
            # the per-scheduler-type spacing. (Inverse of the diffusers flow-match resolution.)
            sigma_list = [sk / (sk + 1.0) for sk in karras_sigmas]
            # Append a 0 sentinel (the default _compute_sigmas always appends a trailing 0)
            sigma_list.append(0.0)
            sigmas = mx.array(sigma_list, dtype=mx.float32)
            logger.info(
                f"Using DiffusionScheduler ({self._diffusion_scheduler_type.value}, "
                f"SNR-matched to flow-matching): {num_steps} steps, "
                f"sigmas range [{sigma_list[0]:.4f}, {sigma_list[-2]:.4f}]"
            )
            return sigmas

        # Default: resolution-dependent mu-shift for FLUX/Z-Image models
        return _compute_sigmas(num_steps, width, height)

    def _encode_prompt(self, prompt: str):
        """Tokenize + text-encode a prompt into conditioning features, applying
        A1111/ComfyUI `(word:weight)` emphasis. Returns cap_feats[num_valid, dim].
        Shared by all pipelines so weighting works everywhere. No emphasis syntax →
        identical to the previous plain encode (weights all 1.0)."""
        tok = self._tokenizer
        # Strip inline <lora:...> tags so they never pollute the text
        # embedding. t2i applies+strips them before calling here; the img2img/inpaint/
        # controlnet/depth pipelines pass the RAW prompt, so without this the literal
        # tag text is tokenized as caption. (Actually APPLYING the LoRA weights on those
        # non-t2i paths remains a deferred enhancement — see wave666_audit4.)
        if "<lora:" in prompt:
            prompt, _ = _parse_lora_tags(prompt)
        parsed = _parse_prompt_attention(prompt)
        clean = "".join(seg for seg, _ in parsed)
        has_w = any(abs(w - 1.0) > 1e-3 for _, w in parsed)
        formatted = tok.apply_chat_template(
            [{"role": "user", "content": clean}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        enc = tok(
            [formatted],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="np",
            return_offsets_mapping=has_w,
        )
        input_ids = mx.array(enc["input_ids"])
        attention_mask = mx.array(enc["attention_mask"])
        cap_feats = self._text_encoder(input_ids, attention_mask)
        num_valid = int(mx.sum(attention_mask[0]).item())
        cap_feats = cap_feats[0, :num_valid, :]
        if has_w:
            # Generic middle-layer: align per-segment weights to tokens, then apply
            # DIRECTION-based weighting (magnitude-scaling is a no-op under Z-Image's
            # RMSNorm'd caption — see diffusion_features).
            offs = enc["offset_mapping"][0] if "offset_mapping" in enc else None
            weights = _build_token_weights(parsed, clean, formatted, offs, num_valid)
            cap_feats = _apply_prompt_weights(cap_feats, weights)
        mx.eval(cap_feats)
        return cap_feats

    def _init_row(
        self,
        latents,
        sigmas,
        cap_feats,
        num_steps: int,
        *,
        start_step: int = 0,
        cancel_flag=None,
        after_step=None,
        on_step=None,
        **transformer_kwargs,
    ) -> DenoiseRow:
        """The row of one image at its start step. The start latents are the caller's (pure noise, a
        noised source, a noised source with a mask): they are all the pipelines differ in. `cancel_flag` is
        checked before every step and raises CancelledError (executor work cannot be killed by
        task.cancel; this flag is the only way to stop it). `after_step(denoised, t)` may rewrite the
        advanced latents (inpaint's RePaint composite). `on_step(latents, t)` runs after the step is
        evaluated (stream previews). Extra kwargs go to the transformer (controlnet)."""
        return DenoiseRow(
            latents,
            sigmas,
            cap_feats,
            num_steps,
            start_step,
            cancel_flag,
            after_step,
            on_step,
            transformer_kwargs,
        )

    def _step(self, row: DenoiseRow) -> None:
        """One flow-matching Euler step of one row (text-to-image, img2img, inpaint, ControlNet and the
        preview stream all run it)."""
        if row.cancel_flag is not None and row.cancel_flag.is_set():
            raise asyncio.CancelledError("image generation cancelled")
        t = row.step
        sigmas = row.sigmas
        sigma_t = sigmas[t].reshape((1,))
        timestep = mx.ones_like(sigma_t) - sigma_t
        noise_pred = self._transformer(
            x=row.latents,
            timestep=timestep,
            sigmas=sigmas,
            cap_feats=row.cap_feats,
            **row.transformer_kwargs,
        )
        # Euler step: x_{t+1} = x_t + (sigma_{t+1} - sigma_t) * noise
        dt = sigmas[t + 1] - sigmas[t]
        latents = row.latents + noise_pred * dt
        if row.after_step is not None:
            latents = row.after_step(latents, t)
        mx.eval(latents)
        row.latents = latents
        row.step = t + 1
        if row.on_step is not None:
            row.on_step(latents, t)

    def _decode_latents(self, latents, width: int, height: int):
        """VAE decode, tiled for large images to reduce peak memory (not evaluated)."""
        if width * height > 1024 * 1024:
            return self._vae.decode_tiled(latents, tile_size_px=512, overlap_px=64)
        return self._vae.decode(latents)

    def _finish(self, latents, width: int, height: int, composite=None) -> bytes:
        """Latents as PNG bytes; `composite(image)` edits the decoded pixels first (inpaint's
        paste-back of the kept region)."""
        image = self._decode_latents(latents, width, height)
        if composite is not None:
            image = composite(image)
        mx.eval(image)
        return self._to_png(image)

    def _denoise_steps(self, latents, sigmas, cap_feats, num_steps: int, **kw):
        """The loop over `_step` as a generator: one yield per Euler step, the final latents are its return value."""
        row = self._init_row(latents, sigmas, cap_feats, num_steps, **kw)
        while not row.done:
            self._step(row)
            yield
        return row.latents

    def _denoise(self, latents, sigmas, cap_feats, num_steps: int, **kw):
        """Run a row from its start step to the last and return the latents: the loop over `_step`."""
        return _drain_steps(
            self._denoise_steps(latents, sigmas, cap_feats, num_steps, **kw)
        )

    def _run_pipeline(self, *args, **kwargs) -> bytes:
        """Run the full diffusion pipeline synchronously (all steps in one task)."""
        return _drain_steps(self._pipeline_steps(*args, **kwargs))

    def _pipeline_steps(
        self,
        prompt,
        width,
        height,
        num_steps,
        seed,
        controlnet=None,
        control_context=None,
        control_scale=1.0,
        cancel_flag=None,
        on_step=None,
    ):
        """The full text-to-image pipeline as a generator: a yield after the text encoder, after every denoise step and
        before the VAE decode, so `run_stepped` can run a decode round of the main LLM between them. Returns PNG bytes."""
        # 1+2. Tokenize + text-encode (with (word:weight) emphasis support)
        cap_feats = self._encode_prompt(prompt)

        # 3. Prepare noise latents (MLX-native random)
        latent_h = height // 8
        latent_w = width // 8
        latents = mx.random.normal(
            shape=[16, 1, latent_h, latent_w],
            key=mx.random.key(seed),
        ).astype(mx.float16)

        # 4. Compute sigma schedule
        sigmas = self._resolve_sigmas(num_steps, width, height)

        yield  # the text encoder is its own slice

        # 5. Denoising loop
        latents = yield from self._denoise_steps(
            latents,
            sigmas,
            cap_feats,
            num_steps,
            cancel_flag=cancel_flag,
            on_step=on_step,
            controlnet=controlnet,
            control_image=control_context,
            control_scale=control_scale,
        )

        yield  # the VAE decode is its own slice
        # 6+7. VAE decode (auto-tile for large images to reduce peak memory) and PNG
        return self._finish(latents, width, height)

    def _load_image_to_tensor(
        self, image_data: bytes, target_wh: tuple[int, int] | None = None
    ) -> tuple[mx.array, int, int]:
        """Load image bytes → (1, 3, H, W) float tensor in [-1, 1].

        Accepts PNG or JPEG bytes. `target_wh=(w,h)` resizes (e.g. a ControlNet map
        MUST match the generation size, else its latent patches misalign with the
        noise patches and the control hints land on the wrong positions).
        """
        from PIL import Image as PILImage

        pil = PILImage.open(io.BytesIO(image_data)).convert("RGB")
        if target_wh is not None and pil.size != tuple(target_wh):
            pil = pil.resize(tuple(target_wh), PILImage.BICUBIC)
        w, h = pil.size
        arr = np.array(pil, dtype=np.float32) / 255.0  # (H, W, 3)
        arr = (arr - 0.5) / 0.5  # normalize to [-1, 1]
        arr = arr.transpose(2, 0, 1)  # (3, H, W)
        tensor = mx.array(arr[np.newaxis, :, :, :])  # (1, 3, H, W)
        return tensor, h, w

    def _run_img2img_pipeline(self, *args, **kwargs) -> bytes:
        """Run the pipeline to the end in the calling thread (all steps in one task)."""
        return _drain_steps(self._img2img_steps(*args, **kwargs))

    def _img2img_steps(
        self,
        prompt: str,
        image_data: bytes,
        width: int,
        height: int,
        num_steps: int,
        seed: int,
        denoise_strength: float = 0.8,
        cancel_flag=None,
    ) -> Generator[None, None, bytes]:
        """Run image-to-image pipeline: encode source, add noise, partial denoise.

        Pipeline:
        1. Load source image → pixel tensor → encode to latents (VAE encoder)
        2. Add noise to latents at the appropriate timestep determined by denoise_strength
        3. Run partial denoising from the noised latents
        4. VAE decode → image

        Args:
            prompt: Text prompt for conditioning.
            image_data: Source image bytes (PNG/JPEG).
            width: Output width.
            height: Output height.
            num_steps: Denoising steps.
            seed: Random seed.
            denoise_strength: How much to re-denoise (0.0=keep source, 1.0=full noise).
        """
        # 1. Load and encode source image
        image_tensor, img_h, img_w = self._load_image_to_tensor(image_data)
        # Resize to target dimensions if needed
        if img_h != height or img_w != width:
            from PIL import Image as PILImage

            pil = (
                PILImage.open(io.BytesIO(image_data))
                .convert("RGB")
                .resize((width, height), PILImage.LANCZOS)
            )
            arr = np.array(pil, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            arr = arr.transpose(2, 0, 1)[np.newaxis, :, :, :]
            image_tensor = mx.array(arr)

        source_latents = self._vae.encode_deterministic(image_tensor)
        mx.eval(source_latents)

        # Add frame dimension for transformer: (16, 1, H/8, W/8)
        source_latents_4d = source_latents[:, np.newaxis, :, :]

        # 2. Tokenize prompt
        # Tokenize + text-encode via the shared path ((word:weight) emphasis +
        # inline-LoRA-tag stripping handled centrally).
        cap_feats = self._encode_prompt(prompt)

        # 4. Compute sigma schedule (respects YUNSHU_DIFFUSION_SCHEDULER opt-in)
        sigmas = self._resolve_sigmas(num_steps, width, height)

        # 5. Add noise to source latents based on denoise_strength
        # Higher denoise_strength → start from later timestep (more noise)
        # denoise_strength=1.0: start from pure noise (timestep 0)
        # denoise_strength=0.0: keep source latents exactly (timestep = num_steps)
        latent_h = height // 8
        latent_w = width // 8
        noise = mx.random.normal(
            shape=[16, 1, latent_h, latent_w],
            key=mx.random.key(seed),
        ).astype(mx.float16)

        # Determine the starting step based on denoise_strength
        # Start from step at index: num_steps * (1 - denoise_strength)
        start_step = denoise_start_step(num_steps, denoise_strength)

        if start_step == 0 and denoise_strength >= 1.0:
            # Full denoising from pure noise (same as text2img)
            latents = noise
        else:
            # Blend source latents with noise at the starting timestep's sigma
            sigma_start = sigmas[start_step]
            # Flow-matching interpolation: latents = (1 - sigma) * source + sigma * noise
            latents = (1.0 - sigma_start) * source_latents_4d.astype(
                mx.float16
            ) + sigma_start * noise

        mx.eval(latents)

        # 6. Partial denoising loop (from start_step to num_steps)
        latents = yield from self._denoise_steps(
            latents,
            sigmas,
            cap_feats,
            num_steps,
            start_step=start_step,
            cancel_flag=cancel_flag,
        )
        yield  # the VAE decode (and paste-back) is its own slice
        # 7. VAE decode (auto-tile for large images) and PNG
        return self._finish(latents, width, height)

    def _run_inpaint_pipeline(self, *args, **kwargs) -> bytes:
        """Run the pipeline to the end in the calling thread (all steps in one task)."""
        return _drain_steps(self._inpaint_steps(*args, **kwargs))

    def _inpaint_steps(
        self,
        prompt: str,
        image_data: bytes,
        mask_data: bytes | None,
        mask_base64: str | None,
        width: int,
        height: int,
        num_steps: int,
        seed: int,
        denoise_strength: float = 1.0,
        cancel_flag=None,
    ) -> Generator[None, None, bytes]:
        """Run inpainting: fill masked regions of an image guided by prompt.

        Pipeline:
        1. Load image → pixel tensor → encode to latents (VAE encoder)
        2. Load/create mask → downsample to latent resolution
        3. Create noise latents; blend: masked_latents = (1-mask)*known_latents + mask*noise
        4. Denoise with mask-aware blending at each step
        5. VAE decode → image

        Args:
            prompt: Text prompt for inpainting.
            image_data: Source image bytes (PNG/JPEG).
            mask_data: PNG whose transparent areas are edited (``_load_mask``). Optional.
            mask_base64: Base64-encoded mask. Used if mask_data is None.
            width: Output width.
            height: Output height.
            num_steps: Denoising steps.
            seed: Random seed.
            denoise_strength: How much to re-denoise masked region (1.0=full).
        """
        # 1. Load and encode source image
        image_tensor, img_h, img_w = self._load_image_to_tensor(image_data)
        # Resize to target dimensions if needed
        if img_h != height or img_w != width:
            from PIL import Image as PILImage

            pil = (
                PILImage.open(io.BytesIO(image_data))
                .convert("RGB")
                .resize((width, height), PILImage.LANCZOS)
            )
            arr = np.array(pil, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            arr = arr.transpose(2, 0, 1)[np.newaxis, :, :, :]
            image_tensor = mx.array(arr)

        known_latents = self._vae.encode_deterministic(image_tensor)
        mx.eval(known_latents)

        latent_h = height // 8
        latent_w = width // 8

        # 2. Create mask tensor (latent res for the denoise loop + pixel res for
        # the final paste-back composite).
        _mask_px = None
        if mask_data is not None:
            mask_tensor = self._load_mask(mask_data, latent_h, latent_w)
            _mask_px = self._load_mask(mask_data, height, width)
        elif mask_base64 is not None:
            mask_bytes = base64.b64decode(mask_base64)
            mask_tensor = self._load_mask(mask_bytes, latent_h, latent_w)
            _mask_px = self._load_mask(mask_bytes, height, width)
        else:
            # No mask → full image inpainting (entire canvas); no paste-back needed.
            mask_tensor = mx.ones((1, 1, latent_h, latent_w), dtype=mx.float16)

        # Add frame dimension for transformer: (16, 1, H/8, W/8)
        known_latents_4d = known_latents[:, np.newaxis, :, :]  # (16, 1, H/8, W/8)
        mask_4d = mask_tensor  # (1, 1, H/8, W/8)

        # 3. Prepare noise latents
        noise = mx.random.normal(
            shape=[16, 1, latent_h, latent_w],
            key=mx.random.key(seed),
        ).astype(mx.float16)

        # Compute sigma schedule first — the masked-region init must be blended at
        # the sigma that MATCHES the timestep the loop starts on (flow-matching),
        # not a raw strength interpolation.
        # (respects YUNSHU_DIFFUSION_SCHEDULER opt-in)
        sigmas = self._resolve_sigmas(num_steps, width, height)

        # Apply denoise strength via a start-step, mirroring _run_img2img_pipeline.
        # The OLD code blended the masked region by `denoise_strength` (a raw lerp)
        # but then ran the loop from t=0 with sigma_0≈1.0 — telling the transformer
        # the input was PURE noise when it was only strength-noised. The masked
        # region was fed at the wrong sigma every step and over-denoised. Now we
        # pick start_step = num_steps*(1-strength) and blend at sigmas[start_step].
        start_step = denoise_start_step(num_steps, denoise_strength)
        sigma_start = sigmas[start_step]
        if start_step == 0 and denoise_strength >= 1.0:
            masked_init = noise
        else:
            # Flow-matching interpolation: x = (1 - sigma) * source + sigma * noise
            masked_init = (1.0 - sigma_start) * known_latents_4d + sigma_start * noise
        # Initialize the KEPT region noised to sigma_start TOO (not the clean
        # sigma≈0 encoding), so the FIRST denoise step (t=start_step) feeds the transformer an
        # ON-MANIFOLD kept context for the high-sigma timestep it is told. The old init left
        # the kept region clean while step 0 ran at sigma_start → off-distribution → boundary
        # seams at the worst (highest-sigma) step. The in-loop RePaint composite below already
        # does this for every step AFTER the first (re-noising to sigma_{t+1}); this extends it
        # to step 0. (At denoise_strength>=1 / start_step=0, sigma_start = sigmas[0] ≈ 0.94.)
        known_init = (1.0 - sigma_start) * known_latents_4d + sigma_start * noise
        latents = (1 - mask_4d) * known_init + mask_4d * masked_init

        mx.eval(latents)

        # 4. Tokenize prompt
        # Tokenize + text-encode via the shared path ((word:weight) emphasis +
        # inline-LoRA-tag stripping handled centrally).
        cap_feats = self._encode_prompt(prompt)

        # 7. Masked denoising loop
        def _repaint(denoised, t):
            # RePaint composite: re-noise the KEPT region to the CURRENT step's noise
            # level (sigma_{t+1}) before blending, so the model's context is on-manifold
            # for the timestep it was told. The old code kept the previous latents for
            # the kept region (clean, sigma~0) while the loop ran at high sigma, which
            # was off-distribution every step and left boundary seams (worst at the
            # early high-sigma steps). At the final step sigma_{t+1}=0 so the kept
            # region ends fully clean, matching the source exactly.
            sigma_next = sigmas[t + 1]
            known_at_sigma = (1 - sigma_next) * known_latents_4d + sigma_next * noise
            return (1 - mask_4d) * known_at_sigma + mask_4d * denoised

        latents = yield from self._denoise_steps(
            latents,
            sigmas,
            cap_feats,
            num_steps,
            start_step=start_step,
            cancel_flag=cancel_flag,
            after_step=_repaint,
        )
        yield  # the VAE decode (and paste-back) is its own slice

        # 8. VAE decode (auto-tile for large images), paste-back, PNG
        # Pixel-space paste-back of the SOURCE in the KEPT (unmasked) region. The
        # kept latents end at the clean VAE encoding (final sigma_next=0 from the trailing
        # schedule 0), so decode(latents) returns decode(encode(source)) there — a LOSSY VAE
        # round-trip that softens / colour-shifts / detail-degrades the WHOLE untouched area,
        # breaking the "unmasked region preserved from the original" contract (the router and
        # _load_mask docstrings). Composite the decoded result with the source in PIXEL space
        # (both in VAE [-1,1], shape (1,3,H,W); mask 1=inpaint/0=keep) so only the masked
        # region uses the freshly generated pixels and the kept region stays faithful.
        def _paste_back(image):
            if _mask_px is None:
                return image
            return self._composite_inpaint(image, image_tensor, _mask_px)

        return self._finish(latents, width, height, composite=_paste_back)

    @staticmethod
    def _composite_inpaint(
        generated: mx.array, source: mx.array, mask_px: mx.array
    ) -> mx.array:
        """Paste-back composite for inpaint.

        mask_px (1,1,H,W): 1.0 = inpainted (use generated), 0.0 = kept (use source).
        generated/source: (1,3,H,W) in the same value space. The mask broadcasts across the
        3 channels. Returns mask*generated + (1-mask)*source so the kept region is byte-exact
        to the source rather than a lossy decode(encode(source))."""
        m = mask_px.astype(generated.dtype)
        return m * generated + (1.0 - m) * source.astype(generated.dtype)

    def _load_mask(self, mask_data: bytes, height: int, width: int) -> mx.array:
        """An OpenAI-style edit mask as (1, 1, height, width) weights: a transparent pixel (alpha 0) is edited
        (1.0), an opaque one kept (0.0), anything between blends. ValueError for a mask with no alpha channel."""
        from PIL import Image as PILImage

        pil = PILImage.open(io.BytesIO(mask_data))
        if pil.mode not in ("RGBA", "LA", "PA") and "transparency" not in pil.info:
            raise ValueError(
                "mask needs an alpha channel: its transparent areas are the ones to edit (a PNG with transparency)"
            )
        alpha = pil.convert("RGBA").getchannel("A")
        alpha = alpha.resize((width, height), PILImage.BILINEAR)
        arr = 1.0 - np.array(alpha, dtype=np.float32) / 255.0
        return mx.array(arr[np.newaxis, np.newaxis, :, :]).astype(mx.float16)

    @tracks_active
    async def inpaint(
        self,
        prompt: str,
        image: bytes,
        mask: bytes | None = None,
        mask_base64: str | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        seed: int | None = None,
        denoise_strength: float = 1.0,
        cancel_event=None,
    ) -> bytes:
        """Inpaint masked regions of an image guided by a text prompt.

        Args:
            prompt: Text description of what to fill in.
            image: Source image bytes (PNG/JPEG).
            mask: PNG whose transparent areas are edited (``_load_mask``). Optional.
            mask_base64: Base64-encoded mask. Optional, used if mask bytes not provided.
            width: Output width.
            height: Output height.
            num_inference_steps: Number of denoising steps.
            seed: Random seed.
            denoise_strength: How much to re-denoise (1.0=full, 0.5=partial).

        Returns:
            PNG bytes of the inpainted image.
        """
        if self._transformer is None:
            raise RuntimeError("Engine not started")

        # Inline <lora:NAME:WEIGHT> tags were silently dropped on /edits + inpaint:
        # _run_inpaint_pipeline's _encode_prompt only STRIPS them. Apply + unload on the
        # executor thread (mirroring generate_image) so inline LoRA applies here too.
        _clean_prompt, _lora_tags = _parse_lora_tags(prompt)

        def _make(cancel_flag):  # honor cancel_event mid-diffusion
            def _inpaint_steps():
                _applied = self._apply_inline_loras(_lora_tags)
                try:
                    return (
                        yield from self._inpaint_steps(
                            prompt=_clean_prompt,
                            image_data=image,
                            mask_data=mask,
                            mask_base64=mask_base64,
                            width=width,
                            height=height,
                            num_steps=num_inference_steps,
                            seed=_seed_or_random(seed),
                            denoise_strength=denoise_strength,
                            cancel_flag=cancel_flag,
                        )
                    )
                finally:
                    if _applied:
                        self.unload_diffusion_lora()

            return _inpaint_steps()

        t0 = time.monotonic()
        png_bytes = await self._run_steps_cancellable(_make, cancel_event)
        elapsed = time.monotonic() - t0
        logger.info(f"Inpaint: {elapsed:.2f}s, prompt='{prompt[:50]}...'")
        return cast(bytes, png_bytes)

    @staticmethod
    def _to_png(image: mx.array) -> bytes:
        """Convert decoded image tensor to PNG bytes."""
        from PIL import Image as PILImage

        # image: (1, 3, H, W) or (3, H, W), float
        if image.ndim == 4:
            arr = np.array(image[0]).transpose(1, 2, 0)  # (H, W, 3)
        else:
            arr = np.array(image).transpose(1, 2, 0)
        # Denormalize: VAE outputs [-1, 1] → [0, 1]
        arr = np.clip(arr / 2.0 + 0.5, 0, 1)
        # ROUND before the uint8 cast. A bare .astype truncates toward zero,
        # biasing every channel down by up to ~1/255 vs the reference
        # (images * 255).round().astype("uint8") — a systematic parity drift on every
        # generated image (all endpoints share _to_png). Values are clipped to [0,1] so
        # round() cannot overflow 255.
        arr = (arr * 255).round().astype(np.uint8)
        pil = PILImage.fromarray(arr, mode="RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()

    def get_stats(self) -> dict:
        stats = {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
        }

        return stats

    def load_lora_adapter(
        self, adapter_path: str, rank: int = 8, scale: float = 20.0
    ) -> bool:
        """Load a LoRA adapter into the image transformer.

        The adapter's config should specify which layers to apply LoRA to.
        Typical targets: attention Q/V projections in the DiT transformer.
        """
        if self._transformer is None:
            logger.error("Cannot load LoRA: transformer not loaded")
            return False
        # Auto-route: a standalone .safetensors file is a diffusion/ComfyUI-format
        # LoRA (lora_down/lora_up/alpha on diffusion_model.layers.*), NOT the
        # mlx_lm.tuner directory format. Use the diffusion loader for it.
        import os as _os

        if _os.path.isfile(adapter_path) and adapter_path.endswith(".safetensors"):
            return self.load_diffusion_lora(adapter_path, strength=1.0)
        if not self._lora_lock.acquire(timeout=30):
            logger.error("Cannot load LoRA: lock contention")
            return False

        try:
            return self._load_lora_adapter_locked(adapter_path, rank, scale)
        finally:
            self._lora_lock.release()

    def _load_lora_adapter_locked(
        self, adapter_path: str, rank: int = 8, scale: float = 20.0
    ) -> bool:
        """Internal: load LoRA with lock already held."""
        import json
        from pathlib import Path

        adapter_dir = Path(adapter_path)
        config_path = adapter_dir / "adapter_config.json"

        if not config_path.exists():
            logger.error(f"No adapter_config.json in {adapter_path}")
            return False

        # Guard: prevent double-wrap (LoRALinear wrapping LoRALinear).
        # If _original_modules is non-empty, a LoRA adapter is already loaded
        # and must be unloaded first. Without this check, calling
        # load_lora_adapter twice wraps LoRALinear inside another LoRALinear,
        # producing garbage output.
        if self._original_modules:
            logger.error(
                "LoRA adapter already loaded — unload first to prevent double-wrap"
            )
            return False

        with open(config_path) as f:
            config = json.load(f)

        lora_params = config.get("lora_parameters", {})
        _rank = lora_params.get("rank", rank)
        _scale = lora_params.get("scale", scale)
        num_layers = config.get("num_layers", 16)

        try:
            from mlx_lm.tuner.lora import LoRALinear

            applied = 0
            for name, module in self._transformer.named_modules():
                if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                    continue
                if applied >= num_layers:
                    break
                # Apply to attention projections (standard LoRA targets).
                # The Z-Image DiT names them to_q/to_k/to_v/to_out (see
                # DiTAttention) — the old set {q_proj,v_proj,qkv} matched NOTHING
                # in self._transformer (those live only in the separate text
                # encoder), so a PEFT-format image LoRA directory loaded as a
                # silent 0-layer no-op that still returned success. Include both
                # naming conventions so transformer- and DiT-style models both hit.
                if any(
                    k in name
                    for k in (
                        "q_proj",
                        "v_proj",
                        "qkv",
                        "to_q",
                        "to_v",
                        "to_out",
                    )
                ):
                    self._original_modules[name] = module
                    # Derive dims from the weight and wrap the EXISTING module via
                    # from_base. MLX's nn.Linear has NO PyTorch-style in_features/
                    # out_features attributes (it exposes .weight of shape [out,in]),
                    # so the old LoRALinear(module.in_features, module.out_features,
                    # ...) raised AttributeError on every module → the whole PEFT
                    # load crashed→return False (masked by the FakeTransformer test
                    # only asserting isinstance(result, bool)). from_base also handles
                    # quantized base layers (the Z-Image transformer is 4-bit).
                    lora_layer = LoRALinear.from_base(
                        cast(Any, module), r=_rank, scale=_scale
                    )
                    # Set the LoRA layer on the parent module. The DiT keeps its
                    # blocks in plain Python lists (self.layers/noise_refiner/
                    # context_refiner), so named_modules() yields names like
                    # "layers.0.attention.to_q" — the mid-path "0" is a LIST INDEX,
                    # not an attribute. A bare getattr(parent, "0") raises
                    # AttributeError('list' object has no attribute '0'), which made
                    # EVERY PEFT-directory image LoRA crash→return False on the real
                    # transformer (the FakeTransformer test uses flat top-level
                    # modules, hiding it). Walk index-aware, like _resolve_lora_module.
                    parts = name.rsplit(".", 1)
                    if len(parts) == 2:
                        parent = self._walk_module_parent(parts[0])
                        if parent is not None:
                            setattr(parent, parts[1], lora_layer)
                    applied += 1

            # Don't report success when nothing was wrapped — a
            # 0-layer "load" silently does nothing (wrong target names, or a
            # standalone-.safetensors adapter that belongs on load_diffusion_lora).
            if applied == 0:
                logger.warning(
                    "LoRA adapter %s matched 0 attention modules in the transformer "
                    "(expected to_q/to_v/to_out or q_proj/v_proj/qkv) — not applied. "
                    "For standalone ComfyUI .safetensors adapters use load_diffusion_lora.",
                    adapter_path,
                )
                return False

            # Load adapter weights
            weights_path = adapter_dir / "adapters.safetensors"
            if weights_path.exists():
                self._transformer.load_weights(str(weights_path), strict=False)

            mx.eval(self._transformer.parameters())
            logger.info(f"LoRA adapter loaded: {adapter_path}, {applied} layers")

            return True
        except Exception as e:
            logger.error(f"Failed to load LoRA adapter: {e}", exc_info=True)
            # Restore original modules to prevent stale _original_modules from
            # blocking subsequent load_lora_adapter calls. Without this, a
            # partial failure (e.g. load_weights crash after some modules were
            # wrapped) leaves LoRALinear wrappers in place AND _original_modules
            # non-empty, so the next call hits the double-wrap guard and fails.
            try:
                for _name, _orig_mod in list(self._original_modules.items()):
                    _parts = _name.rsplit(".", 1)
                    if len(_parts) == 2:
                        _parent = self._walk_module_parent(_parts[0])
                        if _parent is not None:
                            setattr(_parent, _parts[1], _orig_mod)
                self._original_modules.clear()
            except Exception:
                logger.debug("LoRA partial failure restore failed", exc_info=True)
            return False

    def unload_lora_adapter(self) -> bool:
        """Restore original Linear modules, removing LoRA wrappers."""
        if self._transformer is None or not self._original_modules:
            return False
        if not self._lora_lock.acquire(timeout=30):
            logger.error("Cannot unload LoRA: lock contention")
            return False
        try:
            for name, orig_module in self._original_modules.items():
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    # Index-aware walk (mid-path list indices, e.g. "layers.0"); see
                    # the matching note in _load_lora_adapter_locked.
                    parent = self._walk_module_parent(parts[0])
                    if parent is not None:
                        setattr(parent, parts[1], orig_module)
            self._original_modules.clear()
            mx.eval(self._transformer.parameters())
            logger.info("LoRA adapter unloaded, original modules restored")
            return True
        except Exception as e:
            logger.error(f"Failed to unload LoRA adapter: {e}", exc_info=True)
            return False
        finally:
            self._lora_lock.release()

    def _walk_module_parent(self, dotted: str):
        """Walk a dotted module path (mid-path list indices like 'layers.0' allowed)
        from self._transformer and return the resolved object, or None if any hop
        fails. Used by the PEFT-directory LoRA load/unload to set/restore a wrapped
        submodule whose parent lives inside a Python list (the DiT blocks)."""
        obj = self._transformer
        for part in dotted.split("."):
            try:
                obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
            except (AttributeError, IndexError, KeyError, TypeError):
                return None
        return obj

    # ── Diffusion / ComfyUI-format LoRA (standalone .safetensors) ──
    def _resolve_lora_module(self, path: str):
        """Walk a dotted module path (with list indices, e.g. 'layers.0.attention.to_k')
        from self._transformer. Returns (target, parent, last_attr) or (None,None,None).
        The final attr is always a named attribute (setattr-able); list indices only
        occur mid-path."""
        parts = path.split(".")
        obj = self._transformer
        for p in parts[:-1]:
            try:
                obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
            except (AttributeError, IndexError, KeyError, TypeError):
                return None, None, None
        last = parts[-1]
        target = getattr(obj, last, None)
        return target, obj, last

    def _get_zimage_controlnet(self, path: str | None = None):
        """Lazy-load the Z-Image ControlNet (cached). ``path`` defaults to the ControlNet file of the models
        directory."""
        cn = self._zimage_controlnet
        if cn is not None:
            return cn
        if path is None:
            path = str(
                resolve_controlnet_file(
                    model_file_dirs(self._model_path, "controlnet", "ControlNet")
                )
            )
        from .zimage_controlnet import load_zimage_controlnet

        try:
            cn, n_loaded, n_total = load_zimage_controlnet(
                path, dim=self._transformer.dim
            )
        except ValueError as exc:  # mlx names the keys that do not match
            raise ValueError(
                f"{os.path.basename(path)} is not a ControlNet for this model: {str(exc)[:200]}"
            ) from exc
        logger.info(
            "Z-Image ControlNet loaded: %d/%d weights from %s", n_loaded, n_total, path
        )
        self._zimage_controlnet = cn
        return cn

    def _build_control_context(self, control_tensor):
        """Build the 33-ch control context = concat[control_latent(16), mask(1)=0,
        inpaint_latent(16)=0] for pure-control (non-inpaint) use. control_tensor is a
        preprocessed control-map image tensor accepted by the VAE encoder."""
        control_latent = self._vae.encode_deterministic(control_tensor)
        # Normalize to [C, F=1, h, w] (VAE may return [C,h,w] or [1,C,h,w]).
        if control_latent.ndim == 3:
            control_latent = control_latent[:, None, :, :]
        elif control_latent.ndim == 4 and control_latent.shape[0] == 1:
            control_latent = control_latent.transpose(1, 0, 2, 3)
        _, f, h, w = control_latent.shape
        mask = mx.zeros((1, f, h, w), dtype=control_latent.dtype)
        inpaint = mx.zeros((16, f, h, w), dtype=control_latent.dtype)
        return mx.concatenate([control_latent, mask, inpaint], axis=0)  # [33,1,h,w]

    def _run_real_controlnet(self, *args, **kwargs) -> bytes:
        """Run the ControlNet pipeline to the end in the calling thread (all steps in one task)."""
        return _drain_steps(self._controlnet_steps(*args, **kwargs))

    def _controlnet_steps(
        self,
        prompt: str,
        control_map_bytes: bytes,
        control_scale: float,
        width: int,
        height: int,
        num_steps: int,
        seed: int,
        controlnet_path: str | None = None,
        cancel_flag=None,
    ) -> Generator[None, None, bytes]:
        """Run the trained Z-Image Fun-Controlnet-Union pipeline. `control_map_bytes` is
        an ALREADY-PREPROCESSED control map (canny/depth/edge image bytes). Raises if the
        controlnet weights are unavailable. Must run on the MLX executor thread (loads the
        controlnet on first use). Single source of truth shared by generate_controlled_image
        (/generations control_image) and the dedicated /controlnet + /depth-guided routes."""
        cn = self._get_zimage_controlnet(controlnet_path)
        ctrl_tensor, _, _ = self._load_image_to_tensor(
            control_map_bytes, target_wh=(width, height)
        )
        ctx = self._build_control_context(ctrl_tensor)
        result = yield from self._pipeline_steps(
            prompt,
            width,
            height,
            num_steps,
            seed,
            controlnet=cn,
            control_context=ctx,
            control_scale=control_scale,
            cancel_flag=cancel_flag,
        )
        return cast(bytes, result)

    def _apply_inline_loras(self, tags) -> bool:
        """Load each (name, weight) inline-LoRA tag, stacking them; True when any loaded (the caller then unloads).
        A name that is not found, or a file that does not fit the model, raises ValueError and leaves nothing on."""
        if not tags:
            return False
        dirs = model_file_dirs(self._model_path, "loras", "lora", "Lora")
        files = [(str(resolve_lora_file(name, dirs)), weight) for name, weight in tags]
        try:
            for i, (path, weight) in enumerate(files):
                self.load_diffusion_lora(path, strength=weight, stack=i > 0)
        except BaseException:
            self.unload_diffusion_lora()
            raise
        return True

    def load_diffusion_lora(
        self, lora_path: str, strength: float = 1.0, stack: bool = False
    ) -> bool:
        """Wrap the transformer's Linears with a LoRA / LoKr ``.safetensors`` file (works on the 4-bit
        quantized Z-Image transformer). ``stack`` nests on an already loaded adapter. ValueError when the file does
        not fit the model."""
        if self._transformer is None:
            raise RuntimeError("engine not started")
        if not self._lora_lock.acquire(timeout=30):
            raise RuntimeError("cannot load the LoRA: lock contention")
        try:
            return self._load_diffusion_lora_locked(lora_path, strength, stack)
        finally:
            self._lora_lock.release()

    @staticmethod
    def _zimage_lora_key_remap(k: str) -> str:
        """Z-Image adapter: ComfyUI LoRA key → our module path. Strip the
        `diffusion_model.` prefix and collapse Sequential indices that our model
        flattened into a single nn.Linear.

        CRITICAL: the attention output projection is named
        `attention.to_out.0` in the ComfyUI/Flux/Z-Image reference (a Sequential
        whose [0] is the Linear), but our DiTAttention.to_out is a FLAT nn.Linear
        (see line 236, "Was [nn.Linear], now flat"). Without collapsing `.to_out.0`
        the remapped path stayed `...attention.to_out.0`, and _resolve_lora_module
        treated the trailing `0` as a list index → getattr(linear, "0") → None →
        the layer was SILENTLY skipped. That dropped the to_out adaptation on ALL
        30 DiT layers (12.5% of a real adapter's 240 modules) with no error, badly
        weakening every image LoRA — the product's primary feature.
        """
        for prefix in ("base_model.model.", "diffusion_model.", "transformer."):
            k = k.removeprefix(prefix)
        return k.replace("adaLN_modulation.0", "adaLN_modulation").replace(
            "attention.to_out.0", "attention.to_out"
        )

    def _lora_key_remap(self):
        """``_zimage_lora_key_remap``, plus kohya's underscore spelling (``lora_unet_layers_0_attention_to_q``)
        looked up among the transformer's own module names."""
        names: dict[str, str] = {}
        transformer = cast(Any, self._transformer)

        def remap(key: str) -> str:
            module, dot, rest = key.partition(".")
            for prefix in ("lora_unet_", "lora_transformer_"):
                if module.startswith(prefix):
                    if not names:
                        names.update(
                            (name.replace(".", "_"), name)
                            for name, _ in transformer.named_modules()
                        )
                    flat = module[len(prefix) :].replace("_to_out_0", "_to_out")
                    return names.get(flat, module) + dot + rest
            return self._zimage_lora_key_remap(key)

        return remap

    def _load_diffusion_lora_locked(
        self, lora_path: str, strength: float = 1.0, stack: bool = False
    ) -> bool:
        existing = getattr(self, "_diff_lora_restore", None) or []
        if existing and not stack:
            raise RuntimeError("a diffusion LoRA is already loaded")
        try:
            restore, applied = _df_load_diffusion_lora(
                lora_path,
                resolve_module=self._resolve_lora_module,
                key_remap=self._lora_key_remap(),
                strength=strength,
            )
        except ValueError as exc:
            raise ValueError(f"LoRA {os.path.basename(lora_path)}: {exc}") from exc
        self._diff_lora_restore = existing + restore  # stack onto any existing
        mx.eval(self._transformer.parameters())
        logger.info(
            "Diffusion LoRA loaded: %d modules (strength=%.2f, stack=%s)",
            applied,
            strength,
            stack,
        )
        return True

    def unload_diffusion_lora(self) -> bool:
        """Restore the original Linear modules wrapped by load_diffusion_lora."""
        restore = getattr(self, "_diff_lora_restore", None)
        if not restore:
            return False
        if not self._lora_lock.acquire(timeout=30):
            return False
        try:
            # Reverse order so stacked (nested) wrappers unwrap back to the original.
            for parent, attr, orig in reversed(restore):
                setattr(parent, attr, orig)
            self._diff_lora_restore = []
            mx.eval(self._transformer.parameters())
            logger.info("Diffusion LoRA unloaded")
            return True
        finally:
            self._lora_lock.release()
