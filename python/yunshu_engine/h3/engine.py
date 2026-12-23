"""MiniMax-H3 text-to-video+audio engine.

A request is one generator (``_steps``) driven by ``run_stepped``: every ``yield`` is a place where a decode round of the
main LLM may run (the shared MLX thread runs one engine task per advance), and closing the generator is how a cancel
takes effect at a step boundary. Residency is phase-scoped, so a request never holds more than one large model:

    text encoder (30 GB q8) -> release -> DiT (20.5 GB trunk after the AdaLN weights are dropped) -> release
    -> video VAE (5 GB) -> release -> audio VAE (0.6 GB) -> release -> mux

Between requests the engine keeps nothing but the tokenizer and the bundle's file list.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..active_tracking import tracks_active
from ..exceptions import ModelLoadError
from ..modality_engine import ModalityEngine
from ..types import EngineConfig
from . import layout, pipeline
from .bundle import Bundle, find_bundle
from .lora import attach_lora
from .mux import mux_mp4, to_uint8_frames
from .weights import dequantize_linears, load_dit, materialise_stepped

logger = logging.getLogger(__name__)

LICENSE_NOTE = (
    "MiniMax H3 is under the MiniMax H3 Community License: not available in the EU, UK, South Korea or the United "
    "States; commercial products above US$20M yearly revenue need a separate licence; every user must be bound to the "
    "Acceptable Use Policy and 'MiniMax H3' must be shown on a commercial UI (see docs/guides/VIDEO.md)."
)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


@dataclass
class VideoResult:
    path: str
    seconds: float
    width: int
    height: int
    frames: int
    steps: int
    seed: int
    timings: dict[str, float] = field(default_factory=dict)
    peak_gib: float = 0.0


def peak_bytes_estimate(
    width: int, height: int, num_frames: int, n_text: int = 512
) -> int:
    """Upper bound of one request's resident bytes: the largest phase (the text encoder, 30 GB, or the DiT trunk 20.5 GB +
    the packed activations). Activations of the DiT: a few (S, hidden) bf16 tensors + the MLP's (S, 2 * 14336) +
    the SDPA workspace."""
    p = pipeline.Request(width, height, num_frames, 2, 0)
    s = (
        n_text
        + p.latent_frames * (p.latent_h // 2) * (p.latent_w // 2)
        + p.audio_latents * layout.AUDIO_CHANNELS
    )
    act = s * (5376 * 2 * 8 + 28672 * 2 * 2 + 7168 * 2 * 4)
    return max(31 << 30, int(20.6e9) + act + (2 << 30))


class H3VideoEngine(ModalityEngine):
    """``generate_video`` over the H3 bundle in ``model_path``."""

    modality = (
        ""  # one placement key per aux modality; video always runs on the GPU thread
    )
    default_steps = pipeline.DEFAULT_STEPS
    #: experiment (SPEC-41 step 4): run the trunk as dense bf16 (the q8 values dequantized once) instead of 8-bit qmm
    dense_trunk = False
    #: SSD streaming (SPEC-41): read each DiT block from the file as the forward reaches it (resident ~1 GB, not 20.5)
    stream_blocks = False
    #: sampler for the base model: 'res' (second-order exponential multistep, what the mlx-h3 reference runs: 28.6 dB
    #: PSNR to its clip at 20 steps, euler 18.1 dB) or 'euler'. Turbo always runs euler (the LoRA is trained for it).
    solver = "res"

    def __init__(self, model_path: str, config: EngineConfig | None = None) -> None:
        super().__init__(model_path)
        self._config = config
        self._bundle: Bundle | None = None
        self._encode: Callable[[str], list[int]] | None = None

    # -- lifecycle -------------------------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def _load_sync(self) -> None:
        bundle = find_bundle(self._model_path)
        if bundle is None:
            raise ModelLoadError(
                f"'{self._model_path}' is not a MiniMax-H3 bundle (needs mlx-8bit/dit_fl2va_*.safetensors, "
                "mlx-8bit/te_*.safetensors, bf16/vae/minimax_h3_{video,audio}_vae_*.safetensors, tokenizer/tokenizer.json).",
                model_name=Path(self._model_path).name,
            )
        from .text_encoder import load_tokenizer

        logger.info("MiniMax-H3 bundle %s. %s", bundle.root, LICENSE_NOTE)
        self._encode = load_tokenizer(bundle.tokenizer)
        self._bundle = bundle

    def _release(self) -> None:
        self._bundle = None
        self._encode = None

    def workspace_bytes(self, entry: str, params: dict) -> int:
        # The admission estimate runs on the call's own arguments: `seconds` (the route) or `num_frames`, never a bare default
        # (the old default of 125 is not a legal 17 n + 5 count, so every request without num_frames failed here).
        frames = params.get("num_frames")
        if frames is None:
            frames = layout.frames_for_seconds(float(params.get("seconds") or 5.0))
        return peak_bytes_estimate(
            int(params.get("width") or 768),
            int(params.get("height") or 448),
            layout.align_num_frames(int(frames)),
        )

    def get_stats(self) -> dict:
        return {
            "model": self.model_name,
            "family": "minimax-h3",
            "quantization": "q8 (g32)",
        }

    # -- generation ------------------------------------------------------------------------------------------

    def _steps(
        self,
        prompt: str,
        req: pipeline.Request,
        out_path: str,
        progress: Callable[[float, str], None] | None,
        blocks_per_slice: int,
        result: dict[str, Any],
        turbo: bool = False,
    ) -> Generator[None]:
        bundle, encode = self._bundle, self._encode
        if bundle is None or encode is None:
            raise RuntimeError("Engine not started")
        t_all = time.perf_counter()
        timings: dict[str, float] = {}
        mx.reset_peak_memory()

        def note(phase: str, frac: float) -> None:
            timings[phase] = time.perf_counter() - t_all
            if progress:
                progress(frac, phase)

        ids = encode(prompt)
        if not ids:
            raise ValueError("prompt is empty")
        # 1. text encoder
        from .text_encoder import load_text_encoder

        te = load_text_encoder(bundle.text_encoder, materialise=False)
        yield from materialise_stepped(te)
        yield
        text_states = te(mx.array(ids, dtype=mx.int32))
        mx.eval(text_states)
        text_states = text_states.astype(mx.bfloat16)
        mx.eval(text_states)
        del te
        gc.collect()
        mx.clear_cache()
        note("text", 0.02)
        yield

        # 2. DiT
        pl = pipeline.plan(req, len(ids))
        if self.stream_blocks and (turbo or self.dense_trunk):
            raise ValueError(
                "block streaming cannot be combined with turbo or the dense trunk"
            )
        dit = load_dit(bundle.dit, materialise=False, stream=self.stream_blocks)
        if not self.stream_blocks:
            yield from materialise_stepped(dit)
        if turbo:
            if bundle.turbo_lora is None:
                raise ValueError(
                    "turbo needs adapters/minimax-h3-turbo/*.safetensors in the model directory"
                )
            attach_lora(dit, bundle.turbo_lora)
            yield
        dit.precompute(pl.step_timesteps)
        dit.drop_adaln()
        if self.dense_trunk:
            dequantize_linears(dit)
        gc.collect()
        mx.clear_cache()
        refined = dit.refine_text(text_states)
        mx.eval(refined)
        del text_states
        video_rows, audio_rows = pipeline.initial_noise(req)
        mx.eval(video_rows, audio_rows)
        note("dit_load", 0.05)
        yield

        def on_step(done: int, total: int) -> None:
            if progress:
                progress(0.05 + 0.85 * done / total, "denoise")

        video_rows, audio_rows = yield from _drive(
            pipeline.denoise_stepped(
                dit,
                pl,
                refined,
                video_rows,
                audio_rows,
                blocks_per_slice=blocks_per_slice,
                on_step=on_step,
                solver="euler" if turbo else self.solver,
            )
        )
        timings["denoise"] = time.perf_counter() - t_all
        v_lat, a_lat = pipeline.to_latents(req, video_rows, audio_rows)
        del dit, refined, video_rows, audio_rows
        gc.collect()
        mx.clear_cache()
        yield

        # 3. video VAE
        from .vae_weights import load_audio_vae, load_video_vae

        vae = load_video_vae(bundle.video_vae)
        yield
        z = pipeline.denormalise(v_lat, vae.config.latents_mean, vae.config.latents_std)
        pix = vae.decode(mx.array(z))
        pix = pix.astype(mx.float32)
        mean = mx.array(PIXEL_MEAN).reshape(1, 3, 1, 1, 1)
        std = mx.array(PIXEL_STD).reshape(1, 3, 1, 1, 1)
        pix = mx.clip(pix * std + mean, 0.0, 1.0)
        mx.eval(pix)
        video = np.array(pix)
        del vae, pix, z
        gc.collect()
        mx.clear_cache()
        note("video_vae", 0.96)
        yield

        # 4. audio VAE
        avae = load_audio_vae(bundle.audio_vae)
        za = pipeline.denormalise(
            a_lat, avae.config.latents_mean, avae.config.latents_std
        )
        wav = avae.decode(
            mx.array(za)
        )  # (2, 1, samples), stereo carried as two batch items
        mx.eval(wav)
        audio = np.array(wav.astype(mx.float32))[:, 0, :]
        rate = int(avae.config.sampling_rate)
        del avae, wav
        gc.collect()
        mx.clear_cache()
        note("audio_vae", 0.98)

        # pixel conversion and MP4 encoding are CPU work: the caller does them off this thread
        result["video"], result["audio"], result["rate"] = video, audio, rate
        result["timings"] = timings
        result["peak_gib"] = mx.get_peak_memory() / 2**30
        if result.get(
            "keep"
        ):  # a probe that compares arrays (scripts/research/s41_ours_run.py)
            result["frames_np"], result["audio_np"] = to_uint8_frames(video), audio

    @tracks_active
    async def generate_video(
        self,
        prompt: str,
        *,
        out_path: str,
        width: int = 768,
        height: int = 448,
        seconds: float | None = None,
        num_frames: int | None = None,
        steps: int | None = None,
        seed: int = 0,
        turbo: bool = False,
        progress: Callable[[float, str], None] | None = None,
        cancel_event=None,
    ) -> VideoResult:
        if self._bundle is None:
            raise RuntimeError("Engine not started")
        if num_frames is None:
            num_frames = layout.frames_for_seconds(
                seconds if seconds is not None else 5.0
            )
        if turbo and self._bundle.turbo_lora is None:
            raise ValueError(
                "turbo is not available: no adapters/minimax-h3-turbo/*.safetensors in the model directory"
            )
        n_steps = int(steps or (pipeline.TURBO_STEPS if turbo else self.default_steps))
        if turbo and not pipeline.TURBO_RANGE[0] <= n_steps <= pipeline.TURBO_RANGE[1]:
            raise ValueError(
                f"turbo takes {pipeline.TURBO_RANGE[0]}..{pipeline.TURBO_RANGE[1]} steps, got {n_steps}"
            )
        aligned = layout.validate_request(width, height, num_frames, n_steps)
        req = pipeline.Request(width, height, aligned, n_steps, seed)

        from .. import settings
        from ..engine_work import run_stepped

        sliced = float(settings.get("YUNSHU_AUX_SLICE_MS") or 0.0) > 0
        out: dict[str, Any] = {}
        t0 = time.monotonic()
        await run_stepped(
            self,
            lambda: self._steps(
                prompt, req, out_path, progress, 1 if sliced else 0, out, turbo
            ),
            workspace=peak_bytes_estimate(width, height, aligned),
            cancel_event=cancel_event,
        )
        frames = await _write_mp4(out_path, out)
        if progress is not None:
            progress(1.0, "mux")
        dt = time.monotonic() - t0
        logger.info(
            "MiniMax-H3 %dx%d %d frames %d steps: %.1fs peak %.1f GiB",
            width,
            height,
            aligned,
            n_steps,
            dt,
            out.get("peak_gib", 0.0),
        )
        return VideoResult(
            path=out_path,
            seconds=aligned / layout.FPS,
            width=width,
            height=height,
            frames=frames,
            steps=n_steps,
            seed=seed,
            timings=out.get("timings", {}),
            peak_gib=out.get("peak_gib", 0.0),
        )


async def _write_mp4(out_path: str, out: dict[str, Any]) -> int:
    """Encode the decoded video on a worker thread (the MLX thread stays free for the chat); returns the frame
    count. A cancelled caller's file is removed once the encoder lets go of it."""

    def encode() -> int:
        frames = to_uint8_frames(out.pop("video"))
        audio = out.pop("audio")
        mux_mp4(out_path, frames, audio, fps=layout.FPS, sample_rate=out["rate"])
        return int(frames.shape[0])

    task = asyncio.ensure_future(asyncio.to_thread(encode))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(lambda _: Path(out_path).unlink(missing_ok=True))
        raise


def _drive(gen: Generator[int, None, Any]) -> Generator[None, None, Any]:
    """Re-yield a denoise generator's pause points (dropping the step index) and return its value."""
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value
        yield
