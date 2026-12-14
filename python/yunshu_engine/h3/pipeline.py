# Upstream (derived): huggingface/diffusers (Apache-2.0) src/diffusers/modular_pipelines/minimax_h3/{denoise,decoders}.py (396d7a46)
"""MiniMax-H3 text-to-video+audio request driver: noise, the two sigma schedules, the stepped denoise loop and the
latent post-processing. Model-free (the DiT, text states and VAEs are passed in), so each phase's weights can be loaded
and released by the caller (phase-scoped residency) and the loop can be driven one slice at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
import numpy as np

from . import layout
from .dit import MiniMaxH3, rope_tables

VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
DEFAULT_STEPS = 50  # diffusers' default (49 evaluations there); no guidance (distilled into the weights): 1 evaluation / step
TURBO_STEPS = 6  # with the Turbo LoRA: 4-8 evaluations, 6 recommended
TURBO_RANGE = (4, 8)


@dataclass(frozen=True)
class Request:
    width: int
    height: int
    num_frames: int  # already aligned (17 n + 5)
    steps: int
    seed: int

    @property
    def latent_frames(self) -> int:
        return layout.video_latent_frames(self.num_frames)

    @property
    def latent_h(self) -> int:
        return self.height // layout.SPATIAL_RATIO

    @property
    def latent_w(self) -> int:
        return self.width // layout.SPATIAL_RATIO

    @property
    def audio_latents(self) -> int:
        return layout.audio_latent_frames(self.num_frames)


@dataclass
class Plan:
    """Everything the loop needs that does not depend on weights."""

    packed: layout.Packed
    sigmas_video: np.ndarray
    sigmas_audio: np.ndarray
    step_timesteps: list[np.ndarray]  # per step: distinct timesteps (sorted)
    step_index: list[np.ndarray]  # per step: per-row index into them
    runs: list[tuple[int, int, int]]
    n_text: int
    n_audio: int
    n_video: int

    @property
    def steps(self) -> int:
        return len(self.step_timesteps)


def plan(req: Request, n_text: int) -> Plan:
    p = layout.build_packed(
        n_text, req.latent_frames, req.latent_h, req.latent_w, req.audio_latents
    )
    # ``steps`` is the number of DiT evaluations: the grid has one more point (the terminal 0 has no evaluation)
    sv = layout.sigma_schedule(req.steps + 1, VIDEO_SHIFT)
    sa = layout.sigma_schedule(req.steps + 1, AUDIO_SHIFT)
    if len(sv) != len(sa):
        raise ValueError("video and audio schedules collapsed to different lengths")
    uniq, idx = [], []
    for i in range(len(sv) - 1):
        u, inv = layout.row_timesteps(
            p.seq_len,
            p.video_indices,
            p.audio_indices,
            float(np.float32(1.0) - sv[i]),
            float(np.float32(1.0) - sa[i]),
        )
        uniq.append(u)
        idx.append(inv)
    n_audio, n_video = len(p.audio_indices), len(p.video_indices)
    runs = [
        (0, n_text, layout.TEXT_TAG),
        (n_text, n_text + n_audio, layout.AUDIO_TAG),
        (n_text + n_audio, p.seq_len, layout.VIDEO_TAG),
    ]
    return Plan(p, sv, sa, uniq, idx, runs, n_text, n_audio, n_video)


def initial_noise(req: Request, seed: int | None = None) -> tuple[mx.array, mx.array]:
    """Video noise (rows, 96) and audio noise (2 * Na, 32), float32. The draw order and shapes are exactly the
    mlx-h3 reference's (global seed, then a (1, 24, T, H, W) video tensor, then a (1, 32, 2, Na) audio tensor), so
    the same seed starts both pipelines from the same latents."""
    mx.random.seed(req.seed if seed is None else seed)
    video = mx.random.normal(
        (
            1,
            layout.VIDEO_LATENT_CHANNELS,
            req.latent_frames,
            req.latent_h,
            req.latent_w,
        )
    )
    audio = mx.random.normal(
        (1, layout.AUDIO_LATENT_CHANNELS, layout.AUDIO_CHANNELS, req.audio_latents)
    )
    video_rows = mx.array(layout.patchify_video(np.array(video)))
    # (1, 32, 2, Na) -> rows (2 * Na, 32): row c * Na + n holds channel vector of audio channel c at time n.
    audio_rows = mx.array(
        np.array(audio)[0].transpose(1, 2, 0).reshape(-1, layout.AUDIO_LATENT_CHANNELS)
    )
    return video_rows, audio_rows


def _euler(
    sample: mx.array, v: mx.array, t: float, sigma: float, sigma_next: float
) -> mx.array:
    """x0 = x + (1 - t) v ; x' = r x + (1 - r) x0, r = sigma_next / sigma (float32)."""
    x0 = sample + mx.array(cast("Any", np.float32(1.0) - np.float32(t))) * v
    r = mx.array(cast("Any", np.float32(sigma_next) / np.float32(sigma)))
    return r * sample + (mx.array(cast("Any", np.float32(1.0))) - r) * x0


SOLVERS = ("euler", "res")


def res_weights(
    sigma: float, sigma_next: float, sigma_prev: float
) -> tuple[float, float, float]:
    """Coefficients of the second-order exponential multistep step (RES, Zhang et al.; the ``res_multistep`` of ComfyUI)
    in t = -log(sigma): ``x' = e^-h x + h (b1 x0 + b2 x0_prev)`` with ``h = t_next - t``. Their sum is the Euler weight
    (``h (b1 + b2) = 1 - e^-h``), so a constant x0 reduces to the first-order update. float64 on the host."""
    t, t_next, t_prev = -np.log(sigma), -np.log(sigma_next), -np.log(sigma_prev)
    h = t_next - t
    c2 = (t_prev - t) / h
    phi1 = -np.expm1(-h) / h  # phi1(-h) = (1 - e^-h) / h
    phi2 = (1.0 - phi1) / h  # phi2(-h)
    b1 = phi1 - phi2 / c2
    b2 = phi2 / c2
    return float(np.exp(-h)), float(h * b1), float(h * b2)


def _f32(value: float) -> mx.array:
    """A float32 scalar array (host float64 coefficients enter the update as float32, like the reference's)."""
    return mx.array(cast("Any", np.float32(value)))


def _res(
    sample: mx.array, x0: mx.array, x0_prev: mx.array, w: tuple[float, float, float]
) -> mx.array:
    decay, c1, c2 = (_f32(v) for v in w)
    return cast("mx.array", decay * sample + c1 * x0 + c2 * x0_prev)


def denoise_stepped(
    dit: MiniMaxH3,
    pl: Plan,
    refined_text: mx.array,
    video_rows: mx.array,
    audio_rows: mx.array,
    *,
    blocks_per_slice: int = 0,
    on_step: Callable[[int, int], None] | None = None,
    solver: str = "euler",
) -> Generator[int, None, tuple[mx.array, mx.array]]:
    """Run the schedule. Yields the step index at each pause point (after every ``blocks_per_slice`` blocks, and at
    the end of each step); returns the final (video_rows, audio_rows). Closing the generator abandons the request."""
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    rope = rope_tables(pl.packed.position_ids, dit.cfg)
    mx.eval(*rope, refined_text)
    n = pl.steps
    old_x0_v: mx.array | None = None
    old_x0_a: mx.array | None = None
    for i in range(n):
        x = dit.embed(video_rows, audio_rows, refined_text)
        gen = dit.forward_stepped(
            i,
            x,
            pl.runs,
            pl.step_index[i],
            rope,
            n_text=pl.n_text,
            n_audio=pl.n_audio,
            blocks_per_slice=blocks_per_slice,
        )
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                v_vel, a_vel = stop.value
                break
            yield i
        if solver == "res" and i > 0 and i + 1 < n:
            assert old_x0_v is not None and old_x0_a is not None
            # second order from the previous step's clean estimates (the last step is first order: sigma_next = 0)
            x0_v = video_rows + _f32(pl.sigmas_video[i]) * v_vel
            x0_a = audio_rows + _f32(pl.sigmas_audio[i]) * a_vel
            wv = res_weights(
                float(pl.sigmas_video[i]),
                float(pl.sigmas_video[i + 1]),
                float(pl.sigmas_video[i - 1]),
            )
            wa = res_weights(
                float(pl.sigmas_audio[i]),
                float(pl.sigmas_audio[i + 1]),
                float(pl.sigmas_audio[i - 1]),
            )
            video_rows = _res(video_rows, x0_v, old_x0_v, wv)
            audio_rows = _res(audio_rows, x0_a, old_x0_a, wa)
        else:
            if solver == "res":
                x0_v = video_rows + _f32(pl.sigmas_video[i]) * v_vel
                x0_a = audio_rows + _f32(pl.sigmas_audio[i]) * a_vel
            t_video = float(np.float32(1.0) - pl.sigmas_video[i])
            t_audio = float(np.float32(1.0) - pl.sigmas_audio[i])
            video_rows = _euler(
                video_rows,
                v_vel,
                t_video,
                float(pl.sigmas_video[i]),
                float(pl.sigmas_video[i + 1]),
            )
            audio_rows = _euler(
                audio_rows,
                a_vel,
                t_audio,
                float(pl.sigmas_audio[i]),
                float(pl.sigmas_audio[i + 1]),
            )
        if solver == "res":
            old_x0_v, old_x0_a = x0_v, x0_a
        mx.eval(video_rows, audio_rows)
        if on_step:
            on_step(i + 1, n)
        yield i
    return video_rows, audio_rows


def to_latents(
    req: Request, video_rows: mx.array, audio_rows: mx.array
) -> tuple[np.ndarray, np.ndarray]:
    """Rows -> (1, 24, T, H, W) video latents and (2, 32, Na) audio latents (still normalised)."""
    video = layout.unpatchify_video(
        np.array(video_rows), req.latent_frames, req.latent_h, req.latent_w
    )
    audio = np.array(audio_rows).reshape(
        layout.AUDIO_CHANNELS, req.audio_latents, layout.AUDIO_LATENT_CHANNELS
    )
    return video, audio.transpose(0, 2, 1).copy()


def denormalise(
    latents: np.ndarray, mean: Sequence[float], std: Sequence[float]
) -> np.ndarray:
    shape = (1, -1) + (1,) * (latents.ndim - 2)
    return latents * np.asarray(std, np.float32).reshape(shape) + np.asarray(
        mean, np.float32
    ).reshape(shape)
