# Upstream (derived): huggingface/diffusers (Apache-2.0) src/diffusers/modular_pipelines/minimax_h3/{before_denoise,modular_pipeline}.py (396d7a46)
"""MiniMax-H3 request geometry for the text-to-video+audio task: frame / latent arithmetic, the packed
``[text | target audio | target video]`` row layout, rotary positions, per-row timesteps and the schedule.

Numpy only (float64 where the reference is float64: the rotary grids are part of what the released weights were trained
against, and a last-bit difference in them is amplified by the bf16 transformer). No MLX here, so every function is
unit-testable on the CPU and the engine converts the arrays once per request.

Modality tags of a row: 0 video, 1 text, 2 audio (one AdaLN modulation set per (timestep, tag) pair).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
FPS = 24
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_CHANNELS = 2  # stereo, packed channel-major
VIDEO_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32
PATCH = (1, 2, 2)
SPATIAL_RATIO = (
    16  # video VAE: 16x spatial, so a 32-px canvas multiple is one patch row
)
CANVAS_MULTIPLE = SPATIAL_RATIO * PATCH[1]
CANVAS_MAX_PIXELS = 768 * 1344
TRAINED_MIN_SECONDS, MAX_SECONDS = (
    5.0,
    15.0,
)  # diffusers' released range; shorter clips run (smoke tests) but are off-distribution
FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = (
    17,
    5,
)  # 17 pixel frames <-> 5 latent frames (the VAE clip)
MAX_FRAMES = 362
KEYFRAME_NOISE_AUG = 0.999

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


def align_num_frames(num_frames: int) -> int:
    """Snap up to the next ``17 n + 5`` the video VAE can encode."""
    n = max(int(num_frames), 5)
    while n % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        n += 1
    return n


def video_latent_frames(num_frames: int) -> int:
    if num_frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        raise ValueError(f"num_frames must be 17 n + 5, got {num_frames}")
    return (num_frames - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2


def audio_latent_frames(num_frames: int) -> int:
    return int(round(num_frames / FPS * AUDIO_LATENTS_PER_SECOND))


def frames_for_seconds(seconds: float) -> int:
    """Pixel frames of a requested duration, rounded up to a legal count (10 s -> 243 frames = 10.125 s)."""
    return align_num_frames(int(np.ceil(seconds * FPS)))


def validate_request(width: int, height: int, num_frames: int, steps: int) -> int:
    """Raise ``ValueError`` for a request the model cannot serve; return the aligned frame count."""
    if (
        width % CANVAS_MULTIPLE
        or height % CANVAS_MULTIPLE
        or width < CANVAS_MULTIPLE
        or height < CANVAS_MULTIPLE
    ):
        raise ValueError(
            f"width and height must be multiples of {CANVAS_MULTIPLE}, got {width}x{height}"
        )
    if width * height > CANVAS_MAX_PIXELS:
        raise ValueError(
            f"canvas {width}x{height} exceeds the {CANVAS_MAX_PIXELS}-pixel limit"
        )
    aligned = align_num_frames(num_frames)
    if aligned > MAX_FRAMES:
        raise ValueError(
            f"{num_frames} frames (aligned {aligned}) exceeds the 15-second limit of {MAX_FRAMES}"
        )
    if steps < 1 or steps > 100:
        raise ValueError(f"steps must be 1..100, got {steps}")
    return aligned


@dataclass(frozen=True)
class Packed:
    """One request's packed sequence (no padding, one attention document)."""

    position_ids: np.ndarray  # (S, 3) float64 (t, h, w)
    token_tags: np.ndarray  # (S,) int32
    text_indices: np.ndarray
    audio_indices: np.ndarray
    video_indices: np.ndarray
    seq_len: int
    latent_frames: int
    latent_h: int
    latent_w: int
    audio_latents: int  # per channel


def patchify_video(latents: np.ndarray) -> np.ndarray:
    """(1, C, T, H, W) -> (rows, C * 4) rows ordered frame-major then row-major (patch 1x2x2)."""
    _, c, t, h, w = latents.shape
    pt, ph, pw = PATCH
    x = latents.reshape(1, c, t // pt, pt, h // ph, ph, w // pw, pw).transpose(
        0, 2, 4, 6, 1, 3, 5, 7
    )
    return x.reshape(-1, c * pt * ph * pw)


def unpatchify_video(rows: np.ndarray, t: int, h: int, w: int) -> np.ndarray:
    """Inverse of :func:`patchify_video`: (rows, C * 4) -> (1, C, T, H, W)."""
    pt, ph, pw = PATCH
    c = VIDEO_LATENT_CHANNELS
    x = rows.reshape(-1, t // pt, h // ph, w // pw, c, pt, ph, pw).transpose(
        0, 4, 1, 5, 2, 6, 3, 7
    )
    return x.reshape(-1, c, t, h, w)


def _spatial_grid(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return (
        np.linspace(left, left + ratio, dim // patch, endpoint=False)
        * _ROPE_SPATIAL_SCALE
    )


def _temporal_grid(frames: int, origin: float) -> np.ndarray:
    spans = np.array(
        [
            _ROPE_FRAME_RESCALE
            * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)]
            for i in range(frames)
        ],
        dtype=np.float64,
    )
    return origin + np.concatenate([np.zeros(1), np.cumsum(spans[:-1])])


def build_packed(
    num_text: int, latent_frames: int, latent_h: int, latent_w: int, audio_latents: int
) -> Packed:
    """``[text | target audio | target video]`` with the reference's positions (text rows sit on the time axis at their
    row index; the media rows continue that clock, so the text length shifts it)."""
    ph, pw = PATCH[1], PATCH[2]
    rows_per_frame = (latent_h // ph) * (latent_w // pw)
    audio_rows = audio_latents * AUDIO_CHANNELS
    video_rows = latent_frames * rows_per_frame
    seq = num_text + audio_rows + video_rows
    audio_start, video_start = num_text, num_text + audio_rows

    pos = np.zeros((seq, 3), dtype=np.float64)
    pos[:num_text, 0] = np.arange(num_text, dtype=np.float64)

    sqrt_area = np.sqrt(latent_h * latent_w)
    hg, wg = (
        _spatial_grid(latent_h, ph, sqrt_area),
        _spatial_grid(latent_w, pw, sqrt_area),
    )
    mesh = np.meshgrid(hg, wg, indexing="ij")
    frame_grid = np.stack([m.reshape(-1) for m in mesh], axis=-1)  # (rows_per_frame, 2)

    # audio: channel-major, shares the video clock (one unit per 40 Hz latent = 24 fps * 5/3), pinned to the two
    # extremes of the width grid, no height coordinate
    pos[audio_start:video_start, 0] = np.tile(
        num_text + np.arange(audio_latents, dtype=np.float64), AUDIO_CHANNELS
    )
    pos[audio_start:video_start, 2] = np.concatenate(
        [np.full(audio_latents, wg[0]), np.full(audio_rows - audio_latents, wg[-1])]
    )
    vid = np.empty((latent_frames, rows_per_frame, 3), dtype=np.float64)
    vid[:, :, 0] = _temporal_grid(latent_frames, float(num_text))[:, None]
    vid[:, :, 1:] = frame_grid[None]
    pos[video_start:] = vid.reshape(-1, 3)

    tags = np.empty(seq, dtype=np.int32)
    tags[:num_text] = TEXT_TAG
    tags[audio_start:video_start] = AUDIO_TAG
    tags[video_start:] = VIDEO_TAG
    return Packed(
        position_ids=pos,
        token_tags=tags,
        text_indices=np.arange(num_text),
        audio_indices=np.arange(audio_start, video_start),
        video_indices=np.arange(video_start, seq),
        seq_len=seq,
        latent_frames=latent_frames,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_latents=audio_latents,
    )


def sigma_schedule(steps: int, shift: float) -> np.ndarray:
    """``linspace(1, 0, steps)`` through ``s*x / (1 + (s-1)*x)`` (float32, consecutive duplicates collapsed): ``steps``
    sigmas, ``steps - 1`` model evaluations (the terminal 0 has none). Video shift 12.0, audio shift 3.0."""
    base = np.linspace(1.0, 0.0, int(steps), dtype=np.float32)
    s = np.float32(shift)
    sig = (s * base / (np.float32(1) + (s - np.float32(1)) * base)).astype(np.float32)
    keep = np.concatenate([[True], sig[1:] != sig[:-1]])
    return cast("np.ndarray", sig[keep])


def row_timesteps(
    seq_len: int,
    video_indices: np.ndarray,
    audio_indices: np.ndarray,
    t_video: float,
    t_audio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Distinct timesteps (sorted) and each row's index into them. Text rows inherit the video timestep; with no
    conditioning rows (text-to-video) that leaves two distinct values."""
    rows = np.full(seq_len, t_video, dtype=np.float32)
    rows[audio_indices] = t_audio
    uniq, inverse = np.unique(rows, return_inverse=True)
    return uniq.astype(np.float32), inverse.astype(np.int32)


def euler_blend(
    sample: np.ndarray, velocity: np.ndarray, t: float, sigma: float, sigma_next: float
) -> np.ndarray:
    """Reference update (numpy form, used by tests and as the spec of the MLX one): ``x0 = x + (1 - t) v`` then
    ``x_next = r x + (1 - r) x0`` with ``r = sigma_next / sigma``, in float32."""
    x = sample.astype(np.float32)
    x0 = x + np.float32(1.0 - t) * velocity.astype(np.float32)
    r = np.float32(sigma_next) / np.float32(sigma)
    return r * x + (np.float32(1.0) - r) * x0
