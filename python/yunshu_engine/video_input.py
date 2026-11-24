"""Decoding a request's video into frames + metadata for a processor that takes whole videos.

Runs on a worker thread (not the MLX thread): OpenCV decode of a clip takes long enough to stall every
decode row. The sampling rule is mlx-vlm's own (``resolve_video_sampling``: the caller, then the processor's
declared fps / frame limits, then the library defaults), with Yunshu's two settings on top and a cap on the
decoded RGB bytes, because the processors' default of up to 768 frames would hold gigabytes of 8-bit frames
before the processor resizes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import settings


@dataclass
class LoadedVideo:
    frames: Any  # (T, C, H, W) uint8 numpy array
    metadata: Any  # mlx_vlm.utils.VideoMetadata (source frame indices, fps, size)


@dataclass
class FrameGroup:
    """A video whose ``count`` frames travel as image placeholders (the model takes no whole videos)."""

    count: int


def frame_cap(height: int, width: int, budget_bytes: int) -> int:
    """Most 8-bit RGB frames of this size that fit ``budget_bytes``."""
    return max(1, budget_bytes // max(1, 3 * height * width))


def load_video_file(processor: Any, path: str) -> LoadedVideo:
    import cv2
    from mlx_vlm.utils import VideoSampling, load_video, resolve_video_sampling

    overrides: dict[str, Any] = {}
    fps = settings.get("YUNSHU_VIDEO_FPS")
    if fps:
        overrides["fps"] = float(fps)
    limit = int(settings.get("YUNSHU_VIDEO_MAX_FRAMES") or 0)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        cap.release()
    sampling = resolve_video_sampling(processor, overrides)
    budget = int(settings.get("YUNSHU_VIDEO_DECODE_MB")) * 1024 * 1024
    ceiling = min(
        sampling.max_frames or 1 << 30,
        limit or 1 << 30,
        frame_cap(height, width, budget),
    )
    ceiling = max(ceiling, sampling.frame_factor or 2)
    component = getattr(processor, "video_processor", None)
    sampler = (
        getattr(component, "sample_frames", None)
        if getattr(component, "sample_frames_in_loader", False)
        else None
    )
    frames, meta = load_video(
        path,
        VideoSampling(
            fps=sampling.fps,
            min_frames=min(sampling.min_frames or 1, ceiling),
            max_frames=ceiling,
            frame_factor=sampling.frame_factor,
        ),
        frame_sampler=sampler,
    )
    return LoadedVideo(frames=frames, metadata=meta)
