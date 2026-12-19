"""MP4 muxing for a generated clip: H.264 video + AAC stereo audio, in process with PyAV (the ``audio`` extra; no system
ffmpeg). Pure numpy in / file out, so it is testable without a model."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np

VIDEO_CRF = "18"


def mux_mp4(
    path: str | Path,
    frames: np.ndarray,
    audio: np.ndarray,
    *,
    fps: int = 24,
    sample_rate: int = 32000,
) -> Path:
    """``frames`` uint8 (F, H, W, 3) RGB, ``audio`` float (2, S) in [-1, 1] -> ``path`` (written atomically)."""
    import av

    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(
            f"expected uint8 frames (F, H, W, 3), got {frames.dtype} {frames.shape}"
        )
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError(f"expected stereo audio (2, S), got {audio.shape}")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    _f, height, width, _ = frames.shape
    with av.open(str(tmp), "w", format="mp4") as out:
        vs = out.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = width, height, "yuv420p"
        vs.options = {"crf": VIDEO_CRF, "preset": "medium"}
        as_ = out.add_stream("aac", rate=sample_rate)
        as_.layout = "stereo"
        for img in frames:
            for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(pkt)
        for pkt in vs.encode():
            out.mux(pkt)
        pcm = np.clip(audio, -1.0, 1.0).astype(np.float32)
        step = 1024
        for off in range(0, pcm.shape[1], step):
            chunk = np.ascontiguousarray(pcm[:, off : off + step])
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            frame.sample_rate = sample_rate
            frame.pts = off
            for apkt in as_.encode(frame):
                out.mux(apkt)
        for apkt in as_.encode():
            out.mux(apkt)
    tmp.replace(dest)
    return dest


def to_uint8_frames(video: np.ndarray) -> np.ndarray:
    """(1, 3, F, H, W) float in [0, 1] -> (F, H, W, 3) uint8 with round-to-nearest."""
    v = np.clip(video[0].transpose(1, 2, 3, 0) * 255.0 + 0.5, 0.0, 255.0)
    return cast("np.ndarray", v.astype(np.uint8))
