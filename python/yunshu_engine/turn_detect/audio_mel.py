# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): fishaudio/realtime1-mini-atd (Apache-2.0) audio_mel.py @ 3fd38d6f911f669452215168e4f97811acee70f7
# Adapted from Fish Audio Realtime1-Mini-ATD audio_mel.py (Apache-2.0).
"""Causal 16 kHz log-mel frontend for Fish ATD."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_FFT = 400
HOP = 160
CHUNK_FRAMES = 32


@dataclass(frozen=True)
class MelCalibration:
    floor: float
    norm_offset: float = 4.0
    norm_scale: float = 4.0

    @classmethod
    def load(cls, path: str | Path) -> "MelCalibration":
        doc = json.loads(Path(path).read_text())
        for key, expected in (
            ("sample_rate", 16000),
            ("n_fft", 400),
            ("win_length", 400),
            ("hop_length", 160),
            ("n_mels", 128),
            ("f_min", 0),
            ("f_max", 8000),
            ("center", False),
        ):
            if doc.get(key, expected) != expected:
                raise ValueError(f"unsupported {key}: {doc[key]!r}")
        result = cls(
            float(doc["floor"]),
            float(doc.get("norm_offset", 4)),
            float(doc.get("norm_scale", 4)),
        )
        if (
            not all(
                math.isfinite(x)
                for x in (result.floor, result.norm_offset, result.norm_scale)
            )
            or result.norm_scale <= 0
        ):
            raise ValueError("invalid mel calibration")
        return result


def _filterbank() -> np.ndarray:
    step = math.log(6.4) / 27
    max_mel = 15 + math.log(8) / step
    mels = np.linspace(0, max_mel, 130, dtype=np.float32)
    hz = np.where(mels >= 15, 1000 * np.exp(step * (mels - 15)), (200 / 3) * mels)
    freq = np.linspace(0, 8000, 201, dtype=np.float32)
    slopes = hz[None, :] - freq[:, None]
    delta = np.diff(hz)
    return (
        np.maximum(
            0, np.minimum(-slopes[:, :-2] / delta[:-1], slopes[:, 2:] / delta[1:])
        )
        * (2 / (hz[2:] - hz[:-2]))
    ).astype(np.float32)


class StreamingLogMel:
    """Finalize immutable STFT frames and expose 300-frame chunk windows."""

    def __init__(self, calibration: MelCalibration):
        self.calibration = calibration
        self._fb = _filterbank()
        self._window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        self._pcm = np.empty(0, dtype=np.float32)
        self._frames = np.empty((128, 0), dtype=np.float32)
        self.samples_seen = 0
        self._frame_offset = 0

    @property
    def frames_final(self) -> int:
        return self._frame_offset + self._frames.shape[1]

    def append(self, pcm: np.ndarray) -> int:
        samples = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self.samples_seen += samples.size
        self._pcm = np.concatenate((self._pcm, samples))
        count = max(0, (self._pcm.size - N_FFT) // HOP + 1)
        if count:
            frames = np.lib.stride_tricks.sliding_window_view(self._pcm, N_FFT)[::HOP][
                :count
            ]
            power = np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2
            logs = np.log10(np.maximum(power @ self._fb, 1e-10)).T.astype(np.float32)
            self._frames = np.concatenate((self._frames, logs), axis=1)
            self._pcm = self._pcm[count * HOP :].copy()
        return count

    def discard_before(self, frame: int) -> None:
        """Release finalized frames older than an absolute frame index."""
        if not self._frame_offset <= frame <= self.frames_final:
            raise ValueError("invalid frame discard boundary")
        self._frames = self._frames[:, frame - self._frame_offset :].copy()
        self._frame_offset = frame

    def history_window(
        self, chunk: int, frames: int = 300, start_frame: int = 0
    ) -> np.ndarray | None:
        if chunk < 0 or frames <= 0 or not 0 <= start_frame <= chunk * CHUNK_FRAMES:
            raise ValueError("invalid chunk window")
        hi = (chunk + 1) * CHUNK_FRAMES
        if hi > self.frames_final:
            return None
        lo = hi - frames
        first = max(lo, start_frame)
        if first < self._frame_offset:
            raise ValueError("requested mel history has been discarded")
        c = self.calibration
        block = (
            np.maximum(
                self._frames[:, first - self._frame_offset : hi - self._frame_offset],
                c.floor,
            )
            + c.norm_offset
        ) / c.norm_scale
        return np.pad(block, ((0, 0), (first - lo, 0)))


def log_mel(pcm: np.ndarray, calibration: MelCalibration) -> np.ndarray:
    """Normalised ``[128, frames]`` of one whole clip: the streaming front end fed once."""
    stream = StreamingLogMel(calibration)
    stream.append(pcm)
    frames = stream._frames
    c = calibration
    return ((np.maximum(frames, c.floor) + c.norm_offset) / c.norm_scale).astype(
        np.float32
    )
