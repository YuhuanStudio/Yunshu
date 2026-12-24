"""Audio that is still arriving, for a transcriber that decodes while the person speaks (``ASREngine.transcribe_live``)."""

from __future__ import annotations

import asyncio

import numpy as np


class LiveAudio:
    """PCM16 pieces in, float32 at the model's rate out. Fed and drained on the event loop."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.closed = False
        self.wake = asyncio.Event()
        self._chunks: list[np.ndarray] = []

    def feed(self, pcm: bytes) -> None:
        if len(pcm) >= 2 and not self.closed:
            self._chunks.append(
                np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)
                / 32768.0
            )
            self.wake.set()

    def close(self) -> None:
        self.closed = True
        self.wake.set()

    def take(self) -> np.ndarray | None:
        self.wake.clear()
        if not self._chunks:
            return None
        out = np.concatenate(self._chunks)
        self._chunks.clear()
        return np.asarray(out)


class Resampler:
    """Linear interpolation that carries its position across pieces, so a piece boundary adds no click."""

    def __init__(self, source: int, target: int) -> None:
        self.step = source / target
        self._tail = np.zeros(0, np.float32)
        self._at = 0.0  # next output position, in samples of the tail

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self._tail, x])
        n = int((len(buf) - 1 - self._at) // self.step) + 1 if len(buf) else 0
        if n <= 0:
            self._tail = buf
            return np.zeros(0, np.float32)
        at = self._at + self.step * np.arange(n)
        out: np.ndarray = np.interp(at, np.arange(len(buf)), buf).astype(np.float32)
        following = float(at[-1]) + self.step
        drop = min(int(following), len(buf) - 1)
        self._tail, self._at = buf[drop:], following - drop
        return out
