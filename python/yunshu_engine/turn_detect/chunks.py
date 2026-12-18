# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): fishaudio/realtime1-mini-atd (Apache-2.0) streaming_engine.py @ 3fd38d6f911f669452215168e4f97811acee70f7
# Streaming boundaries adapted from Fish Audio Realtime1-Mini-ATD streaming_engine.py.
"""Assemble ATD windows from arbitrary 16 kHz PCM input fragments."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .audio_mel import CHUNK_FRAMES, MelCalibration, StreamingLogMel

CHUNK_SAMPLES = 5120
OVERHANG_SAMPLES = 240


@dataclass(frozen=True)
class AudioWindow:
    mel: np.ndarray
    preroll: bool
    chunk: int


class ChunkWindows:
    """Incrementally emit windows, including the checkpoint's silence preroll.

    The final preroll window includes the first 240 caller samples; those samples
    remain part of the first caller chunk rather than being discarded.
    """

    def __init__(self, calibration: MelCalibration, preroll_chunks: int = 4):
        if preroll_chunks < 0:
            raise ValueError("preroll_chunks must be non-negative")
        self.mel = StreamingLogMel(calibration)
        self.preroll_chunks = preroll_chunks
        self.engine_chunk = 0
        self.context_start = 0
        self.pending = np.empty(0, dtype=np.float32)
        self._preroll_done = False

    def reset_context(self) -> None:
        self.context_start = self.engine_chunk * CHUNK_FRAMES

    def _window(self, samples: np.ndarray, preroll: bool) -> AudioWindow:
        self.mel.append(samples)
        window = self.mel.history_window(
            self.engine_chunk, start_frame=self.context_start
        )
        if window is None:
            raise RuntimeError("insufficient audio for ATD window")
        result = AudioWindow(window, preroll, self.engine_chunk)
        self.engine_chunk += 1
        # The next window can use at most its previous 268 finalized frames.
        self.mel.discard_before(max(0, self.engine_chunk * CHUNK_FRAMES - 268))
        return result

    def append(self, samples: np.ndarray) -> Iterator[AudioWindow]:
        pcm = np.asarray(samples, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("expected finite mono PCM")
        self.pending = np.concatenate((self.pending, pcm))
        if not self._preroll_done:
            if self.pending.size < CHUNK_SAMPLES + OVERHANG_SAMPLES:
                return
            if self.preroll_chunks:
                fed = 0
                for chunk in range(self.preroll_chunks - 1):
                    need = (chunk + 1) * CHUNK_SAMPLES + OVERHANG_SAMPLES
                    yield self._window(np.zeros(need - fed, np.float32), True)
                    fed = need
                zeros = self.preroll_chunks * CHUNK_SAMPLES - fed
                tail = np.concatenate(
                    (np.zeros(zeros, np.float32), self.pending[:OVERHANG_SAMPLES])
                )
                yield self._window(tail, True)
                self.pending = self.pending[OVERHANG_SAMPLES:]
            self._preroll_done = True
        while True:
            required = (
                (self.engine_chunk + 1) * CHUNK_SAMPLES
                + OVERHANG_SAMPLES
                - self.mel.samples_seen
            )
            if self.pending.size < required:
                break
            part, self.pending = self.pending[:required], self.pending[required:]
            yield self._window(part, False)
