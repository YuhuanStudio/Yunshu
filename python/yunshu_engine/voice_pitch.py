"""The pitch of a voice, measured from its sound (numpy only, no model)."""

from __future__ import annotations

import numpy as np

_FRAME_S = 0.04
_HOP_S = 0.01
_MIN_HZ = 60.0
_MAX_HZ = 420.0
# below this share of the strongest autocorrelation a frame has no pitch (breath, consonant, silence)
_VOICED = 0.55


def median_pitch(samples: np.ndarray, rate: int) -> float | None:
    """Median fundamental frequency over the voiced frames, None when there is too little voice to say."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame, hop = int(rate * _FRAME_S), int(rate * _HOP_S)
    low, high = int(rate / _MAX_HZ), int(rate / _MIN_HZ)
    if frame <= high or len(x) < frame:
        return None
    loud = float(np.sqrt(np.mean(x**2)))
    found: list[float] = []
    for start in range(0, len(x) - frame, hop):
        part = x[start : start + frame]
        part = part - part.mean()
        if np.sqrt(np.mean(part**2)) < 0.3 * loud:
            continue
        spectrum = np.fft.rfft(part, 2 * frame)
        corr = np.fft.irfft(spectrum * np.conj(spectrum))[: high + 1]
        if corr[0] <= 0:
            continue
        # unbias: a long lag has fewer products
        corr = corr / (frame - np.arange(high + 1))
        corr = corr / corr[0]
        best = float(corr[low : high + 1].max())
        if best < _VOICED:
            continue
        # the first peak near the best one: a multiple of the period is as strong and an octave too low
        for lag in range(low + 1, high):
            if corr[lag] >= 0.9 * best and corr[lag - 1] <= corr[lag] >= corr[lag + 1]:
                found.append(rate / lag)
                break
    if len(found) < 20:
        return None
    return float(np.median(found))


def pitch_band(hz: float) -> str:
    return "low" if hz < 140 else "medium" if hz < 200 else "high"
