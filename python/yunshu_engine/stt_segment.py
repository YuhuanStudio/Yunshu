# Copyright (c) 2026 Tao Yang (MIT, see THIRD_PARTY_NOTICES.md)
# Upstream (derived): ninehills/cohere-asr-mlx (MIT) at 0fabd5f, src/cohere_asr_opt/segmenter.py: pause runs under a
#   threshold taken from the recording's own noise floor, cuts chosen over the whole recording by dynamic programming.
#   Shortened here: one level of pause penalty by length, no separate handling of very short inputs.
"""Where to cut a long recording: at its pauses, chosen over the whole of it, so no cut falls inside a sentence when a
pause is near.

``cuts(samples, rate, max_s)`` returns ``[(start, end), ...]`` in samples, covering the recording with no gap and no
overlap, each at most ``max_s`` long. A recording no longer than ``max_s`` stays whole. Numpy only, a few milliseconds
for ten minutes of audio.
"""

from __future__ import annotations

import numpy as np

_HOP_S = 0.010
_WINDOW_HOPS = 3  # 30 ms of signal per level value
_MIN_PAUSE_S = 0.08
_NO_PAUSE = (
    80.0  # penalty of a cut outside any pause: taken only when a whole span has none
)


def _level_db(samples: np.ndarray, hop: int) -> np.ndarray:
    """Smoothed RMS level of every hop, in dB."""
    count = len(samples) // hop
    energy = np.square(samples[: count * hop].reshape(count, hop), dtype=np.float64)
    power = np.convolve(
        energy.mean(axis=1), np.ones(_WINDOW_HOPS) / _WINDOW_HOPS, "same"
    )
    return 10.0 * np.log10(power + 1e-16)


def _candidates(level: np.ndarray) -> dict[int, float]:
    """Hop index -> penalty of cutting there."""
    heard = level[level > -120.0]  # digital silence says nothing about the room
    noise, speech = np.percentile(heard if len(heard) > 10 else level, (10, 85))
    snr = max(0.0, speech - noise)
    threshold = max(min(speech - 12.0, noise + 0.30 * snr), noise + 0.15 * snr)
    quiet = np.concatenate(([0], (level <= threshold).astype(np.int8), [0]))
    edges = np.diff(quiet)
    out: dict[int, float] = {}
    for a, b in zip(
        np.flatnonzero(edges == 1).tolist(),
        np.flatnonzero(edges == -1).tolist(),
        strict=True,
    ):
        seconds = (b - a) * _HOP_S
        if seconds < _MIN_PAUSE_S:
            continue
        base = (
            0.0
            if seconds >= 0.35
            else 1.5
            if seconds >= 0.22
            else 6.0
            if seconds >= 0.12
            else 15.0
        )
        depth = max(0.0, speech - float(level[a:b].min()))
        penalty = base - min(seconds, 0.8) * 1.5 - min(depth / 40.0, 1.0) * 0.35
        # the quietest hop, preferring the middle, so both sides keep some silence
        middle = (b - a - 1) / 2
        away = np.abs(np.arange(b - a) - middle) / max(1.0, (b - a) / 2)
        out[int(a + np.argmin(level[a:b] + 3.0 * away))] = penalty
        for extra in range(a + 40, b - 40, 200):  # a long silence may be cut twice
            out.setdefault(int(extra), penalty)
    # every 2 s without a pause, the quietest hop near it, at a price no pause costs
    marks = [0, *sorted(out), len(level)]
    for a, b in zip(marks, marks[1:], strict=False):
        for at in range(a + 200, b, 200):
            lo, hi = max(a + 1, at - 100), min(b, at + 100)
            best = int(lo + np.argmin(level[lo:hi]))
            share = (level[best] - noise) / max(1.0, speech - noise)
            out.setdefault(best, _NO_PAUSE + 20.0 * float(np.clip(share, 0.0, 1.0)))
    return out


def cuts(
    samples: np.ndarray,
    rate: int,
    max_s: float,
    *,
    target_s: float | None = None,
    min_s: float = 6.0,
) -> list[tuple[int, int]]:
    total = len(samples)
    if total <= int(max_s * rate):
        return [(0, total)]
    target_s = target_s if target_s is not None else 0.75 * max_s
    hop = int(_HOP_S * rate)
    level = _level_db(np.asarray(samples, dtype=np.float32), hop)
    penalties = _candidates(level)
    end = len(level)
    frames = [0, *sorted(f for f in penalties if 0 < f < end), end]
    least, most = int(min_s / _HOP_S), int(max_s / _HOP_S) - 1
    cost = [np.inf] * len(frames)
    back = [0] * len(frames)
    cost[0] = 0.0
    first = 0
    for j in range(1, len(frames)):
        while frames[j] - frames[first] > most:
            first += 1
        price = penalties.get(frames[j], 0.0)
        for i in range(first, j):
            span = frames[j] - frames[i]
            if span < least and i > 0:
                break
            here = cost[i] + price + 0.04 * (span * _HOP_S - target_s) ** 2
            if here < cost[j]:
                cost[j], back[j] = here, i
        if not np.isfinite(cost[j]):  # nothing reaches it within the bounds
            cost[j], back[j] = cost[j - 1] + _NO_PAUSE, j - 1
    marks = [total]
    j = back[-1]
    while j > 0:
        marks.append(frames[j] * hop)
        j = back[j]
    marks.append(0)
    marks.reverse()
    return list(zip(marks, marks[1:], strict=False))
