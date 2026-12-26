"""Cuts fall in pauses, cover the recording, and respect the bound."""

from __future__ import annotations

import numpy as np

from yunshu_engine.stt_segment import cuts

RATE = 16000


def _talk(sentences, pause_s=0.5, noise=0.001, seed=0):
    """Loud bursts of the given lengths with quiet between them; returns the samples and the pauses (seconds)."""
    rng = np.random.default_rng(seed)
    parts, pauses, at = [], [], 0.0
    for seconds in sentences:
        parts.append(0.2 * rng.standard_normal(int(seconds * RATE)))
        at += seconds
        parts.append(noise * rng.standard_normal(int(pause_s * RATE)))
        pauses.append((at, at + pause_s))
        at += pause_s
    return np.concatenate(parts).astype(np.float32), pauses


def _check(samples, got, max_s):
    assert got[0][0] == 0 and got[-1][1] == len(samples)
    assert all(a[1] == b[0] for a, b in zip(got, got[1:], strict=False))
    assert all(0 < e - s <= max_s * RATE for s, e in got), got


def test_a_short_recording_is_not_cut():
    samples, _ = _talk([3, 4])
    assert cuts(samples, RATE, 30.0) == [(0, len(samples))]


def test_every_cut_is_inside_a_pause():
    samples, pauses = _talk([7, 9, 6, 11, 8, 5, 12, 9, 7])
    got = cuts(samples, RATE, 30.0)
    _check(samples, got, 30.0)
    assert len(got) >= 3
    for _, end in got[:-1]:
        assert any(a <= end / RATE <= b for a, b in pauses), end / RATE


def test_a_noisy_room_still_finds_its_pauses():
    samples, pauses = _talk([9, 8, 10, 9, 11], noise=0.01)
    for _, end in cuts(samples, RATE, 30.0)[:-1]:
        assert any(a <= end / RATE <= b for a, b in pauses), end / RATE


def test_speech_with_no_pause_is_still_bounded():
    samples = 0.2 * np.random.default_rng(1).standard_normal(100 * RATE).astype(
        np.float32
    )
    got = cuts(samples, RATE, 30.0)
    _check(samples, got, 30.0)


def test_digital_silence_is_one_recording_in_bounded_pieces():
    samples = np.zeros(70 * RATE, np.float32)
    _check(samples, cuts(samples, RATE, 30.0), 30.0)
