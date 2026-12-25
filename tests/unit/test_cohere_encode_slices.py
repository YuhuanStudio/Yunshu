"""The encoder is evaluated once per window when its measured time fits a slice, else layer by layer."""

from __future__ import annotations

import time

import mlx.core as mx

from yunshu_engine.cohere_steps import _encode
from yunshu_engine.stt_steps import Pacer


class _Encoder:
    def __init__(self, seconds):
        self.layers = [self._layer] * 4
        self.seconds = seconds

    def subsampler(self, features, lengths):
        return features, lengths

    def out_norm(self, x):
        return x

    def _layer(self, x, valid):
        time.sleep(self.seconds)
        return x + 1


class _Model:
    def __init__(self, seconds):
        self.model = {
            "encoder": _Encoder(seconds),
            "decoder": type("D", (), {"proj": staticmethod(lambda x: x)})(),
        }


def _run(model, slice_s):
    pacer = Pacer(slice_s)
    steps = _encode(model, mx.zeros((1, 10, 2)), mx.array([10]), (1,), pacer)
    pauses = 0
    while True:
        try:
            next(steps)
            pauses += 1
        except StopIteration as stop:
            memory, _valid, states = stop.value
            assert memory[0, 0, 0].item() == 4 and states[1][0, 0, 0].item() == 2
            return pauses


def test_the_first_window_is_split_and_a_fast_machine_then_runs_it_whole():
    model = _Model(0.012)
    assert _run(model, 0.01) > 0  # not measured yet
    model = _Model(0.0)
    _run(model, 1.0)
    assert _run(model, 1.0) == 0


def test_a_machine_too_slow_for_the_slice_keeps_the_split():
    model = _Model(0.012)
    _run(model, 0.01)
    assert _run(model, 0.01) > 0
