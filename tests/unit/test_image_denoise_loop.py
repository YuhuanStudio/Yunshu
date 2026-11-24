"""The four image pipelines (text-to-image, img2img, inpaint, preview stream) ran four
copies of the Euler step loop. They share ImageGenEngine._denoise now: this test drives
each pipeline's loop through a scripted transformer and checks the steps it saw."""

from __future__ import annotations

import asyncio
import inspect
import threading

import mlx.core as mx
import pytest

from yunshu_engine.image_engine import ImageGenEngine


class _Scripted:
    def __init__(self, cancel_after=None, flag=None):
        self.calls = []
        self.cancel_after = cancel_after
        self.flag = flag

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.cancel_after is not None and len(self.calls) == self.cancel_after:
            self.flag.set()
        return mx.ones_like(kw["x"])


def _engine(tr):
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._transformer = tr
    return eng


def test_only_one_transformer_call_site():
    src = inspect.getsource(ImageGenEngine)
    assert src.count("self._transformer(") == 1


def test_denoise_euler_steps_and_start_step():
    tr = _Scripted()
    sig = mx.array([1.0, 0.5, 0.25, 0.0])
    out = _engine(tr)._denoise(mx.zeros((2,)), sig, None, 3, start_step=1)
    assert len(tr.calls) == 2
    # x += (sigma_{t+1} - sigma_t): -0.25 then -0.25
    assert float(out[0]) == pytest.approx(-0.5)
    assert float(tr.calls[0]["timestep"][0]) == pytest.approx(0.5)


def test_denoise_cancel_raises_between_steps():
    flag = threading.Event()
    tr = _Scripted(cancel_after=1, flag=flag)
    sig = mx.array([1.0, 0.5, 0.25, 0.0])
    with pytest.raises(asyncio.CancelledError):
        _engine(tr)._denoise(mx.zeros((2,)), sig, None, 3, cancel_flag=flag)
    assert len(tr.calls) == 1


def test_denoise_hooks_and_transformer_kwargs():
    tr = _Scripted()
    seen = []
    sig = mx.array([1.0, 0.0])
    _engine(tr)._denoise(
        mx.zeros((1,)),
        sig,
        None,
        1,
        after_step=lambda x, t: x * 0 + 7,
        on_step=lambda x, t: seen.append((t, float(x[0]))),
        controlnet="cn",
    )
    assert seen == [(0, 7.0)]
    assert tr.calls[0]["controlnet"] == "cn"
