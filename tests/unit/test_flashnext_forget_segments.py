"""An engine stop drops the Flash-Next segment bodies of its model: they close over the layer and block (the weights) and are keyed
by ``id(layer)`` (a leak of the whole model after an unload; a later model's layer at the same address would run the old body)."""

import gc
import weakref

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    flashnext._SEGMENTS.clear()
    yield
    flashnext._SEGMENTS.clear()
    mx.set_default_device(previous)


def test_forget_segments_releases_the_model_and_keeps_other_models():
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = mx.ones((4, 4))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Layer(), Layer()]

    mine, other = Model(), Model()
    for model in (mine, other):
        for layer in model.layers:
            flashnext._segment(
                ("a", id(layer), True, 1),
                lambda layer=layer: lambda x: (x @ layer.w,),
                (mx.ones((1, 4)),),
                (1, 0, 1),
            )
    assert len(flashnext._SEGMENTS) == 4
    ref = weakref.ref(mine.layers[0])
    assert flashnext.forget_segments(mine) == 2
    assert len(flashnext._SEGMENTS) == 2
    del mine
    gc.collect()
    assert ref() is None


def test_the_qwen4_family_hook_calls_it(monkeypatch):
    from yunshu_engine.arch.qwen4 import hooks

    seen = []
    monkeypatch.setattr(flashnext, "forget_segments", lambda m: seen.append(m))
    model = nn.Module()
    hooks.Qwen4Hooks.forget(object.__new__(hooks.Qwen4Hooks), model)
    assert seen == [model]
