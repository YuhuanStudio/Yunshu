"""The compiled segment bodies of a layer live on the layer: an engine stop drops them (body and layer are a cycle),
and no process table keyed by ``id`` can serve a later layer the old body."""

import gc
import weakref

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine import module_cache  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


class Layer(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.w = mx.ones((4, 4)) * scale


class Model(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.layers = [Layer(scale), Layer(scale)]


def _run(layer):
    return flashnext._segment(
        layer,
        ("a", True, 1),
        lambda layer=layer: lambda x: (x @ layer.w,),
        (mx.ones((1, 4)),),
        (1, 0, 1),
    )


def test_each_layer_keeps_its_own_body_and_a_stop_releases_the_model() -> None:
    mine, other = Model(1), Model(2)
    for model, total in ((mine, 4.0), (other, 8.0)):
        for layer in model.layers:
            assert _run(layer)[0][0, 0].item() == total
    ref = weakref.ref(mine.layers[0])
    flashnext.forget_segments(mine)
    assert module_cache.get(other.layers[0], flashnext._SEGMENTS)
    del mine, model, layer
    gc.disable()
    try:
        assert ref() is None  # freed by reference counting: no cycle is left
    finally:
        gc.enable()


def test_the_qwen4_family_hook_calls_it(monkeypatch) -> None:
    from yunshu_engine.arch.qwen4 import hooks

    seen = []
    monkeypatch.setattr(flashnext, "forget_segments", lambda m: seen.append(m))
    model = nn.Module()
    hooks.Qwen4Hooks.forget(object.__new__(hooks.Qwen4Hooks), model)
    assert seen == [model]
