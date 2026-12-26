"""Qwen-Image-2.1 engine pieces that need no weights: the greenlet step driver, checkpoint detection, PNG encoding,
the engine factory and the router's multi-reference edit body."""

import io
import json

import pytest
from PIL import Image

from yunshu_engine.image_pipeline import image_engine_class
from yunshu_engine.qwen21_image_engine import (
    Qwen21ImageEngine,
    drive_stepped,
    encode_png,
    is_qwen21_checkpoint,
)


class _Registry:
    def __init__(self):
        self.in_loop = []

    def register(self, cb):
        self.in_loop.append(cb)

    def unregister(self, cb):
        self.in_loop.remove(cb)

    def fire(self, t):
        for cb in list(self.in_loop):
            cb.call_in_loop(t=t)


def _model_call(reg, steps, log):
    def call():
        try:
            for t in range(steps):
                reg.fire(t)
                log.append(t)
            return "done"
        finally:
            log.append("finally")

    return call


def test_one_yield_per_step_and_the_return_value():
    reg, log = _Registry(), []
    gen = drive_stepped(_model_call(reg, 3, log), reg.register, reg.unregister)
    seen = []
    with pytest.raises(StopIteration) as stop:
        while True:
            seen.append(next(gen))
            # the work of step t has not run yet when it is yielded: the caller's gap sits between steps
            assert log == list(range(len(seen) - 1))
    assert seen == [0, 1, 2]
    assert stop.value.value == "done"
    assert reg.in_loop == []  # the pause callback is gone


def test_close_unwinds_the_model_call_and_detaches():
    reg, log = _Registry(), []
    gen = drive_stepped(_model_call(reg, 5, log), reg.register, reg.unregister)
    next(gen)
    next(gen)
    gen.close()
    assert log[-1] == "finally"  # the model call's own cleanup ran
    assert reg.in_loop == []


def test_checkpoint_detection(tmp_path):
    assert not is_qwen21_checkpoint(tmp_path)
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline"})
    )
    assert is_qwen21_checkpoint(tmp_path)
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "ZImagePipeline"})
    )
    assert not is_qwen21_checkpoint(tmp_path)
    (tmp_path / "model_index.json").write_text("not json")
    assert not is_qwen21_checkpoint(tmp_path)


def test_engine_factory(tmp_path):
    from yunshu_engine.image_engine import ImageGenEngine

    assert image_engine_class(str(tmp_path)) is ImageGenEngine
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline"})
    )
    assert image_engine_class(str(tmp_path)) is Qwen21ImageEngine
    assert Qwen21ImageEngine.default_steps == 40
    assert ImageGenEngine.default_steps == 4


def test_png_keeps_alpha_only_when_transparent():
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    rgba = Image.open(io.BytesIO(encode_png(img, transparent=True)))
    assert rgba.mode == "RGBA" and rgba.getpixel((0, 0))[3] == 0
    flat = Image.open(io.BytesIO(encode_png(img, transparent=False)))
    assert flat.mode == "RGB" and flat.getpixel((0, 0)) == (255, 255, 255)
    opaque = Image.new("RGBA", (4, 4), (1, 2, 3, 255))
    assert Image.open(io.BytesIO(encode_png(opaque, transparent=False))).getpixel(
        (0, 0)
    ) == (1, 2, 3)


def test_features_it_does_not_have_refuse_by_name():
    import asyncio

    engine = Qwen21ImageEngine.__new__(Qwen21ImageEngine)
    with pytest.raises(NotImplementedError):
        asyncio.run(engine.inpaint())
    with pytest.raises(NotImplementedError):
        asyncio.run(anext(engine.generate_image_stream()))
