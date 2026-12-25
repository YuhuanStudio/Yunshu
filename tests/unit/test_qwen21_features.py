"""Qwen-Image-2.1 parameters reach mflux as mflux spells them, and a LoRA is put back after the picture."""

import io
import json
from types import SimpleNamespace

import mlx.nn as nn
import pytest
from PIL import Image

from yunshu_engine.mflux_layer import restore_modules
from yunshu_engine.qwen21_image_engine import (
    DEFAULT_GUIDANCE,
    Qwen21ImageEngine,
    guidance_args,
    mask_from_alpha,
)


def _png(mode="RGBA", color=(0, 0, 0, 255), size=(64, 64)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def _engine(tmp_path, turbo):
    index = {"_class_name": "QwenImage21Pipeline"}
    if turbo:
        index["sample_sigmas"] = [1.0, 0.4]
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    return Qwen21ImageEngine(str(tmp_path))


def test_turbo_is_known_by_its_saved_sigmas(tmp_path):
    turbo = _engine(tmp_path, True)
    assert (turbo.default_steps, turbo.supports_guidance) == (8, False)
    base = _engine(tmp_path, False)
    assert (base.default_steps, base.supports_guidance, base.supports_mask) == (
        40,
        True,
        True,
    )


def test_guidance_arguments():
    assert guidance_args(None, "") == {}
    assert guidance_args(1.0, None) == {}
    assert guidance_args(3.0, "") == {"guidance": 3.0, "negative_prompt": ""}
    assert guidance_args(None, "blurry") == {
        "guidance": DEFAULT_GUIDANCE,
        "negative_prompt": "blurry",
    }
    for scale, negative in ((0.5, ""), (1.0, "blurry")):
        with pytest.raises(ValueError):
            guidance_args(scale, negative)


def test_transparent_means_repaint():
    mask = Image.new("RGBA", (4, 4), (0, 0, 0, 255))
    mask.putpixel((1, 1), (0, 0, 0, 0))
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    out = mask_from_alpha(buf.getvalue())
    assert (out.getpixel((1, 1)), out.getpixel((0, 0))) == (255, 0)
    with pytest.raises(ValueError, match="transparency"):
        mask_from_alpha(_png("RGB", (0, 0, 0)))


async def _seen(engine, monkeypatch, **kw):
    seen = {}

    def steps(**kwargs):
        seen.update(kwargs)
        return iter(())

    async def run(_engine_, make_gen, **_kw):
        make_gen()
        return b"png"

    monkeypatch.setattr("yunshu_engine.engine_work.run_stepped", run)
    monkeypatch.setattr(engine, "_steps", steps)
    engine._model = SimpleNamespace()
    await engine.generate_image("a cat", **kw)
    return seen


async def test_request_to_mflux_arguments(tmp_path, monkeypatch):
    engine = _engine(tmp_path, False)
    mask = _png(color=(0, 0, 0, 0))
    seen = await _seen(
        engine,
        monkeypatch,
        images=[_png()],
        mask=mask,
        strength=0.5,
        guidance_scale=3.0,
    )
    extra = seen["extra"]
    assert (extra["strength"], extra["guidance"], extra["negative_prompt"]) == (
        0.5,
        3.0,
        "",
    )
    assert extra["mask_image"].getpixel((0, 0)) == 255
    assert seen["num_inference_steps"] == 40
    assert seen["loras"] == []


async def test_refusals(tmp_path, monkeypatch):
    base = _engine(tmp_path, False)
    base._model = SimpleNamespace()
    for kw in (
        {"mask": _png()},
        {"strength": 0.5},
        {"images": [_png(), _png()], "mask": _png(color=(0, 0, 0, 0))},
        {"images": [_png()], "strength": 0.0},
    ):
        with pytest.raises(ValueError):
            await base.generate_image("x", **kw)
    turbo = _engine(tmp_path, True)
    turbo._model = SimpleNamespace()
    for kw in ({"negative_prompt": "blurry"}, {"guidance_scale": 4.0}):
        with pytest.raises(ValueError, match="without guidance"):
            await turbo.generate_image("x", **kw)


async def test_an_unknown_lora_name_is_refused(tmp_path, monkeypatch):
    engine = _engine(tmp_path, False)
    engine._model = SimpleNamespace()
    with pytest.raises(ValueError):
        await engine.generate_image("x <lora:no-such-adapter:1>")


def test_restore_puts_the_wrapped_layers_back():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(2, 2)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = [Block(), Block()]

    net = Net()
    before = dict(net.named_modules())
    original = net.blocks[1].a

    class Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.linear = inner

    net.blocks[1].a = Wrapper(original)
    restore_modules(net, before)
    assert net.blocks[1].a is original


def test_controlnet_file_must_name_its_family(tmp_path):
    from yunshu_engine.diffusion_adapters import resolve_controlnet_file

    z = tmp_path / "Z-Image-Turbo-Fun-Controlnet-Union.safetensors"
    q = tmp_path / "Qwen-Image-2.1-Fun-Controlnet-Union.safetensors"
    z.write_bytes(b"")
    with pytest.raises(ValueError):
        resolve_controlnet_file([tmp_path], "qwen")
    q.write_bytes(b"")
    assert resolve_controlnet_file([tmp_path], "qwen") == q
    assert resolve_controlnet_file([tmp_path]) == z


def test_a_second_class_shares_modules_and_plain_attributes():
    from yunshu_engine.qwen21_image_engine import share_components

    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 2)
            self.prompt_cache = {}

    class Controlled(Base):
        pass

    base = Base()
    other = share_components(base, Controlled)
    assert type(other) is Controlled and other.layer is base.layer
    assert other.prompt_cache is base.prompt_cache
