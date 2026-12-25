"""The layer over mflux's Qwen-Image-2.1 on a tiny random-weight model (real transformer and VAE classes, on the CPU;
the text encoding comes from the model's own prompt cache)."""

from __future__ import annotations

import importlib.util
import os

import mlx.core as mx
import mlx.nn as nn
import pytest
from PIL import Image

pytest.importorskip("greenlet")
if importlib.util.find_spec("mflux") is None:
    if os.environ.get("CI") or os.environ.get("YUNSHU_TEST_MFLUX_SRC"):
        pytest.fail(
            "mflux is not installed here: uv sync --extra imagegen", pytrace=False
        )
    pytest.skip("mflux (the imagegen extra) is not installed", allow_module_level=True)

from mflux.callbacks.callback_registry import CallbackRegistry  # noqa: E402
from mflux.models.common.compute_precision import ComputePrecision  # noqa: E402
from mflux.models.common.config.model_config import ModelConfig  # noqa: E402
from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import (  # noqa: E402
    Qwen21Transformer,
)
from mflux.models.qwen21.model.qwen21_vae.qwen21_vae import Qwen21VAE  # noqa: E402
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import (  # noqa: E402
    QwenImage21,
)

from yunshu_engine import mflux_layer as layer  # noqa: E402

SIZE = 64
Z = 64

TRANSFORMER = {
    "in_channels": Z,
    "out_channels": Z,
    "num_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "context_in_dim": 32,
    "mlp_ratio": 2,
    "axes_dims_rope": (4, 6, 6),
}


@pytest.fixture(scope="module")
def model():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    m = QwenImage21.__new__(QwenImage21)
    nn.Module.__init__(m)
    m.model_config = ModelConfig.qwen_image_21()
    m.callbacks = CallbackRegistry()
    m.tiling_config = None
    m.vae = Qwen21VAE()  # mflux builds it without a config; the latents here are 4 x 4
    m.transformer = Qwen21Transformer(**TRANSFORMER)
    m.text_encoder = None
    m.small_text_encoder = False
    m.tokenizers = {"qwen21": None}
    embeds = mx.random.normal((1, 5, 32))
    m.prompt_cache = {
        p: (embeds * i, mx.ones((1, 5), dtype=mx.int32))
        for i, p in ((1.0, "a fox"), (-1.0, "a tree"))
    }
    m.compute_precision = ComputePrecision(None)
    m.bits = None
    m.lora_paths, m.lora_scales = None, None
    yield m
    mx.set_default_device(previous)


def _run(model, **kw):
    gen = layer.qwen_steps(
        model, seed=3, width=SIZE, height=SIZE, **{"prompt": "a fox", "steps": 3, **kw}
    )
    yields = []
    while True:
        try:
            yields.append(next(gen))
        except StopIteration as stop:
            return stop.value, yields


@pytest.mark.parametrize("extra", [{}, {"guidance": 3.0, "negative_prompt": "a tree"}])
def test_without_extras_it_is_mflux_picture_for_picture(model, extra):
    picture, yields = _run(model, **extra)
    own = model.generate_image(
        seed=3, prompt="a fox", width=SIZE, height=SIZE, num_inference_steps=3, **extra
    )
    assert picture.tobytes() == own.image.tobytes()
    assert yields == ["encoded", 0, 1, 2]
    assert model.callbacks.in_loop == []


def test_picture_to_picture(model):
    source = Image.new("RGB", (SIZE, SIZE), (200, 30, 90))
    low, high = (
        _run(model, source=source, strength=0.2),
        _run(model, source=source, strength=0.9),
    )
    assert len(low[1]) == len(high[1]) == 4
    assert low[0].tobytes() != high[0].tobytes()


@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_an_adapter_changes_the_picture_and_is_taken_off(model, tmp_path, kind):
    path = tmp_path / f"{kind}.safetensors"
    base = "diffusion_model.transformer_blocks.0.attn.to_q"
    if kind == "lora":
        weights = {
            f"{base}.lora_A.weight": mx.random.normal((2, 32)),
            f"{base}.lora_B.weight": mx.random.normal((32, 2)),
        }
    else:
        weights = {
            f"{base}.lokr_w1": mx.eye(2),
            f"{base}.lokr_w2": mx.random.normal((16, 16)),
        }
    mx.save_safetensors(str(path), weights)
    before = _run(model)[0]
    wrapped = model.transformer.transformer_blocks[0].attn.to_q
    on = _run(model, adapters=[(str(path), 2.0)])[0]
    assert on.tobytes() != before.tobytes()
    assert model.transformer.transformer_blocks[0].attn.to_q is wrapped
    assert _run(model)[0].tobytes() == before.tobytes()


def test_cancel_unwinds(model):
    gen = layer.qwen_steps(
        model, prompt="a fox", seed=1, width=SIZE, height=SIZE, steps=3
    )
    next(gen)
    next(gen)
    gen.close()
    assert model.callbacks.in_loop == []


def test_a_step_cut_between_blocks_makes_the_same_picture(model, monkeypatch):
    plain = _run(model)[0].tobytes()
    monkeypatch.setattr(layer, "SLICE_ABOVE_PIXELS", 0)
    monkeypatch.setattr(layer, "SLICE_SECONDS", 0.0)
    picture, yields = _run(model)
    assert picture.tobytes() == plain
    assert yields.count("blocks") >= 3  # at least one pause inside every step
