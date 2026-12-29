"""Qwen-Image-2.1 as the server draws it (the engine's own step generator, mflux's edit and ControlNet classes) on a
tiny random-weight model on the CPU; the text encoding comes from the model's own prompt cache."""

from __future__ import annotations

import importlib.util
import io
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
from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer_block import (  # noqa: E402
    Qwen21TransformerBlock,
)
from mflux.models.qwen21.model.qwen21_transformer.qwen_image21_transformer import (  # noqa: E402
    QwenImage21Transformer,
)
from mflux.models.qwen21.model.qwen21_vae.vae import QwenImage21VAE  # noqa: E402
from mflux.models.qwen21.variants.controlnet.qwen_image21_controlnet_transformer import (  # noqa: E402
    QwenImage21ControlNet,
)
from mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet import (  # noqa: E402
    QwenImage21Controlnet,
)
from mflux.models.qwen21.variants.edit.qwen_image_21_edit import (  # noqa: E402
    QwenImage21Edit,
)

from yunshu_engine import engagement, mflux_decode, mflux_layer  # noqa: E402
from yunshu_engine.qwen21_image_engine import (  # noqa: E402
    Qwen21ImageEngine,
    encode_png,
    guidance_args,
    share_components,
)

SIZE = 64
BLOCKS = 4
CONFIG = {
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": BLOCKS,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "context_in_dim": 32,
    "mlp_ratio": 2,
    "axes_dims_rope": [4, 6, 6],
}

VAE = {
    "in_channels": 4,
    "out_channels": 4,
    "z_dim": 64,
    "base_dim": 4,
    "decoder_base_dim": 4,
    "dim_mult": [1, 2, 4, 8, 8],
    "num_res_blocks": 1,
    "temporal_downsample": [False, True, True, True],
    "is_residual": True,
    "patch_size": None,
    "latents_mean": [0.0] * 64,
    "latents_std": [1.0] * 64,
}


@pytest.fixture(scope="module")
def engine():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    m = QwenImage21Edit.__new__(QwenImage21Edit)
    nn.Module.__init__(m)
    m.model_config = ModelConfig.qwen_image_21()
    m.callbacks = CallbackRegistry()
    m.tiling_config = None
    m.vae = QwenImage21VAE(VAE)
    m.transformer = QwenImage21Transformer(CONFIG)
    m.text_encoder = None
    m.small_text_encoder = False
    m.tokenizers = {"qwen21": None}
    m.processor = type("P", (), {"image_processor": type("I", (), {"size": {}})()})()
    embeds = mx.random.normal((1, 5, 32))
    m.prompt_cache = {"a fox": (embeds, mx.zeros((1, 5), dtype=mx.int32))}
    m.compute_precision = ComputePrecision(None)
    m.bits = None
    m.lora_paths, m.lora_scales = None, None
    controlled = share_components(m, QwenImage21Controlnet)
    controlled.controlnet = QwenImage21ControlNet(CONFIG)
    e = Qwen21ImageEngine.__new__(Qwen21ImageEngine)
    e._model, e._controlled = m, controlled
    yield e
    mx.set_default_device(previous)


def _gen(engine, control=False, **kw):
    extra = {}
    if control:
        extra["control"] = (Image.new("RGB", (SIZE, SIZE), (20, 90, 200)), 1.0)
    return engine._steps(
        prompt="a fox",
        width=SIZE,
        height=SIZE,
        num_inference_steps=3,
        seed=3,
        references=[],
        transparent=False,
        loras=kw.get("loras", []),
        extra=extra,
    )


def _run(engine, **kw):
    gen = _gen(engine, **kw)
    yields = []
    while True:
        try:
            yields.append(next(gen))
        except StopIteration as stop:
            return Image.open(io.BytesIO(stop.value)).tobytes(), yields


def _blocks(engine):
    return [
        *engine._model.transformer.transformer_blocks,
        *engine._controlled.controlnet.control_blocks,
    ]


@pytest.mark.parametrize("control", [False, True])
def test_a_step_cut_between_blocks_makes_the_same_picture(engine, monkeypatch, control):
    plain, plain_yields = _run(engine, control=control)
    assert "blocks" not in plain_yields
    before = _blocks(engine)
    monkeypatch.setattr(mflux_layer, "SLICE_ABOVE_PIXELS", 0)
    monkeypatch.setattr(mflux_layer, "SLICE_SECONDS", 0.0)
    counted = engagement.snapshot().get("image.block_pause", {}).get("count", 0)
    picture, yields = _run(engine, control=control)
    assert picture == plain
    pauses = yields.count("blocks")
    assert pauses >= 3 * BLOCKS
    assert engagement.snapshot()["image.block_pause"]["count"] - counted == pauses
    assert [id(b) for b in _blocks(engine)] == [id(b) for b in before]
    assert "transformer_blocks" not in engine._model.transformer.__dict__


@pytest.mark.parametrize("control", [False, True])
def test_one_block_is_computed_before_the_first_pause(engine, monkeypatch, control):
    """The served class runs and evaluates its blocks itself: pausing has to happen inside that loop."""
    ran = []
    own = Qwen21TransformerBlock.forward_reference
    monkeypatch.setattr(
        Qwen21TransformerBlock,
        "forward_reference",
        lambda self, *a, **kw: ran.append(1) or own(self, *a, **kw),
    )
    monkeypatch.setattr(mflux_layer, "SLICE_ABOVE_PIXELS", 0)
    monkeypatch.setattr(mflux_layer, "SLICE_SECONDS", 0.0)
    gen = _gen(engine, control=control)
    while next(gen) != "blocks":
        pass
    assert len(ran) == 1
    gen.close()
    assert engine._model.callbacks.in_loop == []
    assert not any(
        type(b).__name__ == "_Paused" for b in _blocks(engine)
    )  # the lists are the model's own again


@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_an_adapter_changes_the_picture_and_is_taken_off(engine, tmp_path, kind):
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
    before = _run(engine)[0]
    wrapped = engine._model.transformer.transformer_blocks[0].attn.to_q
    on = _run(engine, loras=[(str(path), 2.0)])[0]
    assert on != before
    assert engine._model.transformer.transformer_blocks[0].attn.to_q is wrapped
    assert _run(engine)[0] == before


def test_the_scale_a_loaded_adapter_was_asked_for_is_the_one_the_picture_wears(
    engine, tmp_path
):
    """The strength ``load_lora_adapter`` was asked for is the one the picture path puts on the model."""
    path = tmp_path / "warm.safetensors"
    base = "diffusion_model.transformer_blocks.0.attn.to_q"
    mx.save_safetensors(
        str(path),
        {
            f"{base}.lora_A.weight": mx.random.normal((2, 32)),
            f"{base}.lora_B.weight": mx.random.normal((32, 2)),
        },
    )
    assert engine.load_lora_adapter(str(path), scale=2.0)
    assert engine._loaded_loras == [(str(path), 2.0)]
    assert (
        _run(engine, loras=engine._loaded_loras)[0]
        != _run(engine, loras=[(str(path), 1.0)])[0]
    )
    engine.unload_lora_adapter()
    assert engine._loaded_loras == []


@pytest.mark.parametrize("control", [False, True])
def test_a_large_picture_is_decoded_in_parts(engine, monkeypatch, control):
    monkeypatch.setattr(mflux_layer, "DECODE_IN_PARTS_ABOVE_PIXELS", 0)
    vae = engine._model.vae
    _, yields = _run(engine, control=control)
    assert "decode" in yields
    assert engine._model.vae is vae and engine._model.tiling_config is None
    assert "vae" not in engine._model.__dict__


def test_parts_of_the_qwen_decode_are_the_whole_decode(engine, monkeypatch):
    """With the real number of layers and rows cut small: each layer's halo is what keeps it the same."""
    monkeypatch.setattr(mflux_decode, "ROWS", 3)
    vae = engine._model.vae
    latents = mx.random.normal((1, 64, 1, 11, 7)) * 0.3
    pauses = []
    parts = mflux_decode.in_parts(vae, latents, 0.0, lambda: pauses.append(1))
    whole = vae.decode(latents)
    assert parts.shape == whole.shape
    # float32 rounding of convolutions over another number of rows, nothing else
    assert mx.allclose(parts, whole, rtol=0, atol=1e-5)
    assert len(pauses) > 20


def _served(engine, extra, references=()):
    gen = engine._steps(
        prompt="a fox",
        width=SIZE,
        height=SIZE,
        num_inference_steps=3,
        seed=3,
        references=list(references),
        transparent=False,
        loras=[],
        extra=dict(extra),
    )
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def _own(engine, **kw):
    """mflux's own call for the same request."""
    out = engine._model.generate_image(
        seed=3,
        prompt="a fox",
        num_inference_steps=3,
        width=SIZE,
        height=SIZE,
        **kw,
    )
    return encode_png(out.image, transparent=False)


@pytest.fixture
def two_prompts(engine, monkeypatch):
    """A negative prompt the model has "encoded" too."""
    cache = engine._model.prompt_cache
    embeds, mask = cache["a fox"]
    monkeypatch.setitem(cache, "a tree", (-embeds, mask))


def test_the_served_picture_is_mflux_own_call(engine):
    assert _served(engine, {}) == _own(engine)


def test_guidance_reaches_the_model(engine, two_prompts):
    asked = guidance_args(3.0, "a tree")
    guided = _served(engine, asked)
    assert guided == _own(engine, guidance=3.0, negative_prompt="a tree")
    assert guided != _served(engine, {})


def test_image_to_image_follows_the_strength(engine, monkeypatch):
    model = engine._model
    monkeypatch.setattr(
        model.processor.image_processor,
        "size",
        {"shortest_edge": 0, "longest_edge": 10**9},
    )
    # a prompt with one picture: its slots are a quarter of its latent cells (1024 px: 64 x 64)
    slots = mx.concatenate(
        [mx.zeros((1, 5), dtype=mx.int32), mx.ones((1, 1024), dtype=mx.int32)], axis=1
    )
    # one embedding for each slot, as the encoder gives them: with fewer the model reads past their end (it crashed on an M3)
    width = model.prompt_cache["a fox"][0].shape[-1]
    embeds = mx.random.normal((1, slots.shape[1], width), key=mx.random.key(1))
    monkeypatch.setitem(
        model.__dict__,
        "_encode_prompt",
        lambda prompt, images: (embeds, slots),
    )
    source = Image.new("RGBA", (SIZE, SIZE), (200, 30, 90, 255))
    low = _served(engine, {"strength": 0.4}, [source])
    assert low == _own(engine, image_paths=[source], strength=0.4)
    assert low != _served(engine, {"strength": 1.0}, [source])
