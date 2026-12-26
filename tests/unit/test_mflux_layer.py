"""The layer over mflux's Z-Image on a tiny random-weight model (real transformer, VAE and text encoder classes, on the
CPU): without extras it makes mflux's own latents, and every extra does what it says."""

from __future__ import annotations

import contextlib
import importlib.util
import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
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
from mflux.models.z_image.model.z_image_text_encoder.text_encoder import (  # noqa: E402
    TextEncoder,
)
from mflux.models.z_image.model.z_image_transformer.transformer import (  # noqa: E402
    ZImageTransformer,
)
from mflux.models.z_image.model.z_image_vae.vae import VAE  # noqa: E402
from mflux.models.z_image.variants.controlnet.control_types import (  # noqa: E402
    ControlSpec,
)
from mflux.models.z_image.variants.z_image import ZImage  # noqa: E402

from yunshu_engine import mflux_layer as layer  # noqa: E402

SIZE = 64


class _Chars:
    """One token a character, with offsets, as a fast tokenizer reports them."""

    def apply_chat_template(self, messages, **_kw):
        return messages[0]["content"]

    def __call__(self, text, max_length, **_kw):
        return {
            "offset_mapping": [(i, i + 1) for i in range(min(len(text), max_length))]
        }


class _Tokenizer:
    max_length = 16
    tokenizer = _Chars()
    chat_template_kwargs: dict = {}
    add_special_tokens = False

    def tokenize(self, prompt):
        ids = [ord(c) % 90 + 1 for c in prompt][: self.max_length]
        pad = self.max_length - len(ids)
        return SimpleNamespace(
            input_ids=mx.array([ids + [0] * pad]),
            attention_mask=mx.array([[1] * len(ids) + [0] * pad]),
        )


@pytest.fixture(scope="module")
def model():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    m = ZImage.__new__(ZImage)
    nn.Module.__init__(m)
    m.model_config = ModelConfig.z_image_turbo()
    m.callbacks = CallbackRegistry()
    m.tiling_config = None
    m.vae = VAE()
    m.transformer = ZImageTransformer(
        dim=64,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        cap_feat_dim=32,
        axes_dims=[8, 12, 12],
    )
    m.text_encoder = TextEncoder(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        head_dim=16,
    )
    m.tokenizers = {"z_image": _Tokenizer()}
    m.float32 = False
    m.compute_precision = ComputePrecision(None)
    m.bits = None
    m.lora_paths, m.lora_scales = None, None
    yield m
    mx.set_default_device(previous)


def _run(model, **kw):
    """The layer's picture, its yields, and the latents that reached the decoder."""
    seen = {}
    decode = type(model)._decode_latents

    def spy(self, *, latents, **rest):
        seen["latents"] = latents
        return decode(self, latents=latents, **rest)

    type(model)._decode_latents = spy
    try:
        gen = layer.zimage_steps(
            model,
            seed=3,
            width=SIZE,
            height=SIZE,
            **{"prompt": "a fox", "steps": 3, **kw},
        )
        yields = []
        while True:
            try:
                yields.append(next(gen))
            except StopIteration as stop:
                return stop.value, yields, seen.get("latents")
    finally:
        type(model)._decode_latents = decode


def _own(model, **kw):
    """mflux's own call, the latents that reached its decoder."""
    seen = {}

    class _After:
        def call_after_loop(self, latents, **_kw):
            seen["latents"] = latents

    model.callbacks.register(_After())
    try:
        out = model.generate_image(
            seed=3,
            width=SIZE,
            height=SIZE,
            **{"prompt": "a fox", "num_inference_steps": 3, **kw},
        )
    finally:
        model.callbacks.after_loop.clear()
    return out.image, seen["latents"]


def test_without_extras_it_is_mflux_latent_for_latent(model):
    picture, yields, latents = _run(model)
    own_picture, own_latents = _own(model)
    assert mx.array_equal(latents, own_latents)
    assert picture.tobytes() == own_picture.tobytes()
    assert yields == ["encoded", 0, 1, 2, "decode"]
    assert model.callbacks.in_loop == [] and "_encode_prompts" not in model.__dict__


def _source():
    return Image.new("RGB", (SIZE, SIZE), (200, 30, 90))


def test_comfy_strength_runs_the_asked_steps():
    for steps, strength in [(8, 0.3), (8, 0.9), (4, 0.8), (20, 0.5), (8, 0.99)]:
        total, image_strength = layer.comfy_img2img(steps, strength)
        assert total - max(1, int(total * image_strength)) == steps
    assert layer.comfy_img2img(8, 1.0) == (8, None)


def test_picture_to_picture_follows_the_source_more_at_low_strength(model):
    low = _run(model, source=_source(), strength=0.2)
    high = _run(model, source=_source(), strength=0.9)
    assert len(low[1]) == len(high[1]) == 6  # encoded, source, the asked steps, decode
    assert not mx.array_equal(low[2], high[2])
    zero, yields, _ = _run(model, source=_source(), strength=0.0)
    assert yields == [] and zero.tobytes() == _source().tobytes()


def test_picture_to_picture_runs_in_the_weights_precision(model):
    seen = set()
    inner = type(model.transformer).__call__

    def spy(self, *a, **kw):
        seen.add(kw["x"].dtype)
        return inner(self, *a, **kw)

    type(model.transformer).__call__ = spy
    try:
        _run(model, source=_source(), strength=0.5)
    finally:
        type(model.transformer).__call__ = inner
    assert seen == {ModelConfig.precision}


def test_a_mask_keeps_the_rest_pixel_for_pixel(model):
    mask = Image.new("L", (SIZE, SIZE), 0)
    mask.paste(255, (32, 32, 64, 64))
    picture, yields, latents = _run(model, source=_source(), mask=mask)
    assert yields == ["encoded", "source", 0, 1, 2, "decode"]
    assert picture.getpixel((2, 2)) == (200, 30, 90)
    assert picture.getpixel((48, 48)) != (200, 30, 90)
    # an all-white mask is plain text to picture
    everything = _run(model, source=_source(), mask=Image.new("L", (SIZE, SIZE), 255))
    assert mx.allclose(everything[2], _run(model)[2], atol=1e-5)
    with pytest.raises(ValueError, match="source"):
        _run(model, mask=mask)


def _adapter(tmp_path, name, kind):
    path = tmp_path / f"{name}.safetensors"
    base = "diffusion_model.layers.0.feed_forward.w1"
    if kind == "lora":
        weights = {
            f"{base}.lora_down.weight": mx.random.normal((2, 64)),
            f"{base}.lora_up.weight": mx.random.normal((170, 2)),
        }
    else:
        weights = {
            f"{base}.lokr_w1": mx.eye(2) * 0.5,
            f"{base}.lokr_w2": mx.random.normal((85, 32)),
        }
    mx.save_safetensors(str(path), weights)
    return str(path)


@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_an_adapter_changes_the_picture_and_is_taken_off(model, tmp_path, kind):
    before = _run(model)[2]
    layer_before = model.transformer.layers[0].feed_forward.w1
    on = _run(model, adapters=[(_adapter(tmp_path, kind, kind), 1.0)])[2]
    assert not mx.array_equal(on, before)
    assert model.transformer.layers[0].feed_forward.w1 is layer_before
    assert mx.array_equal(_run(model)[2], before)


def test_an_adapter_that_does_not_fit_is_refused(model, tmp_path):
    path = tmp_path / "other.safetensors"
    mx.save_safetensors(
        str(path), {"text_encoder.thing.lora_down.weight": mx.zeros((2, 2))}
    )
    with pytest.raises(ValueError, match="does not fit"):
        _run(model, adapters=[(str(path), 1.0)])


def test_cancel_between_parts_unwinds_the_call(model):
    gen = layer.zimage_steps(
        model, prompt="a fox", seed=1, width=SIZE, height=SIZE, steps=3
    )
    next(gen)
    next(gen)
    gen.close()
    assert model.callbacks.in_loop == [] and "_decode_latents" not in model.__dict__


def test_controlnet_shares_the_model_and_reads_a_local_file(model, tmp_path):
    from mflux.models.z_image.variants.controlnet.transformer_controlnet import (
        ZImageControlNetConfig,
    )

    config = ZImageControlNetConfig(
        control_layers_places=[0],
        control_refiner_layers_places=[0],
        control_in_dim=33,
        add_control_noise_refiner="control_noise_refiner",
        dim=64,
        n_heads=2,
        n_refiner_layers=1,
    )
    from mflux.models.z_image.variants.controlnet.transformer_controlnet import (
        ZImageControlNet,
    )

    branch = ZImageControlNet(config=config)
    weights = dict(tree_flatten(branch.parameters()))
    path = tmp_path / "tiny-controlnet.safetensors"
    mx.save_safetensors(
        str(path),
        {
            k: mx.random.normal(v.shape) * 0.05
            for k, v in weights.items()
            if "rope" not in k
        },
    )
    controlled = layer.zimage_controlnet(model, path, config=config)
    assert controlled.transformer is model.transformer and controlled.vae is model.vae

    lines = Image.new("RGB", (SIZE, SIZE), 0)
    lines.paste((255, 255, 255), (8, 8, 56, 10))

    def run(scale):
        gen = layer.zimage_control_steps(
            controlled,
            prompt="a fox",
            control=lines,
            scale=scale,
            seed=3,
            width=SIZE,
            height=SIZE,
            steps=3,
        )
        yields = []
        while True:
            try:
                yields.append(next(gen))
            except StopIteration as stop:
                return stop.value, yields

    steered, yields = run(1.0)
    assert yields == [
        "encoded",
        "source",
        "control",
        0,
        "control",
        1,
        "control",
        2,
        "decode",
    ]
    off, _ = run(0.0)
    assert steered.tobytes() != off.tobytes()
    assert off.tobytes() == _run(model)[0].tobytes()


def test_a_word_weight_changes_the_picture_and_the_marks_do_not_reach_the_model(model):
    plain = _run(model, prompt="a red fox")[2]
    assert mx.array_equal(_run(model, prompt="a (red:1.0) fox")[2], plain)
    assert not mx.array_equal(_run(model, prompt="a (red:1.6) fox")[2], plain)


@pytest.mark.parametrize("head", ["lora_unet_", "lora_transformer_"])
def test_kohya_flat_names_are_read(model, tmp_path, head):
    path = tmp_path / "kohya.safetensors"
    base = f"{head}layers_0_feed_forward_w1"
    mx.save_safetensors(
        str(path),
        {
            f"{base}.lora_down.weight": mx.random.normal((2, 64)),
            f"{base}.lora_up.weight": mx.random.normal((170, 2)),
        },
    )
    assert not mx.array_equal(
        _run(model, adapters=[(str(path), 1.0)])[2], _run(model)[2]
    )


def _controlled(model, tmp_path):
    from mflux.models.z_image.variants.controlnet.transformer_controlnet import (
        ZImageControlNet,
        ZImageControlNetConfig,
    )

    config = ZImageControlNetConfig(
        control_layers_places=[0],
        control_refiner_layers_places=[0],
        control_in_dim=33,
        add_control_noise_refiner="control_noise_refiner",
        dim=64,
        n_heads=2,
        n_refiner_layers=1,
    )
    mx.random.seed(5)
    weights = dict(tree_flatten(ZImageControlNet(config=config).parameters()))
    path = tmp_path / "tiny-controlnet.safetensors"
    mx.save_safetensors(
        str(path),
        {
            k: mx.random.normal(v.shape) * 0.05
            for k, v in weights.items()
            if "rope" not in k
        },
    )
    return layer.zimage_controlnet(model, path, config=config)


def test_two_models_whose_control_pictures_overlap_keep_their_own_prompts(
    model, tmp_path
):
    other = ZImage.__new__(ZImage)
    nn.Module.__init__(other)
    for key, value in model.items():
        other[key] = value
    other.__dict__.update(
        {k: v for k, v in model.__dict__.items() if k not in other.__dict__}
    )
    other.callbacks = CallbackRegistry()
    first, second = _controlled(model, tmp_path), _controlled(other, tmp_path)
    second.callbacks = other.callbacks
    lines = Image.new("RGB", (SIZE, SIZE), 0)
    lines.paste((255, 255, 255), (8, 8, 56, 10))

    def steps(controlled, prompt):
        return layer.zimage_control_steps(
            controlled,
            prompt=prompt,
            control=lines,
            scale=1.0,
            seed=3,
            width=SIZE,
            height=SIZE,
            steps=3,
        )

    def finish(gen):
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value.tobytes()

    fox, house = finish(steps(first, "a fox")), finish(steps(second, "a green house"))
    assert fox != house
    a, b = steps(first, "a fox"), steps(second, "a green house")
    next(a)
    next(a)
    next(b)
    next(b)
    assert (
        finish(a) == fox and finish(b) == house
    )  # b began inside a, and ended after it
    assert finish(steps(first, "a green house")) == finish(
        steps(second, "a green house")
    )


def test_word_weights_reach_the_control_picture(model, tmp_path):
    controlled = _controlled(model, tmp_path)
    lines = Image.new("RGB", (SIZE, SIZE), 0)

    def run(prompt):
        gen = layer.zimage_control_steps(
            controlled,
            prompt=prompt,
            control=lines,
            scale=1.0,
            seed=3,
            width=SIZE,
            height=SIZE,
            steps=3,
        )
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value.tobytes()

    assert run("a (red:1.0) fox") == run("a red fox") != run("a (red:1.6) fox")


def test_a_step_cut_between_blocks_makes_the_same_picture(model, tmp_path, monkeypatch):
    plain = _run(model)[0].tobytes()
    lines = Image.new("RGB", (SIZE, SIZE), 0)
    lines.paste((255, 255, 255), (8, 8, 56, 10))
    controlled = _controlled(model, tmp_path)

    def control():
        gen = layer.zimage_control_steps(
            controlled,
            prompt="a fox",
            control=lines,
            scale=1.0,
            seed=3,
            width=SIZE,
            height=SIZE,
            steps=3,
        )
        yields = []
        while True:
            try:
                yields.append(next(gen))
            except StopIteration as stop:
                return stop.value.tobytes(), yields

    steered = control()[0]
    monkeypatch.setattr(layer, "SLICE_ABOVE_PIXELS", 0)
    monkeypatch.setattr(layer, "SLICE_SECONDS", 0.0)
    picture, yields, _ = _run(model)
    assert picture.tobytes() == plain
    assert yields.count("blocks") == 3 * 3  # four blocks a step, paused between them
    cut, control_yields = control()
    assert cut == steered and control_yields.count("blocks") > 6
    assert "layers" not in model.transformer.__dict__
    gen = layer.zimage_steps(
        model, prompt="a fox", seed=1, width=SIZE, height=SIZE, steps=3
    )
    next(gen)
    next(gen)  # inside a step
    gen.close()
    assert "layers" not in model.transformer.__dict__
    assert _run(model)[0].tobytes() == plain


def test_the_refiner_hints_reach_the_main_transformer_cut_or_not(
    model, tmp_path, monkeypatch
):
    lines = Image.new("RGB", (SIZE, SIZE), 0)
    lines.paste((255, 255, 255), (8, 8, 56, 10))
    controlled = _controlled(model, tmp_path)
    added = []
    real = layer._refiner_hints

    def watched(transformer, branch, scale):
        added.append(scale)
        return real(transformer, branch, scale)

    def run(scale):
        gen = layer.zimage_control_steps(
            controlled,
            prompt="a fox",
            control=lines,
            scale=scale,
            seed=3,
            width=SIZE,
            height=SIZE,
            steps=3,
        )
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value.tobytes()

    monkeypatch.setattr(layer, "_refiner_hints", watched)
    with_hints = run(1.0)
    monkeypatch.setattr(layer, "_refiner_hints", lambda *a: contextlib.nullcontext())
    assert run(1.0) != with_hints and added == [1.0]
    monkeypatch.setattr(layer, "_refiner_hints", watched)
    monkeypatch.setattr(layer, "SLICE_ABOVE_PIXELS", 0)
    monkeypatch.setattr(layer, "SLICE_SECONDS", 0.0)
    assert run(1.0) == with_hints
    assert "noise_refiner" not in controlled.transformer.__dict__


def test_mflux_adds_no_refiner_hints_of_its_own(model, tmp_path):
    """``_refiner_hints`` adds what mflux computes and leaves out. A release that adds it itself would add it
    twice, without any error: this test is what says so (and why pyproject pins mflux below the next minor)."""
    lines = Image.new("RGB", (SIZE, SIZE), 0)
    lines.paste((255, 255, 255), (8, 8, 56, 10))
    controlled = _controlled(model, tmp_path)
    transformer = controlled.transformer
    seen = {}

    class _Spy:
        def __init__(self, block, name):
            self._block, self._name = block, name

        @property
        def __class__(self):
            return self._block.__class__

        def __call__(self, *a, **kw):
            x = kw["x"] if "x" in kw else a[0]
            out = self._block(*a, **kw)
            seen.setdefault(self._name, (x, out))
            return out

    transformer.__dict__["noise_refiner"] = [
        _Spy(b, "refiner") for b in transformer.noise_refiner
    ]
    first, *rest = transformer.layers
    transformer.__dict__["layers"] = [_Spy(first, "layer"), *rest]
    try:
        controlled.generate_image(
            seed=3,
            prompt="a fox",
            controls=[ControlSpec(type=None, image_path=lines, strength=1.0)],
            num_inference_steps=1,
            width=SIZE,
            height=SIZE,
            controlnet_strength=1.0,
        )
    finally:
        transformer.__dict__.pop("noise_refiner", None)
        transformer.__dict__.pop("layers")
    refined, given = seen["refiner"][1], seen["layer"][0]
    assert mx.array_equal(given[:, : refined.shape[1]], refined), (
        "mflux now changes the picture tokens after its noise refiner, likely the ControlNet's refiner hints: "
        "drop mflux_layer._refiner_hints (and its vendor.json entry) before raising the mflux pin"
    )


def test_a_large_decode_in_parts_is_the_picture_of_the_whole_decode(model, monkeypatch):
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    from yunshu_engine import mflux_decode

    monkeypatch.setattr(VAEBlockDecoder, "STRIP_ROWS", 4)
    latents = mx.random.normal((1, 16, 16, 12)).astype(mx.bfloat16)
    pauses = []
    parts = mflux_decode.in_parts(model.vae, latents, 0.0, lambda: pauses.append(1))
    whole = VAEBlockDecoder.decode(
        model.vae, latents, strips=True, resnet_norm_fp32=False
    )[:, :, None]
    assert mx.array_equal(parts, whole)
    assert len(pauses) > 10


def test_the_attention_output_key_of_comfyui_and_peft_files_is_read(model, tmp_path):
    """``attention.to_out.0``: every DiT layer's output projection; a loader that drops it keeps half of a LoRA."""
    path = tmp_path / "to-out.safetensors"
    base = "diffusion_model.layers.0.attention.to_out.0"
    mx.save_safetensors(
        str(path),
        {
            f"{base}.lora_A.weight": mx.random.normal((2, 64)),
            f"{base}.lora_B.weight": mx.random.normal((64, 2)),
        },
    )
    before = _run(model)[2]
    assert not mx.array_equal(_run(model, adapters=[(str(path), 2.0)])[2], before)
    assert mx.array_equal(_run(model)[2], before)


def test_composite_keeps_the_source_outside_the_mask():
    source = Image.new("RGB", (8, 8), (200, 30, 90))
    painted = Image.new("RGB", (8, 8), (1, 2, 3))
    for value, want in ((0, (200, 30, 90)), (255, (1, 2, 3))):
        out = layer.composite(source, painted, Image.new("L", (8, 8), value))
        assert out.getpixel((4, 4)) == want
