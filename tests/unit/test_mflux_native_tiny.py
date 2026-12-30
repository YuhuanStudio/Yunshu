"""Upstream generation loops and real, tiny random-weight transformers, on the CPU.

Prompt embeddings are fixed test inputs. A tiny learned projection replaces the fixed-size
VAEs, so this checks each native denoise loop without loading a production text encoder/VAE.
The direct call and Yunshu call must have exactly the same latents and pixels.
"""

import io
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("mflux")

from mflux.callbacks.callback_registry import CallbackRegistry  # noqa: E402
from mflux.models.common.compute_precision import ComputePrecision  # noqa: E402
from mflux.models.common.config import ModelConfig  # noqa: E402
from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer  # noqa: E402
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE  # noqa: E402
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein  # noqa: E402
from mflux.models.ming_image.model.ming_transformer.ming_transformer import (
    MingTransformer,  # noqa: E402
)
from mflux.models.ming_image.variants.ming_image import MingImage  # noqa: E402
from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer  # noqa: E402
from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit  # noqa: E402
from mflux.models.seedvr2.model.seedvr2_transformer.transformer import (
    SeedVR2Transformer,  # noqa: E402
)
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: E402

from yunshu_engine.arch.formats.picture_families import KLEIN, MING, QWEN_EDIT, SEEDVR2  # noqa: E402
from yunshu_engine.mflux_image_engine import MfluxImageEngine  # noqa: E402
from yunshu_engine.mflux_layer import native_steps  # noqa: E402


class TinyVAE(nn.Module):
    def __init__(self, channels, output=3):
        super().__init__()
        self.spatial_scale = 8
        self.latent_channels = channels
        self.encoder = nn.Linear(3, channels)
        self.decoder = nn.Linear(channels, output)
        self.bn = SimpleNamespace(
            running_mean=mx.zeros((128,)), running_var=mx.ones((128,)), eps=1e-4
        )

    def encode(self, image):
        encoded = self.encoder(image[:, :, ::8, ::8].transpose(0, 2, 3, 1)).transpose(
            0, 3, 1, 2
        )
        return encoded[:, :, None]

    def decode(self, latent):
        if latent.ndim == 5:
            latent = latent[:, :, 0]
        out = mx.tanh(self.decoder(latent.transpose(0, 2, 3, 1)))
        return mx.repeat(mx.repeat(out, 8, axis=1), 8, axis=2).transpose(0, 3, 1, 2)

    def decode_packed_latents(self, packed, tiling_config=None):
        return self.decode(Flux2VAE._unpatchify_latents(packed))


def model_for(family):
    mx.random.seed(19)
    cls, config = {
        KLEIN.key: (Flux2Klein, ModelConfig.flux2_klein_4b),
        SEEDVR2.key: (SeedVR2, ModelConfig.seedvr2_3b),
        QWEN_EDIT.key: (QwenImageEdit, ModelConfig.qwen_image_edit_2511),
        MING.key: (MingImage, ModelConfig.ming_image_design),
    }[family.key]
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.model_config, model.callbacks, model.tiling_config = (
        config(),
        CallbackRegistry(),
        None,
    )
    model.bits = None
    model.lora_paths = model.lora_scales = None
    model.compute_precision = ComputePrecision(None)
    if family is KLEIN:
        model.transformer = Flux2Transformer(
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=32,
            num_attention_heads=2,
            joint_attention_dim=32,
            axes_dims_rope=(8, 8, 8, 8),
        )
        model.vae = TinyVAE(32)
        embeds, ids = mx.random.normal((1, 5, 32)), mx.zeros((1, 5, 4), dtype=mx.int32)
        model._encode_prompt_pair = lambda **kw: (embeds, ids, None, None)
    elif family is SEEDVR2:
        model.transformer = SeedVR2Transformer(
            vid_dim=64, heads=1, head_dim=64, num_layers=2, mm_layers=1, rope_dim=64
        )
        model.vae = TinyVAE(16)
    elif family is QWEN_EDIT:
        model.transformer = QwenTransformer(
            num_layers=1,
            attention_head_dim=128,
            num_attention_heads=1,
            joint_attention_dim=32,
            zero_cond_t=True,
        )
        model.vae = TinyVAE(16)
        embeds, mask = mx.random.normal((1, 5, 32)), mx.ones((1, 5), dtype=mx.int32)
        model._encode_prompts_with_images = lambda **kw: (
            embeds,
            mask,
            embeds * 0,
            mask,
        )
    else:
        model.transformer = MingTransformer(
            dim=64,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=2,
            cap_feat_dim=16,
            axes_dims=(8, 12, 12),
        )
        model.vae = TinyVAE(16, output=4)
        cap, direct = mx.random.normal((5, 16)), mx.random.normal((3, 64))
        model.encode_prompt = lambda prompt: (cap, direct)
    mx.eval(model.parameters())
    return model


def drain(generator):
    slices = []
    try:
        while True:
            slices.append(next(generator))
    except StopIteration as stop:
        return stop.value, slices


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
def test_native_loop_is_exact_and_files_and_callbacks_leave(family, tmp_path):
    model = model_for(family)
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64), (30, 80, 120)).save(source)
    refs = [source.read_bytes()] if family.references else []
    model = family.for_references(model, bool(refs))
    engine = MfluxImageEngine(family.key)
    engine._model = model
    args, refs = engine._arguments(
        "" if family is SEEDVR2 else "a fox",
        "",
        64,
        64,
        1 if family is SEEDVR2 else 3,
        None,
        7,
        {"images": refs},
    )
    direct_args = args.copy()
    if refs:
        direct_args[family.reference_argument] = (
            str(source) if family.reference_argument == "image_path" else [str(source)]
        )
    latents = []

    class Capture:
        def call_in_loop(self, t, latents=None, **kw):
            mx.eval(latents)
            self.values.append(np.array(latents.astype(mx.float32)))

        def __init__(self):
            self.values = []

    capture = Capture()
    model.callbacks.register(capture)
    direct = model.generate_image(**direct_args)
    model.callbacks.in_loop.remove(capture)
    paths = []
    original = model.generate_image

    def observed(**kw):
        references = kw.get(family.reference_argument) or []
        paths.extend([references] if isinstance(references, str) else references)
        return original(**kw)

    model.generate_image = observed
    result, slices = drain(
        native_steps(
            model,
            args,
            refs,
            family.reference_argument,
            lambda _t, state: latents.append(np.array(state.astype(mx.float32))),
            family.encoding_method,
        )
    )
    assert np.array_equal(np.asarray(result.image), np.asarray(direct.image))
    assert len(latents) == len(capture.values) == args.get("num_inference_steps", 1)
    assert all(
        np.array_equal(a, b) for a, b in zip(latents, capture.values, strict=True)
    )
    assert len(slices) >= len(latents)
    assert all(not Path(path).exists() for path in paths)
    assert model.callbacks.in_loop == []
    if family.encoding_method:
        assert "encoded" in slices


def test_native_cancel_closes_upstream_and_removes_temporary_uploads(tmp_path):
    model = model_for(KLEIN)
    out = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(out, "PNG")
    gen = native_steps(
        KLEIN.for_references(model, True),
        {
            "prompt": "a fox",
            "seed": 7,
            "width": 64,
            "height": 64,
            "num_inference_steps": 3,
        },
        [out.getvalue()],
        encoding_method=KLEIN.encoding_method,
    )
    assert next(gen) == "encoded"
    gen.close()
    assert model.callbacks.in_loop == []
    # It can make another picture; no half-entered upstream loop or callback remains.
    _, slices = drain(
        native_steps(
            model,
            {
                "prompt": "a fox",
                "seed": 7,
                "width": 64,
                "height": 64,
                "num_inference_steps": 3,
            },
            [],
            encoding_method=KLEIN.encoding_method,
        )
    )
    assert slices[-1] == 2
