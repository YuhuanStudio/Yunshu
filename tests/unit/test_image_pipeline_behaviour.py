"""img2img / inpaint run through the real pipeline methods with a fake VAE and a scripted transformer.

Covers: strength 0 keeps the source (no denoise step, decoded latents equal the encoded source), the cancel
flag reaches every step of both pipelines, the inpaint start state noises the kept region to sigma_start, and
the pixel-space paste-back keeps the source exactly outside the mask. Replaces the source-text tests of the
same names."""

from __future__ import annotations

import asyncio
import io
import threading

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from yunshu_engine.image_engine import ImageGenEngine

W = H = 64
KNOWN = 0.25  # what the fake VAE encodes the source to
GENERATED = 0.9  # what the fake VAE decodes to


class _VAE:
    def __init__(self):
        self.decoded_latents = None

    def encode_deterministic(self, image):
        return mx.full((16, H // 8, W // 8), KNOWN)

    def decode(self, latents):
        self.decoded_latents = latents
        return mx.full((1, 3, H, W), GENERATED)


class _Transformer:
    def __init__(self, on_call=None):
        self.calls = []
        self.on_call = on_call

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.on_call is not None:
            self.on_call(len(self.calls))
        return mx.zeros_like(kw["x"])


def _png(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (W, H), color).save(buf, "PNG")
    return buf.getvalue()


def _left_half_mask() -> bytes:
    """Transparent (edited) on the left half, opaque (kept) on the right."""
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[:, W // 2 :, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, "PNG")
    return buf.getvalue()


def _engine(transformer):
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._diffusion_scheduler_type = None
    eng._transformer = transformer
    eng._vae = _VAE()
    eng._encode_prompt = lambda prompt: None
    eng.png_images = []
    eng._to_png = lambda image: eng.png_images.append(np.array(image)) or b"png"
    return eng


def _img2img(eng, **kw):
    return eng._run_img2img_pipeline("p", _png((255, 255, 255)), W, H, 4, 7, **kw)


def _inpaint(eng, mask=None, **kw):
    return eng._run_inpaint_pipeline(
        "p", _png((255, 255, 255)), mask, None, W, H, 4, 7, **kw
    )


def test_img2img_strength_zero_keeps_the_source():
    tr = _Transformer()
    eng = _engine(tr)
    _img2img(eng, denoise_strength=0.0)
    assert tr.calls == []  # no denoise step at all
    lat = np.array(eng._vae.decoded_latents)
    assert np.allclose(lat, KNOWN, atol=1e-3)  # the pure source, no injected noise


def test_inpaint_strength_zero_keeps_the_source():
    tr = _Transformer()
    eng = _engine(tr)
    _inpaint(eng, mask=_left_half_mask(), denoise_strength=0.0)
    assert tr.calls == []
    assert np.allclose(np.array(eng._vae.decoded_latents), KNOWN, atol=1e-3)


def test_img2img_cancel_flag_stops_the_run_between_steps():
    flag = threading.Event()
    tr = _Transformer(on_call=lambda n: flag.set() if n == 1 else None)
    eng = _engine(tr)
    with pytest.raises(asyncio.CancelledError):
        _img2img(eng, denoise_strength=1.0, cancel_flag=flag)
    assert len(tr.calls) == 1  # 4 steps scheduled, the second never starts


def test_inpaint_cancel_flag_stops_the_run_between_steps():
    flag = threading.Event()
    tr = _Transformer(on_call=lambda n: flag.set() if n == 1 else None)
    eng = _engine(tr)
    with pytest.raises(asyncio.CancelledError):
        _inpaint(eng, mask=_left_half_mask(), cancel_flag=flag)
    assert len(tr.calls) == 1


def test_inpaint_first_step_sees_the_kept_region_noised_to_sigma_start():
    tr = _Transformer()
    eng = _engine(tr)
    _inpaint(eng, mask=_left_half_mask(), denoise_strength=1.0)
    first = np.array(tr.calls[0]["x"])[:, 0]  # (16, H/8, W/8)
    noise = np.array(
        mx.random.normal(shape=[16, 1, H // 8, W // 8], key=mx.random.key(7)).astype(
            mx.float16
        )
    )[:, 0]
    s = float(eng._resolve_sigmas(4, W, H)[0])
    half = W // 16
    masked, kept = first[:, :, :half], first[:, :, half:]
    assert np.allclose(
        masked, noise[:, :, :half], atol=1e-2
    )  # inpainted region starts at pure noise
    assert np.allclose(kept, (1 - s) * KNOWN + s * noise[:, :, half:], atol=1e-2)
    assert not np.allclose(kept, KNOWN, atol=1e-2)  # not the clean encoding


def test_inpaint_pastes_the_source_back_outside_the_mask():
    eng = _engine(_Transformer())
    _inpaint(eng, mask=_left_half_mask(), denoise_strength=1.0)
    (img,) = eng.png_images  # (1, 3, H, W) in [-1, 1]; the source is white = 1.0
    assert np.allclose(img[0, :, :, : W // 2], GENERATED, atol=1e-3)
    assert np.allclose(
        img[0, :, :, W // 2 :], 1.0, atol=1e-3
    )  # the source, not the VAE round trip


def test_inpaint_without_a_mask_returns_the_decode_untouched():
    eng = _engine(_Transformer())
    _inpaint(eng, mask=None, denoise_strength=1.0)
    (img,) = eng.png_images
    assert np.allclose(img, GENERATED, atol=1e-3)


def test_to_png_rounds_to_nearest_instead_of_truncating():
    # a VAE value of 0.9998 is 0.9999 after [-1, 1] -> [0, 1], i.e. 254.97 of 255: truncation gives 254
    image = mx.full((1, 3, 2, 2), 0.9998)
    out = np.array(Image.open(io.BytesIO(ImageGenEngine._to_png(image))))
    assert int(out.min()) == 255


@pytest.mark.usefixtures("without_memory_admission")
def test_the_preview_stream_applies_inline_lora_tags_and_unloads_them():
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = _Transformer()
    eng._vae = _VAE()
    eng._diffusion_scheduler_type = None
    encoded, applied, unloaded = [], [], []
    eng._encode_prompt = lambda prompt: encoded.append(prompt)
    eng._apply_inline_loras = lambda tags: applied.append(list(tags)) or True
    eng.unload_diffusion_lora = lambda: unloaded.append(True)

    async def run():
        out = []
        async for chunk in eng.generate_image_stream(
            "a cat <lora:style:0.5>", width=W, height=H, num_inference_steps=2, seed=1
        ):
            out.append(chunk)
        return out

    chunks = asyncio.run(run())
    eng._executor.shutdown(
        wait=True
    )  # the unload runs in the worker's finally, after the last chunk
    assert chunks[-1]["is_final"]
    assert applied == [[("style", 0.5)]]
    assert [p.strip() for p in encoded] == [
        "a cat"
    ]  # the tags are stripped from the encoded prompt
    assert unloaded == [True]
