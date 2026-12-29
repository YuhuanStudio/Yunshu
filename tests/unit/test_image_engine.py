"""The Z-Image engine end to end on the tiny random-weight model of ``test_mflux_layer`` (CPU): what a request needs
from the server, on top of the layer's own tests."""

from __future__ import annotations

import asyncio
import io
import json
import struct
from pathlib import Path

import mlx.core as mx
import pytest
from PIL import Image
from test_mflux_layer import _adapter, model  # noqa: F401 - the tiny model fixture

from yunshu_engine import image_engine as ie
from yunshu_engine.exceptions import ModelLoadError


@pytest.fixture
def engine(model, monkeypatch, tmp_path):  # noqa: F811
    async def stepped(_engine_, make_gen, *, cancel_event=None, **_kw):
        gen = make_gen()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError
                try:
                    next(gen)
                except StopIteration as stop:
                    return stop.value
                await asyncio.sleep(0)  # as a real slice boundary: other tasks run
        finally:
            gen.close()

    monkeypatch.setattr("yunshu_engine.engine_work.run_stepped", stepped)
    monkeypatch.setattr(ie, "model_file_dirs", lambda *a: [tmp_path])
    e = ie.ImageGenEngine(str(tmp_path / "z-image-turbo"))
    e._model = model
    # This fixture replaces the full checkpoint by width-64/32 random modules
    # (the VAE stays full-sized). Its first three 64px renders grew sampled CPU
    # phys_footprint by 790,086,376 bytes, including lazy weights/imports:
    # fixtures/tiny_image_workspace.json. Reserve a whole GiB, still through
    # the real ledger; the full checkpoint's measured 512px floor is 5.055 GiB
    # and does not describe this injected model. Keep that production table.
    footprint = json.loads(
        (Path(__file__).parents[1] / "fixtures/tiny_image_workspace.json").read_text()
    )
    assert [
        model.transformer.dim,
        len(model.transformer.layers),
        *model.text_encoder.embed_tokens.weight.shape,
        len(model.text_encoder.layers),
        model.tokenizers["z_image"].max_length,
    ] == footprint["geometry"]
    budget = footprint["fixture_workspace_bytes"]
    assert footprint["growth_bytes"] < budget
    full_workspace = e.workspace_bytes
    monkeypatch.setattr(
        e,
        "workspace_bytes",
        lambda entry, params: min(full_workspace(entry, params), budget),
    )
    return e


def _picture(engine, prompt="a fox", **kw):
    kw.setdefault("seed", 3)
    return asyncio.run(
        engine.generate_image(prompt, width=64, height=64, num_inference_steps=3, **kw)
    )


def _png(color=(200, 30, 90), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (64, 64), color).save(buf, "PNG")
    return buf.getvalue()


def test_a_seed_repeats_and_no_seed_does_not(engine):
    assert _picture(engine) == _picture(engine)
    assert _picture(engine, seed=None) != _picture(engine, seed=None)


def test_the_tiny_picture_reserves_its_workspace_and_refuses_when_it_cannot_fit(
    engine, monkeypatch
):
    from yunshu_engine.memory_admission import MemoryAdmissionError
    from yunshu_engine.memory_ledger import get_ledger

    ledger, seen = get_ledger(), []
    make = engine._make

    def observe(*args, **kwargs):
        seen.append(ledger.total("workspace"))
        return make(*args, **kwargs)

    monkeypatch.setattr(engine, "_make", observe)
    assert _picture(engine)
    assert seen == [1 << 30] and ledger.total("workspace") == 0
    monkeypatch.setattr(ledger.admission(), "_ceiling_free", lambda: 512 << 20)
    with pytest.raises(MemoryAdmissionError, match="Metal working set"):
        _picture(engine)
    assert seen == [1 << 30]  # refused before building the picture generator


def test_requests_are_refused_before_anything_runs(engine):
    for kw in ({"guidance_scale": 3.0}, {"negative_prompt": "blurry"}):
        with pytest.raises(ValueError, match="without guidance"):
            _picture(engine, **kw)
    with pytest.raises(ValueError, match="not found"):
        _picture(engine, "a fox <lora:nothing:1>")
    with pytest.raises(ValueError, match="multiples of 16"):
        asyncio.run(engine.generate_image("a", width=72, height=64))


def test_an_adapter_stays_on_for_the_next_request_that_wants_it_and_leaves_for_another(
    engine, tmp_path
):
    _adapter(tmp_path, "warm", "lora")
    wrapped = engine._model.transformer.layers[0].feed_forward.w1
    plain = _picture(engine)
    first = _picture(engine, "a fox <lora:warm:1>")
    on = engine._model.transformer.layers[0].feed_forward.w1
    assert on is not wrapped and first != plain
    assert _picture(engine, "a fox <lora:warm:1>") == first
    assert engine._model.transformer.layers[0].feed_forward.w1 is on  # not read again
    assert _picture(engine) == plain  # another request never wears it
    assert engine._model.transformer.layers[0].feed_forward.w1 is wrapped


def test_pictures_running_at_once_do_not_share_an_adapter(engine, tmp_path):
    _adapter(tmp_path, "warm", "lora")
    alone = [_picture(engine), _picture(engine, "a fox <lora:warm:1>")]

    async def both():
        return await asyncio.gather(
            engine.generate_image(
                "a fox", width=64, height=64, num_inference_steps=3, seed=3
            ),
            engine.generate_image(
                "a fox <lora:warm:1>",
                width=64,
                height=64,
                num_inference_steps=3,
                seed=3,
            ),
        )

    assert asyncio.run(both()) == alone


def test_a_cancelled_picture_raises_and_the_next_one_runs(engine):
    before = _picture(engine)
    event = asyncio.Event()
    event.set()
    with pytest.raises(asyncio.CancelledError):
        _picture(engine, cancel_event=event)
    assert _picture(engine) == before


def test_edits_strength_and_mask(engine):
    def edit(**kw):
        return asyncio.run(
            engine.generate(
                "a fox",
                image=_png(),
                width=64,
                height=64,
                num_inference_steps=3,
                seed=3,
                **kw,
            )
        )[0]

    assert Image.open(io.BytesIO(edit(denoise_strength=0.0))).getpixel((5, 5)) == (
        200,
        30,
        90,
    )
    alpha = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
    alpha.paste((0, 0, 0, 0), (32, 32, 64, 64))
    buf = io.BytesIO()
    alpha.save(buf, "PNG")
    painted = Image.open(io.BytesIO(edit(mask=buf.getvalue(), denoise_strength=1.0)))
    assert painted.getpixel((2, 2)) == (200, 30, 90) and painted.getpixel((48, 48)) != (
        200,
        30,
        90,
    )
    with pytest.raises(ValueError, match="alpha"):
        edit(mask=_png())


def test_the_stream_reports_every_step_and_ends_with_the_picture(engine):
    async def run():
        return [
            e
            async for e in engine.generate_image_stream(
                "a fox",
                width=64,
                height=64,
                num_inference_steps=3,
                seed=3,
                preview_interval=2,
            )
        ]

    events = asyncio.run(run())
    assert [e["step"] for e in events] == [1, 2, 3, 3]
    assert [e["image"] is not None for e in events] == [False, True, True, True]
    assert events[-1]["is_final"] and events[-1]["image"] == _picture(engine)


def test_the_former_packing_is_refused_with_what_to_pull(tmp_path):
    root = tmp_path / "Z-Image-Turbo-MLX-4bit"
    (root / "transformer").mkdir(parents=True)
    (root / "quantize_config.json").write_text("{}")
    head = json.dumps(
        {"a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
    ).encode()
    (root / "transformer" / "model.safetensors").write_bytes(
        struct.pack("<Q", len(head)) + head + b"\0\0"
    )
    assert ie.packed_by_yunshu(root)
    with pytest.raises(ModelLoadError, match="no engine reads"):
        ie.ImageGenEngine(str(root))._load_sync()
    assert not ie.packed_by_yunshu(tmp_path)


def test_a_file_written_again_under_its_name_is_read_again(engine, tmp_path):
    _adapter(tmp_path, "warm", "lora")
    first = _picture(engine, "a fox <lora:warm:1>")
    mx.random.seed(99)
    _adapter(tmp_path, "warm", "lora")
    assert _picture(engine, "a fox <lora:warm:1>") != first
    (tmp_path / "broken.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError, match="cannot read"):
        _picture(engine, "a fox <lora:broken:1>")


def test_the_former_packing_leaves_the_lists_and_its_name_goes_to_the_replacement(
    tmp_path,
):
    from types import SimpleNamespace

    from yunshu_engine import model_offer
    from yunshu_engine.model_manager import ModelManager

    root = tmp_path / "Z-Image-Turbo-MLX-4bit"
    (root / "transformer").mkdir(parents=True)
    for d in ("vae", "text_encoder"):
        (root / d).mkdir()
    (root / "quantize_config.json").write_text("{}")
    head = json.dumps(
        {"a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
    ).encode()
    (root / "transformer" / "m.safetensors").write_bytes(
        struct.pack("<Q", len(head)) + head + b"\0\0"
    )
    assert model_offer.reason_left_out(root, "DIFFUSION") == "former_packing"
    manager = ModelManager.__new__(ModelManager)
    old = SimpleNamespace(model_path=str(root))
    manager._entries = {"Z-Image-Turbo-MLX-4bit": old}
    assert (
        manager.resolve_model_id("Z-Image-Turbo-MLX-4bit") == "Z-Image-Turbo-MLX-4bit"
    )  # nothing to take its place
    manager._entries["Z-Image-Turbo-mflux-4bit"] = SimpleNamespace(
        model_path=str(tmp_path)
    )
    assert (
        manager.resolve_model_id("Z-Image-Turbo-MLX-4bit") == "Z-Image-Turbo-mflux-4bit"
    )
    del manager._entries["Z-Image-Turbo-MLX-4bit"]
    assert (
        manager.resolve_model_id("z-image-turbo-mlx-4bit") == "Z-Image-Turbo-mflux-4bit"
    )


def test_a_side_past_the_models_largest_is_refused_with_the_limit(engine):
    with pytest.raises(ValueError, match="2048 px"):
        asyncio.run(engine.generate_image("a", width=2064, height=64))


def test_the_preview_stream_applies_inline_lora_tags(engine, tmp_path):
    _adapter(tmp_path, "warm", "lora")
    plain = _picture(engine)
    worn = _picture(engine, "a fox <lora:warm:1>")
    assert _picture(engine) == plain != worn

    async def run():
        return [
            e
            async for e in engine.generate_image_stream(
                "a fox <lora:warm:1>",
                width=64,
                height=64,
                num_inference_steps=3,
                seed=3,
                preview_interval=2,
            )
        ]

    assert asyncio.run(run())[-1]["image"] == worn
    assert _picture(engine) == plain  # the next request does not wear it


def test_a_loaded_adapter_is_on_every_picture_until_unloaded(engine, tmp_path):
    path = _adapter(tmp_path, "warm", "lora")
    plain = _picture(engine)
    assert not engine.load_lora_adapter(str(tmp_path / "missing.safetensors"))
    assert engine.load_lora_adapter(path)
    assert _picture(engine) != plain
    assert engine.unload_lora_adapter() and not engine.unload_lora_adapter()
    assert _picture(engine) == plain


def test_the_scale_a_loaded_adapter_was_asked_for_reaches_the_picture(engine, tmp_path):
    """The strength a caller asked for was the one the picture was drawn at, not 1.0."""
    path = _adapter(tmp_path, "warm", "lora")
    bare = _picture(engine)
    engine.load_lora_adapter(path, scale=0.5)
    half = _picture(engine)
    engine.unload_lora_adapter()
    engine.load_lora_adapter(path, scale=1.0)
    full = _picture(engine)
    engine.unload_lora_adapter()
    assert half != bare and full != bare
    assert half != full, "the scale asked for made no difference to the picture"
    assert half == _picture(engine, "a fox <lora:warm:0.5>")


def test_a_masked_edit_at_strength_zero_keeps_the_source(engine):
    alpha = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    buf = io.BytesIO()
    alpha.save(buf, "PNG")
    out = asyncio.run(
        engine.generate(
            "a fox",
            image=_png(),
            mask=buf.getvalue(),
            width=64,
            height=64,
            num_inference_steps=3,
            seed=3,
            denoise_strength=0.0,
        )
    )[0]
    assert Image.open(io.BytesIO(out)).convert("RGB").getpixel((5, 5)) == (200, 30, 90)
