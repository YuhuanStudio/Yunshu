"""Prompt enhancement and halfway pictures share the existing Qwen model and denoise call."""

import asyncio
import io
import threading

import pytest
from PIL import Image
from test_mflux_layer_qwen import engine as tiny_engine  # noqa: F401 - real tiny Qwen fixture

from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine


@pytest.fixture
def engine(tiny_engine, monkeypatch):
    e = Qwen21ImageEngine("Qwen-Image-2.1")
    e._model, e._controlled = tiny_engine._model, tiny_engine._controlled
    from yunshu_engine.qwen21_image_engine import RGBA_PROMPT_PREFIX

    e._model.prompt_cache[RGBA_PROMPT_PREFIX.format(prompt="a fox")] = (
        e._model.prompt_cache["a fox"]
    )

    async def stepped(_owner, make_steps, cancel_event=None):
        gen = make_steps()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError()
                try:
                    next(gen)
                except StopIteration as stop:
                    return stop.value
                await asyncio.sleep(0.01)
        finally:
            gen.close()

    monkeypatch.setattr("yunshu_engine.engine_work.run_stepped", stepped)
    return e


async def test_previews_keep_the_final_picture_exact_and_alpha_is_request_local(engine):
    kwargs = dict(
        prompt="a fox",
        width=64,
        height=64,
        num_inference_steps=3,
        seed=3,
        background="transparent",
    )
    plain = await engine.generate_image(**kwargs)
    events = [
        e async for e in engine.generate_image_stream(**kwargs, preview_interval=2)
    ]
    assert [e["step"] for e in events] == [1, 2, 3, 3]
    assert events[0]["image"] is None
    for event in events[1:]:
        assert Image.open(io.BytesIO(event["image"])).mode == "RGBA"
    assert events[-1]["image"] == plain
    assert events[-1]["is_final"]
    assert all(not e["is_final"] for e in events[:-1])
    opaque = [
        e
        async for e in engine.generate_image_stream(
            **(kwargs | {"background": "opaque"}), preview_interval=1
        )
    ]
    assert all(Image.open(io.BytesIO(e["image"])).mode == "RGB" for e in opaque)
    assert engine._model.callbacks.in_loop == []


async def test_enhancement_is_opt_in_and_uses_the_loaded_encoder(engine, monkeypatch):
    rewritten = []

    def rewrite(prompt):
        rewritten.append(prompt)
        return "a fox", None

    monkeypatch.setattr(engine._model, "_rewrite_text_prompt", rewrite)
    args = dict(width=64, height=64, num_inference_steps=3, seed=3)
    normal = await engine.generate_image("a fox", **args)
    assert rewritten == []
    enhanced = await engine.generate_image("fox", **args, enhance_prompt=True)
    assert rewritten == ["fox"]
    assert normal == enhanced
    assert engine._model.callbacks.in_loop == []
    from yunshu_engine.image_metadata import read

    signed = await engine.generate_image(
        "fox", **args, enhance_prompt=True, embed_metadata=True
    )
    recipe = read(signed)
    assert recipe["prompt"] == "a fox" and recipe["original_prompt"] == "fox"


async def test_a_preview_error_propagates_and_next_picture_works(engine, monkeypatch):
    from mflux.utils.image_util import ImageUtil

    def broken(_decoded):
        raise ValueError("preview decode failed")

    with monkeypatch.context() as patch:
        patch.setattr(ImageUtil, "to_pil", broken)
        with pytest.raises(ValueError, match="preview decode failed"):
            async for _event in engine.generate_image_stream(
                "a fox",
                width=64,
                height=64,
                num_inference_steps=3,
                seed=3,
                preview_interval=1,
            ):
                pass
    assert engine._model.callbacks.in_loop == []
    assert await engine.generate_image(
        "a fox", width=64, height=64, num_inference_steps=3, seed=3
    )


async def test_an_old_saved_encoder_without_a_generation_head_refuses_enhancement(
    engine, monkeypatch
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        engine._model, "text_encoder", SimpleNamespace(has_generation_head=False)
    )
    with pytest.raises(ValueError, match="enhance_prompt.*generation head"):
        await engine.generate_image(
            "a fox",
            width=64,
            height=64,
            num_inference_steps=3,
            seed=3,
            enhance_prompt=True,
        )


async def test_cancel_at_a_preview_cleans_up_the_upstream_callback(engine):
    cancel = threading.Event()
    events = []
    async for event in engine.generate_image_stream(
        "a fox",
        width=64,
        height=64,
        num_inference_steps=3,
        seed=3,
        preview_interval=1,
        cancel_event=cancel,
    ):
        events.append(event)
        cancel.set()
    assert events
    assert not any(e["is_final"] for e in events)
    assert engine._model.callbacks.in_loop == []


def test_rewrite_yields_token_by_token_with_the_upstream_encoder_and_unwinds_on_close():
    from types import SimpleNamespace

    import mlx.core as mx
    from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import (
        QwenImage21TextEncoder,
    )

    from yunshu_engine import mflux_layer

    config = {
        "image_token_id": 120,
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "intermediate_size": 96,
            "max_position_embeddings": 4096,
            "rope_theta": 5000000.0,
            "rope_scaling": {"mrope_section": [6, 5, 5]},
            "attention_bias": False,
            "rms_norm_eps": 1e-6,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_heads": 2,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0],
        },
    }
    mx.random.seed(11)
    encoder = QwenImage21TextEncoder(config)
    mx.eval(encoder.parameters())
    head = encoder.lm_head
    ids = mx.array([[3, 7, 11]], dtype=mx.int32)
    direct = encoder.generate(ids, max_new_tokens=6, stop_token_ids=())
    model = SimpleNamespace(text_encoder=encoder)
    fell_back = []

    def call():
        with mflux_layer.prompt_reply_slices(model):
            try:
                return encoder.generate(ids, max_new_tokens=6, stop_token_ids=())
            except Exception:
                fell_back.append(True)
                return []

    generator, yielded = mflux_layer.drive(call), []
    with pytest.raises(StopIteration) as stop:
        while True:
            yielded.append(next(generator))
    assert yielded == ["rewrite"] * 6
    assert stop.value.value == direct
    assert encoder.lm_head is head
    generator = mflux_layer.drive(call)
    assert next(generator) == "rewrite"
    generator.close()
    assert encoder.lm_head is head
    assert fell_back == []
