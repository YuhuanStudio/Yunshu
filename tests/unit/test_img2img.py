"""Tests for ImageGenEngine.generate() — unified text-to-image and img2img."""

import asyncio

import pytest

from yunshu_engine.image_engine import ImageGenEngine


@pytest.fixture
def engine(monkeypatch, without_memory_admission):
    """An image engine whose two pipelines record what they were asked and return fixed bytes."""
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()
    eng.calls = []

    def img2img_steps(**kwargs):
        eng.calls.append(("img2img", kwargs))
        yield
        return b"varied"

    async def generate_image(**kwargs):
        eng.calls.append(("text", kwargs))
        return b"drawn"

    monkeypatch.setattr(eng, "_img2img_steps", img2img_steps)
    monkeypatch.setattr(eng, "generate_image", generate_image)
    return eng


class TestGenerateUnified:
    def test_text_only_takes_the_text_pipeline(self, engine):
        assert asyncio.run(engine.generate(prompt="a cat", seed=3)) == [b"drawn"]
        ((kind, asked),) = engine.calls
        assert kind == "text" and asked["prompt"] == "a cat" and asked["seed"] == 3

    def test_an_image_takes_the_variation_pipeline(self, engine):
        out = asyncio.run(
            engine.generate(
                prompt="a variation",
                image=b"source",
                width=256,
                height=128,
                denoise_strength=0.4,
                seed=5,
            )
        )
        assert out == [b"varied"]
        ((kind, asked),) = engine.calls
        assert kind == "img2img"
        assert asked["image_data"] == b"source" and asked["prompt"] == "a variation"
        assert (
            asked["width"],
            asked["height"],
            asked["denoise_strength"],
            asked["seed"],
        ) == (256, 128, 0.4, 5)


class TestGenerateVariation:
    def test_without_a_prompt_a_default_one_is_used_and_the_seed_is_drawn(self, engine):
        assert asyncio.run(engine._generate_variation(source_image=b"source")) == [
            b"varied"
        ]
        asyncio.run(engine._generate_variation(source_image=b"source"))
        first, second = (asked for _, asked in engine.calls)
        assert first["prompt"].startswith("A variation of the provided image")
        assert first["seed"] != second["seed"]


class TestImageEditsEndpoint:
    """Test the images/edits and images/variations endpoints accept valid requests."""

    def test_edits_request_model(self):
        from yunshu_gateway.routers.images import ImageEditsRequest

        req = ImageEditsRequest(
            image="dGVzdA==",  # base64 of "test"
            prompt="make it red",
        )
        assert req.prompt == "make it red"
        assert req.model == "Z-Image-Turbo-MLX-4bit"

    def test_variations_request_model(self):
        from yunshu_gateway.routers.images import ImageVariationsRequest

        req = ImageVariationsRequest(
            image="dGVzdA==",
        )
        assert req.model == "Z-Image-Turbo-MLX-4bit"
        assert req.n == 1
