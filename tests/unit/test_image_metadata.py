"""SPEC-145 item 2: the recipe inside a picture. Off unless a request or the setting asks for it, written in the
form the picture tools already read (AUTOMATIC1111's ``parameters`` chunk + the exact recipe as JSON), carried into
jpeg and webp as EXIF, and read back by one function. CPU only: no model is loaded, the pictures are invented."""

import io
import json

import pytest
from PIL import Image


def _picture(colour=(10, 200, 30), size=(64, 64)) -> Image.Image:
    return Image.new("RGB", size, colour)


def _png(image: Image.Image, **kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", **kw)
    return buf.getvalue()


def _save(image: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, fmt, **kw)
    return buf.getvalue()


RECIPE = {
    "prompt": "a cat, sitting in the rain",
    "negative_prompt": "blurry",
    "seed": 42,
    "steps": 8,
    "guidance": 4.0,
    "width": 64,
    "height": 64,
    "model": "Z-Image-Turbo-mflux-4bit",
    "lora_paths": ["my_lora.safetensors"],
    "lora_scales": [0.7],
}


class TestRecipe:
    def test_a_lora_is_named_by_its_file_not_by_where_it_lives(self):
        """The recipe travels inside a picture that gets shared: a server's model directory is not part of what the
        picture was made with."""
        from yunshu_engine.image_metadata import recipe_of

        recipe = recipe_of(
            prompt="p",
            seed=1,
            steps=4,
            width=64,
            height=64,
            model="m",
            loras=[("/private/models/loras/my_lora.safetensors", 0.7)],
        )
        assert recipe["lora_paths"] == ["my_lora.safetensors"]
        assert recipe["lora_scales"] == [0.7]
        assert "/private" not in json.dumps(recipe)

    def test_no_lora_is_no_list(self):
        from yunshu_engine.image_metadata import recipe_of

        recipe = recipe_of(
            prompt="p", seed=1, steps=4, width=64, height=64, model="m", loras=[]
        )
        assert recipe["lora_paths"] is None
        assert recipe["negative_prompt"] is None
        assert recipe["guidance"] is None

    def test_the_line_is_automatic1111s_shape(self):
        """What sd-webui writes and every viewer of generated pictures shows: the prompt, then one line of
        ``Key: value`` pairs split on commas."""
        from yunshu_engine.image_metadata import parameters_line

        first, second, third = parameters_line(RECIPE).split("\n")
        assert first == "a cat, sitting in the rain"
        assert second == "Negative prompt: blurry"
        assert third.startswith("Steps: 8, CFG scale: 4, Seed: 42, Size: 64x64")
        assert "Model: Z-Image-Turbo-mflux-4bit" in third
        assert "LoRA: my_lora.safetensors: 0.7" in third

    def test_a_prompt_with_a_comma_survives_in_the_json_not_only_in_the_line(self):
        """The ``parameters`` line is read by splitting on commas, so it cannot carry a prompt with one in it
        intact: the exact recipe rides beside it."""
        from yunshu_engine.image_metadata import png_info, read

        recipe = dict(RECIPE, prompt="a cat, a dog, a hat")
        data = _png(_picture(), pnginfo=png_info(recipe))
        with Image.open(io.BytesIO(data)) as image:
            assert image.text["parameters"].startswith("a cat, a dog, a hat\n")
        assert read(data)["prompt"] == "a cat, a dog, a hat"

    def test_no_recipe_means_no_chunks(self):
        from yunshu_engine.image_metadata import png_info

        assert png_info(None) is None
        assert png_info({}) is None


class TestReadBack:
    def test_a_png(self):
        from yunshu_engine.image_metadata import png_info, read

        assert read(_png(_picture(), pnginfo=png_info(RECIPE))) == RECIPE

    @pytest.mark.parametrize("fmt", ["JPEG", "WEBP"])
    def test_jpeg_and_webp_carry_it_as_exif(self, fmt):
        """Neither has text chunks, so the recipe moves to EXIF UserComment — mflux's tag, prefix and key names, so
        a picture made here reads in mflux's tools and one made there reads here."""
        from yunshu_engine.image_metadata import exif, png_info, read

        png = _png(_picture(), pnginfo=png_info(RECIPE))
        comment = exif(png)
        assert comment is not None
        assert read(_save(_picture(), fmt, exif=comment)) == RECIPE

    def test_a_picture_mflux_wrote_reads_here(self):
        """mflux writes the same key names into the same EXIF tag (mflux/utils/image_util.py `_embed_metadata`)."""
        from yunshu_engine.image_metadata import USER_COMMENT_TAG, read

        theirs = {
            "prompt": "a cat",
            "seed": 7,
            "steps": 4,
            "guidance": 1.0,
            "width": 64,
            "height": 64,
            "model": "z-image-turbo",
            "mflux_version": "0.24.0",
        }
        exif_block = Image.Exif()
        exif_block[USER_COMMENT_TAG] = (
            b"ASCII\x00\x00\x00" + json.dumps(theirs).encode()
        )
        assert (
            read(_save(_picture(), "JPEG", exif=exif_block.tobytes()))["prompt"]
            == "a cat"
        )

    def test_a_picture_without_a_recipe_reads_as_nothing(self):
        from yunshu_engine.image_metadata import read

        assert read(_png(_picture())) is None
        assert read(_save(_picture(), "JPEG")) is None

    def test_another_tool_s_line_is_not_read_as_an_exact_recipe(self):
        """A ``parameters`` line is a rendering, not the recipe: reading it back would invent numbers that were never
        written. Only the exact JSON is read."""
        from yunshu_engine.image_metadata import PARAMETERS_CHUNK, read

        data = _png(_picture(), text={PARAMETERS_CHUNK: "a cat\nSteps: 8, Seed: 1"})
        assert read(data) is None

    @pytest.mark.parametrize("data", [b"", b"not a picture", _png(_picture())[:200]])
    def test_a_file_that_is_not_a_picture(self, data):
        from yunshu_engine.image_metadata import exif, read

        assert read(data) is None
        assert exif(data) is None


class TestOffByDefault:
    def test_the_bytes_of_a_picture_are_the_bytes_before(self, tmp_path):
        """The default writes nothing: one encode pass either way, no re-encode, no chunk."""
        from yunshu_engine.image_engine import png_bytes

        assert png_bytes(_picture()) == _png(_picture())

    def test_the_setting_is_off(self, monkeypatch):
        from yunshu_engine import settings as cfg

        monkeypatch.delenv("YUNSHU_IMAGE_METADATA", raising=False)
        cfg.clear_overrides()
        assert cfg.get("YUNSHU_IMAGE_METADATA") is False

    def test_the_request_asks_and_the_setting_answers(self, tmp_path, monkeypatch):
        from yunshu_engine import settings as cfg
        from yunshu_engine.image_engine import ImageGenEngine

        engine = ImageGenEngine(str(tmp_path / "Z-Image-Base"))
        monkeypatch.delenv("YUNSHU_IMAGE_METADATA", raising=False)
        cfg.clear_overrides()
        assert engine._embed_asked({}) is False
        assert engine._embed_asked({"embed_metadata": True}) is True
        assert engine._embed_asked({"embed_metadata": False}) is False

        monkeypatch.setenv("YUNSHU_IMAGE_METADATA", "1")
        cfg.clear_overrides()
        assert engine._embed_asked({}) is True
        # a request can still refuse what the server would otherwise write
        assert engine._embed_asked({"embed_metadata": False}) is False


class TestEngineWiring:
    """The recipe has to name what the picture was actually drawn with — above all the seed, which a random one
    would otherwise be drawn twice and disagree with itself."""

    def _z_engine(self, tmp_path):
        from yunshu_engine.image_engine import ImageGenEngine

        engine = ImageGenEngine(str(tmp_path / "Z-Image-Base"))
        engine._model = object()  # only the "Engine not started" check looks at it here
        return engine

    def test_nothing_is_written_by_default(self, tmp_path):
        engine = self._z_engine(tmp_path)
        args = engine._request(
            "a cat",
            width=64,
            height=64,
            num_inference_steps=8,
            guidance_scale=4.0,
            seed=42,
        )
        assert "recipe" not in engine._sign(args, {})

    def test_the_seed_of_the_recipe_is_the_seed_of_the_picture(self, tmp_path):

        engine = self._z_engine(tmp_path)
        args = engine._request(
            "a cat",
            width=64,
            height=64,
            num_inference_steps=8,
            guidance_scale=4.0,
            seed=42,
        )
        signed = engine._sign(args, {"embed_metadata": True})
        assert signed["seed"] == signed["recipe"]["seed"] == 42
        assert signed["recipe"]["steps"] == 8
        assert signed["recipe"]["guidance"] == 4.0
        assert signed["recipe"]["model"] == "Z-Image-Base"
        assert (
            "recipe" in signed
        )  # _make passes it to _parts, which writes it into the PNG

    @pytest.mark.asyncio
    async def test_a_random_seed_is_drawn_once(self, tmp_path, monkeypatch):
        """Two draws of a random seed would name one seed in the picture and another in the recipe."""
        from yunshu_engine import engine_work
        from yunshu_engine import qwen21_image_engine as qwen21

        engine = qwen21.Qwen21ImageEngine(str(tmp_path / "Qwen-Image-2.1"))
        engine._model = object()
        seen: dict = {}

        def fake_steps(**kw):
            seen.update(kw)
            return b"png"

        async def fake_run(engine_, make_gen, *, cancel_event=None):
            return make_gen()

        monkeypatch.setattr(engine, "_steps", fake_steps)
        monkeypatch.setattr(qwen21, "picture_steps", lambda steps: steps)
        monkeypatch.setattr(engine_work, "run_stepped", fake_run)
        png = await engine.generate_image("a cat", seed=42, embed_metadata=True)
        assert png == b"png"
        assert seen["seed"] == seen["recipe"]["seed"] == 42

        seen.clear()
        await engine.generate_image("a cat", embed_metadata=True)
        assert seen["recipe"]["seed"] == seen["seed"]

    @pytest.mark.asyncio
    async def test_off_by_default_on_that_engine_too(self, tmp_path, monkeypatch):
        from yunshu_engine import engine_work
        from yunshu_engine import qwen21_image_engine as qwen21

        engine = qwen21.Qwen21ImageEngine(str(tmp_path / "Qwen-Image-2.1"))
        engine._model = object()
        seen: dict = {}

        def fake_steps(**kw):
            seen.update(kw)
            return b"png"

        async def fake_run(engine_, make_gen, *, cancel_event=None):
            return make_gen()

        monkeypatch.setattr(engine, "_steps", fake_steps)
        monkeypatch.setattr(qwen21, "picture_steps", lambda steps: steps)
        monkeypatch.setattr(engine_work, "run_stepped", fake_run)
        await engine.generate_image("a cat", seed=1)
        assert seen["recipe"] is None


class TestRoute:
    def test_the_field_is_accepted_and_everything_else_is_still_refused(self):
        from yunshu_gateway.routers.images import (
            ImageEditsRequest,
            ImageGenerateRequest,
            ImageVariationsRequest,
        )

        assert (
            ImageGenerateRequest(prompt="p", embed_metadata=True).embed_metadata is True
        )
        assert ImageGenerateRequest(prompt="p").embed_metadata is None
        assert (
            ImageVariationsRequest(image="AA==", embed_metadata=True).embed_metadata
            is True
        )
        assert ImageEditsRequest(image="AA==", prompt="p").embed_metadata is None
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ImageGenerateRequest(prompt="p", embed_metadatae=True)

    def test_both_routes_pass_what_the_person_asked(self):
        """A field the router drops would be a silent no-op for a person who asked for it."""
        from yunshu_gateway.routers import images

        engine = type("E", (), {"supports_guidance": False})()
        req = images.ImageGenerateRequest(prompt="p", embed_metadata=True)
        args = images._generation_args(engine, req, 64, 64, 8, 1)
        assert args["embed_metadata"] is True
        edit = images.ImageEditsRequest(image="AA==", prompt="p", embed_metadata=False)
        assert (
            images._edit_args(engine, edit, b"x", 64, 64, 8, 1)["embed_metadata"]
            is False
        )
        # unset: the engine asks the setting
        assert (
            images._generation_args(
                engine, images.ImageGenerateRequest(prompt="p"), 64, 64, 8, 1
            )["embed_metadata"]
            is None
        )

    @pytest.mark.parametrize("fmt", ["jpeg", "webp"])
    def test_the_format_conversion_carries_the_recipe(self, fmt):
        """The engine's PNG becomes jpeg or webp after it comes back, so the recipe has to move with it."""
        from yunshu_engine.image_engine import png_bytes
        from yunshu_engine.image_metadata import read
        from yunshu_gateway.routers.image_openai import Options, encode

        png = png_bytes(_picture(), dict(RECIPE))
        opts = Options(fmt, 90, 8, 0, "auto", "auto")
        assert read(encode(png, opts)) == RECIPE

    def test_a_picture_without_a_recipe_converts_as_before(self):
        from yunshu_gateway.routers.image_openai import Options, encode

        png = _png(_picture())
        assert encode(png, Options("png", 90, 8, 0, "auto", "auto")) == png
        assert (
            encode(png, Options("jpeg", 90, 8, 0, "auto", "auto"))[:3]
            == b"\xff\xd8\xff"
        )
