"""Declarations govern loading, API capabilities and named refusals without loading weights."""

import asyncio
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from yunshu_engine.arch.formats.picture_families import (
    FAMILIES,
    KLEIN,
    MING,
    QWEN_EDIT,
    SEEDVR2,
    family_for_path,
)
from yunshu_engine.image_pipeline import create_pipeline_for_path, image_engine_class
from yunshu_engine.mflux_image_engine import MfluxImageEngine


def png(size=(64, 64)):
    stream = io.BytesIO()
    Image.new("RGB", size, (20, 60, 100)).save(stream, "PNG")
    return stream.getvalue()


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
def test_one_engine_for_all_new_families(tmp_path, family):
    root = tmp_path / family.key
    root.mkdir()
    (root / "model_index.json").write_text(
        json.dumps({"yunshu_image_family": family.key})
    )
    assert image_engine_class(str(root)) is MfluxImageEngine
    e = create_pipeline_for_path(str(root))
    assert e.default_steps == family.steps
    assert e.max_references == family.references
    assert e.supports_transparency == family.transparency
    params = {"images": [b"source"] if family.minimum_references else []}
    if family.workspace:
        assert e.workspace_bytes("generate_image", params) > 0
    else:
        with pytest.raises(ValueError, match="size:.*no measured workspace"):
            e.workspace_bytes("generate_image", params)


def test_renamed_checkpoints_and_wrong_variants(tmp_path):
    assert family_for_path("/models/FLUX.2-klein-4B-mflux-q4") is KLEIN
    for name in [
        "flux2-klein-base-4b",
        "flux2-klein-9b",
        "flux-3-image-klein-4b",
        "seedvr2-7b",
        "ming-image-2",
    ]:
        assert family_for_path(name) is None
        with pytest.raises(ValueError, match="model:"):
            image_engine_class(name)
    (tmp_path / "model_index.json").write_text('{"yunshu_image_family":"invented"}')
    with pytest.raises(ValueError, match="yunshu_image_family"):
        family_for_path(tmp_path)


def test_hf_snapshot_hash_uses_the_repository_name_without_network_or_geometry_guessing(
    tmp_path,
):
    snapshot = (
        tmp_path
        / "models--mflux-community--flux2-klein-4b-mflux-q4"
        / "snapshots"
        / "opaque-hash"
    )
    assert family_for_path(snapshot) is KLEIN
    assert image_engine_class(str(snapshot)) is MfluxImageEngine
    unsupported = (
        tmp_path
        / "models--mflux-community--flux2-klein-9b-mflux-q4"
        / "snapshots"
        / "opaque-hash"
    )
    with pytest.raises(ValueError, match="model:"):
        image_engine_class(str(unsupported))


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
def test_parameters_offered_and_refused_by_name(family):
    e = MfluxImageEngine(family.key)
    e._model = object()
    refs = [png()] if family.minimum_references else []
    prompt = "" if family.operation == "upscale" else "draw a fox"

    def args(**kw):
        return e._arguments(prompt, "", 64, 64, None, None, 3, {"images": refs} | kw)

    call, _ = args()
    assert call["seed"] == 3
    if family.operation == "upscale":
        assert call == {"seed": 3, "resolution": 64, "softness": 0.0}
        assert args(softness=0.5)[0]["softness"] == 0.5
    else:
        assert call["num_inference_steps"] == family.steps
        assert call["prompt"] == prompt
    for name, value in [
        ("mask", png()),
        ("control_image", png()),
        ("enhance_prompt", True),
        ("scheduler", "invented"),
        ("image_strength", 0.5),
        ("surprise", 2),
    ]:
        with pytest.raises(ValueError, match=name):
            args(**{name: value})
    with pytest.raises(ValueError, match="denoise_strength"):
        asyncio.run(e.generate(prompt, image=png(), denoise_strength=0.5))
    if not family.negative_prompt:
        with pytest.raises(ValueError, match="negative_prompt"):
            e._arguments(prompt, "bad", 64, 64, None, None, 3, {"images": refs})
    if not family.transparency:
        with pytest.raises(ValueError, match="background"):
            args(background="transparent")
    with pytest.raises(ValueError, match="lora"):
        e.load_lora_adapter("anything.safetensors")


def test_upscaling_preserves_aspect_and_refuses_generation_controls():
    e = MfluxImageEngine(SEEDVR2.key)
    e._model = object()
    kw = {"images": [png((64, 128))]}
    assert e._arguments("", "", 64, 128, 1, None, 0, kw)[0]["resolution"] == 64
    for prompt, width, steps, field in [
        ("draw", 64, 1, "prompt"),
        ("", 128, 1, "size"),
        ("", 64, 2, "num_inference_steps"),
    ]:
        with pytest.raises(ValueError, match=field):
            e._arguments(prompt, "", width, 128, steps, None, 0, kw)


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
def test_discovery_and_descriptor_follow_declaration(tmp_path, family):
    from yunshu_engine.arch.formats.engine_kind import image_layout_blocker
    from yunshu_engine.media_facts import request_parameters
    from yunshu_engine.model_manager import ModelType, _detect_model_type

    root = tmp_path / family.key
    root.mkdir()
    # Ming's root config describes its language encoder, and SeedVR2's is empty.
    (root / "config.json").write_text(
        '{"model_type":"bailing_moe_v2", "vision_config":{}}'
    )
    assert _detect_model_type(str(root)) == ModelType.IMAGE_GEN
    if family is SEEDVR2:
        assert image_layout_blocker(root) is None
    params = request_parameters("image", root, {})
    assert params["num_inference_steps"]["default"] == family.steps
    assert ("input_references" in params) == bool(family.references)
    assert ("negative_prompt" in params) == family.negative_prompt
    assert "denoise_strength" not in params
    assert ("transparent" in params["background"]["values"]) == family.transparency


def test_existing_models_keep_defaults_and_load_arguments(monkeypatch, tmp_path):
    import yunshu_engine.arch.formats.picture_families as families
    from yunshu_engine.image_engine import ImageGenEngine
    from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

    for key, turbo, steps, cls in [
        ("z-image-turbo", True, 4, ImageGenEngine),
        ("z-image", False, 28, ImageGenEngine),
        ("qwen-image-2.1", False, 40, Qwen21ImageEngine),
        ("qwen-image-2.1-turbo", True, 8, Qwen21ImageEngine),
    ]:
        root = tmp_path / key
        root.mkdir()
        if key.startswith("qwen"):
            index = {"_class_name": "QwenImage21Pipeline"}
            if turbo:
                index["sample_sigmas"] = [1, 0]
            (root / "model_index.json").write_text(json.dumps(index))
        e = cls(str(root), quantize=8)
        f = FAMILIES[key]
        assert e._family is f
        assert (e.turbo, e.default_steps) == (turbo, steps)
        seen = []
        model = SimpleNamespace(parameters=lambda: [])
        fake_class = lambda **kw: (seen.append(kw), model)[1]
        config = object()
        with monkeypatch.context() as mp:
            mp.setattr(
                families.importlib,
                "import_module",
                lambda name: (
                    SimpleNamespace(**{f.model_class.rsplit(".", 1)[1]: fake_class})
                    if name == f.model_class.rsplit(".", 1)[0]
                    else SimpleNamespace(
                        ModelConfig=SimpleNamespace(
                            **{f.config_factory: lambda: config}
                        )
                    )
                ),
            )
            e._load_sync()
        assert seen == [
            {"model_path": str(root), "model_config": config, "quantize": 8}
        ]
        assert e._model is model


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
def test_downloads_need_all_declared_parts_and_finish_without_a_root_mtime_change(
    tmp_path, family
):
    from yunshu_engine.model_discovery import weights_complete
    from yunshu_engine.model_offer import reason_left_out

    root = tmp_path / family.key
    root.mkdir()
    (root / "config.json").write_text("{}")
    assert not weights_complete(root)[0]
    assert reason_left_out(root, "IMAGE_GEN") == "incomplete"
    if family.flat_weights:
        for filename in family.flat_weights:
            (root / filename).write_bytes(b"tiny")
    else:
        for component in family.components:
            part = root / component
            part.mkdir()
            (part / "model.safetensors.index.json").write_text(
                '{"weight_map":{"a":"0.safetensors", "b":"1.safetensors"}}'
            )
            (part / "0.safetensors").write_bytes(b"tiny")
        (root / family.tokenizer).mkdir(exist_ok=True)
        (root / family.tokenizer / "tokenizer.json").write_text("{}")
        assert not weights_complete(root)[0]
        for component in family.components:
            (root / component / "1.safetensors").write_bytes(b"tiny")
    assert weights_complete(root) == (True, "complete")
    assert reason_left_out(root, "IMAGE_GEN") is None
