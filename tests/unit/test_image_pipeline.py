"""Tests for image pipeline registry — multi-model diffusion support."""

import json
import os
import tempfile


class TestPipelineType:
    def test_enum_values(self):
        from yunshu_engine.image_pipeline import PipelineType

        assert PipelineType.Z_IMAGE.value == "z_image"
        assert PipelineType.FLUX.value == "flux"
        assert PipelineType.FLUX2.value == "flux2"
        assert PipelineType.QWEN_IMAGE.value == "qwen_image"


class TestPipelineInfo:
    def test_creation(self):
        from yunshu_engine.image_pipeline import PipelineInfo, PipelineType

        info = PipelineInfo(
            pipeline_type=PipelineType.Z_IMAGE,
            name="Test",
            description="Test pipeline",
            default_steps=4,
            latent_channels=16,
        )
        assert info.pipeline_type == PipelineType.Z_IMAGE
        assert info.default_steps == 4

    def test_features_list(self):
        from yunshu_engine.image_pipeline import PipelineInfo, PipelineType

        info = PipelineInfo(
            pipeline_type=PipelineType.Z_IMAGE,
            name="Test",
            description="Test",
            supported_features=["text2img", "inpaint"],
        )
        assert "inpaint" in info.supported_features


class TestRegistry:
    def test_register_and_get(self):
        from yunshu_engine.image_pipeline import (
            PipelineInfo,
            PipelineType,
            get_pipeline_info,
            register_pipeline,
        )

        register_pipeline(
            "test-pipeline-x",
            PipelineInfo(
                pipeline_type=PipelineType.Z_IMAGE,
                name="Test Pipeline X",
                description="Test",
            ),
        )
        info = get_pipeline_info("Test-Pipeline-X")
        assert info is not None
        assert info.name == "Test Pipeline X"

    def test_get_nonexistent(self):
        from yunshu_engine.image_pipeline import get_pipeline_info

        assert get_pipeline_info("nonexistent-pipeline-xyz") is None

    def test_list_pipelines(self):
        from yunshu_engine.image_pipeline import list_pipelines

        pipelines = list_pipelines()
        assert len(pipelines) > 0
        assert any("z-image" in name for name in pipelines)

    def test_zimage_turbo_registered(self):
        from yunshu_engine.image_pipeline import get_pipeline_info

        info = get_pipeline_info("z-image-turbo-mflux-4bit")
        assert info is not None
        assert "text2img" in info.supported_features
        assert "inpaint" in info.supported_features
        assert info.default_steps == 4

    def test_flux_registered(self):
        from yunshu_engine.image_pipeline import get_pipeline_info

        info = get_pipeline_info("flux-dev")
        assert info is not None

    def test_qwen_image_registered(self):
        from yunshu_engine.image_pipeline import get_pipeline_info

        info = get_pipeline_info("qwen-image")
        assert info is not None


class TestDetectPipelineType:
    def test_zimage_path(self):
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        assert (
            detect_pipeline_type("/models/Z-Image-Turbo-mflux-4bit")
            == PipelineType.Z_IMAGE
        )

    def test_flux_path(self):
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        assert detect_pipeline_type("/models/flux-dev") == PipelineType.FLUX
        assert detect_pipeline_type("/models/FLUX.1-schnell") == PipelineType.FLUX

    def test_flux2_path(self):
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        assert detect_pipeline_type("/models/flux2-klein") == PipelineType.FLUX2

    def test_qwen_path(self):
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        assert detect_pipeline_type("/models/qwen-image-2.5") == PipelineType.QWEN_IMAGE

    def test_unknown_path(self):
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        assert detect_pipeline_type("/random/path") == PipelineType.UNKNOWN

    def test_directory_structure_detection(self):
        """Test detection from directory structure when name is ambiguous."""
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create Z-Image directory structure
            for d in ("transformer", "vae", "text_encoder"):
                os.makedirs(os.path.join(tmpdir, d))

            result = detect_pipeline_type(tmpdir)
            assert result == PipelineType.Z_IMAGE

    def test_config_based_detection(self):
        """Test detection from transformer config.json."""
        from yunshu_engine.image_pipeline import PipelineType, detect_pipeline_type

        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "transformer"))
            config = {"_class_name": "FluxTransformer2DModel"}
            with open(os.path.join(tmpdir, "transformer", "config.json"), "w") as f:
                json.dump(config, f)

            result = detect_pipeline_type(tmpdir)
            assert result == PipelineType.FLUX


class TestGetPipelineInfoForPath:
    def test_known_path(self):
        from yunshu_engine.image_pipeline import get_pipeline_info_for_path

        info = get_pipeline_info_for_path("/models/Z-Image-Turbo-mflux-4bit")
        assert info.name == "Z-Image-Turbo-mflux-4bit"

    def test_unknown_path_fallback(self):
        from yunshu_engine.image_pipeline import get_pipeline_info_for_path

        info = get_pipeline_info_for_path("/some/random/model")
        assert info is not None  # Should return a default info


class TestCreatePipeline:
    def test_create_zimage(self):
        from yunshu_engine.image_engine import ImageGenEngine
        from yunshu_engine.image_pipeline import create_pipeline_for_path

        pipeline = create_pipeline_for_path("/models/Z-Image-Turbo-mflux-4bit")
        assert isinstance(pipeline, ImageGenEngine)

    def test_create_flux_fallback(self):
        """Flux should fall back to Z-Image engine (not yet supported)."""
        from yunshu_engine.image_engine import ImageGenEngine
        from yunshu_engine.image_pipeline import create_pipeline_for_path

        pipeline = create_pipeline_for_path("/models/flux-dev")
        assert isinstance(pipeline, ImageGenEngine)


class TestQuantizeAtLoad:
    """SPEC-145 item 1: a person can ask for a smaller picture model without making a copy first. Lossy, so it
    is off unless asked, and a checkpoint's own model_settings.json wins over the server-wide setting."""

    def _model(self, tmp_path, settings: dict | None = None) -> str:
        d = tmp_path / "Z-Image-Turbo"
        d.mkdir()
        if settings is not None:
            (d / "model_settings.json").write_text(json.dumps(settings))
        return str(d)

    def test_off_unless_asked(self, tmp_path, monkeypatch):
        from yunshu_engine import settings as cfg
        from yunshu_engine.image_pipeline import image_quantize_bits

        monkeypatch.delenv("YUNSHU_IMAGE_QUANTIZE", raising=False)
        cfg.clear_overrides()
        assert image_quantize_bits(self._model(tmp_path)) is None

    def test_the_setting_applies_to_every_picture_model(self, tmp_path, monkeypatch):
        from yunshu_engine import settings as cfg
        from yunshu_engine.image_pipeline import image_quantize_bits

        monkeypatch.setenv("YUNSHU_IMAGE_QUANTIZE", "8")
        cfg.clear_overrides()
        assert image_quantize_bits(self._model(tmp_path)) == 8

    def test_the_checkpoint_outranks_the_setting(self, tmp_path, monkeypatch):
        from yunshu_engine import settings as cfg
        from yunshu_engine.image_pipeline import image_quantize_bits

        monkeypatch.setenv("YUNSHU_IMAGE_QUANTIZE", "8")
        cfg.clear_overrides()
        path = self._model(tmp_path, {"quantize": 4})
        assert image_quantize_bits(path) == 4

    def test_both_engines_take_it(self, tmp_path):
        """The kwarg reaches mflux on either engine: the Z-Image constructor and the Qwen one both have it."""
        import inspect

        from yunshu_engine.image_engine import ImageGenEngine
        from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

        assert "quantize" in inspect.signature(ImageGenEngine.__init__).parameters
        assert "quantize" in inspect.signature(Qwen21ImageEngine.__init__).parameters

    def test_the_engine_passes_it_to_mflux(self, tmp_path):
        """A construction that drops the bits would be a silent no-op for a person who asked for 8."""
        from yunshu_engine import image_engine

        seen = {}

        class FakeZ:
            def __init__(self, **kw):
                seen.update(kw)

            def parameters(self):
                return []

        import sys
        import types

        z_image = types.ModuleType("mflux.models.z_image.variants.z_image")
        z_image.ZImage = FakeZ
        config = types.ModuleType("mflux.models.common.config.model_config")
        config.ModelConfig = types.SimpleNamespace(
            z_image_turbo=lambda: None, z_image=lambda: None
        )
        saved = {
            k: sys.modules.get(k)
            for k in (
                "mflux.models.z_image.variants.z_image",
                "mflux.models.common.config.model_config",
            )
        }
        sys.modules["mflux.models.z_image.variants.z_image"] = z_image
        sys.modules["mflux.models.common.config.model_config"] = config
        try:
            eng = image_engine.ImageGenEngine(str(tmp_path), quantize=8)
            eng._load_sync()
        finally:
            for k, v in saved.items():
                sys.modules[k] = v
        assert seen.get("quantize") == 8
