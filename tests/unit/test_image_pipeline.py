"""Tests for image pipeline registry — multi-model diffusion support."""

import json
import logging
import os
import tempfile

import pytest


class TestPipelineType:
    def test_enum_values(self):
        from yunshu_engine.image_pipeline import PipelineType

        assert PipelineType.Z_IMAGE.value == "z_image"
        assert PipelineType.FLUX.value == "flux"
        assert PipelineType.FLUX2.value == "flux2"
        assert PipelineType.QWEN_IMAGE.value == "qwen_image"


@pytest.mark.parametrize("per_model, wanted", [(None, 8), (4, 4)])
def test_serving_loader_reads_picture_precision_on_each_load(
    tmp_path, monkeypatch, per_model, wanted
):
    import asyncio

    from yunshu_engine import image_pipeline
    from yunshu_engine.model_manager import ModelType, instantiate_engine

    (tmp_path / "transformer").mkdir()
    if per_model is not None:
        (tmp_path / "model_settings.json").write_text(
            json.dumps({"quantize": per_model})
        )
    monkeypatch.setenv("YUNSHU_IMAGE_QUANTIZE", "8")

    class Picture:
        def __init__(self, path, config, *, quantize):
            self.quantize = quantize

        async def start(self):
            pass

    monkeypatch.setattr(image_pipeline, "image_engine_class", lambda _: Picture)
    first = asyncio.run(instantiate_engine(ModelType.IMAGE_GEN, str(tmp_path)))
    assert first.quantize == wanted
    monkeypatch.setenv("YUNSHU_IMAGE_QUANTIZE", "4")
    again = asyncio.run(instantiate_engine(ModelType.IMAGE_GEN, str(tmp_path)))
    assert first.quantize == wanted and again.quantize == 4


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


#: a fake model that reports no bit width at all (an older mflux, or a family that does not store it)
_NO_BITS = object()

#: the shape of a real picture model: three parts, each a handful of leaves, in bfloat16 as a checkpoint is
_PARTS = ("vae", "transformer", "text_encoder")

#: checkpoint shapes as ``{part: (leaves left at their file's width, leaves made smaller, bits)}``
_MADE_AT_4 = {name: (0, 1, 4) for name in _PARTS}
_MADE_AT_8 = {name: (0, 1, 8) for name in _PARTS}
_AT_ITS_FILE = {name: (1, 0, None) for name in _PARTS}
#: the mixed checkpoint that broke the claim: an 8-bit VAE beside a full-precision transformer and text encoder
_MIXED = {"vae": (0, 1, 8), "transformer": (1, 0, None), "text_encoder": (1, 0, None)}
#: a part quantized inside itself — some of its own leaves carry scales, the rest do not (a file made smaller
#: layer by layer). The second element is then a list of ``(leaves, bits)`` groups instead of ``(leaves, bits)``.
_HALF_QUANT = {
    "vae": (0, 1, 8),
    "transformer": (1, [(1, 4)]),
    "text_encoder": (1, 0, None),
}


def _leaf_groups(spec) -> list[tuple[int, int | None]]:
    """One part's leaves as groups of equal width: ``(leaves, bits)``, ``bits`` None for a leaf left at its
    file's width. Accepts ``(plain, smaller, bits)`` and ``(plain, [(smaller, bits), ...])``."""
    second = spec[1]
    if isinstance(second, list):
        return [(count, bits) for count, bits in second if count]
    return [(second, spec[2])] if second else []


def _fake_picture_model(*, bits, parts):
    """An invented tiny picture model in **real** mlx, the shape mflux builds: the parts named in ``parts``, each
    ``(leaves left at their file's width, leaves made smaller, bits)``; ``bits`` is what mflux's resolution
    reported on the model.

    Real ``nn.Linear`` and real ``nn.quantize``, because the bits the engine reads are the bits mlx puts on a
    module — ``QuantizedLinear.bits`` for a quantized leaf, the dtype of the weight for the rest — and a hand-made
    fake would only prove the fake agrees with itself."""
    import mlx.core as mx
    import mlx.nn as nn

    class Part(nn.Module):
        def __init__(self, plain: int, groups: list[tuple[int, int | None]]):
            super().__init__()
            for i in range(plain):
                leaf = nn.Linear(64, 64, bias=False)
                leaf.weight = mx.random.normal((64, 64)).astype(mx.bfloat16)
                setattr(self, f"p{i}", leaf)
            for g, (count, _bits) in enumerate(groups):
                for i in range(count):
                    leaf = nn.Linear(64, 64, bias=False)
                    leaf.weight = mx.random.normal((64, 64)).astype(mx.bfloat16)
                    setattr(self, f"q{g}_{i}", leaf)

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            for name, spec in parts.items():
                setattr(self, name, Part(spec[0], _leaf_groups(spec)))
            if bits is not _NO_BITS:
                self.bits = bits

    model = FakeModel()
    for name, spec in parts.items():
        for g, (_count, group_bits) in enumerate(_leaf_groups(spec)):
            if group_bits is None:
                continue
            # from the root, so the predicate sees the same dotted paths mflux's own does ("vae.q0_0")
            nn.quantize(
                model,
                group_size=64,
                bits=group_bits,
                class_predicate=lambda path, module, name=name, g=g: path.startswith(
                    f"{name}.q{g}_"
                ),
            )
    return model


#: the checkpoint's directory name is what ``get_stats`` reports as the model, so a fake load uses a fixed one
_CKPT_NAME = {"z-image": "Z-Image-Turbo", "qwen": "Qwen-Image-2.1-Edit"}


def _load_with_fake_mflux(tmp_path, *, engine: str, quantize, bits, parts):
    """One picture engine's ``_load_sync`` against a fake mflux model; returns ``(log records, engine)``. The gates
    venv has no mflux — the real load is measured through gpuq (``rsi/READY-S145.md``) — so what a CPU test can
    prove is the wiring and the words: which number the engine says runs, and whether it read it off the modules."""
    import sys
    import types

    model = _fake_picture_model(bits=bits, parts=parts)
    ckpt = tmp_path / _CKPT_NAME[engine]
    ckpt.mkdir(parents=True)

    if engine == "z-image":
        module = types.ModuleType("mflux.models.z_image.variants.z_image")
        module.ZImage = lambda **kw: model
        config = types.ModuleType("mflux.models.common.config.model_config")
        config.ModelConfig = types.SimpleNamespace(
            z_image_turbo=lambda: None, z_image=lambda: None
        )
        from yunshu_engine.image_engine import ImageGenEngine

        engine_obj = ImageGenEngine(str(ckpt), quantize=quantize)
    else:
        index = ckpt / "model_index.json"
        index.write_text(json.dumps({"_class_name": "QwenImage21Pipeline"}))
        module = types.ModuleType(
            "mflux.models.qwen21.variants.edit.qwen_image_21_edit"
        )
        module.QwenImage21Edit = lambda **kw: model
        config = types.ModuleType("mflux.models.common.config")
        config.ModelConfig = types.SimpleNamespace(
            qwen_image_21_turbo=lambda: None, qwen_image_21=lambda: None
        )
        from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

        engine_obj = Qwen21ImageEngine(str(ckpt), quantize=quantize)

    names = (module.__name__, config.__name__)
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules[names[0]] = module
    sys.modules[names[1]] = config

    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    # the ancestor logger: ``say_bits_what_runs`` lives in image_engine, so on either engine its words come from
    # that module's logger, and the engine's own load line from its own
    log = logging.getLogger("yunshu_engine")
    handler = Collect(level=logging.INFO)
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        engine_obj._load_sync()
    finally:
        log.removeHandler(handler)
        log.setLevel(logging.NOTSET)
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return records, engine_obj


def _said(records) -> str:
    return "\n".join(record.getMessage() for record in records)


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

    def test_the_bits_are_read_off_the_modules_not_off_the_report(self):
        """The measurement itself, on real mlx modules: a model whose leaves disagree with what mflux reported."""
        from yunshu_engine.image_engine import bits_each_part_runs_at

        assert bits_each_part_runs_at(_fake_picture_model(bits=8, parts=_MIXED)) == {
            "vae": {8: 1},
            "transformer": {16: 1},
            "text_encoder": {16: 1},
        }

    def test_a_smaller_checkpoint_keeps_its_own_bits_and_says_so(self, tmp_path):
        """Asked 8 of a checkpoint made at 4: mflux keeps the stored level and ignores the request
        (``QuantizationResolution``), so the log must say 4 runs, at warning level, and must not claim 8."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=8, bits=4, parts=_MADE_AT_4
        )
        assert "transformer runs at 4 bits" in _said(records)
        assert "every part runs at 8 bits as asked" not in _said(records)
        assert [
            record.levelno
            for record in records
            if "runs at 4 bits" in record.getMessage()
        ] == [logging.WARNING]

    def test_what_was_asked_is_what_runs_when_the_file_was_full_precision(
        self, tmp_path
    ):
        """The spec's own example, 8 bit of a bf16 file: the file carries no level, mflux quantizes on load,
        and every part really is 8 — so this is the one case that may say the request reached."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=8, bits=8, parts=_MADE_AT_8
        )
        said = _said(records)
        assert "every part runs at 8 bits as asked" in said
        assert all(record.levelno < logging.WARNING for record in records)

    def test_a_mixed_checkpoint_says_which_part_did_not_get_the_bits(self, tmp_path):
        """The defect: an 8-bit VAE beside a full-precision transformer. mflux reads the stored level off the
        first component whose file carries it and applies it to the whole model, so ``model.bits`` says 8 while
        the transformer runs at its file's width — and the picture comes out the full-precision one."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=8, bits=8, parts=_MIXED
        )
        said = _said(records)
        assert (
            "asked for 8 bits, but text_encoder runs at 16 bits; transformer runs at 16 bits"
            in said
        )
        assert [
            record.levelno
            for record in records
            if "did not reach them" in record.getMessage()
        ] == [logging.WARNING]

    def test_nothing_asked_names_the_bits_the_checkpoint_has(self, tmp_path):
        """The default: a checkpoint served as it stands. Its own bits are worth saying, and nothing was asked."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=None, bits=4, parts=_MADE_AT_4
        )
        said = _said(records)
        assert "the checkpoint's own" in said
        assert "transformer: 4 bits" in said

    def test_a_model_that_reports_no_bit_width_claims_none(self, tmp_path):
        """No ``bits`` on the model: the modules are still read, and mflux's own report is said to be nothing
        rather than a width invented for it."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=8, bits=_NO_BITS, parts=_AT_ITS_FILE
        )
        said = _said(records)
        assert "transformer runs at 16 bits" in said
        assert "mflux's own report is none" in said
        assert "every part runs at 8 bits as asked" not in said

    def test_a_model_with_no_leaves_at_all_claims_none(self, tmp_path):
        """Nothing to read: say what was asked and that it is not confirmed, rather than claim a width."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="z-image", quantize=8, bits=_NO_BITS, parts={}
        )
        said = _said(records)
        assert "reports no bit width" in said
        assert "every part runs at 8 bits as asked" not in said

    def test_the_qwen_engine_says_what_runs_too(self, tmp_path):
        """One defect, the whole class: both picture engines went through the same claim."""
        records, _eng = _load_with_fake_mflux(
            tmp_path, engine="qwen", quantize=8, bits=8, parts=_MIXED
        )
        assert "transformer runs at 16 bits" in _said(records)


class TestStatsSayWhatRuns:
    """SPEC-145, the lead's answer of 12-28: ``get_stats()["quantize"]`` reaches HTTP
    (``routers/models.py``, ``routers/monitoring.py``) and said what was *asked*, which on a checkpoint built from
    parts at different precisions is simply wrong. It now says what runs; the asked value comes beside it only when
    the two differ. The shape is the golden in ``tests/fixtures/image_quantize_stats_golden.json``."""

    _SHAPES = {
        "made_at_4": _MADE_AT_4,
        "made_at_8": _MADE_AT_8,
        "at_its_file": _AT_ITS_FILE,
        "mixed": _MIXED,
        "half_quant": _HALF_QUANT,
        "none": {},
    }

    def _golden(self) -> dict:
        with open(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "fixtures",
                "image_quantize_stats_golden.json",
            )
        ) as fh:
            return json.load(fh)

    def test_the_shape_of_every_case_is_the_golden(self, tmp_path):
        golden = self._golden()
        for i, (case, spec) in enumerate(golden.items()):
            if case.startswith("_"):
                continue
            _records, engine = _load_with_fake_mflux(
                tmp_path / str(i),
                engine=spec["engine"],
                quantize=spec["asked"],
                bits=_NO_BITS if spec["mflux_bits"] is None else spec["mflux_bits"],
                parts=self._SHAPES[spec["parts"]],
            )
            assert engine.get_stats() == spec["stats"], case

    def test_the_asked_value_is_beside_it_only_when_it_differs(self, tmp_path):
        """A person who asked for 8 of a full-precision file still reads their 8; a request that reached nothing
        sees both numbers, so the difference is visible instead of hidden behind one wrong one."""
        _r, same = _load_with_fake_mflux(
            tmp_path / "same", engine="qwen", quantize=8, bits=8, parts=_MADE_AT_8
        )
        assert "quantize_asked" not in same.get_stats()

        _r, off = _load_with_fake_mflux(
            tmp_path / "off", engine="qwen", quantize=8, bits=8, parts=_MIXED
        )
        assert off.get_stats()["quantize_asked"] == 8

    def test_the_z_image_engine_says_the_same_thing(self, tmp_path):
        """One defect, the whole class: the Z-Image engine got the same field, beside the three it already had."""
        _r, engine = _load_with_fake_mflux(
            tmp_path / "z", engine="z-image", quantize=8, bits=8, parts=_MIXED
        )
        stats = engine.get_stats()
        assert set(stats) == {
            "model",
            "loaded",
            "running",
            "quantize",
            "quantize_asked",
        }
        assert stats["model"] == str(tmp_path / "z" / "Z-Image-Turbo")
        assert stats["quantize"] == {"text_encoder": 16, "transformer": 16, "vae": 8}
        assert stats["quantize_asked"] == 8

    def test_an_engine_that_never_loaded_reports_no_bits(self, tmp_path):
        """Nothing is measured before a load, so nothing is claimed: the request is not a measurement."""
        from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

        stats = Qwen21ImageEngine(str(tmp_path / "nope"), quantize=8).get_stats()
        assert stats["quantize"] is None
        assert stats["quantize_asked"] == 8
