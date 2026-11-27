"""A text-only mlx-lm checkpoint is served by Engine's round driver (generic layer).

Routing is tested with fakes (no weights); the loaded engine is tested on a random-weight ``qwen3`` checkpoint
with the real Qwen tokenizer on CPU (skipped when the vocabulary GGUF is absent, like the other cpu_models tests).
"""

from __future__ import annotations

import asyncio
import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.support.cpu_models import build_qwen3_dir, qwen_vocab_gguf, session_dir  # noqa: E402
from yunshu_engine import model_manager  # noqa: E402
from yunshu_engine.model_manager import ModelType  # noqa: E402
from yunshu_engine.round_driver import textlm  # noqa: E402
from yunshu_engine.runner_build import build_batch_runner  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _config_dir(tmp_path, **extra):
    cfg = dict(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
    )
    cfg.update(extra)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def test_text_checkpoint_is_supported_and_vision_checkpoint_is_not(tmp_path):
    assert textlm.text_driver_supported(_config_dir(tmp_path))
    vlm = tmp_path / "vlm"
    vlm.mkdir()
    assert not textlm.text_driver_supported(_config_dir(vlm, vision_config={"x": 1}))
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    assert not textlm.text_driver_supported(
        _config_dir(unknown, model_type="no_such_arch")
    )
    assert not textlm.text_driver_supported(tmp_path / "missing")


class _Recorder:
    made: list = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        _Recorder.made.append(self)

    async def start(self):
        pass


def _route(monkeypatch, tmp_path, **config):
    _Recorder.made = []
    monkeypatch.setattr("yunshu_engine.engine.Engine", _Recorder)
    path = _config_dir(tmp_path, **config)
    asyncio.run(model_manager.instantiate_engine(ModelType.LLM, path))
    (made,) = _Recorder.made
    return made


def test_text_models_route_to_the_round_driver_engine_by_default(monkeypatch, tmp_path):
    made = _route(monkeypatch, tmp_path)
    assert made.kwargs.get("text_mode") is True


def test_a_kv_quantization_option_stays_on_the_round_driver(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_KV_QUANT_BITS", "8")
    made = _route(monkeypatch, tmp_path)
    assert made.kwargs.get("text_mode") is True


def test_a_checkpoint_with_extra_params_loads_leniently_and_missing_params_still_fail(
    monkeypatch, tmp_path
):
    calls = []
    reloaded = []

    def fake_load_model(path, lazy=False, strict=True, model_config=None, **kw):
        calls.append(strict)
        if strict:
            raise ValueError("Received 4 parameters not in model: layers.0.k_norm")
        from tests.support.round_driver_textlm_support import tiny_model

        return tiny_model(), {}

    monkeypatch.setattr("mlx_lm.utils.load_model", fake_load_model)
    monkeypatch.setattr(
        textlm, "_reload_dropped_weights", lambda m, p: reloaded.append(p)
    )
    textlm.load_text_model(tmp_path)
    assert calls == [True, False] and reloaded == [tmp_path]

    def missing(path, **kw):
        raise ValueError("Missing 2 parameters: layers.0.q_proj.weight")

    monkeypatch.setattr("mlx_lm.utils.load_model", missing)
    with pytest.raises(ValueError, match="Missing"):
        textlm.load_text_model(tmp_path)


def test_an_unknown_family_is_refused(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="cannot be served"):
        _route(monkeypatch, tmp_path, model_type="no_such_arch")
    assert _Recorder.made == []


def test_lora_adapters_in_the_model_directory_stay_on_the_driver(monkeypatch, tmp_path):
    adapter = tmp_path / "adapters" / "mine"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    made = _route(monkeypatch, tmp_path)
    assert made.kwargs.get("text_mode") is True


needs_gguf = pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
)


@pytest.fixture(scope="module")
def engine():
    from yunshu_engine.engine import Engine

    path = build_qwen3_dir(session_dir("qwen3-text-driver"), vocab_size=151936)
    eng = Engine(str(path), text_mode=True)
    eng.load()
    return eng


@needs_gguf
def test_text_engine_builds_the_generic_layer_without_a_processor(engine):
    assert engine._processor is None and engine._is_vlm is False
    assert engine._batch_runner.driver is not None
    assert isinstance(engine._model, textlm.TextModelAdapter)


@needs_gguf
def test_runner_tokens_equal_mlx_lm_generate_step(engine):
    from mlx_lm.generate import generate_step

    from yunshu_engine.batch_runner import RunStats

    ids = engine._tokenizer.encode("hello there, how are you today?")
    got = list(
        engine._batch_runner.iter_tokens(
            ids, max_tokens=6, stats=RunStats(), allow_draft=False
        )
    )
    want = []
    for tok, _ in generate_step(mx.array(ids), engine._model.model, max_tokens=6):
        want.append(int(tok))
    assert got == want


def _clamp_engine(max_ctx: int):
    from types import SimpleNamespace

    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    lm = SimpleNamespace(args=SimpleNamespace(max_position_embeddings=max_ctx))
    eng._model = SimpleNamespace(language_model=lm)
    return eng


def test_max_tokens_is_clamped_to_the_context_window():
    eng = _clamp_engine(100)
    assert eng._clamp_to_context(40, 512) == 60
    assert eng._clamp_to_context(40, 20) == 20


def test_a_prompt_that_fills_the_context_window_is_refused():
    from yunshu_engine.context_budget import ContextBudgetError

    with pytest.raises(ContextBudgetError):
        _clamp_engine(100)._clamp_to_context(100, 8)


def test_unknown_window_leaves_max_tokens_alone():
    from types import SimpleNamespace

    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._model = SimpleNamespace(language_model=SimpleNamespace())
    assert eng._clamp_to_context(5000, 512) == 512


def test_quantize_on_load_quantizes_linears_and_rejects_a_typo():
    import mlx.nn as nn

    from tests.support.round_driver_textlm_support import tiny_model

    model = tiny_model()
    assert textlm.quantize_on_load(model, "mxfp4")
    kinds = {type(m) for _, m in model.named_modules()}
    assert nn.QuantizedLinear in kinds
    with pytest.raises(ValueError):
        textlm.quantize_on_load(tiny_model(), "mxfp3")


def test_kv_quantization_of_a_text_model_selects_its_decode_format(tmp_path):
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    assert Engine._text_kv_format(tmp_path) == "bf16"
    try:
        settings.set_override("YUNSHU_KV_QUANT_BITS", "8")
        assert Engine._text_kv_format(tmp_path) == "int8"
        settings.set_override("YUNSHU_KV_QUANT_BITS", "4")
        assert (
            Engine._text_kv_format(tmp_path) == "q4"
        )  # 2/3/4/auto: tests/unit/test_driver_kv_quant.py
        settings.clear_overrides()
        settings.set_override("YUNSHU_KV_PRECISION", "int8")
        assert Engine._text_kv_format(tmp_path) == "int8"
    finally:
        settings.clear_overrides()


def test_text_runner_builds_the_prefix_cache_for_a_plain_kv_model(
    monkeypatch, tmp_path
):
    """APC engages on a text row: the manager is built (the mlx-lm model's KV layers are restorable) and
    handed to both the runner and the generic-layer driver."""
    from tests.support.round_driver_textlm_support import tiny_model
    from yunshu_engine.engine import Engine

    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    eng = Engine.__new__(Engine)
    eng._text_mode = True
    eng._kv_format = "bf16"
    eng._config = {"model_type": "llama"}
    eng._model = textlm.TextModelAdapter(tiny_model())
    eng._processor = None
    eng._tokenizer = None
    eng._apc_backend = None
    eng._apc_semantic_hash = None
    eng._executor = None
    eng._model_path = str(tmp_path)
    eng._mx_large_model = False
    eng._active_count = 0
    eng._backend_caps = None
    runner = build_batch_runner(eng, str(tmp_path))
    assert runner.apc_manager is not None
    assert runner.apc_manager.exact_cache_min_tokens >= 32
    assert runner.driver.apc is runner.apc_manager or runner.driver.apc is not None


def test_warm_prompts_are_prefilled_through_the_runner(monkeypatch):
    """YUNSHU_WARM_PROMPTS reach the prefix cache on a VLM / text engine (the text fast path's warm-up)."""
    import yunshu_engine.engine as ve

    eng = ve.Engine.__new__(ve.Engine)
    eng._apc_backend = object()
    eng._tokenizer = type(
        "T", (), {"encode": lambda self, t, add_special_tokens=False: [len(t), 7]}
    )()
    eng._executor = None
    calls = []
    async def generate(ids, **kw):
        calls.append((ids, kw["max_tokens"]))

    eng._generate_vlm_runner_text = generate
    eng._runner_kwargs = lambda **kw: {"max_tokens": kw["max_tokens"]}
    monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "hello||hi there")
    asyncio.run(eng._warm_prompt_prefill())
    assert calls == [([5, 7], 1), ([8, 7], 1)]
    eng._apc_backend = None
    calls.clear()
    asyncio.run(eng._warm_prompt_prefill())
    assert calls == []


def test_text_embedder_pools_the_backbone_hidden_states_not_the_logits(tmp_path):
    """A chat checkpoint still answers /v1/embeddings: hidden-size unit vectors from the unmodified model."""
    from tests.support.round_driver_textlm_support import ARGS, tiny_model

    class Tok:
        @staticmethod
        def encode(text):
            return [4 + (ord(c) % 20) for c in text]

    from yunshu_engine.text_embedder import TextEmbedder

    emb = TextEmbedder(tiny_model(), Tok(), str(tmp_path))
    (a, b) = emb.embed(["hello", "world"])
    assert len(a) == ARGS["hidden_size"] != ARGS["vocab_size"]
    assert abs(sum(x * x for x in a) - 1.0) < 1e-4 and a != b
    (p,) = emb.pool(["hello"], "LAST")
    assert len(p) == ARGS["hidden_size"]


def test_per_model_settings_enable_thinking_is_the_default_for_a_text_engine():
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._config = {"model_type": "qwen3"}
    eng._model_path = "m"
    eng._model_default_thinking = True
    assert eng._default_enable_thinking(None) is True
    assert eng._default_enable_thinking(False) is False  # the request wins
    eng._model_default_thinking = None
    assert eng._default_enable_thinking(None) is None


def test_per_model_kv_quant_bits_select_int8_unless_explicitly_off(tmp_path):
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    (tmp_path / "model_settings.json").write_text('{"kv_cache_quant_bits": 8}')
    path = _config_dir(tmp_path)
    assert textlm.text_driver_blockers(path) == []
    assert Engine._text_kv_format(path) == "int8"
    try:
        settings.set_override("YUNSHU_KV_QUANT_BITS", "off")
        assert Engine._text_kv_format(path) == "bf16"
    finally:
        settings.clear_overrides()


def test_a_vision_checkpoint_quantizes_only_its_language_model_on_load():
    from types import SimpleNamespace

    import mlx.nn as nn

    from tests.support.round_driver_textlm_support import tiny_model
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._text_mode = False
    tower = nn.Linear(32, 32)
    eng._model = SimpleNamespace(language_model=tiny_model(), vision_tower=tower)
    assert eng._quantize_language_model() is False  # unset: nothing changes
    try:
        settings.set_override("YUNSHU_QUANT_MODE", "mxfp4")
        assert eng._quantize_language_model() is True
    finally:
        settings.clear_overrides()
    kinds = {type(m) for _, m in eng._model.language_model.named_modules()}
    assert nn.QuantizedLinear in kinds
    assert type(tower) is nn.Linear


def test_explicit_bf16_precision_is_the_lossless_format(tmp_path):
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    try:
        settings.set_override("YUNSHU_KV_PRECISION", "bf16")
        assert Engine._text_kv_format(tmp_path) == "bf16"
        settings.set_override(
            "YUNSHU_KV_PRECISION", "int8"
        )  # control: the value matters
        assert Engine._text_kv_format(tmp_path) == "int8"
    finally:
        settings.clear_overrides()


def test_affine_quantizes_the_language_model_on_load():
    from types import SimpleNamespace

    import mlx.nn as nn

    from tests.support.round_driver_textlm_support import tiny_model
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._text_mode = False
    tower = nn.Linear(32, 32)
    eng._model = SimpleNamespace(language_model=tiny_model(), vision_tower=tower)
    assert eng._quantize_language_model() is False  # control: unset quantizes nothing
    try:
        settings.set_override("YUNSHU_QUANT_MODE", "affine")
        assert eng._quantize_language_model() is True
    finally:
        settings.clear_overrides()
    quantized = [
        m
        for _, m in eng._model.language_model.named_modules()
        if isinstance(m, nn.QuantizedLinear)
    ]
    assert quantized and all(m.bits == 4 and m.group_size == 64 for m in quantized)
    assert type(tower) is nn.Linear


def test_low_bit_kv_is_refused_for_a_family_with_a_measured_unusable_result(tmp_path):
    import json

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    try:
        for bits in ("2", "3", "4"):
            settings.set_override("YUNSHU_KV_QUANT_BITS", bits)
            with pytest.raises(RuntimeError, match="refused.*KLD 9.2"):
                Engine._text_kv_format(tmp_path)
        settings.set_override("YUNSHU_KV_QUANT_BITS", "8")
        assert Engine._text_kv_format(tmp_path) == "int8"  # 8-bit measured fine on the same checkpoint
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
        settings.set_override("YUNSHU_KV_QUANT_BITS", "4")
        assert Engine._text_kv_format(tmp_path) == "q4"
    finally:
        settings.clear_overrides()


def test_vision_language_checkpoint_carries_bf16_or_int8_kv_and_refuses_the_rest(tmp_path):
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    try:
        settings.set_override("YUNSHU_KV_QUANT_BITS", "8")
        assert Engine._text_kv_format(tmp_path, text=False) == "int8"
        for bits in ("auto", "2", "3", "4"):
            settings.set_override("YUNSHU_KV_QUANT_BITS", bits)
            with pytest.raises(RuntimeError, match="text-only"):
                Engine._text_kv_format(tmp_path, text=False)
    finally:
        settings.clear_overrides()
