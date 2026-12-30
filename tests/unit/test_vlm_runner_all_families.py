"""Every VLM family on the runner: non-Qwen runner build, audio through
prepare_media, Gemma channel reasoning, and the VLM gateway 400s."""

import importlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tests.support.async_events import agen, drain
from yunshu_engine.batch_runner import BatchRunner, RunStats
from yunshu_engine.engine import Engine
from yunshu_engine.runner_build import build_batch_runner


def test_non_qwen_family_gets_runner_without_speculative_decode(monkeypatch):
    eng = Engine.__new__(Engine)
    eng._config = {"model_type": "gemma4"}
    eng._model = SimpleNamespace(language_model=nn.Module())
    eng._processor = object()
    eng._apc_backend = None
    eng._apc_semantic_hash = None
    eng._executor = None
    eng._model_path = "/models/gemma-4-e4b-it"
    eng._mx_large_model = False
    # An unsupported cache must still run without APC.
    eng.backend_capabilities = lambda lm=None: SimpleNamespace(
        cache=SimpleNamespace(has_sliding_window=True)
    )
    monkeypatch.setattr(
        "mlx_vlm.apc.model_apc_plan", lambda lm: SimpleNamespace(restorable=False)
    )
    monkeypatch.setenv("YUNSHU_DRAFT", "/nonexistent/drafter")

    def _no_spec(*a, **k):
        raise AssertionError("speculative decoding set up for a non-Qwen family")

    monkeypatch.setattr("yunshu_engine.mtp_checkpoint.is_mtp_capable", _no_spec)
    runner = build_batch_runner(eng, "/models/gemma-4-e4b-it")
    assert isinstance(runner, BatchRunner)
    assert runner.drafter is None and runner.apc_manager is None


def test_prepare_media_forwards_audio_features(monkeypatch):
    utils = importlib.import_module("mlx_vlm.utils")
    seen = {}

    def fake_prepare_inputs(processor, images=None, audio=None, prompts=None, **kw):
        seen.update(images=images, audio=audio, prompt=prompts)
        return {
            "input_ids": mx.array([[1, 2, 3]]),
            "input_features": mx.ones((1, 4, 8)),
            "feature_attention_mask": mx.ones((1, 4)),
        }

    monkeypatch.setattr(utils, "prepare_inputs", fake_prepare_inputs)

    class Embeds:
        def to_dict(self):
            return {"inputs_embeds": mx.zeros((1, 3, 2))}

    captured = {}

    def get_input_embeddings(input_ids, pixel_values, mask=None, **data):
        captured.update(data)
        return Embeds()

    model = SimpleNamespace(
        config=SimpleNamespace(image_token_index=None),
        language_model=nn.Module(),
        get_input_embeddings=get_input_embeddings,
    )
    runner = BatchRunner(model, processor=object())
    ids, kwargs, salt = runner.prepare_media("<audio> hi", audio=["wave"])
    assert seen["audio"] == ["wave"] and seen["images"] is None
    assert ids.tolist() == [1, 2, 3]
    assert "input_features" in captured and "feature_attention_mask" in captured
    assert "input_features" in kwargs and "inputs_embeds" in kwargs
    assert salt is None  # no APC manager


OPEN, CLOSE, EOS = 700, 701, 2
PIECES = {
    OPEN: "",
    CLOSE: "",
    10: "thought",
    11: "\n",
    12: "sky is",
    13: " blue",
    14: "Blue.",
}


class _Detok:
    def __init__(self):
        self.last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, t):
        self.last_segment = PIECES[t]

    def finalize(self):
        self.last_segment = ""


class _GemmaTok:
    detokenizer = _Detok()

    def encode(self, text, add_special_tokens=False):
        # <think> is not a single token for Gemma: several pieces.
        return {"<think>": [50, 51], "</think>": [52, 51]}[text]


def test_gemma_channel_reasoning_split_and_label_dropped():
    eng = Engine.__new__(Engine)
    eng._tokenizer = _GemmaTok()
    eng._reasoning_channel_ids = (OPEN, CLOSE)
    eng._get_eos_ids = lambda: [EOS]
    passed = {}

    @agen
    def aiter_tokens(input_ids, stats, **kw):
        passed.update(kw)
        for t in (OPEN, 10, 11, 12, 13, CLOSE, 14, EOS):
            stats.generated += 1
            yield t

    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)
    events = drain(
        eng._runner_events(
            [5, 6],
            max_tokens=32,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=None,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=None,
            enable_thinking=True,
            thinking_budget=100,
            cancel_event=None,
            stats=RunStats(),
        )
    )
    reasoning = "".join(e[0] for e in events if e[2] == "reasoning")
    content = "".join(e[0] for e in events if e[2] == "normal")
    assert reasoning == "sky is blue"
    assert content == "Blue."
    assert events[-1][3] == "stop"
    # The budget uses the model's own markers.
    assert passed["thinking_start_token"] == "<|channel>"
    assert passed["thinking_end_token"] == "<channel|>"


def test_gemma4_thinking_defaults_off_in_both_entry_points():
    eng = Engine.__new__(Engine)
    eng._config = {"model_type": "gemma4"}
    eng._model_path = "/models/whatever"
    assert eng._default_enable_thinking(None) is False
    assert eng._default_enable_thinking(True) is True
    eng._config = {"model_type": "qwen3_5"}
    assert eng._default_enable_thinking(None) is None


def test_gateway_rejects_lora_for_vlm(monkeypatch):
    """An engine without an adapter bank (every vision model) answers 400 to a LoRA request, never a base-model answer."""
    from fastapi.testclient import TestClient

    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("vlm")
    engine._lora_manager = None
    set_engine(engine)
    try:
        r = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/chat/completions",
            json={
                "model": "vlm",
                "messages": [{"role": "user", "content": "hi"}],
                "lora_adapter": "a1",
            },
        )
    finally:
        set_engine(None)
    assert r.status_code == 400, r.text
    assert "not supported for multimodal" in r.text


def test_restorable_sliding_window_family_gets_checkpoint_apc(monkeypatch):
    from mlx_vlm.models.cache import KVCache, RotatingKVCache

    eng = Engine("/models/gemma-4-e2b-it-4bit")
    eng._config = {"model_type": "gemma4"}
    lm = SimpleNamespace(
        named_modules=lambda: [],
        make_cache=lambda: [RotatingKVCache(max_size=8), KVCache()],
    )
    eng._model = SimpleNamespace(language_model=lm)
    eng._processor = object()
    eng._mx_large_model = False
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(eng, "_install_apc_identity", lambda lm: None)
    # Real Apple GPU path: a paravirtual-Metal VM (the CI runner) deliberately serves
    # the stock runner without APC, which tests/unit/test_paravirtual_metal.py covers.
    from yunshu_engine.utils import hardware

    monkeypatch.setattr(hardware, "is_paravirtual_metal", lambda: False)
    runner = build_batch_runner(eng, eng._model_path)
    assert runner.apc_manager is not None
    coordinator = runner.apc_manager.coordinator(lm)
    assert coordinator.is_checkpoint and coordinator.enabled
    runner.apc_manager.close()
    eng._executor.shutdown()


def test_media_keys_follow_the_media_and_not_the_text_length(monkeypatch):
    utils = importlib.import_module("mlx_vlm.utils")
    raw = {"input_ids": mx.array([[1, 2, 3]]), "image_grid_thw": mx.array([[1, 4, 4]])}
    monkeypatch.setattr(utils, "prepare_inputs", lambda *a, **k: dict(raw))
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_index=None),
        language_model=nn.Module(),
        get_input_embeddings=lambda *a, **k: SimpleNamespace(to_dict=lambda: {}),
    )
    runner = BatchRunner(model, processor=object(), apc_manager=object())
    runner._proc_fp = "processor"

    def keys(audio=(0.0, 1.0)):
        return runner.prepare_media("p", audio=[np.array(audio)])[1]["yunshu_key_ids"]

    first = keys()
    assert first[0] < 0 and keys() == first
    raw["input_ids"] = mx.array([[1, 2, 3, 4]])
    assert keys()[:3] == first  # more text behind the same media
    assert keys(audio=(0.0, 2.0))[0] != first[0]
    raw["image_grid_thw"] = mx.array([[1, 2, 8]])
    assert keys()[0] != first[0]


def test_media_ids_include_wrapper_config_and_native_audio():
    from yunshu_engine.media_ids import media_token_ids

    model = SimpleNamespace(
        config=SimpleNamespace(
            image_token_id=900, audio_token_id=901, video_token_id=902
        ),
        language_model=SimpleNamespace(config=SimpleNamespace()),
    )
    assert media_token_ids(model) == {900, 901, 902}
    native = SimpleNamespace(
        config=SimpleNamespace(
            thinker_config=SimpleNamespace(image_token_index=903, audio_token_index=904)
        )
    )
    assert media_token_ids(native) == {903, 904}


def test_processor_placeholder_ids_reach_a_config_that_declares_none():
    """MiniCPM-V 4.6: the checkpoint carries image/video ids its config class drops (upstream)."""
    from yunshu_engine.media_ids import carry_placeholder_ids, media_token_ids

    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace()))
    processor = SimpleNamespace(image_token_id=248056, video_token_id=248057)
    assert media_token_ids(model) == set()
    assert carry_placeholder_ids(model, processor) == {248056, 248057}
    assert media_token_ids(model) == {248056, 248057}
    # a second pass carries nothing, and a config that already declares an id keeps it
    assert carry_placeholder_ids(model, processor) == set()
    other = SimpleNamespace(config=SimpleNamespace(image_token_id=1))
    assert carry_placeholder_ids(other, processor) == {248057}
    assert other.config.image_token_id == 1
    # no processor, or no config: nothing to carry, nothing raised
    assert carry_placeholder_ids(model, None) == set()
    assert carry_placeholder_ids(SimpleNamespace(), processor) == set()


def test_image_cache_control_maps_wrapper_media_expansion(monkeypatch):
    eng = Engine.__new__(Engine)
    eng._model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=900),
        language_model=SimpleNamespace(config=SimpleNamespace()),
    )
    eng._tokenizer = SimpleNamespace(encode=lambda *a, **k: [1, 900, 2, 3])
    eng._apply_vlm_template_with_cache = lambda *a, **k: "prompt"
    monkeypatch.setattr(
        "yunshu_engine.prompt_caching.rendered_boundaries",
        lambda *a, **k: {
            "points": [(2, 300)],
            "writes": [(2, 300)],
            "lookup_points": [2],
        },
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "file://fixture"}}],
        }
    ]
    plan = dict(markers={"MARK": 300}, tools={}, messages=messages)
    resolved = eng._resolve_prompt_cache_plan(
        plan, messages, [1, 900, 900, 2, 3], {"inputs_embeds": object()}, False, {}
    )
    assert resolved["points"] == [(3, 300)] and resolved["lookup_points"] == [3]


def test_image_cache_control_maps_processor_wrappers_and_skips_unsafe_head(monkeypatch):
    eng = Engine.__new__(Engine)
    eng._model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=900),
        language_model=SimpleNamespace(config=SimpleNamespace()),
    )
    eng._tokenizer = SimpleNamespace(encode=lambda *a, **k: [1, 900, 2, 3])
    eng._processor = SimpleNamespace(
        image_token_id=900,
        boi_token="BEGIN",
        eoi_token="END",
        tokenizer=SimpleNamespace(
            encode=lambda text, **k: [901] if text == "BEGIN" else [902]
        ),
    )
    eng._apply_vlm_template_with_cache = lambda *a, **k: "prompt"
    monkeypatch.setattr(
        "yunshu_engine.prompt_caching.rendered_boundaries",
        lambda *a, **k: {
            "points": [(1, 300), (2, 300), (3, 300)],
            "writes": [(2, 300)],
            "lookup_points": [1, 2],
        },
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "file://fixture"}}],
        }
    ]
    plan = dict(markers={"MARK": 300}, tools={}, messages=messages)
    result = eng._resolve_prompt_cache_plan(
        plan,
        messages,
        [1, 901, 900, 900, 902, 2, 3],
        {"inputs_embeds": object()},
        False,
        {},
    )
    assert result["points"] == [(5, 300), (6, 300)]
    assert result["writes"] == [(5, 300)] and result["lookup_points"] == [5]
    # Unknown processor transformations never cause an inference 500 over a hint.
    assert (
        eng._resolve_prompt_cache_plan(
            plan,
            messages,
            [1, 999, 900, 902, 2, 3],
            {"inputs_embeds": object()},
            False,
            {},
        )
        is None
    )


def test_an_image_the_processor_drops_fails_closed(monkeypatch):
    """A tokenizer-only processor yields no pixel_values: the request must fail, not answer without its image."""
    import pytest

    utils = importlib.import_module("mlx_vlm.utils")
    monkeypatch.setattr(
        utils,
        "prepare_inputs",
        lambda processor, **kw: {"input_ids": mx.array([[1, 2, 3]])},
    )
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_index=None),
        language_model=nn.Module(),
        get_input_embeddings=lambda *a, **k: None,
    )
    runner = BatchRunner(model, processor=object())
    with pytest.raises(ValueError, match="no image inputs"):
        runner.prepare_media("<image> read this", image_paths=["page.png"])


def test_the_family_processing_module_is_imported_before_the_processor_loads(
    monkeypatch,
):
    from yunshu_engine import engine_load

    seen = []
    real = importlib.import_module

    def fake_import(name, *a, **k):
        if name.startswith("mlx_vlm.models.glm_ocr."):
            seen.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    engine_load._import_family_processing("glm_ocr")
    assert "mlx_vlm.models.glm_ocr.processing" in seen
    from transformers import AutoProcessor  # noqa: F401  (the import registered GlmOcrProcessor)

    engine_load._import_family_processing(None)  # no model type: nothing to import
