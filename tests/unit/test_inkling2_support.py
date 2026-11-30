"""Inkling-2-Mini (model_type ``inkling2_loop``): the output framing its template teaches, and the prefix-cache contract of its
looped layout (``CacheList(AttentionSinkKVCache, ArraysCache(4))`` per layer application, windowed and global layers)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

TEMPLATE = Path(__file__).with_name("fixtures") / "inkling2" / "chat_template.jinja"


def _render(messages, **kwargs):
    from transformers.utils.chat_template_utils import _compile_jinja_template

    return _compile_jinja_template(TEMPLATE.read_text(encoding="utf-8")).render(
        messages=messages, **kwargs
    )


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "d",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def test_template_ends_at_the_last_message_the_model_writes_its_own_message_header():
    out = _render([{"role": "user", "content": "hi"}])
    assert out == (
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>hi<|end_message|>"
    )
    assert not out.endswith("<|message_model|>")


@pytest.mark.parametrize(
    ("effort", "level"),
    [
        ("none", "0"),
        ("low", "0.2"),
        ("medium", "0.7"),
        ("high", "0.9"),
        ("max", "0.99"),
    ],
)
def test_reasoning_effort_names_map_onto_the_numeric_level(effort, level):
    out = _render([{"role": "user", "content": "hi"}], reasoning_effort=effort)
    assert f"Thinking effort level: {level}<|end_message|>" in out


def test_a_tool_round_trip_renders_the_json_call_message_and_the_named_tool_reply():
    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "need the tool",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]
    out = _render(messages, tools=[TOOL])
    assert out.startswith("<|message_system|>tool_declare<|content_xml|>[")
    assert (
        "<|message_model|><|content_thinking|>need the tool<|end_message|>"
        '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>'
        "<|content_model_end_sampling|>"
        "<|message_tool|>get_weather<|content_text|>sunny<|end_message|>"
    ) in out


def test_the_template_refuses_tool_arguments_that_are_still_a_json_string():
    """The engine must hand the template a parsed object: the template raises on a string (canonicalize upstream)."""
    from jinja2.exceptions import TemplateError

    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"a": 1}'},
                }
            ],
        },
    ]
    with pytest.raises(TemplateError):
        _render(messages)


# --- prefix cache of the looped layout (mlx on the CPU: runs on the M3 helper) ---------------------------------------------


@pytest.fixture
def cpu_arrays():
    mx = pytest.importorskip("mlx.core")
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield mx
    mx.set_default_device(device)


def _layout(window):
    from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList

    return [
        CacheList(AttentionSinkKVCache(window), ArraysCache(4)),  # a windowed layer
        CacheList(AttentionSinkKVCache(None), ArraysCache(4)),  # a global layer
    ]


def _feed(mx, entry, start, n):
    base = mx.arange(start, start + n, dtype=mx.float32)
    kv = mx.broadcast_to(base[None, None, :, None], (1, 2, n, 4))
    kv_cache, conv = entry.caches
    kv_cache.update_and_fetch(kv, kv)
    conv[0] = mx.full((1, 3, 4), float(start + n))


def test_the_looped_layout_is_admitted_by_the_prefix_cache(cpu_arrays):
    from yunshu_engine.apc_manager import prefix_cache_refusal

    model = SimpleNamespace(make_cache=lambda: _layout(8))
    assert prefix_cache_refusal(model) is None


@pytest.mark.parametrize("which", [0, 1])
def test_clone_restores_a_windowed_and_a_global_layer_exactly(cpu_arrays, which):
    mx = cpu_arrays
    from mlx_vlm.apc_adapters import clone_cache_entry

    entry = _layout(8)[which]
    _feed(mx, entry, 0, 13)  # past the 8-token window
    targets = []
    copy = clone_cache_entry(entry, min_capacity_tokens=None, eval_targets=targets)
    mx.eval(targets)
    a, b = entry.caches[0], copy.caches[0]
    assert (a.offset, a.max_size, a.size()) == (b.offset, b.max_size, b.size())
    assert mx.array_equal(a.state[0], b.state[0]).item()
    assert mx.array_equal(a.state[1], b.state[1]).item()
    assert mx.array_equal(entry.caches[1][0], copy.caches[1][0]).item()
    # the restored cache keeps appending like the original
    _feed(mx, entry, 13, 3)
    _feed(mx, copy, 13, 3)
    assert mx.array_equal(entry.caches[0].state[0], copy.caches[0].state[0]).item()


def test_the_ssd_validator_accepts_a_windowed_sink_checkpoint_past_its_window(
    cpu_arrays,
):
    """A windowed layer stores its last ``max_size`` rows while its offset counts every token: the validator used to read that as
    a truncated dense cache and dropped every Inkling checkpoint longer than the window as foreign."""
    mx = cpu_arrays
    from mlx_vlm.apc_adapters import clone_cache_entry

    from yunshu_engine.apc_manager import check_loaded_cache

    entries = _layout(8)
    for entry in entries:
        _feed(mx, entry, 0, 13)
    stored = [
        clone_cache_entry(e, min_capacity_tokens=None, eval_targets=[]) for e in entries
    ]
    mx.eval([a for e in stored for a in e.caches[0].state])
    tokens = list(range(13))
    assert check_loaded_cache(tokens, stored, _layout(8), kv_heads=2, head_dim=4)
    # a different window than the live model's, or an offset that is not the token count, is still foreign
    assert not check_loaded_cache(tokens, stored, _layout(4), kv_heads=2, head_dim=4)
    assert not check_loaded_cache(
        tokens[:-1], stored, _layout(8), kv_heads=2, head_dim=4
    )


def test_a_windowed_and_a_global_layer_survive_the_ssd_round_trip_and_pass_the_validator(
    cpu_arrays, tmp_path
):
    """The disk path itself (not a clone): save, load, then the same check the SSD tier runs on a file it reads back."""
    mx = cpu_arrays
    from yunshu_engine.apc_manager import SpillDiskStore, check_loaded_cache

    entries = _layout(8)
    for entry in entries:
        _feed(mx, entry, 0, 13)  # past the 8-token window
    store = SpillDiskStore(tmp_path, namespace="inkling", num_workers=1)
    try:
        assert store.save_exact_cache(7, range(13), 0, entries, synchronous=True)
        loaded = store.load_exact_cache(7)
        assert loaded is not None
        tokens, _, restored = loaded
        for before, after in zip(entries, restored, strict=True):
            a, b = before.caches[0], after.caches[0]
            assert type(b).__name__ == "AttentionSinkKVCache"
            assert (a.offset, a.max_size, a.size()) == (b.offset, b.max_size, b.size())
            assert isinstance(b.offset, int) and (
                b.max_size is None or isinstance(b.max_size, int)
            )
            assert mx.array_equal(a.state[0], b.state[0]).item()
            assert mx.array_equal(a.state[1], b.state[1]).item()
        assert check_loaded_cache(
            list(tokens), restored, _layout(8), kv_heads=2, head_dim=4
        )
        # the restored cache goes on like the original
        _feed(mx, entries[0], 13, 3)
        _feed(mx, restored[0], 13, 3)
        assert mx.array_equal(
            entries[0].caches[0].state[0], restored[0].caches[0].state[0]
        ).item()
    finally:
        store.close()


# --- the engine's VLM load reads the native quantization sidecar like the stock loader ---------------------------------------------


def test_native_quantization_comes_from_the_sidecar_of_a_modelopt_checkpoint(tmp_path):
    import json

    from yunshu_engine.engine_load import _native_quantization

    expected = {
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {"mode": "nvfp4"}
    }
    model = SimpleNamespace(
        quantization_from_metadata=lambda meta: (
            expected if meta["quant_method"] == "inkling2" else None
        )
    )
    config = {
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    }
    assert _native_quantization(model, config, tmp_path) is None  # no sidecar file
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "inkling2"})
    )
    assert _native_quantization(model, config, tmp_path) == expected
    # a model class that does not read it, or another quantization method, keeps the generic derivation
    assert _native_quantization(SimpleNamespace(), config, tmp_path) is None
    assert (
        _native_quantization(
            model, {"quantization_config": {"quant_method": "mxfp4"}}, tmp_path
        )
        is None
    )
    assert _native_quantization(model, {}, tmp_path) is None


def test_an_unexpected_quantization_scale_tensor_refuses_the_load_but_a_drafter_head_is_dropped():
    from yunshu_engine.engine_load import scale_tensors_dropped

    extra = {
        "language_model.model.layers.3.mlp.switch_mlp.up_proj.weight_scale_2",
        "language_model.model.layers.3.mlp.switch_mlp.up_proj.pre_quant_scale",
        "mtp.layers.0.mlp.gate_proj.weight_scale_2",
        "language_model.mtp.0.proj.weight_global_scale",
        "language_model.model.layers.3.some_unused_tensor",
    }
    assert scale_tensors_dropped(extra) == [
        "language_model.model.layers.3.mlp.switch_mlp.up_proj.pre_quant_scale",
        "language_model.model.layers.3.mlp.switch_mlp.up_proj.weight_scale_2",
    ]
    assert scale_tensors_dropped(set()) == []


def test_quantization_transforms_and_the_mxfp8_config_follow_the_stock_loader(
    monkeypatch,
):
    import sys
    import types

    from yunshu_engine.engine_load import (
        _native_quantization,
        _transform_quantized_weights,
    )

    seen = {}

    def fake_transform(weights, qc):
        seen["qc"] = qc
        return {**weights, "converted": 1}, {
            "group_size": 16,
            "bits": 4,
            "mode": "nvfp4",
        }

    import mlx_vlm.quantization.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "transform_quantized_weights", fake_transform)
    config = {"text_config": {"quantization_config": {"quant_method": "modelopt"}}}
    out = _transform_quantized_weights({"w": 1}, config)
    assert out == {"w": 1, "converted": 1} and seen["qc"] == {
        "quant_method": "modelopt"
    }
    assert config["quantization"] == {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    assert config["quantization_config"] == config["quantization"]
    fp8 = {"quantization_config": {"quant_method": "fp8"}}
    _transform_quantized_weights({}, fp8)
    assert fp8["quantization_config"] == {
        "quant_method": "fp8"
    }  # an fp8 block is kept as it was

    module = types.ModuleType("fake_language")
    module.make_quantization_config = lambda model: {
        "mode": "mxfp8",
        "bits": 8,
        "group_size": 32,
    }
    sys.modules["fake_language"] = module
    language = type("Language", (), {"__module__": "fake_language"})()
    model = types.SimpleNamespace(language_model=language)
    mx8 = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "MXFP8"}}
    assert _native_quantization(model, mx8, "/nonexistent") == {
        "mode": "mxfp8",
        "bits": 8,
        "group_size": 32,
    }


def test_an_answer_now_request_keeps_the_conversations_prefix_effort():
    """A compaction summary (answer_now) renders the conversation's own prefix. Inkling's effort line is the FIRST message, so the
    thinking-off rung must not be added to it: it changed every prefix token and lost the whole cache (cached 0 of 21884)."""
    from yunshu_engine import answer_now
    from yunshu_engine.engine_prompt import PromptMixin

    engine = SimpleNamespace(
        _chat_profile=lambda: SimpleNamespace(
            thinking_switch=None, effort_levels=["none", "low"]
        )
    )
    off = PromptMixin._thinking_off_effort
    assert off(engine, False, None) == {"reasoning_effort": "none"}
    assert off(engine, False, {"x": 1}) == {"reasoning_effort": "none"}
    flag = {answer_now.KEY: {"prefill": "Summary:"}}
    assert off(engine, False, flag) == {}
    # the rendered prefix of the answer-now prompt equals the thinking conversation's own render (same first message)
    messages = [{"role": "user", "content": "hi"}]
    base = _render(messages)
    assert base.startswith(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    )
    assert _render(messages, **off(engine, False, flag)) == base
