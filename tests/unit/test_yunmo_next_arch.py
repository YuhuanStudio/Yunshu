"""Yunmo-Next MLX port: geometry, registry, and cached decode == full forward on a tiny random model."""

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import validate
from yunshu_engine.arch.yunmo_next.model import Model, ModelArgs

TINY = dict(
    vocab_size=97,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=8,
    recurrent_num_heads=2,
    recurrent_head_dim=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    attention_head_dim=16,
    attention_window=5,
    global_attention_stride=2,
    attn_res_block_size=6,
)


def _tiny():
    model = Model(ModelArgs.from_dict(TINY))
    mx.random.seed(0)
    flat = tree_flatten(model.parameters())
    model.load_weights(
        [(k, mx.random.normal(v.shape) * 0.3 if v.ndim > 1 else v) for k, v in flat]
    )
    return model


def test_real_config_geometry():
    a = ModelArgs()
    w = a.mlp_widths
    assert len(w) == 60 and w[:4] == (5472, 4560, 2736, 1824)
    assert sum(w) == 60 * 3648
    assert [i for i in range(60) if a.is_global_layer(i)] == [8, 20, 32, 44, 56]
    assert sum(a.is_attention_layer(i) for i in range(60)) == 15


def test_registry_declares_the_arch():
    assert registry.resolve("yunmo_next") == "yunmo_next"
    assert validate("yunmo_next", registry.load("yunmo_next").MANIFEST) == []


def test_cached_decode_equals_full_forward_across_the_window():
    model = _tiny()
    ids = mx.array(np.random.default_rng(1).integers(0, 97, size=(1, 17)))
    full = np.array(model(ids)[0])
    cache = model.make_cache()
    parts = [np.array(model(ids[:, :9], cache=cache)[0])]
    for t in range(9, 17):
        parts.append(np.array(model(ids[:, t : t + 1], cache=cache)[0]))
    # 1e-5 on an M3; the M5's fp32 matmul rounds coarser (a step and a window differ by ~2e-2 there)
    assert np.abs(np.concatenate(parts) - full).max() < 5e-2


def test_checkpoint_names_load_strictly():
    model = _tiny()
    names = {k for k, _ in tree_flatten(model.parameters())}
    assert "model.layers.0.mixer.q_proj.weight" in names  # attention layer
    assert "model.layers.1.mixer.f_proj.0.weight" in names  # KDA layer
    assert "model.layers.1.mixer.g_proj.1.bias" in names
    assert "model.layers.3.depth_routers.pre_mixer.source_bias" in names
    assert "model.layers.2.depth_routers.pre_mixer.source_bias" not in names
    assert "model.final_depth_router.query" in names


def test_the_mlx_vlm_wrapper_is_what_the_loader_imports():
    """Yunshu loads through mlx-vlm only (engine_load): the arch registers mlx_vlm.models.yunmo_next, whose Model has the
    language_model and returns the port's logits unchanged."""
    import importlib

    from yunshu_engine.arch.yunmo_next import install_mlx_vlm_model

    install_mlx_vlm_model()
    vlm = importlib.import_module("mlx_vlm.models.yunmo_next")
    cfg = vlm.ModelConfig.from_dict(
        {"model_type": "yunmo_next", "text_config": {}, "vision_config": {}, **TINY}
    )
    wrapped = vlm.Model(cfg)
    port = _tiny()
    wrapped.load_weights(
        list(wrapped.sanitize(dict(tree_flatten(port.parameters()))).items())
    )
    ids = mx.array(np.random.default_rng(2).integers(0, 97, size=(1, 9)))
    got = np.array(wrapped(ids).logits)
    assert np.abs(got - np.array(port(ids))).max() < 1e-5
    kinds = {type(c).__module__ for c in wrapped.make_cache()}
    assert kinds == {"mlx_vlm.models.cache"}  # APC clones mlx-vlm's cache classes


def test_chat_encoder_renders_the_release_protocol():
    """The release ships no chat template; without one the model ran off protocol (12-15 probe)."""
    from yunshu_engine.arch.registry import chat_encoder

    enc = chat_encoder("yunmo_next")
    assert enc is not None
    text = enc.render([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    assert text == (
        "<|bos|><|start|>system<|channel|>analysis<|message|>推理強度：無<|end|>"
        "<|start|>user<|channel|>analysis<|message|>Hi<|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
    )
    turns = enc.render(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Q2"},
        ],
        add_generation_prompt=True,
        reasoning_effort="high",
    )
    assert "推理強度：高\nBe brief.<|end|>" in turns
    assert "<|start|>assistant<|channel|>final<|message|>A<|return|>" in turns
    assert turns.endswith("<|start|>assistant<|channel|>analysis<|message|>")


def test_encoder_stops_end_the_answer_not_the_reasoning():
    """<|return|> ends a final answer (12-15 check: without it the reply ran on into new turns); <|end|> also closes
    the reasoning message, so stopping there would cut a reasoned answer."""
    from yunshu_engine.arch.registry import chat_encoder

    stops = chat_encoder("yunmo_next").STOP_TOKENS
    assert "<|return|>" in stops and "<|end|>" not in stops
