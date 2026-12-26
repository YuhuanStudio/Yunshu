"""A text-only checkpoint of a vision-language class (OpenJev: Qwen3.5 stored as language_model.* with no vision tensors) loads through
the one loader: the towers the class builds from default configs are dropped, not reported as 393 missing parameters (the loader switch
had made OpenJev unloadable)."""

from __future__ import annotations

import json

import pytest

from tests.support.fixed_host import fixed_host

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.text_family_sweep_support import _TXT  # noqa: E402


def _config() -> dict:
    text = {
        **_TXT, "model_type": "qwen3_5_text", "head_dim": 16, "layer_types": ["linear_attention", "full_attention"] * 2,
        "num_hidden_layers": 4, "attn_output_gate": True, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "partial_rotary_factor": 0.25,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                            "mrope_section": [1, 1, 0]},
    }  # fmt: skip
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text,
        "tie_word_embeddings": False,
    }


def test_a_text_only_qwen3_5_checkpoint_loads_and_matches_the_saved_language_model(
    tmp_path,
    monkeypatch,
):
    from mlx.utils import tree_flatten, tree_map
    from mlx_vlm.models import qwen3_5

    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import scope

    config = _config()
    cfg = qwen3_5.ModelConfig.from_dict({**config, "vision_config": {}})
    mx.random.seed(2)
    ref = qwen3_5.Model(cfg)
    ref.language_model.update(  # the checkpoint holds bf16: the reference runs the same numbers
        tree_map(
            lambda v: (
                v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
            ),
            ref.language_model.parameters(),
        )
    )
    mx.eval(ref.language_model.parameters())
    weights = {
        f"language_model.{k}": v
        for k, v in tree_flatten(ref.language_model.parameters())
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

    eng = Engine(str(tmp_path))
    eng._estream_resident = 0.0
    eng._text_only = True
    eng._has_vision = False
    with (
        scope.family_scope(registry.load_hooks(config).family),
        fixed_host(monkeypatch),  # SPEC-116: the load asks the ledger about the host
    ):
        model = eng._load_vision_model(tmp_path)
    assert (
        model.vision_tower is None
    )  # the default-config tower was dropped, not left random
    ids = mx.array([[1, 5, 9, 2, 7, 11, 3, 8]])
    got = model.language_model(ids).logits
    want = ref.language_model(ids).logits
    diff = mx.abs(got.astype(mx.float32) - want.astype(mx.float32))
    # the served family hooks (batch-invariant projections) differ from the stock class in the last bits: same numbers, not the same bits
    assert (diff.mean() / mx.abs(want.astype(mx.float32)).mean()).item() < 0.02, (
        diff.mean().item(),
        diff.max().item(),
    )


def test_a_tower_with_some_checkpoint_tensors_is_kept_so_a_partial_tower_still_fails():
    import mlx.nn as nn

    from yunshu_engine.engine_load import drop_absent_towers

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Linear(2, 2)
            self.vision_tower = nn.Linear(2, 2)
            self.audio_tower = nn.Linear(2, 2)

    m = M()
    weights = {"language_model.weight": 0, "vision_tower.weight": 0}
    assert drop_absent_towers(m, weights) == ["audio_tower"]
    assert m.vision_tower is not None and m.audio_tower is None


def test_a_checkpoint_head_that_goes_unused_is_refused():
    """A flat-layout text checkpoint whose own lm_head the class would drop (it ties the head to the embedding) loaded the wrong head."""
    from yunshu_engine.engine_load import refuse_unused_head

    emb = mx.arange(12, dtype=mx.float32).reshape(3, 4)
    model_params = {
        "language_model.model.embed_tokens.weight",
        "language_model.model.norm.weight",
    }
    # a head equal to the embedding (a tied export that still ships it) is not a loss
    refuse_unused_head(
        {"lm_head.weight"},
        {"language_model.model.embed_tokens.weight": emb, "lm_head.weight": emb},
        model_params,
    )
    # a different head would be discarded: refused
    with pytest.raises(RuntimeError, match="ships its own output head"):
        refuse_unused_head(
            {"lm_head.weight"},
            {
                "language_model.model.embed_tokens.weight": emb,
                "lm_head.weight": emb + 1,
            },
            model_params,
        )
    # a class that has a head of its own takes the key (nothing to refuse here)
    refuse_unused_head(
        {"lm_head.weight"},
        {"lm_head.weight": emb},
        model_params | {"language_model.lm_head.weight"},
    )
