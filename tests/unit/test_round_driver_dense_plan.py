"""The dense decode forward consumes the LayerPlan: ``unsupported`` is derived from it and each layer's attention /
MLP runs through ``blocks.registry`` when a block is registered for the plan's kind."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.unit.test_round_driver_dense import (  # noqa: E402
    FEEDS,
    PROMPTS,
    VOCAB,
    _prefilled,
    cpu_device,  # noqa: F401
    tiny_dense,
)
from yunshu_engine.arch.plan_build import build_plan  # noqa: E402
from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.kv import slot_attention  # noqa: E402
from yunshu_engine.blocks.protocol import Invariance  # noqa: E402
from yunshu_engine.round_driver import dense, textlm  # noqa: E402


def qwen3_lm():
    from mlx_lm.models import qwen3

    cfg = dict(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        rope_theta=1e6,
        tie_word_embeddings=True,
    )
    return textlm.TextLM(qwen3.Model(qwen3.ModelArgs.from_dict(cfg)))


def fake_attention(kind, calls):
    class Fake:
        invariance = Invariance(False)

        @classmethod
        def bind(cls, module, cfg, index=0):
            self = cls()
            self.module, self.index = module, index
            return self

        def __call__(self, x, spans, lane, cache):
            calls.append(self.index)
            return slot_attention(self.module, x, self.index, spans, cache, lane, False)

        def kv_spec(self):
            return None

    Fake.kind = kind
    return Fake


def test_unsupported_equals_the_plan_reason_when_the_plan_is_unsupported():
    lm = textlm.TextLM(tiny_dense())
    assert dense.unsupported(lm) is None
    assert build_plan(lm).unsupported == ""
    layer = lm.model.model.layers[0]
    del layer.mlp.gate_proj  # not SwiGLU any more
    reason = build_plan(lm).unsupported
    assert reason
    assert dense.unsupported(lm) == reason


def test_a_qk_norm_layer_is_unsupported_without_its_block(monkeypatch):
    lm = qwen3_lm()
    registry.get("attention", "qk_norm_gqa")  # imports and registers the real block
    assert "no executable block" in dense.unsupported(
        lm
    )  # registered but not adopted (_UNPROVEN)
    monkeypatch.setattr(
        dense, "_UNPROVEN", set()
    )  # adoption enabled: QKNormGQA is registered, Qwen3 qualifies
    assert dense.unsupported(lm) is None
    monkeypatch.setattr(registry, "_BLOCKS", {})
    monkeypatch.setitem(
        registry.MODULES, ("attention", "qk_norm_gqa"), "yunshu_engine.blocks.not_there"
    )
    assert "no executable block" in dense.unsupported(lm)
    monkeypatch.setitem(
        registry._BLOCKS,
        ("attention", "qk_norm_gqa"),
        fake_attention("qk_norm_gqa", []),
    )
    assert dense.unsupported(lm) is None


def test_the_head_dim_rule_holds_for_every_class_that_runs_slot_attention(monkeypatch):
    monkeypatch.setattr(dense, "_UNPROVEN", set())
    lm = qwen3_lm()
    attn = lm.model.model.layers[0].self_attn
    attn.head_dim = 24  # declared head_dim no longer equals q_proj rows / heads
    assert "head_dim" in dense.unsupported(lm)


def _step_logits(model):
    batch = dense.DenseBatch(textlm.TextLM(model), kernel=False)
    row = _prefilled(model, PROMPTS[0])
    batch.join([row])
    batch.rows = [row]
    logits = batch.forward([1], mx.array([FEEDS[0][0]], dtype=mx.int32))
    mx.eval(logits)
    return batch, logits


def test_forward_dispatches_attention_through_the_registry(monkeypatch):
    model = tiny_dense()
    _, plain = _step_logits(model)
    calls: list[int] = []
    monkeypatch.setitem(
        registry._BLOCKS, ("attention", "plain_gqa"), fake_attention("plain_gqa", calls)
    )
    batch, via_registry = _step_logits(model)
    assert calls == list(range(len(batch.layers)))
    assert all(block is not None for block in batch._attn)
    assert mx.array_equal(plain, via_registry).item()
