"""Unit tests for the LayerPlan data model (MODM DESIGN section 2). Pure python, no mlx."""

import dataclasses

import pytest

from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec


def _bc(kind, split_invariant=True, unsupported=""):
    return BlockChoice(kind, split_invariant=split_invariant, unsupported=unsupported)


def _layer(i, attention=None, mlp=None, kv=None):
    return LayerSpec(
        index=i,
        attention=attention if attention is not None else _bc("plain_gqa"),
        mlp=mlp if mlp is not None else _bc("swiglu_dense"),
        kv=kv if kv is not None else _bc("slot_ragged"),
    )


def _mixed_plan():
    return LayerPlan(
        layers=(
            _layer(0, attention=_bc("gated_delta"), kv=_bc("recurrent_state")),
            _layer(1, mlp=_bc("routed_moe")),
            _layer(2, attention=_bc("gated_delta"), kv=_bc("recurrent_state")),
            _layer(3, mlp=_bc("routed_moe")),
        )
    )


def test_empty_plan():
    plan = LayerPlan(layers=())
    assert plan.unsupported == "no decoder layers"
    assert plan.split_invariant is False
    assert plan.prefill_alignment == 0
    assert plan.counts() == {}
    assert plan.kinds("attention") == frozenset()


def test_mixed_plan_counts_and_kinds():
    plan = _mixed_plan()
    assert plan.counts() == {
        "attention:gated_delta": 2,
        "mlp:swiglu_dense": 2,
        "kv:recurrent_state": 2,
        "attention:plain_gqa": 2,
        "mlp:routed_moe": 2,
        "kv:slot_ragged": 2,
    }
    assert plan.kinds("attention") == frozenset({"gated_delta", "plain_gqa"})
    assert plan.kinds("mlp") == frozenset({"swiglu_dense", "routed_moe"})
    assert plan.kinds("kv") == frozenset({"recurrent_state", "slot_ragged"})


def test_mixed_plan_summary_literal():
    plan = _mixed_plan()
    assert plan.summary() == (
        "layer plan: attention:gated_delta x2, mlp:swiglu_dense x2, kv:recurrent_state x2, "
        "attention:plain_gqa x2, mlp:routed_moe x2, kv:slot_ragged x2"
    )


def test_unsupported_picks_first_in_layer_then_block_order():
    layers = (
        _layer(0),
        _layer(
            1,
            mlp=BlockChoice("other", unsupported="mlp reason"),
            kv=BlockChoice("other", unsupported="kv reason"),
        ),
        _layer(
            2,
            attention=BlockChoice("other", unsupported="attn reason"),
        ),
    )
    plan = LayerPlan(layers=layers)
    # layer 1 mlp comes before layer 1 kv and before layer 2 attention
    assert plan.unsupported == "layer 1 mlp: mlp reason"
    assert plan.split_invariant is False
    assert "; unsupported: layer 1 mlp: mlp reason" in plan.summary()


def test_unsupported_block_order_within_layer():
    plan = LayerPlan(
        layers=(
            _layer(
                5,
                attention=BlockChoice("other", unsupported="a"),
                mlp=BlockChoice("other", unsupported="m"),
                kv=BlockChoice("other", unsupported="k"),
            ),
        )
    )
    assert plan.unsupported == "layer 5 attention: a"


def test_unsupported_empty_when_all_usable():
    assert _mixed_plan().unsupported == ""
    assert "unsupported" not in _mixed_plan().summary()


def test_split_invariant_true_when_all_invariant_and_usable():
    plan = _mixed_plan()
    assert plan.split_invariant is True
    assert plan.prefill_alignment == 64


def test_split_invariant_false_when_one_block_not_invariant():
    layers = (
        _layer(0),
        _layer(1, mlp=BlockChoice("swiglu_dense", split_invariant=False)),
    )
    plan = LayerPlan(layers=layers)
    assert plan.unsupported == ""
    assert plan.split_invariant is False
    assert plan.prefill_alignment == 0


def test_split_invariant_false_when_any_block_unsupported():
    layers = (
        _layer(0),
        _layer(
            1, kv=BlockChoice("slot_ragged", split_invariant=True, unsupported="no")
        ),
    )
    plan = LayerPlan(layers=layers)
    assert plan.split_invariant is False
    assert plan.prefill_alignment == 0


def test_prefill_alignment_follows_split_invariant():
    assert _mixed_plan().prefill_alignment == 64
    not_inv = LayerPlan(
        layers=(LayerSpec(0, BlockChoice("x"), BlockChoice("y"), BlockChoice("z")),)
    )
    assert not_inv.prefill_alignment == 0


def test_dataclasses_are_frozen():
    plan = _mixed_plan()
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.layers = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.layers[0].index = 9
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.layers[0].attention.kind = "other"
