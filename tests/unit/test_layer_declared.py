"""MODM P0: every layer of the plan declares block / served / native-with-reason; native layers are counted fallbacks."""

import logging

import pytest

from yunshu_engine import fallbacks
from yunshu_engine.arch import registry as arch_registry
from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
from yunshu_engine.blocks import declare
from yunshu_engine.blocks.catalog import CATALOG
from yunshu_engine.blocks.registry import MODULES


def _plan_of_kinds(kinds):
    """One layer per attention kind, one per MLP kind, one per KV kind (the others plain)."""
    layers = []
    for i, (block, kind) in enumerate(kinds):
        choices = {"attention": "plain_gqa", "mlp": "swiglu_dense", "kv": "slot_ragged"}
        choices[block] = kind
        layers.append(
            LayerSpec(i, *(BlockChoice(choices[b]) for b in ("attention", "mlp", "kv")))
        )
    return LayerPlan(tuple(layers))


@pytest.fixture(autouse=True)
def _clean():
    fallbacks.reset()
    yield
    fallbacks.reset()


def test_every_catalog_kind_has_a_declaration_for_every_adapter():
    plan = _plan_of_kinds(sorted(CATALOG))
    for adapter in arch_registry.adapters():
        declared = declare.declare_layers(
            plan, binds=adapter.binds, registered=MODULES.keys(), serves=adapter.serves
        )
        assert len(declared) == len(plan.layers)
        for layer in declared:
            for d in layer:
                assert d.state in (declare.BLOCK, declare.SERVED, declare.NATIVE), (
                    adapter.name,
                    d,
                )
                if d.state != declare.BLOCK:
                    assert d.reason, (
                        f"{adapter.name}: {d.block}:{d.kind} is {d.state} with no reason"
                    )


def test_bound_kind_is_a_block_and_unbound_registered_kind_is_native_with_reason():
    key = ("attention", "mla_attention")
    assert key in MODULES
    d = declare.declare_choice(
        *key, "", binds=set(), registered=MODULES.keys(), serves={}
    )
    assert d.state == declare.NATIVE and d.reason
    bound = declare.declare_choice(
        *key, "", binds={key}, registered=MODULES.keys(), serves={}
    )
    assert bound.state == declare.BLOCK and bound.reason == ""


def test_unsupported_choice_is_native_with_the_plan_reason():
    d = declare.declare_choice(
        "attention",
        "other",
        "attention has sinks",
        binds=set(),
        registered=set(),
        serves={},
    )
    assert (d.state, d.reason) == (declare.NATIVE, "attention has sinks")


def test_report_counts_one_fallback_per_native_layer_and_summarises():
    plan = _plan_of_kinds([("attention", "mla_attention")] * 3)
    declared = declare.declare_layers(
        plan, binds=set(), registered=MODULES.keys(), serves={}
    )
    rows = declare.report(declared, logging.getLogger("t"), "generic")
    assert rows["attention:mla_attention"]["layers"] == 3
    counts = fallbacks.counts()
    assert counts["layer_native:attention:mla_attention"]["count"] == 3
    assert counts["layer_native:attention:mla_attention"]["first"]


def test_empty_plan_is_counted_not_silent():
    assert declare.report((), logging.getLogger("t"), "x") == {}
    assert "layer_declaration_missing" in fallbacks.counts()


def test_generic_adapter_binds_window_attention_and_geglu():
    adapter = arch_registry.adapter("generic")
    plan = _plan_of_kinds(
        [("attention", "sliding_window_attention"), ("mlp", "geglu_dense")]
    )
    declared = declare.declare_layers(
        plan, binds=adapter.binds, registered=MODULES.keys(), serves=adapter.serves
    )
    assert (
        declared[0][0].state == declare.BLOCK and declared[1][1].state == declare.BLOCK
    )


# -- real plans from the probes (fake modules, no mlx): the declaration pinned per adapter --------------------------------
from types import SimpleNamespace  # noqa: E402

from yunshu_engine.arch import plan_build  # noqa: E402
from yunshu_engine.blocks.bind import BoundBlocks, BoundLayer  # noqa: E402


def _attn(**extra):
    return SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1, rope=1, **extra)


def _mlp(**extra):
    return SimpleNamespace(gate_proj=1, up_proj=1, down_proj=1, **extra)


def _lm(*layers):
    return SimpleNamespace(model=SimpleNamespace(layers=list(layers)))


def _states(declared):
    return {(d.block, d.kind): d.state for layer in declared for d in layer}


def _declare(adapter_name, plan, **kw):
    adapter = arch_registry.adapter(adapter_name)
    return declare.declare_layers(
        plan,
        binds=kw.pop("binds", adapter.binds),
        registered=MODULES.keys(),
        serves=adapter.serves,
        bind_keys=adapter.binds,
        **kw,
    )


def test_gemma_like_plan_on_the_generic_adapter_binds_window_and_geglu_and_names_the_rest():
    layers = [
        SimpleNamespace(self_attn=_attn(), mlp=_mlp()),
        SimpleNamespace(self_attn=_attn(), mlp=_mlp()),
    ]
    cfg = {
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 512,
        "hidden_activation": "gelu_pytorch_tanh",
    }
    plan = plan_build.build_plan(_lm(*layers), cfg)
    states = _states(_declare("generic", plan))
    assert states[("attention", "sliding_window_attention")] == declare.BLOCK
    assert states[("attention", "plain_gqa")] == declare.BLOCK
    assert states[("mlp", "geglu_dense")] == declare.BLOCK
    assert states[("kv", "rotating_window")] in (declare.SERVED, declare.NATIVE)


def test_mla_like_plan_on_the_generic_adapter_is_native_with_a_reason():
    layer = SimpleNamespace(self_attn=_attn(), mlp=_mlp())
    plan = plan_build.build_plan(_lm(layer), {"kv_lora_rank": 512, "q_lora_rank": 1536})
    declared = _declare("generic", plan)
    d = declared[0][0]
    assert (d.kind, d.state) == ("mla_attention", declare.NATIVE) and d.reason


def test_qwen35_like_plan_declares_no_native_layer():
    linear = SimpleNamespace(conv1d=1, A_log=1)
    layer = SimpleNamespace(linear_attn=linear, mlp=_mlp())
    plan = plan_build.build_plan(_lm(layer), {"layer_types": ["linear_attention"]})
    declared = _declare("qwen3_5", plan)
    assert _states(declared) == {
        ("attention", "gated_delta"): declare.SERVED,
        ("mlp", "swiglu_dense"): declare.SERVED,
        ("kv", "recurrent_state"): declare.SERVED,
    }


def test_flash_next_like_unplannable_layers_are_served_not_counted_as_fallbacks():
    layer = SimpleNamespace(
        mlp=SimpleNamespace(switch_mlp=1, gate=1), self_attn=SimpleNamespace()
    )
    plan = plan_build.build_plan(_lm(layer), {"n_routed_experts": 8})
    declared = _declare("flash_next", plan)
    assert declare.NATIVE not in _states(declared).values(), _states(declared)


def test_a_bind_that_did_not_produce_a_block_is_native_not_block():
    layer = SimpleNamespace(self_attn=_attn(), mlp=_mlp())
    plan = plan_build.build_plan(_lm(layer), {})
    refused = BoundBlocks((BoundLayer(0, attention=None, mlp=object()),))
    states = _states(_declare("generic", plan, bound=refused))
    assert states[("attention", "plain_gqa")] == declare.NATIVE
    assert states[("mlp", "swiglu_dense")] == declare.BLOCK


def test_dense_layer_runs_every_executable_kind_so_a_qk_norm_text_model_is_not_a_fallback():
    pytest.importorskip("mlx.core")
    from yunshu_engine.round_driver import dense

    layer = SimpleNamespace(self_attn=_attn(q_norm=1, k_norm=1), mlp=_mlp())
    plan = plan_build.build_plan(_lm(layer), {})
    runs = {
        (b, c.kind)
        for s in plan.layers
        for b, c in s.blocks()
        if b != "kv" and dense._executable(b, c.kind)
    }
    states = _states(_declare("dense", plan, binds=runs))
    assert states[("attention", "qk_norm_gqa")] == declare.BLOCK
    assert states[("mlp", "swiglu_dense")] == declare.BLOCK
