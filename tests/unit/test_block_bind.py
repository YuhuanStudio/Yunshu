"""MODM A0: the per-layer bind point instantiates the plan's listed blocks on the layers' own modules."""

from types import SimpleNamespace

import pytest

from yunshu_engine import fallbacks
from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
from yunshu_engine.blocks import bind, registry
from yunshu_engine.round_driver.composed import ComposedLayer


class FakeAttention:
    kind = "plain_gqa"

    def __init__(self, module, index):
        self.module, self.index = module, index

    @classmethod
    def bind(cls, module, cfg=None, index=0):
        if getattr(module, "bad", False):
            raise ValueError("cannot bind")
        return cls(module, index)


class FakeMLP:
    kind = "swiglu_dense"

    def __init__(self, module, index):
        self.module, self.index = module, index

    @classmethod
    def bind(cls, module, cfg=None, index=0):
        return cls(module, index)


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    for key in registry.MODULES:
        registry.get(
            *key
        )  # a module imported under the stand-in would register there and nowhere else
    monkeypatch.setattr(
        registry,
        "_BLOCKS",
        {("attention", "plain_gqa"): FakeAttention, ("mlp", "swiglu_dense"): FakeMLP},
    )
    fallbacks.reset()
    yield
    fallbacks.reset()


def _layers(n=2):
    return [
        SimpleNamespace(self_attn=SimpleNamespace(i=i), mlp=SimpleNamespace(i=i))
        for i in range(n)
    ]


def _plan(n=2, attention="plain_gqa", unsupported=""):
    return LayerPlan(
        layers=tuple(
            LayerSpec(
                index=i,
                attention=BlockChoice(attention, unsupported=unsupported),
                mlp=BlockChoice("swiglu_dense"),
                kv=BlockChoice("slot_ragged"),
            )
            for i in range(n)
        )
    )


def test_listed_blocks_bind_to_each_layers_own_module():
    layers = _layers()
    got = bind.bind_plan(
        layers,
        _plan(),
        {},
        frozenset({("attention", "plain_gqa"), ("mlp", "swiglu_dense")}),
    )
    assert (
        got.attention(1).module is layers[1].self_attn and got.attention(1).index == 1
    )
    assert got.mlp(0).module is layers[0].mlp
    assert got.engaged() == {"attention:plain_gqa": 2, "mlp:swiglu_dense": 2}
    assert not fallbacks.counts()


def test_an_unlisted_block_stays_the_modules_own_forward():
    got = bind.bind_plan(_layers(), _plan(), {}, frozenset({("mlp", "swiglu_dense")}))
    assert got.attention(0) is None and got.mlp(0) is not None
    assert bind.bind_plan(_layers(), _plan(), {}, frozenset()).engaged() == {}


def test_a_listed_block_that_cannot_run_is_counted_not_silent():
    got = bind.bind_plan(
        _layers(),
        _plan(unsupported="attention has sinks"),
        {},
        frozenset({("attention", "plain_gqa")}),
    )
    assert got.attention(0) is None
    assert fallbacks.counts()["plan_bind_failed"]["count"] == 2
    fallbacks.reset()
    got = bind.bind_plan(
        _layers(),
        _plan(attention="mla_attention"),
        {},
        frozenset({("attention", "mla_attention")}),
    )  # no executable block registered for it
    assert got.attention(0) is None and "plan_bind_failed" in fallbacks.counts()
    fallbacks.reset()
    layers = _layers()
    layers[0].self_attn.bad = True
    got = bind.bind_plan(layers, _plan(), {}, frozenset({("attention", "plain_gqa")}))
    assert got.attention(0) is None and got.attention(1) is not None
    assert "cannot bind" in fallbacks.counts()["plan_bind_failed"]["first"]


def test_composed_layer_binds_what_its_adapter_lists(monkeypatch):
    layers = _layers()
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=layers), args=SimpleNamespace(hidden_size=8)
    )
    from yunshu_engine.arch import plan_build

    monkeypatch.setattr(plan_build, "build_plan", lambda lm, cfg=None: _plan())
    from yunshu_engine.blocks import native

    monkeypatch.setattr(
        native, "install", lambda layers, bound: None
    )  # fake layers are not nn.Modules
    base = FamilyAdapter(
        "bindtest",
        "generic",
        lambda lm: None,
        Stages(decode_set=lambda *a: None, prefill=lambda *a, **k: None),
        binds=frozenset({("attention", "plain_gqa")}),
    )
    layer = ComposedLayer(base, lm)
    assert layer.bound.engaged() == {"attention:plain_gqa": 2}
    none = ComposedLayer(
        FamilyAdapter(
            "nobinds",
            "generic",
            lambda lm: None,
            Stages(decode_set=lambda *a: None, prefill=lambda *a, **k: None),
        ),
        lm,
    )
    assert none.bound.engaged() == {}
