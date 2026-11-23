from __future__ import annotations

import dataclasses

from yunshu_engine.blocks.protocol import (
    AttentionBlock,
    Invariance,
    KVSpec,
    MLPBlock,
    conforms,
)


class FakeAttn:
    kind = "fake_attn"
    invariance = Invariance(split_invariant=True)

    @classmethod
    def bind(cls, module, cfg):
        return cls()

    def __call__(self, x, spans, lane, cache):
        return x

    def kv_spec(self):
        return KVSpec(kind="fake_attn", n_kv_heads=1, head_dim=8)


class FakeMLP:
    kind = "fake_mlp"
    invariance = Invariance(split_invariant=False)

    @classmethod
    def bind(cls, module, cfg):
        return cls()

    def __call__(self, x2d, spans, lane):
        return x2d


def test_conformant_attention_block_has_no_problems():
    assert conforms(FakeAttn) == []


def test_conformant_mlp_block_has_no_problems():
    assert conforms(FakeMLP) == []


def test_missing_kind_is_named():
    cls = type("NoKind", (FakeMLP,), {"kind": None})
    assert conforms(cls) == ["kind: missing or not a str"]


def test_missing_invariance_is_named():
    cls = type("NoInv", (FakeAttn,), {"invariance": "yes"})
    assert conforms(cls) == ["invariance: missing or not an Invariance"]


def test_missing_bind_is_named():
    cls = type("NoBind", (FakeMLP,), {"bind": None})
    assert conforms(cls) == ["bind: missing or not callable"]


def test_missing_call_is_named():
    cls = type("NoCall", (FakeMLP,), {"__call__": None})
    assert conforms(cls) == ["__call__: missing"]


def test_missing_kv_spec_is_named_for_attention_only():
    cls = type("NoKV", (FakeAttn,), {"kv_spec": None})
    assert conforms(cls) == ["kv_spec: missing"]


def test_mlp_without_kv_spec_is_conformant():
    assert "kv_spec: missing" not in conforms(FakeMLP)


def test_protocols_are_importable_and_runtime_checkable():
    assert isinstance(FakeAttn(), AttentionBlock)
    assert isinstance(FakeMLP(), MLPBlock)


def test_kvspec_and_invariance_frozen_and_hashable():
    spec = KVSpec(kind="x", n_kv_heads=2, head_dim=4)
    inv = Invariance(split_invariant=True, needs=("fused_sdpa",))
    assert hash(spec) == hash(KVSpec(kind="x", n_kv_heads=2, head_dim=4))
    assert hash(inv) == hash(Invariance(split_invariant=True, needs=("fused_sdpa",)))
    for obj, field in ((spec, "kind"), (inv, "split_invariant")):
        try:
            setattr(obj, field, None)
        except dataclasses.FrozenInstanceError:
            continue
        raise AssertionError(f"{type(obj).__name__}.{field} is not frozen")


def test_invariance_default_alignment_is_64():
    assert Invariance(split_invariant=True).alignment == 64
