"""The executable block registry: register checks the protocol, get imports lazily and returns None when absent."""

from typing import ClassVar

import pytest

from yunshu_engine.blocks import registry
from yunshu_engine.blocks.protocol import Invariance, KVSpec


class _Good:
    kind: ClassVar[str] = "unit_test_kind"
    invariance: ClassVar[Invariance] = Invariance(False)

    @classmethod
    def bind(cls, module, cfg, index=0):
        return cls()

    def __call__(self, x, spans, lane, cache):
        return x

    def kv_spec(self):
        return KVSpec("slot_ragged", 1, 64)


def test_register_then_get_then_bind(monkeypatch):
    monkeypatch.setattr(registry, "_BLOCKS", {})
    assert registry.get("attention", "unit_test_kind") is None
    assert registry.register("attention", _Good) is _Good
    assert registry.get("attention", "unit_test_kind") is _Good
    assert isinstance(
        registry.bind("attention", "unit_test_kind", None, None, 3), _Good
    )


def test_register_refuses_a_class_that_breaks_the_protocol():
    class Bad:
        pass

    with pytest.raises(TypeError, match="block protocol"):
        registry.register("attention", Bad)


def test_a_listed_module_that_does_not_exist_yet_is_none(monkeypatch):
    monkeypatch.setattr(registry, "_BLOCKS", {})
    monkeypatch.setitem(
        registry.MODULES, ("attention", "nope"), "yunshu_engine.blocks.not_there_yet"
    )
    assert registry.get("attention", "nope") is None


def test_bind_names_the_missing_kind(monkeypatch):
    monkeypatch.setattr(registry, "_BLOCKS", {})
    with pytest.raises(KeyError, match="no executable attention block"):
        registry.bind("attention", "never_listed", None, None)
