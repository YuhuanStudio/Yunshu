"""``module_cache``: what is computed for an object lives on it, and no other object reads it."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import module_cache


def test_a_value_is_read_back_from_its_own_object_only():
    a, b = SimpleNamespace(), SimpleNamespace()
    assert module_cache.get(a, "_slot") is None
    assert module_cache.put(a, "_slot", 3) == 3
    assert module_cache.get(a, "_slot") == 3
    b.__dict__.update(a.__dict__)  # what ``dflash_fast._copy_with`` does
    assert module_cache.get(b, "_slot") is None


def test_drop_reaches_every_module_of_a_model():
    child = SimpleNamespace()
    model = SimpleNamespace(modules=lambda: [child])
    for obj in (model, child):
        module_cache.put(obj, "_slot", 1)
    module_cache.drop(model, "_slot")
    assert module_cache.get(model, "_slot") is None
    assert module_cache.get(child, "_slot") is None


def test_a_token_is_stable_for_its_object_and_new_for_any_other():
    a, b = SimpleNamespace(), SimpleNamespace()
    first = module_cache.token(a)
    assert module_cache.token(a) == first != module_cache.token(b)
    b.__dict__.update(a.__dict__)
    assert module_cache.token(b) != first
