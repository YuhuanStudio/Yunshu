"""PatchSet must not keep a patched model instance alive (a model swap has to free the weights)."""

import gc
import weakref

from yunshu_engine.kernels.patching import PatchSet


class _Model:
    pass


def test_an_instance_patch_does_not_keep_the_instance_alive():
    ps = PatchSet()
    m = _Model()
    ref = weakref.ref(m)
    ps.setattr(m, "f", lambda: 1)
    del m
    gc.collect()
    assert ref() is None
    ps.restore()  # a dead target is skipped
    assert len(ps) == 0


def test_a_live_instance_patch_is_still_restored_and_class_patches_too():
    ps = PatchSet()
    m = _Model()
    m.f = "old"
    ps.setattr(m, "f", "new")
    ps.setattr(_Model, "g", 5)
    assert m.f == "new" and _Model.g == 5
    ps.restore()
    assert m.f == "old" and not hasattr(_Model, "g")


class _Lm:
    def __call__(self):
        return "orig"


def test_an_old_value_that_is_a_bound_method_of_the_instance_does_not_pin_it():
    ps = PatchSet()
    m = _Lm()
    m.f = (
        m.__call__
    )  # an earlier patch left a bound method of the instance in its __dict__
    ref = weakref.ref(m)
    ps.setattr(m, "f", lambda: 2)
    del m
    gc.collect()
    assert ref() is None


def _closure_over(obj):
    return lambda: obj


def test_an_old_closure_over_the_instance_does_not_pin_it_and_restores_while_alive():
    ps = PatchSet()
    m = _Lm()
    old = m.f = _closure_over(m)
    ps.setattr(m, "f", lambda: 2)
    ps.restore()
    assert m.f is old
    m.f = _closure_over(m)
    ps.setattr(m, "f", lambda: 3)
    ref = weakref.ref(m)
    del m, old
    gc.collect()
    assert ref() is None


def test_dead_records_are_pruned_on_the_next_setattr():
    ps = PatchSet()
    m = _Lm()
    ps.setattr(m, "f", 1)
    del m
    gc.collect()
    ps.setattr(_Lm, "g", 1)
    try:
        assert len(ps) == 1
    finally:
        ps.restore()
