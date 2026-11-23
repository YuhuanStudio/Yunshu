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
