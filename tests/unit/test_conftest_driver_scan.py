"""The autouse fixtures find every loaded copy of fullcmp_run.py without scanning the whole heap."""

import gc
import importlib.util
import sys
import types

from tests.support.harness_path import harness_path
from tests.unit import conftest as cf

DRIVER = harness_path() / "fullcmp_run.py"


def _gc_scan():
    return [
        o
        for o in gc.get_objects()
        if issubclass(type(o), types.ModuleType)
        # the module's own dict: torch._classes' namespace modules answer any attribute with a RuntimeError
        and str(
            types.ModuleType.__getattribute__(o, "__dict__").get("__file__", "")
        ).endswith("fullcmp_run.py")
    ]


def _every_lookup():
    """The lookup of every conftest instance in this process (pytest loads the suite's conftest under one name, this file imports it under
    another: each instance patched module_from_spec and tracks the copies built after its own import, so the answer depends on test order
    unless the instances are unioned)."""
    found = {}
    for name, m in list(sys.modules.items()):
        if name.split(".")[-1] != "conftest":
            continue
        fn = getattr(m, "_loaded_driver_modules", None)
        if callable(fn):
            for o in fn():
                found[id(o)] = o
    for o in cf._loaded_driver_modules():
        found[id(o)] = o
    return list(found.values())


def test_copy_outside_sys_modules_is_found_and_matches_the_heap_scan():
    if not DRIVER.exists():
        import pytest

        pytest.skip("no fullcmp_run.py in this tree")
    spec = importlib.util.spec_from_file_location("fullcmp_copy_unit", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    assert "fullcmp_copy_unit" not in sys.modules
    gc.collect()  # a copy a finished test dropped into a cycle is no longer alive for either side
    got = _every_lookup()
    assert any(m is mod for m in got)
    extra = [m for m in _gc_scan() if id(m) not in {id(g) for g in got}]
    assert not extra, [
        (m.__name__, getattr(m, "__spec__", None), m.__dict__.get("__loader__"))
        for m in extra
    ]


def test_lookup_does_not_walk_the_heap(monkeypatch):
    """Structural, not timed: the lookup never calls gc.get_objects (a wall-clock ratio against the scan flaked with heap size and load)."""

    def boom(*a, **k):
        raise AssertionError("the driver lookup walked the heap")

    monkeypatch.setattr(gc, "get_objects", boom)
    cf._loaded_driver_modules()


def test_heap_scan_survives_torch_classes_namespace_modules():
    """torch.classes' lazy namespace modules (``_PATCHES`` ...) answer ANY attribute with a RuntimeError once some earlier test on the worker imported torch."""
    import pytest

    torch = pytest.importorskip("torch")
    ns = torch.classes._PATCHES  # a namespace module the heap now holds
    with pytest.raises(RuntimeError):
        _ = ns.__file__
    assert isinstance(_gc_scan(), list)


def test_heap_scan_does_not_inspect_objects_pretending_to_be_modules(monkeypatch):
    class ForeignLibrary:
        # cffi's sounddevice library claims ModuleType, but fetching its dict
        # resolves every C symbol (including Windows-only PaWasapi_IsLoopback).
        __class__ = types.ModuleType

        @property
        def __dict__(self):
            raise AssertionError("foreign symbols were resolved")

    library = ForeignLibrary()
    assert isinstance(library, types.ModuleType)
    monkeypatch.setattr(gc, "get_objects", lambda: [library])
    assert _gc_scan() == []
