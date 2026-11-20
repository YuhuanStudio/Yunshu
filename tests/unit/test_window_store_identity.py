"""The DFlash window store lives in blocks.window_store; the arch path re-exports the same objects."""

import importlib
import types

from yunshu_engine.blocks import window_store

OLD = "yunshu_engine.arch.qwen35.dflash_apc_window"


def test_old_path_names_are_the_same_objects():
    old = importlib.import_module(OLD)
    names = [n for n in vars(window_store) if not n.startswith("__")]
    assert "put" in names and "_STATE" in names and "_STORE" in names
    for name in names:
        if isinstance(getattr(window_store, name), types.ModuleType):
            continue
        assert getattr(old, name) is getattr(window_store, name), name


def test_old_path_defines_no_function_or_class_of_its_own():
    old = importlib.import_module(OLD)
    own = [
        n
        for n, obj in vars(old).items()
        if getattr(obj, "__module__", None) == OLD
    ]
    assert own == []
