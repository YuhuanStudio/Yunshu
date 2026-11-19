"""The round driver's layers come from the formats table ``layers`` (family layers live in their arch packages)."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("mlx_vlm")

from yunshu_engine.arch import formats  # noqa: E402
from yunshu_engine.round_driver import layer as layer_mod  # noqa: E402


def test_the_table_keeps_the_old_selection_order() -> None:
    names = [name for _, name in formats.table("layers")["order"]]
    assert names == ["FlashNextLayer", "PackedLayer", "DenseLayer", "GenericLayer"]
    assert [n for _, n in formats.table("layers")["default"]] == ["FlashNextLayer"]
    assert [n for _, n in formats.table("layers")["fallback"]] == ["PackedLayer"]


def test_every_entry_resolves_and_the_registry_lists_them_in_order() -> None:
    table = formats.table("layers")
    resolved = tuple(getattr(importlib.import_module(m), n) for m, n in table["order"])
    assert layer_mod.REGISTRY.layers == resolved
    assert [c.__name__ for c in resolved] == [
        "FlashNextLayer",
        "PackedLayer",
        "DenseLayer",
        "GenericLayer",
    ]


def test_the_family_layers_live_in_their_arch_packages() -> None:
    from yunshu_engine.arch.qwen4.layer import FlashNextLayer
    from yunshu_engine.arch.qwen35.layer import PackedLayer

    assert FlashNextLayer.__module__ == "yunshu_engine.arch.qwen4.layer"
    assert PackedLayer.__module__ == "yunshu_engine.arch.qwen35.layer"
    assert not hasattr(layer_mod, "FlashNextLayer")
    assert not hasattr(layer_mod, "PackedLayer")


def test_the_generic_layer_refuses_a_model_a_default_layer_serves(monkeypatch) -> None:
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen4 import flashnext

    flash = SimpleNamespace(args=SimpleNamespace(model_type="qwen4"))
    monkeypatch.setattr(flashnext, "is_flash_next", lambda m: m is flash)
    layer = layer_mod.GenericLayer(flash)
    with pytest.raises(ValueError, match="takes no drafter and no Flash-Next model"):
        layer.drafters(
            flash,
            drafter=None,
            dflash_drafter=None,
            plain_verify=False,
            kv_format="bf16",
        )


def test_the_moved_layers_import_by_absolute_path() -> None:
    """Their lazy imports used to be relative to round_driver; a relative one would resolve inside arch."""
    import ast
    from pathlib import Path

    root = Path(layer_mod.__file__).resolve().parents[1] / "arch"
    for rel in ("qwen35/layer.py", "qwen4/layer.py"):
        tree = ast.parse((root / rel).read_text())
        relative = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.level
        ]
        assert not relative, (rel, relative)


def test_every_lazy_import_of_the_moved_layers_resolves() -> None:
    import ast
    from pathlib import Path

    root = Path(layer_mod.__file__).resolve().parents[1] / "arch"
    for rel in ("qwen35/layer.py", "qwen4/layer.py"):
        tree = ast.parse((root / rel).read_text())
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.ImportFrom)
                and n.module
                and n.module.startswith("yunshu_engine")
            ):
                importlib.import_module(n.module)
