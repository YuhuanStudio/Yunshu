"""The round driver's layers are the adapter registry's adapters (family adapters live in their arch packages)."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("mlx_vlm")

from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.round_driver import layer as layer_mod  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402


def test_the_registry_keeps_the_old_selection_order() -> None:
    names = [a.name for a in registry.adapters()]
    assert names == ["flash_next", "qwen3_5", "dense", "generic"]
    assert [a.name for a in registry.adapters() if a.exclusive] == ["flash_next"]


def test_every_adapter_resolves_and_the_registry_lists_them_in_order() -> None:
    adapters = registry.adapters()
    resolved = tuple(
        importlib.import_module(f"yunshu_engine.arch.{n}.adapter").ADAPTER
        for n in registry.ADAPTER_ORDER
    )
    assert adapters == resolved
    assert [a.name for a in resolved] == ["flash_next", "qwen3_5", "dense", "generic"]
    assert all(registry.adapter(a.name) is a for a in resolved)


def test_the_family_adapters_live_in_their_arch_packages() -> None:
    assert registry.adapter("flash_next").arch == "qwen4"
    assert registry.adapter("qwen3_5").arch == "qwen35"
    for name in ("flash_next", "qwen3_5"):
        a = registry.adapter(name)
        mod = importlib.import_module(f"yunshu_engine.arch.{a.arch}.adapter")
        assert mod.ADAPTER is a
    assert not hasattr(layer_mod, "FlashNextLayer")
    assert not hasattr(layer_mod, "PackedLayer")


def test_the_generic_layer_refuses_a_model_an_exclusive_layer_serves() -> None:
    from types import SimpleNamespace

    # the exclusive adapter's own probe claims this one (the engine's Flash-Next text config)
    flash = type("LanguageModel", (), {"__module__": "mlx_vlm.models.qwen4_exp.language"})()
    assert registry.adapter("flash_next").probe(flash)
    layer = ComposedLayer(registry.adapter("generic"), flash)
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
    for rel in ("qwen35/adapter.py", "qwen4/adapter.py"):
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
    for rel in ("qwen35/adapter.py", "qwen4/adapter.py"):
        tree = ast.parse((root / rel).read_text())
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.ImportFrom)
                and n.module
                and n.module.startswith("yunshu_engine")
            ):
                importlib.import_module(n.module)
