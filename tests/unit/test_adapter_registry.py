"""The adapter registry: the four FamilyAdapter objects, selected in the same order as the layer registry."""

from __future__ import annotations

import pytest

from yunshu_engine.arch import registry

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import TinyLM  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_adapters_are_the_four_families_in_selection_order():
    assert [a.name for a in registry.adapters()] == [
        "flash_next",
        "qwen3_5",
        "dense",
        "generic",
    ]


def test_exactly_one_adapter_is_exclusive():
    exclusive = [a.name for a in registry.adapters() if a.exclusive]
    assert exclusive == ["flash_next"]


def test_select_adapter_is_the_first_matching_probe_in_order():
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from scripts.research.phaseb_verify import tiny_config

    from tests.support.round_driver_flashnext_support import make_tiny

    flash_lm, _head = make_tiny()
    for lm in (TinyLM(), LanguageModel(tiny_config()), flash_lm):
        first = next(a for a in registry.adapters() if a.probe(lm))
        assert registry.select_adapter(lm) is first
    assert registry.select_adapter(LanguageModel(tiny_config())).name == "qwen3_5"
    assert registry.select_adapter(flash_lm).name == "flash_next"


def test_adapter_by_name_and_unknown_name_raises():
    assert registry.adapter("qwen3_5").name == "qwen3_5"
    with pytest.raises(KeyError):
        registry.adapter("nope")
