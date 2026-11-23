"""The Flash-Next FamilyAdapter (MODM M-1 A2b): its data and stages equal the old ``FlashNextLayer`` methods.

The old class stays untouched until the cutover; these tests pin the new adapter to it on the tiny Flash-Next
fixture the round-driver registry test uses."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.adapter import FamilyAdapter  # noqa: E402
from yunshu_engine.arch.formats import layers as formats_layers  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4.adapter import ADAPTER  # noqa: E402
from yunshu_engine.arch.qwen4.layer import FlashNextLayer  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.fixture(scope="module")
def flash_lm():
    from tests.unit.test_round_driver_flashnext import make_tiny

    lm, _head = make_tiny()
    return lm


def test_adapter_is_a_family_adapter_with_the_flash_next_data() -> None:
    assert isinstance(ADAPTER, FamilyAdapter)
    assert ADAPTER.name == "flash_next"
    assert ADAPTER.arch == "qwen4"
    assert ADAPTER.probe is flashnext.is_flash_next
    assert ADAPTER.init is None
    assert ADAPTER.aligned_spans is False
    assert ADAPTER.scoring_span is None


def test_exclusive_is_true_and_agrees_with_the_generic_refusal_table() -> None:
    # the generic layer refuses a model claimed by an exclusive layer; the formats table names FlashNextLayer
    assert ADAPTER.exclusive is True
    assert ("yunshu_engine.arch.qwen4.layer", "FlashNextLayer") in formats_layers.TABLE[
        "exclusive"
    ]


def test_caps_match_the_old_layer() -> None:
    assert ADAPTER.caps == FlashNextLayer.caps


def test_probe_matches_the_old_supports(flash_lm) -> None:
    assert ADAPTER.probe(flash_lm) is FlashNextLayer.supports(flash_lm) is True


def test_every_stage_is_wired(flash_lm) -> None:
    stages = ADAPTER.stages
    for name in (
        "logits",
        "drafters",
        "decode_set",
        "prefill",
        "decode_caches",
        "clear_verify_state",
        "ple_prefetch",
    ):
        assert getattr(stages, name) is not None, name


def test_ple_prefetch_matches_the_old_method_without_ple(flash_lm) -> None:
    old = FlashNextLayer(flash_lm).ple_prefetch(flash_lm)
    new = ComposedLayer(ADAPTER, flash_lm).ple_prefetch(flash_lm)
    assert old is None
    assert new is old
