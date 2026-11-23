"""The Qwen3.5 ``FamilyAdapter`` gives the same answers as ``PackedLayer`` (MODM M-1, CPU tiny model)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen35 import adapter as q35_adapter  # noqa: E402
from yunshu_engine.arch.qwen35.layer import PackedLayer  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import Drafters  # noqa: E402

ADAPTER = q35_adapter.ADAPTER


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.fixture(scope="module")
def packed_lm():
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from scripts.research.phaseb_verify import tiny_config

    return LanguageModel(tiny_config())


def test_adapter_declares_the_packed_layer_identity():
    assert ADAPTER.name == "qwen3_5"
    assert ADAPTER.name == PackedLayer.name
    assert ADAPTER.arch == "qwen35"
    assert ADAPTER.aligned_spans is True
    assert ADAPTER.aligned_spans is PackedLayer.aligned_spans
    assert ADAPTER.scoring_span is None
    assert ADAPTER.exclusive is False
    assert ADAPTER.init is None


def test_adapter_caps_equal_the_packed_layer_caps():
    assert ADAPTER.caps == PackedLayer.caps


def test_probe_agrees_with_packed_supports(packed_lm):
    assert bool(ADAPTER.probe(packed_lm)) == bool(PackedLayer.supports(packed_lm))
    assert bool(ADAPTER.probe(object())) == bool(PackedLayer.supports(object()))


def test_composed_layer_reports_the_same_flags(packed_lm):
    old = PackedLayer(packed_lm)
    new = ComposedLayer(ADAPTER, packed_lm)
    assert new.name == old.name
    assert new.aligned_spans == old.aligned_spans
    assert new.scoring_span == old.scoring_span
    assert new.caps == old.caps


def test_logits_stage_matches_the_packed_layer(packed_lm):
    mx.random.seed(3)
    hidden = mx.random.normal((5, packed_lm.args.hidden_size)).astype(mx.bfloat16)
    old = PackedLayer(packed_lm).logits(hidden)
    new = ComposedLayer(ADAPTER, packed_lm).logits(hidden)
    assert mx.array_equal(old, new).item()


def test_drafters_stage_matches_the_packed_layer(packed_lm):
    kw = {
        "drafter": None,
        "dflash_drafter": None,
        "plain_verify": False,
        "kv_format": "bf16",
    }
    old = PackedLayer(packed_lm).drafters(packed_lm, **kw)
    new = ComposedLayer(ADAPTER, packed_lm).drafters(packed_lm, **kw)
    assert isinstance(new, Drafters)
    assert new.max_draft == old.max_draft
    assert new.head is None and old.head is None
    assert new.dflash is None and old.dflash is None


def test_clear_verify_state_runs_without_error(packed_lm):
    ComposedLayer(ADAPTER, packed_lm).clear_verify_state()
