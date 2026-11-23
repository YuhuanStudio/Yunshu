"""The four family adapters keep the identity fields the old layer classes had (the classes are deleted; the cutover
refequiv on 27B, Flash-Next and gemma4 is the behavioural proof)."""

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import SCORING_SPAN  # noqa: E402

EXPECTED = {
    "flash_next": dict(aligned_spans=False, scoring_span=None, exclusive=True),
    "qwen3_5": dict(aligned_spans=True, scoring_span=None, exclusive=False),
    "dense": dict(aligned_spans=False, scoring_span=SCORING_SPAN, exclusive=False),
    "generic": dict(aligned_spans=False, scoring_span=SCORING_SPAN, exclusive=False),
}


@pytest.mark.parametrize("name", list(EXPECTED))
def test_adapter_fields(name):
    adapter = registry.adapter(name)
    for field, value in EXPECTED[name].items():
        assert getattr(adapter, field) == value, field
    layer = ComposedLayer(adapter, "LM")
    assert layer.name == adapter.name == name
    assert layer.caps == adapter.caps
    assert layer.aligned_spans == adapter.aligned_spans
    assert layer.scoring_span == adapter.scoring_span


def test_only_flash_next_is_exclusive():
    assert [a.name for a in registry.adapters() if a.exclusive] == ["flash_next"]


def test_generic_is_the_last_fallback():
    assert registry.adapters()[-1].name == "generic"
    assert registry.adapters()[-1].probe(object()) is True
