"""The lower bound of every numeric setting is enforced: the minimum itself is accepted, a value below it is refused with the setting's name.
This is the test the `setting:<NAME>=min` coverage items point at (YUNSHU_DRAFT_BITS, YUNSHU_NEXT_TURN_DELAY_S, YUNSHU_PLE_ROW_CACHE and every
other setting with a minimum)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_engine import settings  # noqa: E402

BOUNDED = sorted(
    n
    for n, s in settings.REGISTRY.items()
    if s.minimum is not None and s.type in ("int", "float")
)


@pytest.fixture(autouse=True)
def _clean():
    settings.clear_overrides()
    yield
    settings.clear_overrides()


def test_the_min_coverage_items_are_among_the_bounded_settings():
    for name in (
        "YUNSHU_DRAFT_BITS",
        "YUNSHU_NEXT_TURN_DELAY_S",
        "YUNSHU_PLE_ROW_CACHE",
    ):
        assert name in BOUNDED, name


@pytest.mark.parametrize("name", BOUNDED)
def test_the_minimum_is_accepted_and_a_value_below_it_is_refused(name):
    s = settings.REGISTRY[name]
    low = s.minimum
    settings.set_override(name, low)
    assert float(settings.get(name)) == float(low)
    below = low - 1 if s.type == "int" else low - 0.01
    settings.set_override(name, below)
    with pytest.raises(settings.SettingError, match=name):
        settings.get(name)
