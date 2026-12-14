"""A lone row may draft up to the layer's solo width; with several rows the default width stays."""

from types import SimpleNamespace

from yunshu_engine.round_driver.allocate import CostCurve
from yunshu_engine.round_driver.driver import RoundDriver


def _driver(rows: int, solo: int):
    curve = CostCurve({1: 10.0, 2: 10.5, 4: 11.0, 8: 12.0, 16: 14.0})
    return SimpleNamespace(
        batch=SimpleNamespace(rows=[object()] * rows),
        max_draft=1,
        solo_draft=solo,
        _cost_curve=lambda n, m=None: curve,
        _verify_mode=lambda n: None,
        chain_ms=0.0,
        _probe_depth=lambda *a: None,
    )


def _row():
    return SimpleNamespace(
        req=SimpleNamespace(max_tokens=1000), generated=10, rates=[0.9, 0.9, 0.9]
    )


def test_a_lone_row_drafts_past_the_default_width():
    assert RoundDriver._depths(_driver(1, 3), [_row()]) == [3]


def test_several_rows_keep_the_default_width():
    assert RoundDriver._depths(_driver(4, 3), [_row() for _ in range(4)]) == [1] * 4


def test_no_solo_declaration_keeps_the_default_width():
    assert RoundDriver._depths(_driver(1, 0), [_row()]) == [1]


def test_a_lone_row_prices_steps_on_its_own_curve():
    driver = SimpleNamespace(_costs={})
    lone = RoundDriver._cost_curve(driver, 1)
    several = RoundDriver._cost_curve(driver, 4)
    assert lone is not several
    assert RoundDriver._cost_curve(driver, 2) is several
    assert RoundDriver._cost_curve(driver, 8) is several
