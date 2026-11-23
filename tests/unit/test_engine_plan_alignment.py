"""Engine._checked_prefill_alignment returns the plan's alignment (MODM M-9 step 2): never above the installed kernels."""

from types import SimpleNamespace

import pytest

from yunshu_engine import fallbacks
from yunshu_engine.arch import plan_build
from yunshu_engine.engine import Engine


@pytest.fixture(autouse=True)
def _clean():
    fallbacks.reset()
    yield
    fallbacks.reset()


def _run(monkeypatch, installed, derived=None, raises=False):
    def fake(lm, cfg=None, split_installed=False):
        assert split_installed is installed
        if raises:
            raise RuntimeError("probe walk failed")
        return SimpleNamespace(summary=lambda: "plan", layers=()), derived

    monkeypatch.setattr(plan_build, "plan_for_engine", fake)
    monkeypatch.setattr(plan_build, "log_plan", lambda plan, logger: None)
    fake_engine = SimpleNamespace(
        _model=SimpleNamespace(language_model=object()), _split_prefill=installed
    )
    return Engine._checked_prefill_alignment(fake_engine)


def test_the_plan_value_is_returned_when_it_agrees(monkeypatch):
    assert _run(monkeypatch, True, 64) == 64
    assert "plan_alignment_mismatch" not in fallbacks.counts()


def test_a_plan_that_covers_less_wins_and_is_counted(monkeypatch):
    assert _run(monkeypatch, True, 0) == 0
    assert "plan_alignment_mismatch" in fallbacks.counts()


def test_no_installed_kernels_is_zero(monkeypatch):
    assert _run(monkeypatch, False, 0) == 0


def test_an_unwalkable_model_keeps_the_installed_value(monkeypatch):
    assert _run(monkeypatch, True, raises=True) == 64
    assert "plan_build_failed" in fallbacks.counts()
