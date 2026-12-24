"""The shared picture layer: a bounded buffer cache while a step runs, emptied between steps, the peak in the log."""

import logging

import pytest

from yunshu_engine import image_engine as ie


def test_every_step_runs_under_the_cache_limit_and_gives_it_back(monkeypatch, caplog):
    limits, cleared = [], []
    monkeypatch.setattr(ie.mx, "set_cache_limit", lambda n: limits.append(n) or 7)
    monkeypatch.setattr(ie.mx, "clear_cache", lambda: cleared.append(1))

    def steps():
        yield 0
        yield 1
        return "picture"

    gen = ie.picture_steps(steps())
    with caplog.at_level(logging.INFO, logger=ie.__name__):
        assert [next(gen), next(gen)] == [0, 1]
        with pytest.raises(StopIteration) as stop:
            next(gen)
    assert stop.value.value == "picture"
    assert limits == [ie.PICTURE_CACHE_LIMIT, 7] * 3
    assert len(cleared) == 3
    assert "picture: MLX peak" in caplog.text


def test_a_cancelled_picture_closes_its_steps(monkeypatch):
    closed = []

    def steps():
        try:
            yield 0
            yield 1
        finally:
            closed.append(1)

    gen = ie.picture_steps(steps())
    next(gen)
    gen.close()
    assert closed == [1]
