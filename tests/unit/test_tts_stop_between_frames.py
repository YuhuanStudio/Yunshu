"""A reply that is not streamed is stopped between two frames, and an uninterrupted one is left as it was."""

import asyncio
import threading

import pytest

from yunshu_engine import tts_engine


class Model:
    model_type = "fish_drama3"

    def __init__(self):
        self.made = 0

    @property
    def config(self):
        return type("C", (), {"model_type": "fish_drama3"})()

    def _frames(self, n):
        for i in range(n):
            self.made += 1
            yield i


@pytest.fixture(autouse=True)
def _traits(monkeypatch):
    from yunshu_engine.speech_traits import speech_traits

    monkeypatch.setattr(tts_engine, "_traits", lambda m: speech_traits("fish_drama3"))


def test_the_frames_pass_through_and_the_model_is_left_as_it_was():
    model = Model()
    with tts_engine._stops_between_frames(model, threading.Event()):
        assert list(model._frames(5)) == [0, 1, 2, 3, 4]
    assert "_frames" not in vars(model)


def test_no_frame_is_made_after_the_client_left():
    model, gone = Model(), threading.Event()
    with (
        pytest.raises(asyncio.CancelledError),
        tts_engine._stops_between_frames(model, gone),
    ):
        for frame in model._frames(100):
            if frame == 2:
                gone.set()
    assert model.made == 4
    assert "_frames" not in vars(model)


def test_the_real_model_still_has_the_frame_loop():
    drama = pytest.importorskip("mlx_audio.tts.models.fish_drama3.drama3")
    from yunshu_engine.speech_traits import speech_traits

    name = speech_traits("fish_drama3").frame_loop
    assert any(
        callable(getattr(c, name, None))
        for c in vars(drama).values()
        if isinstance(c, type)
    )
