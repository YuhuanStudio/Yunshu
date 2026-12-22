"""Thinker audio placeholders follow frontend and convolution geometry."""

import pytest

from yunshu_engine.arch.fish_omni.audio_layout import audio_token_count


@pytest.mark.parametrize("seconds", [1, 2, 8, 60])
def test_full_second_audio_blocks_have_thirteen_slots(seconds):
    assert audio_token_count(seconds * 16000) == seconds * 13


def test_empty_and_partial_audio():
    assert audio_token_count(0) == 0
    assert audio_token_count(1) == 1
    assert audio_token_count(640) == 1
    assert audio_token_count(641) == 1
    with pytest.raises(ValueError):
        audio_token_count(-1)
