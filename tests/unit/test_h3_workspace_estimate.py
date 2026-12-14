"""The admission estimate of an H3 video request is computed from the call's own arguments (the route passes `seconds`)."""

import pytest

from yunshu_engine.h3 import engine as h3


def estimate(**params):
    # workspace_bytes does not read the engine instance
    return h3.H3VideoEngine.workspace_bytes(None, "generate_video", params)


def test_a_request_with_only_seconds_has_an_estimate():
    # used to raise "num_frames must be 17 n + 5, got 125": the default frame count was not a legal one
    assert estimate(seconds=5.0, width=768, height=448) >= 31 << 30


def test_defaults_and_explicit_frames_agree_for_the_default_clip():
    assert estimate() == estimate(seconds=5.0) == estimate(num_frames=124)


def test_a_longer_clip_never_needs_less_memory():
    # the estimate has a 31 GB floor (the text-encoder phase), so a short clip may sit exactly on it
    assert estimate(seconds=15) >= estimate(seconds=5)


@pytest.mark.parametrize("frames", [5, 22, 124, 243])
def test_any_legal_frame_count_is_accepted(frames):
    assert estimate(num_frames=frames) > 0
