"""Mutation-survivor kills for the SSE frame decoder (MUTATION_1126)."""

from __future__ import annotations

from yunshu_gateway.wire.sse_frames import SSEFramer


def test_multi_data_lines_are_joined_with_a_newline():
    (frame,) = SSEFramer().feed(b"data: a\ndata: b\n\n")
    assert frame.data == "a\nb"


def test_only_one_space_after_the_colon_is_dropped():
    (frame,) = SSEFramer().feed(b"data:  x\n\n")
    assert frame.data == " x"
    (frame,) = SSEFramer().feed(b"data:y\n\n")
    assert frame.data == "y"


def test_event_name_is_the_last_event_line():
    (frame,) = SSEFramer().feed(b"event: a\nevent: b\ndata: 1\n\n")
    assert frame.event == "b"
