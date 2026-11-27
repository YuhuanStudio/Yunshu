"""Mutation-survivor kills, round 2 (MUTATION2_1127): SSE frame decoding."""

from __future__ import annotations

from yunshu_engine.sse_frames import SSEFramer


def test_comment_line_without_a_space_keeps_its_first_character():
    frames = SSEFramer().feed(":keepalive\n\n:x\n\n: spaced\n\n")
    assert [f.comments for f in frames] == [["keepalive"], ["x"], ["spaced"]]


def test_scanned_counts_each_fed_byte_plus_the_straddle_byte():
    framer = SSEFramer()
    framer.feed(b"data: a\n\n")
    assert framer.scanned == len(b"data: a\n\n") + 1
    framer.feed(b"data: b")
    assert framer.scanned == len(b"data: a\n\n") + len(b"data: b") + 2
