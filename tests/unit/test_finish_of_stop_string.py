"""A stop-string hit is logged as ``stop``, not as no reason (B-253)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_gateway.x_yunshu import finish_of


def test_a_stop_string_hit_reads_as_stop():
    assert (
        finish_of(SimpleNamespace(stop_string_hit=True, finish_reason=None)) == "stop"
    )
    assert finish_of(
        SimpleNamespace(stop_string_hit=False, finish_reason="length")
    ) == ("length")
    assert finish_of(None) is None
