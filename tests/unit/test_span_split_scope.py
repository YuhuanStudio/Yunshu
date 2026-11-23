"""The plan-derived split bit: scoped, nestable, never leaks (MODM M-9 interface)."""

import pytest

from yunshu_engine.blocks import span


def test_default_off_scoped_on_and_restored():
    assert span.split_active() is False
    with span.split_scope(True):
        assert span.split_active() is True
        with span.split_scope(False):
            assert span.split_active() is False
        assert span.split_active() is True
    assert span.split_active() is False


def test_an_exception_does_not_leak_the_scope():
    with pytest.raises(RuntimeError):
        with span.split_scope(True):
            raise RuntimeError("x")
    assert span.split_active() is False


def test_segment_carries_the_bit_default_off():
    assert "split" in span.Segment.__dataclass_fields__
    assert span.Segment.__dataclass_fields__["split"].default is False
