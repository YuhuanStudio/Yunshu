"""The plan's split bit (structure-derived, ``Engine._plan_split_stamp``) is stamped on every prompt segment; a segment
runs its prefill inside split_scope with that bit alone."""

import mlx.core as mx

from yunshu_engine.blocks import span
from yunshu_engine.engine import Engine
from yunshu_engine.kernels import gdn_prefill
from yunshu_engine.round_driver import generic, probe


def test_prefill_and_tail_scopes_take_the_stamped_bit():
    assert not span.split_active()
    with gdn_prefill.prefill_scope(True):
        assert span.split_active()
    with gdn_prefill.tail_scope(True):
        assert span.split_active()
    with gdn_prefill.prefill_scope(False):
        assert not span.split_active()
    assert not span.split_active()


def test_generic_prefill_scope_follows_the_stamp_alone():
    with generic._prefill_scope(True):
        assert span.split_active()
    with generic._prefill_scope(False):
        assert not span.split_active()


def test_segment_carries_the_stamp():
    ids = mx.zeros((3,), dtype=mx.int32)
    assert span.Segment([], ids, split=True).split is True
    assert span.Segment([], ids).split is False


def test_the_probe_segment_carries_the_stamp():
    ids = mx.zeros((3,), dtype=mx.int32)
    assert probe._segment(None, [], ids, 2048, 1 << 60, 2048, True).split is True
    assert probe._segment(None, [], ids, 2048, 1 << 60, 2048).split is False


def test_the_engine_stamp_is_the_plan_not_the_install_label(monkeypatch):
    from tests.unit.split_plans import NO_SPLIT, SPLIT

    engine = object.__new__(Engine)
    assert not engine._key_plan().split_invariant
    engine._split_prefill = True  # the install label alone claims nothing
    engine._model = object()
    for plan, expected in ((SPLIT, True), (NO_SPLIT, False)):
        engine.__dict__.pop("_layer_plan", None)
        monkeypatch.setattr(Engine, "_checked_prefill_alignment", _fake_plan(plan))
        assert engine._key_plan().split_invariant is expected


def _fake_plan(plan):
    def check(self):
        self._layer_plan = plan
        return plan.prefill_alignment

    return check
