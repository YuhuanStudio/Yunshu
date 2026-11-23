"""The generic family as a FamilyAdapter (arch/generic/adapter.py) against the old GenericLayer: same answers.

ComposedLayer(ADAPTER, lm, ...) and GenericLayer(lm, ...) are built over the same fake language model and must
agree on every stage the adapter moved: identity fields, the row cache, the APC key with jump-forward off and on,
the APC view with a declared prefill-only slot, and the admit refusal.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine import settings  # noqa: E402
from yunshu_engine.arch.generic.adapter import ADAPTER  # noqa: E402
from yunshu_engine.round_driver import generic  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import GenericLayer  # noqa: E402

DECLARED = "glm5_next_text"  # declares PREFILL_ONLY_CACHES slots (-1,)


def _lm(model_type=DECLARED):
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type))


def _pair(lm, model_type=DECLARED, **kw):
    old = GenericLayer(lm, model_type)
    new = ComposedLayer(ADAPTER, lm, model_type=model_type, **kw)
    return old, new


class _Sub:
    def __init__(self, tokens=0):
        self.offset = tokens
        self.keys = object() if tokens else None
        self.values = object() if tokens else None


class _Layer:
    def __init__(self, *subs):
        self.caches = list(subs)


def test_identity_fields_match_the_old_layer():
    old, new = _pair(_lm())
    assert new.name == old.name == "generic"
    assert new.caps == old.caps
    assert new.scoring_span == old.scoring_span
    assert new.aligned_spans == old.aligned_spans
    assert ADAPTER.exclusive is False
    assert ADAPTER.arch == "generic"


def test_new_cache_is_built_on_the_same_model(monkeypatch):
    seen = []

    def fake_new_cache(lm):
        seen.append(lm)
        return ["row", "row", "row"]

    monkeypatch.setattr(generic, "new_cache", fake_new_cache)
    lm = _lm()
    old, new = _pair(lm)
    assert len(old.new_cache()) == len(new.new_cache()) == 3
    assert seen[0] is lm and seen[1] is lm


@pytest.mark.parametrize("jump_forward", [False, True])
def test_apc_suffix_matches_with_jump_forward_off_and_on(monkeypatch, jump_forward):
    original = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda key, *a, **kw: (
            jump_forward if key == "YUNSHU_JUMP_FORWARD" else original(key, *a, **kw)
        ),
    )
    old, new = _pair(_lm())
    assert new.apc_suffix() == old.apc_suffix()
    assert new.apc_suffix().endswith(":jump-forward") is jump_forward


def test_apc_view_hides_the_declared_slot_like_the_old_layer():
    from mlx_vlm.models.cache import CacheList, KVCache

    old, new = _pair(_lm())
    assert new.state.prefill_only.slots == old.prefill_only.slots == (-1,)

    row = [CacheList(KVCache(), KVCache())]
    k = mx.zeros((1, 2, 4, 8))
    for sub in row[0].caches:
        sub.update_and_fetch(k, k)

    old_view = old.apc_view(row)
    new_view = new.apc_view(row)
    assert len(old_view) == len(new_view) == 1
    for view in (old_view, new_view):
        assert view[0].caches[0] is row[0].caches[0]
        assert view[0].caches[1].keys is None
    # the row itself is untouched by either view
    assert row[0].caches[1].keys is not None


def test_undeclared_family_has_no_prefill_only_slots_in_either_layer():
    old, new = _pair(_lm("qwen3_5"), model_type="qwen3_5")
    assert old.prefill_only is None
    assert new.state.prefill_only is None
    cache = [_Layer(_Sub(4), _Sub(4))]
    assert new.apc_view(cache) is cache
    assert old.apc_view(cache) is cache


def test_admit_refuses_missing_prompt_kwargs_the_same_way():
    req = SimpleNamespace(prompt_kwargs=None, ids=[1, 2, 3])
    old, new = _pair(_lm())
    with pytest.raises(ValueError) as old_err:
        old.admit(SimpleNamespace(), req)
    with pytest.raises(ValueError) as new_err:
        new.admit(SimpleNamespace(), req)
    assert str(new_err.value) == str(old_err.value)
    assert "prompt_kwargs are required" in str(new_err.value)
