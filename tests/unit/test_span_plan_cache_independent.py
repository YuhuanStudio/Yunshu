"""A prompt's span plan (its checkpoint cuts) is a function of the prompt: cache on (miss) == cache off."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _coordinator, _mgr, _prompt


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _driver(manager, aligned_spans=True):
    from yunshu_engine.round_driver.driver import RoundDriver

    d = object.__new__(RoundDriver)
    d._plan_manager = manager
    d._media_ids = frozenset()
    d._new_coordinator = lambda m: _coordinator(m)  # type: ignore[method-assign]
    manager.divergence_cuts = aligned_spans
    return d


def _row(ids):
    from yunshu_engine.round_driver.driver import Request

    return SimpleNamespace(req=Request(ids=ids, max_tokens=1), ckpts=[])


def _ids(session, n=3000, shared=2300):
    head = list(range(100, 100 + shared))
    return _prompt(head, [10_000 + session] * (n - shared))


def test_cache_off_plan_equals_cache_on_plan_for_the_same_prompt():
    ids = _ids(1)
    on = _mgr(prefill_alignment=64, prefill_stride=2048)
    cold_on = _coordinator(on).checkpoint_lengths(ids, set())
    row = _row(ids)
    _driver(_mgr(prefill_alignment=64, prefill_stride=2048))._plan_only(row)
    assert row.ckpts == [c for c in cold_on if 0 < c < len(ids)]
    assert row.ckpts, "the plan must carry cuts a store could use"


def test_history_does_not_change_the_plan_of_a_family_that_is_not_split_invariant():
    ids = _ids(2)
    manager = _mgr(prefill_alignment=64, prefill_stride=2048)
    manager.divergence_cuts = False
    c = _coordinator(manager)
    c.checkpoint_lengths(
        _ids(1), set()
    )  # a recent, different prompt: sharing 2300 tokens
    with_history = c.checkpoint_lengths(ids, set())
    fresh = _coordinator(_mgr(prefill_alignment=64, prefill_stride=2048))
    assert with_history == fresh.checkpoint_lengths(ids, set())
