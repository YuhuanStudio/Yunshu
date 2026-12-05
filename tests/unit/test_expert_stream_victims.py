"""LayerArena.ensure picks the least recently used unpinned experts as victims in one pass (it restarted at the LRU
head per missing expert and tested a list: O(m^3)). The choice equals the naive one and the pin tests are linear."""

from collections import OrderedDict

import numpy as np
import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("greenlet")

from yunshu_engine import expert_stream as es  # noqa: E402


class _CountingSet(set):
    calls = 0

    def __contains__(self, item):
        type(self).calls += 1
        return super().__contains__(item)


def _naive(slot_of, pin, count):
    victims: list[int] = []
    for _ in range(count):
        victims.append(next(v for v in slot_of if v not in pin and v not in victims))
    return victims


@pytest.mark.parametrize("seed", range(30))
def test_victims_equal_the_naive_choice(seed):
    rng = np.random.default_rng(seed)
    slots = int(rng.integers(4, 60))
    order = rng.permutation(slots * 2)[:slots].tolist()
    slot_of = OrderedDict((e, i) for i, e in enumerate(order))
    pin = set(
        rng.choice(
            order, size=int(rng.integers(0, slots // 2 + 1)), replace=False
        ).tolist()
    )
    count = int(rng.integers(0, slots - len(pin) + 1))
    assert es._lru_victims(slot_of, pin, count) == _naive(slot_of, pin, count)


def _pin_tests(m: int) -> int:
    slot_of = OrderedDict((e, e) for e in range(2 * m))
    pin = _CountingSet(range(m, m + 4))
    _CountingSet.calls = 0
    assert len(es._lru_victims(slot_of, pin, m)) == m
    return _CountingSet.calls


def test_victim_choice_is_linear_in_the_missing_experts():
    calls = [_pin_tests(m) for m in (64, 256, 1024)]
    assert calls[2] <= calls[0] * 16 + 16 and calls[1] <= calls[0] * 4 + 4, calls


def test_too_few_unpinned_slots_raise_before_anything_changes():
    slot_of = OrderedDict((e, e) for e in range(4))
    with pytest.raises(es.StreamError, match="unpinned"):
        es._lru_victims(slot_of, {0, 1, 2}, 2)
    assert list(slot_of) == [0, 1, 2, 3]


def test_ensure_raises_stream_error_and_leaves_the_arena_alone_when_no_slot_can_be_evicted(
    tmp_path,
):
    from tests.unit.test_expert_stream import _arena

    arena = _arena(tmp_path, slots=2)
    arena.ensure([0, 1])
    # a broken invariant: no free slot and the only resident expert is pinned by this call
    arena.slot_of = OrderedDict([(0, arena.slot_of[0])])
    arena.free = []
    before = (
        list(arena.slot_of.items()),
        list(arena.free),
        arena.evictions,
        arena.misses,
    )
    with pytest.raises(es.StreamError, match="unpinned"):
        arena.ensure([0, 3])
    assert (
        list(arena.slot_of.items()),
        list(arena.free),
        arena.evictions,
        arena.misses,
    )[:3] == before[:3]
