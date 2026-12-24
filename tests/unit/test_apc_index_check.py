"""A restored block indexer that does not follow its K/V is a miss, and the entry goes (the doubled index keys of a
short row decoded beside a long one heal by being prefilled again)."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import apc_manager as am  # noqa: E402
from yunshu_engine import engagement  # noqa: E402


def _cache(*positions):
    return SimpleNamespace(index_position_ids=mx.array(positions, dtype=mx.int32))


@pytest.mark.parametrize(
    ("caches", "fits"),
    [
        ([], True),
        ([SimpleNamespace()], True),  # a layer without an indexer
        ([_cache([0, 1, 2, 3])], True),
        ([_cache([5, 6, 7])], True),
        ([_cache([0, 1, 2, 1, 2, 3])], False),  # a window recorded twice
        ([_cache([0, 1, 2, 3, 2, 3])], False),
        # a picture row: positions in three axes, the time axis stands still inside the picture
        (
            [_cache([[0, 1, 2, 2, 2, 3]], [[0, 1, 2, 2, 3, 3]], [[0, 1, 2, 3, 2, 3]])],
            True,
        ),
        (
            [_cache([[0, 1, 2, 1, 2, 3]], [[0, 1, 2, 1, 2, 3]], [[0, 1, 2, 1, 2, 3]])],
            False,
        ),
        ([SimpleNamespace(), _cache([0, 1, 0, 1])], False),
    ],
)
def test_whether_the_index_follows_the_kv(caches, fits):
    assert am._index_fits(caches) is fits


@pytest.mark.parametrize("sound", [True, False])
def test_a_lookup_drops_an_entry_that_does_not_fit(sound, monkeypatch):
    manager = am.YunshuAPCManager(
        num_blocks=8, block_size=16, overrides={"memory_max_gb": 1}
    )
    coordinator = manager.coordinator(None)
    tokens = list(range(40))
    key = am._sequence_hash(tuple(tokens[:32]), 0, manager.block_size)
    manager._exact_cache[key] = SimpleNamespace(
        token_ids=tuple(tokens[:32]), extra_hash=0
    )
    positions = list(range(32)) if sound else [*range(30), 28, 29]
    hit = {"warm_cache": [_cache(positions)], "prefix_len": 32, "extra_hash": 0}
    retracted: list = []
    monkeypatch.setattr(coordinator, "_lookup_choosing", lambda *a, **kw: hit)
    monkeypatch.setattr(manager, "retract_lookup", retracted.append)
    engagement.reset()
    got = coordinator.lookup(tokens)
    if sound:
        assert got is hit and key in manager._exact_cache and not retracted
    else:
        assert got is None and key not in manager._exact_cache and retracted == [32]
        assert engagement.snapshot()["apc_index_mismatch"]["count"] == 1
