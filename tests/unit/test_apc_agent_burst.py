"""A main conversation waits while 16 sub-agents run (B-143): its checkpoint stays in RAM.

Sizes follow the production serve log (numbers only): sub-agent prompts of 10.9K to 12.4K tokens in one burst, a
main conversation of 500K, a RAM tier of about 650K tokens. One token here stands for 50."""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

from tests.support.apc_write_behind_support import _disk_mgr  # noqa: E402

SCALE = 50
MAIN = 500_000 // SCALE
BURST = [10941, 11140, 11383, 11508, 11599, 11343, 11495, 11742]
BURST += [11880, 11957, 12166, 12261, 12342, 12433, 12228, 12109]
TIER = 650_000 // SCALE


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _cache(n):
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, 16)), mx.ones((1, 1, n, 16)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def _ids(agent, n):
    return [agent * 100_000 + i for i in range(n)]


def _store(m, agent, n):
    m.begin_request()
    assert m.store_exact_cache(_ids(agent, n), _cache(n))
    m.disk.flush()


def _in_ram(m, agent, n):
    return m.probe_exact_length(_ids(agent, n + 2), 0, n, 0, include_disk=False) == n


def _manager(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m._memory_headroom = lambda: 64 << 30
    per_token = sum(c.nbytes for c in _cache(1000)) / 1000
    m.memory_max_bytes = int(TIER * per_token)
    return m


def test_the_waiting_main_conversation_keeps_its_checkpoint(tmp_path):
    m = _manager(tmp_path)
    _store(m, 0, MAIN)
    kept = []
    for turn in range(3):
        for i, size in enumerate(BURST):
            _store(m, i + 1, size // SCALE + 8 * turn)
            kept.append(_in_ram(m, 0, MAIN))
    assert m._resident_bytes_locked() <= m.memory_max_bytes
    assert all(kept), f"main conversation left RAM after store {kept.index(False)}"
    m.close()


def test_an_evicted_sub_agent_is_still_restored(tmp_path):
    m = _manager(tmp_path)
    _store(m, 0, MAIN)
    for i, size in enumerate(BURST):
        _store(m, i + 1, size // SCALE)
    for i, size in enumerate(BURST):
        n = size // SCALE
        m.begin_request()
        cache, hit = m.lookup_exact_cache(_ids(i + 1, n) + [7, 7])
        assert cache is not None and hit == n, i
    m.close()


def test_emptying_the_tier_hands_the_longest_new_tip_to_the_writer_first(tmp_path):
    m = _manager(tmp_path)
    for agent, n in ((1, 200), (2, 220), (3, 240), (0, MAIN // 10)):
        _store(m, agent, n)  # all protected; the newest is the longest
    order, spill = [], m._exact_cache.spill
    m._exact_cache.spill = lambda key, entry: (
        order.append(len(entry.token_ids)),
        spill(key, entry),
    )
    assert m.shed_ram(1 << 40) > 0
    assert order == [MAIN // 10, 240, 220, 200]
    _store(m, 1, 200)
    _store(m, 2, 100)
    _store(m, 3, 240)
    m.shed_ram(1)  # a part of the tier: the shortest goes
    assert order[-1] == 100
    m.close()


def test_the_checkpoint_just_stored_is_not_the_one_evicted(tmp_path):
    m = _manager(tmp_path)
    m._exact_cache_max = 1
    _store(m, 0, 300)
    _store(m, 1, 100)  # shorter than the only other, protected, entry
    assert _in_ram(m, 1, 100)
    m.close()


def test_two_large_sub_agents_leave_the_waiting_main_conversation(tmp_path):
    """500K and two of 100K in a tier of 650K: room is made by bytes, before the new entry is in the table."""
    m = _manager(tmp_path)
    _store(m, 0, MAIN)
    for agent in (1, 2, 3):
        _store(m, agent, 100_000 // SCALE)
        assert _in_ram(m, 0, MAIN), agent
    m.close()
