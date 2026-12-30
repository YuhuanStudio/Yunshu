"""Sixteen agents exceed the RAM tier (B-143): each restores within its configured SSD restart gap."""

import pytest

mx = pytest.importorskip("mlx.core")


from tests.support.apc_write_behind_support import _cache, _disk_mgr  # noqa: E402

AGENTS = 16
SYSTEM = list(range(10, 74))  # a shared opening, as sub-agents have


def _ids(agent, n):
    own = [1000 * (agent + 1) + i for i in range(n - len(SYSTEM))]
    return SYSTEM + own


@pytest.mark.parametrize("min_gain", [0, 64])
def test_every_agent_restores_its_previous_turn(tmp_path, min_gain):
    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=min_gain)
    m._memory_headroom = lambda: 64 << 30
    one = sum(c.nbytes for c in _cache(256))
    m.memory_max_bytes = 4 * one  # a quarter of the agents fit
    last = {}
    lost = []
    for turn in range(4):
        for agent in range(AGENTS):
            n = 128 + 32 * turn
            m.begin_request()
            if agent in last:
                cache, hit = m.lookup_exact_cache(_ids(agent, n))
                # Small-gain evictions deliberately keep the shorter SSD checkpoint
                # (SPEC-157). Zero gain retains the exact-tip contract; a positive
                # gain bounds the prefill, and must never lose the conversation.
                if cache is None or not 0 <= last[agent] - hit < max(1, min_gain):
                    lost.append((turn, agent, hit, last[agent]))
                if cache is not None:
                    assert cache[-1].offset == hit
            m.begin_request()
            m.store_exact_cache(_ids(agent, n), _cache(n))
            m.disk.flush()
            last[agent] = n
    assert lost == []
    assert m._resident_bytes_locked() <= m.memory_max_bytes
    m.close()
