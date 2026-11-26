"""YunshuAPCManager through the real mlx-vlm BatchGenerator on a tiny hybrid (GDN) Qwen3.5.

A conversation that grows reuses its own last checkpoint, a new session with the same system
turn reuses the head checkpoint, older checkpoints of a grown conversation are dropped, and
every output equals a cold run's (lossless).
"""
# ruff: noqa: F811

import random

import pytest

from tests.support.driver_runner import driver_runner  # noqa: E402
from tests.support.apc_manager_e2e_support import _processor, _run, model  # noqa: F401,F811
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402

IM_START, USER = 900, 901


@pytest.fixture(autouse=True)
def _prefill_checkpoints_only(monkeypatch):
    # These tests pin the prefill-checkpoint / tier mechanics. The default next-turn mode
    # (decode, user 2026-11-02) also stores each finished reply's decode cache, a second
    # checkpoint at prompt + reply tokens that changes which positions and tiers exist; that mode
    # is covered by test_decode_cache_next_turn.py.
    monkeypatch.setenv("YUNSHU_NEXT_TURN_PREFILL", "off")


def test_growth_head_reuse_supersede_and_lossless_output(model):
    rnd = random.Random(1)

    def toks(n):
        return [rnd.randrange(3, 800) for _ in range(n)]

    head = toks(300)
    s1 = [7, *head, IM_START, USER, *toks(200)]
    s1b = s1 + toks(90)  # the same conversation, longer
    s2 = [7, *head, IM_START, USER, *toks(150)]  # a new session, same system turn

    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 128},
        head_marker=(IM_START, USER),
    )
    runner = driver_runner(
        model, processor=_processor(), apc_manager=mgr, apc_semantic_hash=0
    )
    outs, stats = [], []
    for ids in (s1, s1b, s2):
        o, st = _run(runner, ids)
        outs.append(o)
        stats.append(st)

    assert stats[0].cached_tokens == 0 and stats[0].cache_tier == "none"
    assert stats[1].cached_tokens == len(s1) - 1 and stats[1].cache_tier == "ram"
    assert stats[2].cached_tokens == 301 and stats[2].cache_tier == "ram"  # the head
    # s1b's store supersedes s1's checkpoints except 502, the one s1b restored (s1 minus its last
    # token): kept so a retry of s1b's previous turn hits it (contract of 2026-11-12). The head and
    # both sessions' latest remain.
    assert sorted(mgr.snapshot()["entry_tokens"]) == [301, 384, 452, 502, 512, 592]
    assert mgr.snapshot()["head_checkpoints"] == 1

    cold = driver_runner(model, processor=_processor())
    for ids, got in zip((s1, s1b, s2), outs, strict=True):
        assert _run(cold, ids)[0] == got


def test_ssd_reload_gives_the_same_tokens_as_ram_and_cold(model, tmp_path):
    from yunshu_engine.apc_manager import SpillDiskStore

    rnd = random.Random(5)
    a = [rnd.randrange(3, 800) for _ in range(260)]
    b = [rnd.randrange(3, 800) for _ in range(260)]
    a2 = a + [rnd.randrange(3, 800) for _ in range(40)]

    def manager(**kw):
        disk = SpillDiskStore(
            tmp_path, namespace="e2e", num_workers=1, max_bytes=1 << 30
        )
        return YunshuAPCManager(
            num_blocks=64,
            block_size=16,
            disk=disk,
            overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 0},
            **kw,
        )

    def runner_for(mgr):
        return driver_runner(
            model, processor=_processor(), apc_manager=mgr, apc_semantic_hash=0
        )

    # one RAM entry: the second conversation pushes the first one out to the SSD
    mgr = manager(max_entries=1)
    runner = runner_for(mgr)
    _run(runner, a)
    _run(runner, b)
    mgr.disk.flush()
    out_ssd, st_ssd = _run(runner, a2)
    assert st_ssd.cache_tier == "ssd" and st_ssd.cached_tokens == len(a) - 1
    assert st_ssd.cache_reload_ms is not None

    runner_ram = runner_for(manager(max_entries=8))
    _run(runner_ram, a)
    out_ram, st_ram = _run(runner_ram, a2)
    assert st_ram.cache_tier == "ram"

    out_cold, _ = _run(driver_runner(model, processor=_processor()), a2)
    assert out_ssd == out_ram == out_cold


@pytest.fixture(autouse=True)
def prompt_checkpoints_only(monkeypatch):
    # These tests compare prompt checkpoints with cold prefill. Reply-cache
    # reuse has its own tests and can supersede those checkpoints at finish.
    monkeypatch.setenv("YUNSHU_NEXT_TURN_PREFILL", "off")
