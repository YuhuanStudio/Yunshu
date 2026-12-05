"""YunshuAPCManager: checkpoint policy (supersede, head boundary, entries) and lookup provenance."""

import time

import pytest
from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from tests.support.apc_manager_support import (  # noqa: F401,F811
    IM_START,
    USER,
    _cache,
    _coordinator,
    _mgr,
    _prompt,
    mx,
)
from yunshu_engine.apc_manager import (  # noqa: E402
    YunshuAPCManager,
    auto_memory_gb,
)


def test_auto_memory_scales_with_machine_and_model():
    gib = 1 << 30
    assert auto_memory_gb(128 * gib, 16 * gib) == 32.0
    assert auto_memory_gb(64 * gib, 16 * gib) == 16.0
    assert auto_memory_gb(32 * gib, 16 * gib) == 4.0
    assert auto_memory_gb(16 * gib, 16 * gib) == 0.0
    assert auto_memory_gb(512 * gib, 16 * gib) == 32.0


def test_head_boundary_is_the_start_of_the_first_user_turn():
    m = _mgr()
    ids = _prompt(range(100, 150), range(200, 260))
    assert m.head_boundary(ids) == 2 + 50
    assert m.head_boundary([1, 2, 3]) == 0
    assert _mgr().head_boundary([IM_START, USER, 5]) == 0  # no system turn
    m.head_marker = None
    assert m.head_boundary(ids) == 0


def test_user_first_multiturn_chat_does_not_pin_a_fake_system_head():
    ids = [
        IM_START,
        USER,
        *range(100, 140),
        IM_START,
        999,
        *range(200, 240),
        IM_START,
        USER,
        5,
    ]
    assert _mgr().head_boundary(ids) == 0


def test_checkpoint_lengths_are_final_one_interval_and_the_head():
    m = _mgr()
    c = _coordinator(m)
    head = list(range(100, 3000))  # a long system turn
    ids = _prompt(head, range(5000, 12000))
    lengths = c.checkpoint_lengths(ids, set())
    final = len(ids) - 1
    interval = ((final - 1) // 2048) * 2048
    assert lengths == sorted({final, interval, m.head_boundary(ids)})
    assert m._generation == 1
    # a short prompt: just the final one, no interval/head below the minimum
    short = _prompt(range(100, 110), range(200, 220))
    assert c.checkpoint_lengths(short, set()) == [len(short) - 1]
    m.keep_interval_checkpoint = False
    assert c.checkpoint_lengths(ids, set()) == sorted({final, m.head_boundary(ids)})


def test_head_checkpoint_never_cuts_media_tokens():
    m = _mgr()
    c = _coordinator(m)
    ids = _prompt(range(100, 400), range(500, 900))
    h = m.head_boundary(ids)
    assert h in c.checkpoint_lengths(ids, set())
    # an image after the head: restoring only the head would leave media in the suffix
    ids2 = list(ids)
    ids2[h + 5] = 4242
    assert h not in c.checkpoint_lengths(ids2, {4242})


def test_entries_are_not_capped_at_two():
    m = _mgr()
    assert m._exact_cache_max >= 8


def test_newer_checkpoint_supersedes_earlier_request_but_not_the_same_request():
    m = _mgr()
    a = list(range(1000, 1100))
    m.begin_request()
    m.store_exact_cache(a[:48], _cache(48))  # interval checkpoint of request 1
    m.store_exact_cache(a[:96], _cache(96))  # its final: both belong to request 1
    assert len(m._exact_cache) == 2
    m.begin_request()  # request 2 extends request 1
    m.store_exact_cache(a[:100] + [1, 2, 3], _cache(103))
    assert [len(e.token_ids) for e in m._exact_cache.values()] == [103]


def test_head_checkpoint_survives_supersede_and_other_sessions_are_untouched():
    m = _mgr()
    head = list(range(100, 150))
    s1 = _prompt(head, range(200, 232))
    s2 = _prompt(list(range(300, 350)), range(400, 432))
    for ids in (s1, s2):
        m.begin_request()
        h = m.head_boundary(ids)
        m.note_head(ids[:h])
        m.store_exact_cache(ids[:h], _cache(h))
        m.store_exact_cache(ids[:-1], _cache(len(ids) - 1))
    assert len(m._exact_cache) == 4
    # session 1 grows: its earlier final goes, both heads and session 2 stay
    m.begin_request()
    s1b = s1 + [1, 2, 3, 4]
    m.store_exact_cache(s1b[:-1], _cache(len(s1b) - 1))
    lengths = sorted(len(e.token_ids) for e in m._exact_cache.values())
    h1, h2 = m.head_boundary(s1), m.head_boundary(s2)
    assert lengths == sorted([h1, h2, len(s2) - 1, len(s1b) - 1])
    # a new session with the same head reuses the head checkpoint
    new = _prompt(head, range(500, 520))
    cache, n = m.lookup_exact_cache(new)
    assert n == h1 and cache is not None


def test_lookup_provenance_ram_and_none():
    m = _mgr()
    ids = list(range(1000, 1100))
    m.begin_request()
    m.store_exact_cache(ids[:96], _cache(96))
    _, n = m.lookup_exact_cache(ids + [5, 6])
    assert n == 96
    rec = m.take_lookup(len(ids) + 2, 96)
    assert rec.tier == "ram" and rec.cached == 96 and rec.ms >= 0
    _, n = m.lookup_exact_cache([9] * 50)
    assert n == 0
    assert m.take_lookup(50, 0).tier == "none"


def test_snapshot_reports_occupancy():
    m = _mgr()
    m.begin_request()
    m.store_exact_cache(list(range(1000, 1096)), _cache(96))
    snap = m.snapshot()
    assert snap["entries"] == 1 and snap["entry_tokens"] == [96]
    assert snap["memory_max_bytes"] == 1 << 30
    assert snap["resident_bytes"] > 0


def test_runner_records_tier_on_the_job_and_x_yunshu_reports_it():
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import BatchRunner, RunStats
    from yunshu_gateway import x_yunshu

    m = _mgr()
    ids = list(range(1000, 1100))
    m.begin_request()
    m.store_exact_cache(ids[:96], _cache(96))
    prompt = ids + [5, 6]
    _, n = m.lookup_exact_cache(prompt)
    runner = BatchRunner(object(), object(), apc_manager=m)
    stats = RunStats(cached_tokens=n, used_apc=True)
    job = SimpleNamespace(ids=prompt, stats=stats)
    runner._note_cache(job)
    assert stats.cache_tier == "ram" and stats.cache_reload_ms is not None

    info = x_yunshu.RequestInfo("r", "POST", "/v1/chat/completions")
    info.gen = SimpleNamespace(stats=stats)
    out = x_yunshu.build_stats(
        info, {"prompt_tokens": len(prompt), "completion_tokens": 1}
    )
    assert out["cache"]["tier"] == "ram" and out["cache"]["cached_tokens"] == 96
    assert out["cache"]["reload_ms"] == stats.cache_reload_ms
    headers = dict(x_yunshu.stats_headers(out, info))
    assert headers[b"x-yunshu-cache-tier"] == b"ram"

    # a lookup that found nothing reports "none"; lookups from before admission are ignored
    m.lookup_exact_cache([9] * 40)
    cold = SimpleNamespace(ids=[9] * 40, stats=RunStats(used_apc=True))
    runner._note_cache(cold)
    assert cold.stats.cache_tier == "none"
    late = SimpleNamespace(
        ids=[9] * 40, stats=RunStats(used_apc=True, t_admit=time.perf_counter() + 1)
    )
    runner._note_cache(late)
    assert late.stats.cache_tier is None
    info2 = x_yunshu.RequestInfo("r2", "POST", "/v1/chat/completions")
    out2 = x_yunshu.build_stats(
        info2, {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 4}}
    )
    assert out2["cache"] == {"tier": "ram", "cached_tokens": 4, "reload_ms": None}


def _disk_mgr(tmp_path, gb=1, **kw):
    from yunshu_engine.apc_manager import SpillDiskStore

    disk = SpillDiskStore(tmp_path, namespace="t", num_workers=1, max_bytes=1 << 30)
    return YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        disk=disk,
        overrides={"memory_max_gb": gb},
        head_marker=(IM_START, USER),
        **kw,
    )


def _files(tmp_path):
    return sorted(p.name for p in tmp_path.rglob("*.safetensors"))


def test_ssd_receives_a_checkpoint_when_ram_evicts_it_not_when_stored(tmp_path):
    m = _disk_mgr(tmp_path, max_entries=2)
    a, b, c = (list(range(1000 * i, 1000 * i + 96)) for i in (1, 2, 3))
    for ids in (a, b):
        m.begin_request()
        m.store_exact_cache(ids, _cache(96))
    m.disk.flush()
    assert _files(tmp_path) == []  # both retained in RAM: nothing written
    m.begin_request()
    m.store_exact_cache(c, _cache(96))  # third entry: the LRU one (a) goes to the SSD
    m.disk.flush()
    assert len(_files(tmp_path)) == 1
    cache, n = m.lookup_exact_cache(a + [1, 2])
    assert n == 96 and cache is not None
    assert m.take_lookup(98, 96).tier == "ssd"


def test_superseded_checkpoints_are_never_written(tmp_path):
    m = _disk_mgr(tmp_path)
    ids = list(range(1000, 1200))
    for n in (96, 112, 128, 144):
        m.begin_request()
        m.store_exact_cache(ids[:n], _cache(n))
    assert len(m._exact_cache) == 1
    m.disk.flush()
    assert _files(tmp_path) == []


def test_close_persists_resident_checkpoints_for_a_restart(tmp_path):
    m = _disk_mgr(tmp_path)
    ids = list(range(2000, 2096))
    m.begin_request()
    m.store_exact_cache(ids, _cache(96))
    m.close()
    assert len(_files(tmp_path)) == 1
    fresh = _disk_mgr(tmp_path)  # a restarted server, empty RAM
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    assert fresh.take_lookup(98, 96).tier == "ssd"
    fresh.close()


def test_explicit_split_plans_survive_a_restart(tmp_path):
    """Explicit checkpoints restore only under their recorded split plan; the receipts must
    persist with the SSD entries or every explicit checkpoint misses after a restart."""
    m = _disk_mgr(tmp_path)
    m._span_plans[123] = ()
    m._span_plans[456] = (17, 4100)
    m.close()
    fresh = _disk_mgr(tmp_path)
    assert fresh._span_plans == {123: (), 456: (17, 4100)}
    fresh.close()


def test_entry_too_large_for_ram_is_written_synchronously(tmp_path):
    m = _disk_mgr(tmp_path, gb=0.000001)  # ~1 KiB: nothing fits
    ids = list(range(3000, 3096))
    m.begin_request()
    m.store_exact_cache(ids, _cache(96))
    assert len(m._exact_cache) == 0
    assert len(_files(tmp_path)) == 1
    _, n = m.lookup_exact_cache(ids + [1])
    assert n == 96


def test_explicit_breakpoint_is_stored_and_survives_growing_turn():
    m = _mgr()
    c = _coordinator(m)
    ids = list(range(6000, 6300))
    plan = {"points": [(113, 300)], "written": 0}
    c.set_request(ids, plan)
    assert c.checkpoint_lengths(ids, set()) == [113]
    m.begin_request()
    m.protect_boundary(ids[:113], 0, 300)
    assert m.store_exact_cache(ids[:113], _cache(113))
    m.begin_request()
    assert m.store_exact_cache(ids[:280], _cache(280))
    assert 113 in [len(e.token_ids) for e in m._exact_cache.values()]


def test_explicit_ttl_refreshes_only_on_a_read(monkeypatch):
    m = _mgr()
    clock = [100.0]
    monkeypatch.setattr("yunshu_engine.apc_manager.time.monotonic", lambda: clock[0])
    ids = list(range(2000, 2200))
    m.protect_boundary(ids[:113], 0, 300)
    m.store_exact_cache(ids[:113], _cache(113))
    clock[0] = 350.0
    assert m.lookup_exact_cache(ids)[1] == 113
    clock[0] = 600.0
    assert m.lookup_exact_cache(ids)[1] == 113
    clock[0] = 901.0
    assert m.lookup_exact_cache(ids)[1] == 0


def test_failed_explicit_store_reports_no_creation_or_retention(monkeypatch):
    from mlx_vlm.apc_coordinator import APCCoordinator

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(6000, 6300))
    plan = {"points": [(113, 300)], "written": 0}
    c.set_request(ids, plan)
    c.checkpoint_lengths(ids, set())
    monkeypatch.setattr(APCCoordinator, "store_checkpoint", lambda *a, **k: False)
    assert not c.store_checkpoint(ids[:113], [])
    assert plan["written"] == 0
    assert not m._retention


def test_successful_explicit_store_reports_full_rendered_prefix(monkeypatch):
    from mlx_vlm.apc_coordinator import APCCoordinator

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(6000, 6300))
    plan = {"points": [(113, 300)], "written": 0}
    c.set_request(ids, plan)
    c.checkpoint_lengths(ids, set())
    monkeypatch.setattr(APCCoordinator, "store_checkpoint", lambda *a, **k: True)
    assert c.store_checkpoint(ids[:113], [])
    assert plan["written"] == 113
    assert m._retention


def test_expired_async_spill_cannot_resurrect_a_breakpoint(monkeypatch):
    from mlx_vlm.apc import APCManager

    m = _mgr()
    ids = list(range(2000, 2200))
    now = [100.0]
    monkeypatch.setattr("yunshu_engine.apc_manager.time.monotonic", lambda: now[0])
    m.protect_boundary(ids[:113], 0, 300)
    # A queued disk publication lands after expiry and returns its old state.
    monkeypatch.setattr(
        APCManager,
        "lookup_exact_cache",
        lambda self, tokens, *args, **kw: (
            (["old"], 113) if kw.get("max_prefix_tokens", 200) >= 113 else (None, 0)
        ),
    )
    now[0] = 401.0
    assert m.lookup_exact_cache(ids)[1] == 0


def test_prefix_restored_after_ttl_expiry_is_usable_again(monkeypatch):
    m = _mgr()
    ids = list(range(2000, 2200))
    now = [100.0]
    monkeypatch.setattr("yunshu_engine.apc_manager.time.monotonic", lambda: now[0])
    m.protect_boundary(ids[:96], 0, 300)
    now[0] = 401.0
    m.lookup_exact_cache(ids)  # expires the boundary: tombstone
    assert m.store_exact_cache(ids[:96], _cache(96), _any_length=True)
    cache, n = m.lookup_exact_cache(ids)
    assert n == 96 and cache is not None


def test_declined_store_keeps_the_ttl_tombstone(monkeypatch):
    from mlx_vlm.apc import APCManager as _Base
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    ids = list(range(2000, 2200))
    now = [100.0]
    monkeypatch.setattr("yunshu_engine.apc_manager.time.monotonic", lambda: now[0])
    m.protect_boundary(ids[:96], 0, 300)
    now[0] = 401.0
    m.lookup_exact_cache(ids)  # expires the boundary: tombstone
    key = _sequence_hash(tuple(ids[:96]), 0, m.block_size)
    assert key in m._expired_boundaries
    monkeypatch.setattr(_Base, "store_exact_cache", lambda self, *a, **k: False)
    assert not m.store_exact_cache(ids[:96], _cache(96), _any_length=True)
    assert key in m._expired_boundaries  # nothing was stored: the veto stays


def test_rejected_span_plan_does_not_refresh_retention(monkeypatch):
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(2000, 2200))
    now = [100.0]
    monkeypatch.setattr("yunshu_engine.apc_manager.time.monotonic", lambda: now[0])
    c.set_request(ids, {"points": [(113, 300)], "written": 0})
    m.protect_boundary(ids[:113], 0, 300)
    m.store_exact_cache(ids[:113], _cache(113))
    key = _sequence_hash(tuple(ids[:113]), 0, m.block_size)
    m._span_plans[key] = (17,)  # the source used a different earlier split
    now[0] = 350.0
    assert (
        c.lookup(
            ids, extra_hash=0, safe_lookup_min=0, suffix_is_text_only=lambda n: True
        )
        is None
    )
    assert m._retention[key][0] == 400.0


def test_manager_stats_count_only_restores_the_coordinator_accepts(monkeypatch):
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(2000, 2200))
    c.set_request(ids, {"points": [(113, 300)], "written": 0})
    m.store_exact_cache(ids[:113], _cache(113))
    key = _sequence_hash(tuple(ids[:113]), 0, m.block_size)
    m._span_plans[key] = (17,)  # a different earlier split: the checks refuse it
    # skip the metadata pre-check so the refusal happens after the restore
    monkeypatch.setattr(m, "probe_exact_length", lambda *a: 0)
    args = dict(extra_hash=0, safe_lookup_min=0, suffix_is_text_only=lambda n: True)
    assert c.lookup(ids, **args) is None
    assert m.tier_hits["ram"] == 0
    assert not [r for r in m.lookups if r.tier == "ram"]
    m._span_plans[key] = ()  # the plan now matches: this restore is accepted
    assert c.lookup(ids, **args)["prefix_len"] == 113
    assert m.tier_hits["ram"] == 1
    assert [r.cached for r in m.lookups if r.tier == "ram"] == [113]


def test_refused_restore_takes_back_every_hit_counter(monkeypatch):
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(2000, 2200))
    c.set_request(ids, {"points": [(113, 300)], "written": 0})
    m.store_exact_cache(ids[:113], _cache(113))
    key = _sequence_hash(tuple(ids[:113]), 0, m.block_size)
    m._span_plans[key] = (17,)  # a different earlier split: the checks refuse it
    monkeypatch.setattr(m, "probe_exact_length", lambda *a: 0)
    before = (m.stats.hits, m.stats.exact_hits, m.stats.matched_tokens)
    entry_hits = dict(m._entry_hits)
    observed = dict(m.observation.hits)
    args = dict(extra_hash=0, safe_lookup_min=0, suffix_is_text_only=lambda n: True)
    assert c.lookup(ids, **args) is None
    assert (m.stats.hits, m.stats.exact_hits, m.stats.matched_tokens) == before
    assert dict(m._entry_hits) == entry_hits
    assert dict(m.observation.hits) == observed
    m._span_plans[key] = ()  # accepted this time: it counts once
    assert c.lookup(ids, **args)["prefix_len"] == 113
    assert m.stats.hits == before[0] + 1
    assert m.stats.matched_tokens == before[2] + 113
    assert sum(v[0] for v in m._entry_hits.values()) == 1


def test_canonical_seams_without_a_write_do_not_clone(monkeypatch):
    from mlx_vlm.apc_coordinator import APCCoordinator

    m = _mgr()
    c = _coordinator(m)
    ids = list(range(6000, 6300))
    plan = {"points": [(80, 300), (113, 300)], "writes": [(113, 300)], "written": 0}
    c.set_request(ids, plan)
    assert c.checkpoint_lengths(ids, set()) == [80, 113]
    calls = []
    monkeypatch.setattr(
        APCCoordinator, "store_checkpoint", lambda *a, **k: calls.append(a) or True
    )
    assert not c.store_checkpoint(ids[:80], [])
    assert not calls
    assert c.store_checkpoint(ids[:113], [])
    assert len(calls) == 1
    assert plan["written"] == 113


def test_identical_prompt_policies_remain_fifo_until_prefill_finishes():
    c = _coordinator(_mgr())
    ids = list(range(2000, 2200))
    first = {"points": [(80, 300)], "written": 0}
    second = {"points": [(113, 3600)], "written": 0}
    c.set_request(ids, first)
    c.set_request(ids, second)
    assert c.request(ids) is first
    c.release_request(ids, first)
    assert c.request(ids) is second
    c.release_request(ids, second)
    assert c.request(ids) is None


def _turn(m, ids, stride=2048):
    """One request of a growing conversation: its interval checkpoint and its final."""
    m.begin_request()
    final = len(ids) - 1
    interval = (final - 1) // stride * stride
    m.store_exact_cache(ids[:interval], _cache(interval))
    m.store_exact_cache(ids[:final], _cache(final))


def _conversation(turns=12, step=3500, start=2000):
    ids = [3] * 40
    ids += [IM_START, USER]
    out = []
    n = start
    for t in range(turns):
        ids = ids + [10000 + t] * (n - len(ids))
        out.append(list(ids) + [5])
        n += step
    return out


def test_branch_inside_a_grown_conversation_hits_a_retained_turn_boundary():
    m = _mgr()
    prompts = _conversation()
    for p in prompts:
        _turn(m, p)
    full = prompts[-1]
    mid = len(full) // 2
    branch = full[:mid] + [777] * 500
    _, n = m.lookup_exact_cache(branch)
    # a radix cache would hit ~mid; superseding everything leaves only the head
    assert n >= mid - 12000, (n, mid)
    assert n % 16 == 0 or n


def test_retained_anchors_are_thinned_and_bounded():
    m = _mgr()
    prompts = _conversation(turns=40, step=1000)
    for p in prompts:
        _turn(m, p)
    lengths = sorted(len(e.token_ids) for e in m._exact_cache.values())
    # geometric spacing: a handful of anchors, not one per turn
    assert len(lengths) <= 14, lengths
    # linear follow-up still finds the newest checkpoint
    _, n = m.lookup_exact_cache(prompts[-1] + [9, 9])
    assert n == len(prompts[-1]) - 1


def test_anchor_rows_become_views_of_the_newest_checkpoint():
    m = _mgr()
    prompts = _conversation(turns=6, step=5000)
    rebound = 0
    for i, p in enumerate(prompts):
        if i:
            m.lookup_exact_cache(p)  # the request restores its predecessor's final
        _turn(m, p)
        rebound += m.share_anchor_rows(p[: len(p) - 1], 0)
    assert rebound > 0
    donor = max(m._exact_cache.values(), key=lambda e: len(e.token_ids))
    anchors = [
        e
        for e in m._exact_cache.values()
        if e is not donor and len(e.token_ids) in set(m._anchors.values())
    ]
    assert anchors
    shared = sum(
        1 for e in anchors if e.prompt_cache[1].keys.shape[-2] == len(e.token_ids)
    )
    assert shared == len(anchors)
    # same bits as before: every row of an anchor equals the donor's row
    for e in anchors:
        n = len(e.token_ids)
        assert bool(
            mx.all(e.prompt_cache[1].keys == donor.prompt_cache[1].keys[..., :n, :])
        )
    # a request that did not restore anything shares nothing
    m._last_hit = None
    assert m.share_anchor_rows(prompts[-1][:-1], 0) == 0


def _shared_conversation(m, turns=6, step=5000):
    prompts = _conversation(turns=turns, step=step)
    for i, p in enumerate(prompts):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    return prompts


def _logical(m):
    from mlx_vlm.apc import _cache_nbytes

    return sum(_cache_nbytes(e.prompt_cache) for e in m._exact_cache.values())


def test_resident_bytes_count_a_shared_kv_buffer_once():
    m = _mgr()
    _shared_conversation(m)
    assert m._kv_share
    saved = sum(v for _, v in m._kv_share.values())
    assert saved > 0
    assert m.resident_bytes() == _logical(m) - saved


def test_resident_bytes_count_a_buffer_pinned_by_views_after_its_owner_left():
    from mlx_vlm.apc import _cache_nbytes

    m = _mgr()
    _shared_conversation(m)
    root = next(iter({r for r, _ in m._kv_share.values()}))
    owner_kv = m._roots[root]
    owner_total = _cache_nbytes(m._exact_cache[root].prompt_cache)
    before = m.resident_bytes()
    m._exact_cache.pop(root)  # the owner is evicted; the anchors still pin its buffer
    assert m.resident_bytes() == before - owner_total + owner_kv


def test_anchor_bytes_are_capped_by_a_budget():
    m = _mgr()
    prompts = _conversation(turns=12, step=3500)
    for p in prompts:  # no restore, so nothing is shared: anchors own their rows
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    assert m._anchors
    m.memory_max_bytes = 20 << 20
    m.enforce_anchor_budget()
    assert m.anchor_bytes() <= m.anchor_budget_bytes() == int(0.15 * (20 << 20))
    newest = max(len(e.token_ids) for e in m._exact_cache.values())
    assert newest == len(prompts[-1]) - 1  # the newest checkpoint is never an anchor


def test_memory_pressure_evicts_anchors_before_a_big_allocation():
    m = _mgr()
    prompts = _conversation(turns=12, step=3500)
    for p in prompts:
        _turn(m, p)
    anchors = len(m._anchors)
    assert anchors
    m._memory_headroom = lambda: 0  # no free memory at all
    m._make_room(1 << 30)
    assert not m._anchors
    assert len(m._exact_cache) < anchors + 3


def test_request_path_never_clears_the_allocator_pool_but_pressure_does(monkeypatch):
    """Clearing the pool walks every pooled buffer (4-13 ms): it is the follow-up's TTFT."""
    import yunshu_engine.apc_manager as am

    calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: calls.append(1))
    monkeypatch.setattr(am, "RELEASE_FREED_BYTES", 1)
    m = _mgr()
    _shared_conversation(m, turns=4, step=5000)
    assert not calls
    m._memory_headroom = lambda: 0
    m._make_room(1 << 30)
    assert calls


def test_anchors_are_re_pointed_before_the_new_copy_is_evaluated():
    m = _mgr()
    prompts = _conversation(turns=5, step=5000)
    for i, p in enumerate(prompts[:-1]):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    last = prompts[-1]
    m.lookup_exact_cache(last)  # the request restores its predecessor
    final = last[: len(last) - 1]
    m.begin_request()
    m._supersede(final, 0, m._generation)  # what release_superseded does first
    snapshot = _cache(len(final))  # the copy, not stored yet
    held = {k: e.prompt_cache[1].keys for k, e in m._exact_cache.items()}
    views = m.share_anchor_rows_lazy(final, snapshot, 0)
    assert views, "anchors at or below the restore point must be re-pointed"
    changed = [
        k for k, e in m._exact_cache.items() if e.prompt_cache[1].keys is not held[k]
    ]
    assert changed
    assert all(k in m._kv_share for k in changed)
    mx.eval(views)
    m.finish_anchor_sharing()
    for k in changed:
        e = m._exact_cache[k]
        n = len(e.token_ids)
        assert bool(mx.all(e.prompt_cache[1].keys == snapshot[1].keys[..., :n, :]))


def test_make_room_reads_free_memory_once(monkeypatch):
    from mlx_vlm.apc import APCManager

    m = _mgr()
    for p in _conversation(turns=8, step=3500):
        _turn(m, p)
    assert m._anchors
    reads = []

    def headroom(self):
        reads.append(1)
        return 1 << 40

    monkeypatch.setattr(APCManager, "_memory_headroom", headroom)
    m._make_room(1 << 20)
    assert len(reads) == 1


def test_anchor_budget_on_a_big_machine_is_one_gib():
    m = _mgr()
    m.memory_max_bytes = 32 << 30  # the 128 GB machine's APC budget
    # each anchor owns a ~0.2 GiB recurrent state that cannot be shared: ~5 anchors at most
    assert m.anchor_budget_bytes() == 1 << 30


def test_immediate_checkpoint_store_re_points_anchors_at_once(monkeypatch):
    """A store that cannot be deferred (APC budget) has no flush after it: the anchors must
    not keep, and pin, their own K/V buffers until some later flush."""
    from mlx_vlm.apc_coordinator import APCCoordinator

    m = _mgr()
    prompts = _conversation(turns=6, step=5000)
    for i, p in enumerate(prompts[:-1]):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    last = prompts[-1]
    m.lookup_exact_cache(last)
    final = last[: len(last) - 1]

    def upstream_store(self, token_ids, prompt_cache, **kw):
        return self.manager.store_exact_cache(tuple(token_ids), prompt_cache)

    monkeypatch.setattr(APCCoordinator, "store_checkpoint", upstream_store)
    c = _coordinator(m)
    c.defer_checkpoint_stores = False
    m.begin_request()
    assert c.store_checkpoint(final, _cache(len(final)))
    anchors = [e for k, e in m._exact_cache.items() if k in m._anchors]
    assert anchors
    # every anchor at or below the restore point already views the new checkpoint's buffer
    assert all(k in m._kv_share for k in m._anchors if k in m._exact_cache)
    state_only = sum(sum(x.nbytes for x in e.prompt_cache[0].cache) for e in anchors)
    assert m.anchor_bytes() <= state_only + 4096


def test_store_re_points_anchors_before_it_copies_the_cache(monkeypatch):
    """The copy a store makes must not coexist with the anchors' own K/V rows (the peak)."""
    m = _mgr()
    prompts = _conversation(turns=6, step=5000)
    for i, p in enumerate(prompts[:-1]):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    last = prompts[-1]
    m.lookup_exact_cache(last)
    final = last[: len(last) - 1]
    from mlx_vlm.apc import APCManager

    seen = {}
    original = APCManager.store_exact_cache

    def spy(self, token_ids, prompt_cache, **kw):
        # the copy happens inside this call: by now no anchor may own K/V rows of its own
        seen["own_kv"] = [
            e.prompt_cache[1].keys is not None and k not in self._kv_share
            for k, e in self._exact_cache.items()
            if k in self._anchors
        ]
        return original(self, token_ids, prompt_cache, **kw)

    monkeypatch.setattr(APCManager, "store_exact_cache", spy)
    m.begin_request()
    assert m.store_exact_cache(final, _cache(len(final)))
    assert seen["own_kv"] and not any(seen["own_kv"])
    # and afterwards they view the stored copy, not the live cache that was passed in
    stored = m._exact_cache[
        next(k for k, e in m._exact_cache.items() if len(e.token_ids) == len(final))
    ]
    for k in m._anchors:
        if k in m._exact_cache:
            n = len(m._exact_cache[k].token_ids)
            assert bool(
                mx.all(
                    m._exact_cache[k].prompt_cache[1].keys
                    == stored.prompt_cache[1].keys[..., :n, :]
                )
            )


def test_enforcing_the_anchor_budget_does_not_re_walk_unchanged_anchors(monkeypatch):
    import mlx_vlm.apc as upstream

    m = _mgr()
    for p in _conversation(turns=8, step=3500):
        _turn(m, p)
    assert m._anchors
    m.anchor_bytes()  # warm
    calls = []
    real = upstream._cache_nbytes
    monkeypatch.setattr(
        upstream, "_cache_nbytes", lambda c, *a: calls.append(1) or real(c, *a)
    )
    for _ in range(5):
        m.enforce_anchor_budget()
    assert not calls


def test_small_releases_do_not_clear_the_allocator_pool(monkeypatch):
    import yunshu_engine.apc_manager as am

    calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: calls.append(1))
    am.release_freed_buffers(900 << 20)
    assert not calls
    am.release_freed_buffers(2 << 30)
    assert calls


def test_anchors_survive_the_pre_copy_re_point_of_a_store(monkeypatch):
    """The incoming cache is pinned by the anchors only until its copy is stored: charging
    those bytes to the anchors' budget at that moment dropped every anchor (>150K contexts)."""
    m = _mgr()
    prompts = _conversation(turns=6, step=5000)
    for i, p in enumerate(prompts[:-1]):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    last = prompts[-1]
    m.lookup_exact_cache(last)
    final = last[: len(last) - 1]
    before = len(m._anchors)
    assert before >= 3
    m.memory_max_bytes = (
        4 << 20
    )  # anchor budget ~600 KB, smaller than the incoming cache
    m.begin_request()
    assert m.store_exact_cache(final, _cache(len(final)))
    assert (
        len(m._anchors) >= before - 1
    )  # thinning may retire one, the budget may not wipe all


def test_budget_sheds_the_anchor_that_owns_its_rows_not_the_whole_chain():
    m = _mgr()
    _shared_conversation(m, turns=6, step=5000)
    anchors = [k for k in m._anchors if k in m._exact_cache and k in m._kv_share]
    assert len(anchors) >= 3
    owner = max(anchors, key=lambda k: len(m._exact_cache[k].token_ids))
    del m._kv_share[owner]  # this one owns its rows (as after an un-re-pointed store)
    m.memory_max_bytes = int(m.anchor_bytes() / 0.15 * 0.5)
    m.enforce_anchor_budget()
    assert owner not in m._exact_cache
    assert all(k in m._exact_cache for k in anchors if k != owner)


def test_dense_media_lane_uses_exact_checkpoint_and_rejects_foreign_pixels():
    from types import SimpleNamespace

    m = _mgr()
    c = m.coordinator(SimpleNamespace(make_cache=lambda: [KVCache()]))
    assert (
        c.strategy == "checkpoint"
        # a plain-KV model stores exact checkpoints on every family (the driver restores checkpoints only)
    )
    c.media_checkpoint = True
    assert c.is_checkpoint and c.legacy_mode == "exact"
    ids = [1] * 20 + [4242] * 8 + [2] * 80
    points = c.checkpoint_lengths(ids, {4242})
    assert points == [107]
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 107, 4)), mx.ones((1, 1, 107, 4)))
    assert c.store_checkpoint(ids[:107], [kv], extra_hash=123)
    args = dict(
        safe_lookup_min=28,
        suffix_is_text_only=lambda n: n >= 28,
        prefix_has_media=lambda n: n > 20,
    )
    hit = c.lookup(ids, extra_hash=123, **args)
    assert hit is not None and hit["prefix_len"] == 107

    assert c.lookup(ids, extra_hash=456, **args) is None
    # A multi-turn continuation reuses the same image-containing checkpoint.
    hit = c.lookup(ids + [3] * 12, extra_hash=123, **args)
    assert hit is not None and hit["prefix_len"] == 107


def test_media_cost_rejects_before_clone_and_leaves_text_lookup_unchanged(monkeypatch):
    from types import SimpleNamespace

    from mlx_vlm.apc import APCManager

    m = _mgr()
    c = m.coordinator(SimpleNamespace(make_cache=lambda: [KVCache()]))
    c.media_checkpoint = True
    ids = list(range(108))
    m.store_exact_cache(ids[:107], _cache(107), extra_hash=123)
    m.media_restore_cost.observe(108, 0, 0.06)
    m.media_restore_cost.observe(108, 107, 0.015)
    calls = []
    original = APCManager.lookup_exact_cache

    def lookup(*a, **kw):
        calls.append(1)
        return original(*a, **kw)

    monkeypatch.setattr(APCManager, "lookup_exact_cache", lookup)
    args = dict(
        safe_lookup_min=0,
        suffix_is_text_only=lambda n: True,
        prefix_has_media=lambda n: True,
    )
    assert c.lookup(ids + [200] * 31, extra_hash=123, **args) is None
    assert calls == [] and m.media_restore_cost.skips == 1
    assert c.lookup(ids, extra_hash=123, **args)["prefix_len"] == 107
    assert len(calls) == 1
    # The context must be reset; direct/text callers retain normal admission.
    assert m.lookup_exact_cache(ids + [200] * 31, extra_hash=123)[1] == 107


def test_media_cost_accounts_for_trimmed_dense_followup():
    from types import SimpleNamespace

    m = _mgr()
    c = m.coordinator(SimpleNamespace(make_cache=lambda: [KVCache()]))
    c.media_checkpoint = True
    ids = list(range(109))
    m.store_exact_cache(ids[:108], [_cache(108)[1]], extra_hash=123)
    follow = ids[:96] + [200] * 35
    # This is a real dense hit, even though the stored 108-token prompt is
    # not itself a prefix of the follow-up (the trailing template changed).
    assert m.lookup_exact_cache(follow, extra_hash=123)[1] == 96
    m.media_restore_cost.observe(109, 0, 0.06)
    m.media_restore_cost.observe(109, 108, 0.015)
    args = dict(
        safe_lookup_min=0,
        suffix_is_text_only=lambda n: True,
        prefix_has_media=lambda n: True,
    )
    assert c.lookup(follow, extra_hash=123, **args) is None
    assert m.media_restore_cost.skips == 1


def test_console_snapshot_counts_hits_and_omits_token_content():
    m = _mgr()
    ids = list(range(300))
    m.observation.request_id = "http-id"
    m.begin_request()
    assert m.store_exact_cache(ids, _cache(300))
    cache, count = m.lookup_exact_cache(ids + [999])
    assert cache is not None and count == 300
    snap = m.console_snapshot()
    assert snap["entries"][0]["tokens"] == 300
    assert snap["entries"][0]["bytes_logical"] > 0
    assert snap["entries"][0]["hits"] == 1
    assert snap["events"][-1]["request_id"] == "http-id"
    assert all("token_ids" not in row for row in snap["entries"])


def test_rehearsal_checkpoint_does_not_supersede_the_request_just_served():
    """yv gate agent.restart_idle: a retry of the same prompt must still find its final checkpoint."""
    a = list(range(1000, 1100))
    reply = [1, 2, 3, 4]
    for rehearsing, kept in ((False, [103]), (True, [96, 103])):
        m = _mgr()
        m.begin_request()
        m.store_exact_cache(a[:96], _cache(96))  # the served request's final checkpoint
        m.begin_request()
        if rehearsing:
            m.keep_prior_for = tuple(a[:100] + reply[:3])
        m.store_exact_cache(a[:100] + reply[:3], _cache(103))
        assert sorted(len(e.token_ids) for e in m._exact_cache.values()) == kept
        if rehearsing:
            cache, n = m.lookup_exact_cache(a[:97])  # the same prompt again
            assert n == 96 and cache is not None
        m.keep_prior_for = None


def test_a_retry_reply_store_keeps_the_checkpoint_that_served_it():
    """yv gate agent.restart_idle (0.1.7): a retry of the same prompt restores its final
    checkpoint from RAM, then stores its reply cache (prompt + reply, the next-turn decode
    store). That store must not thin the checkpoint the retry itself was served from, or the
    next retry (or the restart's SSD tier) only finds an older anchor."""
    a = list(range(1000, 1100))
    reply = [1, 2, 3, 4]
    m = _mgr()
    m.begin_request()
    m.store_exact_cache(a[:96], _cache(96))  # the first request's final checkpoint
    m.begin_request()  # the retry
    cache, n = m.lookup_exact_cache(a[:100])
    assert n == 96 and cache is not None
    m.store_exact_cache(a[:100] + reply[:3], _cache(103), _any_length=True)
    assert sorted(len(e.token_ids) for e in m._exact_cache.values()) == [96, 103]
    m.begin_request()  # a second retry still finds it
    cache, n = m.lookup_exact_cache(a[:100])
    assert n == 96 and cache is not None
    # a later request that grew past it keeps the checkpoint the previous request restored (the
    # retry-of-the-last-turn rule, 2026-11-12): the next retry still hits it
    m.begin_request()
    m.store_exact_cache(a + reply + [7] * 28, _cache(132), _any_length=True)
    assert 96 in {len(e.token_ids) for e in m._exact_cache.values()}


def test_rehearsal_guard_covers_the_late_ssd_supersede_hook():
    """The SSD write of the rehearsal's checkpoint finishes after the rehearsal task ended; its
    hook must still leave the previous request's checkpoint (and no tombstone) alone."""
    a = list(range(1000, 1100))
    m = _mgr()
    m.begin_request()
    m.store_exact_cache(a[:96], _cache(96))
    m.keep_prior_for = tuple(a[:100] + [1, 2, 3])

    class Disk:
        dropped = []

        def exact_prefixes_of(self, *a, **k):
            raise AssertionError("guarded: must not even look for prefixes to drop")

    m.disk = Disk()
    m._born[12345] = 99
    m._disk_superseded_by(12345, a[:100] + [1, 2, 3], 0)
    assert m.disk_superseded == 0


def test_long_lookup_logs_the_decision(caplog):
    import logging

    m = _mgr()
    a = list(range(5000, 5000 + 4200))
    m.begin_request()
    m.store_exact_cache(a[:4192], _cache(4192))
    with caplog.at_level(logging.DEBUG, logger="yunshu_engine.apc_manager"):
        m.lookup_exact_cache(a[:4195])
    line = [r.getMessage() for r in caplog.records if "APC lookup:" in r.getMessage()]
    assert line and "prefix_entries=[4192]" in line[0] and "prompt=4195" in line[0]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_ssd_native_reader_keeps_bits_and_avoids_python_tensor_copies(
    tmp_path, monkeypatch, dtype
):
    """An SSD restart uses native tensors and still returns a private cache."""
    import mlx_vlm.apc as upstream

    ids = list(range(2000, 2096))
    source = _cache(96)
    cache_dtype = getattr(mx, dtype)
    source[0].cache = [a.astype(cache_dtype) for a in source[0].cache]
    source[1].keys = source[1].keys.astype(cache_dtype)
    source[1].values = source[1].values.astype(cache_dtype)
    m = _disk_mgr(tmp_path)
    m.store_exact_cache(ids, source)
    m.close()
    fresh = _disk_mgr(tmp_path)

    def forbidden(*args):
        raise AssertionError("native exact restore must not copy Python tensor bytes")

    monkeypatch.setattr(upstream, "_mlx_array_from_safetensors_bytes", forbidden)
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    assert fresh.take_lookup(98, 96).tier == "ssd"
    for a, b in zip(source[0].cache, cache[0].cache, strict=True):
        assert a.dtype == b.dtype
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
    for a, b in ((source[1].keys, cache[1].keys), (source[1].values, cache[1].values)):
        assert a.dtype == b.dtype
        assert mx.array_equal(
            a[..., :96, :].view(mx.uint16), b[..., :96, :].view(mx.uint16)
        ).item()
    from yunshu_engine.apc_manager import _EXACT_DISK_ARRAYS

    assert _EXACT_DISK_ARRAYS.get() is None
    cache[1].keys[..., :96, :] = mx.zeros_like(cache[1].keys[..., :96, :])
    again, matched = fresh.lookup_exact_cache(ids + [9, 9])
    assert matched == 96
    assert mx.array_equal(
        source[1].keys[..., :96, :], again[1].keys[..., :96, :]
    ).item()
    fresh.close()


@pytest.mark.parametrize(
    "kind",
    [
        "kv",
        "rotating_kv",
        "chunked_kv",
        "ring_kv",
        "arrays",
        "simple_kv",
        "pooling",
        "minimax_m3",
        "cache_list",
        "tuple",
        "quantized",
        "empty",
    ],
)
def test_ssd_native_roundtrip_all_decoder_kinds(tmp_path, monkeypatch, kind):
    """Every upstream decoder branch preserves native state, including packed KV."""
    import mlx_vlm.apc as upstream
    from mlx_vlm.models import cache as caches

    from yunshu_engine.apc_manager import SpillDiskStore

    k = mx.arange(32, dtype=mx.float32).reshape(1, 1, 4, 8).transpose(0, 1, 3, 2)
    v = -k
    rec = ArraysCache(3)
    rec.cache = [k, mx.zeros((1, 2, 0), dtype=mx.bfloat16), None]
    rec.left_padding = mx.array([0], dtype=mx.int32)
    rec.lengths = mx.array([8], dtype=mx.int32)
    kv = KVCache()
    kv.keys, kv.values, kv.offset = k, v, 8
    if kind == "kv":
        source = kv
    elif kind == "rotating_kv":
        source = caches.RotatingKVCache(max_size=16, keep=2)
        source.keys, source.values, source.offset, source._idx = k, v, 8, 8
    elif kind == "chunked_kv":
        source = caches.ChunkedKVCache(chunk_size=16)
        source.keys, source.values, source.offset = k, v, 8
    elif kind == "ring_kv":
        from mlx_vlm.models.unlimited_ocr.language import RingSlidingKVCache

        source = RingSlidingKVCache(16)
        source.keys, source.values, source.offset = k, v, 8
    elif kind == "arrays":
        source = rec
    elif kind == "simple_kv":
        source = caches.SimpleKVCache()
        source.keys, source.values, source.cache_length = k, v, 8
    elif kind == "pooling":
        source = caches.PoolingCache(4)
        source.pooled, source.buf_kv, source.buf_gate = k, v, rec.cache[1]
        source.remainder = 2
    elif kind == "minimax_m3":
        from mlx_vlm.models.minimax_m3_vl.language import MiniMaxM3KVCache

        source = MiniMaxM3KVCache()
        source.kv_cache = kv
        source.index_keys, source.index_offset = k, 8
    elif kind == "cache_list":
        source = caches.CacheList(kv, rec)
    elif kind == "tuple":
        source = (kv, rec)
    elif kind == "quantized":
        source = caches.QuantizedKVCache(group_size=32, bits=4)
        q = mx.arange(256, dtype=mx.float32).reshape(1, 1, 8, 32) / 7
        source.update_and_fetch(q, -q)
    else:
        source = caches.CacheList(KVCache(), rec)

    store = SpillDiskStore(tmp_path, namespace="native", num_workers=1)
    try:
        assert store.save_exact_cache(123, range(8), 0, [source], synchronous=True)

        def forbidden(*args):
            raise AssertionError("native restore must not copy Python tensor bytes")

        monkeypatch.setattr(upstream, "_mlx_array_from_safetensors_bytes", forbidden)
        loaded = store.load_exact_cache(123)
        assert loaded is not None
        assert loaded[:2] == (tuple(range(8)), 0)
        before, after, before_meta, after_meta = {}, {}, {}, {}
        assert store._snapshot_exact_cache_entry(source, "c0", before, before_meta)
        assert store._snapshot_exact_cache_entry(loaded[2][0], "c0", after, after_meta)
        assert before_meta == after_meta
        assert before.keys() == after.keys()
        for name, value in before.items():
            restored = after[name]
            assert restored.dtype == value.dtype
            assert restored.shape == value.shape
            assert mx.array_equal(value.view(mx.uint8), restored.view(mx.uint8)).item()
    finally:
        store.close()


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_ssd_native_reader_shared_across_module_aliases(tmp_path, monkeypatch, dtype):
    """Both supported package spellings must use the installed reader's scope."""
    import importlib.util
    import sys

    import mlx_vlm.apc as upstream

    import yunshu_engine.apc_manager as canonical

    name = "yunshu_engine._apc_reader_alias"
    spec = importlib.util.spec_from_file_location(name, canonical.__file__)
    alias = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, alias)
    spec.loader.exec_module(alias)
    source = _cache(8)
    for c in source:
        if isinstance(c, ArraysCache):
            c.cache = [a.astype(getattr(mx, dtype)) for a in c.cache]
        else:
            c.keys = c.keys.astype(getattr(mx, dtype))
            c.values = c.values.astype(getattr(mx, dtype))
    store = alias.SpillDiskStore(tmp_path, namespace="alias", num_workers=1)
    try:
        assert store.save_exact_cache(123, range(8), 0, source, synchronous=True)

        def forbidden(*args):
            raise AssertionError(
                "native exact restore must not copy Python tensor bytes"
            )

        monkeypatch.setattr(upstream, "_mlx_array_from_safetensors_bytes", forbidden)
        loaded = store.load_exact_cache(123)
        assert loaded is not None
        assert canonical._EXACT_DISK_ARRAYS is alias._EXACT_DISK_ARRAYS
    finally:
        store.close()


def test_anchor_size_memo_does_not_keep_an_evicted_checkpoint_alive():
    import gc
    import weakref

    from mlx_vlm.apc import APCExactCacheEntry

    m = _mgr()
    entry = APCExactCacheEntry((1,), 0, [])
    m._exact_cache[7] = entry
    m._anchors[7] = 1
    m.anchor_bytes()
    held = weakref.ref(entry)
    # The anchor's metadata may survive a RAM eviction for an SSD lookup.
    del m._exact_cache[7]
    del entry
    gc.collect()
    assert 7 in m._anchors
    assert held() is None


def test_checkpoints_never_land_before_or_inside_media_tokens():
    """A snapshot must sit at/after the last media token (a text-only suffix): never inside an
    image/video/audio span, nor before one (the suffix would re-embed media)."""
    from mlx_vlm.apc import media_safe_prefix_min

    from tests.support.apc_manager_support import _coordinator

    media = {5000, 5001}
    m = _mgr(prefill_alignment=64)
    c = _coordinator(m)
    head = list(range(100, 400))
    body_a = list(range(200, 900))
    img = [5000] * 300  # spans the interval/aligned points below it
    body_b = list(range(1000, 3500))
    prompts = [
        _prompt(head, body_a + img + body_b),  # image after the head
        _prompt(head + img, body_a + body_b),  # image inside the system turn
        _prompt(head, body_a + body_b + [5001] * 40 + [9, 8, 7]),  # image near the end
    ]
    for ids in prompts:
        floor = media_safe_prefix_min(ids, media)
        for n in c.checkpoint_lengths(ids, media):
            assert n >= floor and n % 64 == 0, (n, floor)
            assert not media.intersection(ids[n:]), n


def test_upstream_checkpoint_planner_keeps_yunshu_policy_with_stable_prefix():
    """mlx-vlm 0.7.12 supplies hint kwargs when constructing APC metadata."""
    from types import SimpleNamespace

    from mlx_vlm.generate.ar import BatchGenerator

    manager = _mgr()
    coordinator = _coordinator(manager)
    ids = _prompt(range(100, 3000), range(5000, 12000))
    expected = coordinator.checkpoint_lengths(ids, set())
    generator = SimpleNamespace(apc=coordinator, _apc_media_token_ids=lambda: set())
    # The upstream entry point must not raise before a request is admitted;
    # Yunshu keeps its own bounded head/final/interval checkpoint policy.
    got = BatchGenerator._apc_exact_checkpoint_lengths(generator, ids, 71, 512)
    assert got == expected


def test_store_reserve_follows_policy_and_defaults_to_static():
    from yunshu_engine.apc_manager import YunshuAPCManager

    m = YunshuAPCManager.__new__(YunshuAPCManager)
    m.memory_reserve_bytes = 10 << 30
    assert m.memory_reserve_bytes == 10 << 30
    m.reserve_policy = lambda ctx, storing: ctx * (1000 if storing else 10)
    assert m.memory_reserve_bytes == 10 << 30  # no request seen yet: static
    m.reserve_context = 32768
    assert m.memory_reserve_bytes == 32768 * 10  # a prefill-time check
    m._storing = True
    assert m.memory_reserve_bytes == 32768 * 1000  # a store: the next-turn estimate
    m.reserve_policy = lambda ctx, storing: None
    assert m.memory_reserve_bytes == 10 << 30


def test_unrelated_checkpoint_of_a_head_length_is_not_a_head():
    m = _mgr()
    head = list(range(100, 164))
    m.begin_request()
    m.note_head(head)
    other = list(range(5000, 5064))  # same length, different tokens
    m.store_exact_cache(other, _cache(64))
    m.store_exact_cache(head, _cache(64))
    assert len(m._head_keys) == 1
    (k,) = m._head_keys
    assert tuple(m._exact_cache[k].token_ids) == tuple(head)


def test_drain_note_left_just_before_the_holder_releases_is_not_lost():
    import threading

    from yunshu_engine.apc_manager import SpillDiskStore

    m = _mgr()
    m.disk = object.__new__(SpillDiskStore)
    runs = []
    m._drain_unpersisted_locked = lambda disk: runs.append(1)

    class Window:
        """The writer-idle hook runs between the holder's last loop test and release()."""

        def __init__(self):
            self.real = threading.Lock()
            self.fired = False

        def acquire(self, blocking=True):
            return self.real.acquire(blocking)

        def release(self):
            if not self.fired:
                self.fired = True
                m._drain_unpersisted(blocking=False)  # fails to acquire, leaves a note
            self.real.release()

    m._persist_lock = Window()
    m._drain_unpersisted()
    assert len(runs) == 2


def test_oversize_checkpoint_does_not_raise_the_queue_bound_for_other_threads():
    import threading

    from yunshu_engine.apc_manager import SpillDiskStore, _Held

    m = _mgr()
    disk = object.__new__(SpillDiskStore)
    disk.queue_max_bytes = 64  # far below the checkpoint's size
    disk._pending_bytes = 0
    disk._pending_lock = __import__("threading").Lock()
    m.disk = disk
    ids = tuple(range(96))
    m._exact_cache[1] = _Held(ids, 0, _cache(96))
    m._unpersisted[1] = None
    seen = {}

    def write_now(*a, **k):
        t = threading.Thread(target=lambda: seen.update(other=disk.queue_max_bytes))
        t.start()
        t.join()
        seen["own"] = disk.queue_max_bytes
        return True

    disk.write_now = write_now
    m._drain_unpersisted()
    assert seen["own"] > 64  # the oversize entry may go alone into the empty queue
    assert seen["other"] == 64  # nobody else sees a raised bound
    assert disk.queue_max_bytes == 64


def test_cold_decode_store_enforces_the_anchor_budget():
    """Cold request: prefill checkpoints share one buffer, then the decode store keeps one as an anchor.

    Measured on a 230K-token 27B conversation: checkpoints 229376 and 230272 (one 14.3 GiB buffer)
    were flushed, the decode store added 230297 (not owned, a full clone), thinning kept 229376 as an
    anchor and nothing enforced the budget (no restore, so no sharing call): apc_ram stayed 28.5 GiB.
    """
    from yunshu_engine.apc_manager import share_prefix_rows

    m = _mgr()
    enforced = []
    real = m.enforce_anchor_budget
    m.enforce_anchor_budget = lambda: enforced.append(real()) or enforced[-1]
    ids = _conversation(turns=1, step=1, start=30000)[0]
    a, b = 28672, 29696
    m.begin_request()
    pending = []
    for n in (a, b):
        snap = _cache(n)
        pending.append((tuple(ids[:n]), snap, 0, [], m._generation))
    views = share_prefix_rows(pending)
    mx.eval(views)
    for tokens, snap, extra, _t, _gen in pending:
        assert m.store_exact_cache(tokens, snap, extra_hash=extra, _owned=True)
    m.memory_max_bytes = 2 << 20  # budget 300 KiB: one checkpoint's rows are 900 KiB
    m.begin_request()
    full = ids[:29900]
    assert m.store_exact_cache(tuple(full), _cache(len(full)))  # the decode-cache store
    assert sum(enforced) == 1, "the over-budget prefill anchor was dropped by the store"
    assert m.anchor_bytes() <= m.anchor_budget_bytes()
    assert a not in {len(e.token_ids) for e in m._exact_cache.values()}


def test_budget_eviction_keeps_the_anchor_registered_for_its_ssd_copy():
    """An anchor evicted from RAM must stay protected from the disk supersede (it restores from the SSD)."""
    from yunshu_engine.apc_manager import _sequence_hash, share_prefix_rows

    m = _mgr()
    ids = _conversation(turns=1, step=1, start=30000)[0]
    a, b = 28672, 29696
    m.begin_request()
    pending = [(tuple(ids[:n]), _cache(n), 0, [], m._generation) for n in (a, b)]
    mx.eval(share_prefix_rows(pending))
    for tokens, snap, extra, _t, _gen in pending:
        m.store_exact_cache(tokens, snap, extra_hash=extra, _owned=True)
    m.memory_max_bytes = 2 << 20
    m.begin_request()
    full = tuple(ids[:29900])
    assert m.store_exact_cache(full, _cache(len(full)))
    key_a = _sequence_hash(tuple(ids[:a]), 0, m.block_size)
    assert key_a not in m._exact_cache, "evicted from RAM by the budget"
    assert key_a in m._anchors

    dropped = []

    class Disk:
        def exact_prefixes_of(self, tokens, extra_hash, exclude=None):
            return [key_a]

        def drop_exact(self, h):
            dropped.append(h)
            return True

    m.disk = Disk()
    key_full = _sequence_hash(full, 0, m.block_size)
    m._disk_superseded_by(key_full, full, 0)
    assert dropped == []


def test_flush_does_not_drop_anchors_while_the_new_checkpoints_are_half_stored():
    """Mid-flush the incoming buffer is not stored yet: it must not count as pinned by the anchors."""
    from yunshu_engine.apc_manager import share_prefix_rows

    m = _mgr()
    prompts = _conversation(turns=6, step=5000)
    for i, p in enumerate(prompts[:-1]):
        if i:
            m.lookup_exact_cache(p)
        _turn(m, p)
        m.share_anchor_rows(p[: len(p) - 1], 0)
    last = prompts[-1]
    m.lookup_exact_cache(last)
    final = len(last) - 1
    interval = (final - 1) // 2048 * 2048
    m.begin_request()
    pending = [
        (tuple(last[:n]), _cache(n), 0, [], m._generation) for n in (interval, final)
    ]
    for tokens, _snap, extra, _t, gen in pending:
        m.release_superseded(tokens, extra, _generation=gen)
    views = share_prefix_rows(pending)
    views += m.share_anchor_rows_lazy(pending[1][0], pending[1][1], 0)
    mx.eval(views)
    anchors = {k for k in m._anchors if k in m._exact_cache}
    assert anchors
    state_only = sum(
        sum(x.nbytes for x in m._exact_cache[k].prompt_cache[0].cache) for k in anchors
    )
    # the donor's K/V is far above it
    m.anchor_budget_bytes = lambda: state_only + 20000
    for tokens, snap, extra, _t, gen in pending:
        m.store_exact_cache(
            tokens, snap, extra_hash=extra, _generation=gen, _owned=True
        )
        assert anchors <= set(m._exact_cache), "dropped before the batch was stored"
    m.finish_anchor_sharing()
    assert anchors <= set(m._exact_cache)
    assert m.anchor_bytes() <= m.anchor_budget_bytes()
