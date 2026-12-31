"""C33: a prompt edited below its tip restores the nearest stored point at or below the edit, with bounded memory.

Flash-Next, a 60K prompt edited at 25 / 50 / 90 % restored 0 tokens every time (33.8 s, the cold time) while an exact repeat hit 58624: a prefill
stored only its tips (the last full interval and the prompt end: ``APC flush: 2 checkpoint(s) [57344, 58624]``), so no checkpoint existed below an
edit. Agentic edits and compaction rewrite the middle of the context, so a handful of interior fork points is stored too.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402

N = 58674


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def lookup(coordinator, ids):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


def stored_prompt(manager):
    ids = list(range(N))
    c = _coordinator(manager)
    c.checkpoint_lengths(ids, set())
    for n in sorted(c._store_lengths):
        assert not c.store_declines(n), n
        assert manager.store_exact_cache(ids[:n], _cache(n), extra_hash=7)
    return ids, sorted(c._store_lengths)


def test_the_stored_set_holds_bounded_interior_points_below_the_tips():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids, stored = stored_prompt(manager)
    interior = [
        n for n in stored if 2048 <= n < 57344
    ]  # the head boundary (896) is a different checkpoint
    assert 3 <= len(interior) <= 8, stored
    assert all(n % 2048 == 0 for n in interior), stored
    assert stored[-1] == 58624 and 57344 in stored


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.9])
def test_an_edit_restores_the_nearest_stored_point_at_or_below_it(fraction):
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids, stored = stored_prompt(manager)
    edit = int(N * fraction)
    edited = ids[:edit] + [10**6 + k for k in range(N - edit)]
    hit = lookup(_coordinator(manager), edited)
    assert hit is not None, f"an edit at {edit} restored nothing: stored {stored}"
    nearest = max(p for p in stored if p <= edit)
    assert hit["prefix_len"] == nearest and edit - nearest <= 12288, (
        edit,
        nearest,
        stored,
    )


def kv(n: int, width: int = 32):
    """A plain KV cache of n tokens owning n * width * 8 bytes (about 4 MB at 16K tokens): sized so the stored set exceeds the test budget."""
    from mlx_vlm.models.cache import KVCache

    cache = KVCache()
    cache.update_and_fetch(mx.ones((1, 1, n, width)), mx.ones((1, 1, n, width)))
    mx.eval(cache.keys, cache.values)
    return [cache]


def test_fork_points_count_against_the_byte_budget_and_go_before_the_tips(monkeypatch):
    """The interior points sit at the oldest end of the LRU: under byte pressure they are evicted before any tip checkpoint, and the table stays
    within its budget."""
    import yunshu_engine.apc_manager as am
    from tests.support.apc_manager_support import IM_START, USER

    monkeypatch.setattr(am, "FORK_MIN_SPACING", 2048)
    manager = am.YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": 0.0125},  # about 13 MB
        head_marker=(IM_START, USER),
        prefill_stride=2048,
        prefill_alignment=64,
    )
    budget = manager.memory_max_bytes
    n = 20000
    ids = list(range(1000, 1000 + n))
    c = _coordinator(manager)
    c.checkpoint_lengths(ids, set())
    stored = sorted(c._store_lengths)
    forks = [p for p in stored if manager.is_fork_point(ids[:p])]
    tips = [p for p in stored if p not in forks]
    assert forks and tips, stored
    for p in tips:  # tips first (the oldest entries by order), then the forks
        assert manager.store_exact_cache(ids[:p], kv(p), extra_hash=7)
    for p in forks:
        manager.store_exact_cache(
            ids[:p], kv(p), extra_hash=7
        )  # a fork point only takes free room: it may be declined
    assert manager._resident_bytes_locked() <= budget
    other = [5_000_000 + k for k in range(n)]
    assert manager.store_exact_cache(
        other[:8192], kv(8192), extra_hash=7
    )  # pressure: a new 2 MB entry (8K tokens)
    held = {p for p in stored if manager.holds_exact(ids[:p], 7)}
    assert set(tips) <= held, (
        f"a tip was evicted before the fork points: held {sorted(held)}"
    )
    assert manager._resident_bytes_locked() <= budget


def pending_entry(tokens, cache):
    # (tokens, snapshot, extra_hash, targets, generation, policy, signature): what the deferred flush holds per checkpoint
    return (tuple(tokens), cache, 7, [], 1, None, None)


def test_a_fork_point_shares_the_tip_rows_however_far_below_the_tip_it_is():
    """The flush shares a shorter checkpoint's K/V rows with a longer one only when they are at most SHARE_MAX_TAIL (4096) apart, so every fork point
    (10K to 50K below the tip) was a full copy: 7.5 GiB of fork points under a 1.9 GiB tip on Flash-Next at 60K. A fork point is a view of the tip's rows."""
    import yunshu_engine.apc_manager as am

    ids = list(range(40000))
    tip, fork = pending_entry(ids, kv(40000)), pending_entry(ids[:10000], kv(10000))
    assert (
        am.share_prefix_rows([fork, tip]) == []
    )  # the default tail bound: 30000 apart, no view
    views = am.share_prefix_rows(
        [fork, tip], unbounded=lambda tokens: len(tokens) == 10000
    )
    assert len(views) == 2
    assert fork[1][0].keys is not None and fork[1][0].keys.shape[-2] >= 10000


def test_the_number_of_fork_points_scales_with_the_recurrent_state_size(monkeypatch):
    """A fork point costs its recurrent state (hundreds of MiB on Flash-Next / 27B): the points are capped so one prompt's fork states stay near
    FORK_STATE_BUDGET (1 GiB), the spacing growing instead."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    manager._state_bytes = 0
    many = manager.fork_points(58624)
    manager._state_bytes = 160 << 20
    some = manager.fork_points(58624)
    manager._state_bytes = 600 << 20
    few = manager.fork_points(58624)
    assert len(many) >= len(some) >= len(few) >= 1
    assert len(some) * (160 << 20) <= (1 << 30) + (160 << 20)
    assert len(few) * (600 << 20) <= (1 << 30) + (600 << 20)


def test_rows_shared_with_the_tip_count_once_in_the_resident_bytes():
    """A fork point made of views of the tip's rows was counted at its full logical size, so a 60K prompt's seven fork points looked like 8.8 GiB
    next to a 1.9 GiB tip: the byte budget evicted the earlier prompt's tips to make room for memory that was never allocated."""
    import yunshu_engine.apc_manager as am

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(40000))
    tip, fork = pending_entry(ids, kv(40000)), pending_entry(ids[:10000], kv(10000))
    shared: list = []
    mx.eval(
        am.share_prefix_rows(
            [fork, tip], unbounded=lambda t: len(t) == 10000, shared_out=shared
        )
    )
    assert len(shared) == 1
    for entry in (tip, fork):
        assert manager.store_exact_cache(
            entry[0], entry[1], extra_hash=7, _any_length=True
        )
    alone = manager._resident_bytes_locked()
    for record in shared:
        manager.register_prefix_share(*record)
    after = manager._resident_bytes_locked()
    fork_bytes = 10000 * 32 * 8
    assert alone - after == pytest.approx(fork_bytes, rel=0.05), (alone, after)


def test_a_fork_point_flushed_without_its_tip_views_the_stored_tip():
    """A 120K prompt's tips are stored during prefill and only its fork points go through the deferred flush: with no longer checkpoint in the
    batch the fork points copied their own rows (27B: 7.3 GiB for three fork points, 22.8 GiB resident for the prompt)."""
    import yunshu_engine.apc_manager as am

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(40000))
    assert manager.store_exact_cache(ids, kv(40000), extra_hash=7, _any_length=True)
    fork = pending_entry(ids[:10000], kv(10000))
    shared: list = []
    views = am.share_prefix_rows(
        [fork],
        unbounded=lambda t: len(t) == 10000,
        shared_out=shared,
        stored_donor=manager.stored_donor,
    )
    mx.eval(views)
    assert len(views) == 2 and len(shared) == 1 and len(shared[0][1]) == 40000
    other = pending_entry(list(range(5000, 15000)), kv(10000))
    assert (
        am.share_prefix_rows(
            [other], unbounded=lambda t: True, stored_donor=manager.stored_donor
        )
        == []
    )


def test_pending_fork_points_count_only_their_state_against_the_deferred_budget(
    monkeypatch,
):
    """A fork point's K/V rows become views of the tip's at the flush, so it adds only its state to the pending bytes. Counted in full it pushed
    the tip's capture over the memory budget into an immediate store of its own full copy (27B 120K: 22.8 GiB resident instead of 7.7)."""
    from tests.support.apc_manager_support import _cache

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    manager._state_bytes = 1000
    monkeypatch.setattr(coordinator, "store_declines", lambda *a, **k: False)
    manager.memory_max_bytes = 1_500_000  # a 10K fork (320 KB) plus the 40K tip (1.28 MB) exceeds it counted in full
    monkeypatch.setattr(manager, "is_fork_point", lambda ids: len(ids) == 10000)
    stored = []
    monkeypatch.setattr(
        manager,
        "store_exact_cache",
        lambda ids, cache, **kw: stored.append(len(ids)) or True,
    )
    ids = list(range(40000))
    assert coordinator.store_checkpoint(ids[:10000], _cache(10000), extra_hash=7)
    assert coordinator.store_checkpoint(ids, _cache(40000), extra_hash=7)
    assert stored == [], f"the tip was stored at once instead of deferred: {stored}"


def _capture_coordinator(monkeypatch, manager):
    from tests.support.apc_manager_support import _cache  # noqa: F401

    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = True
    monkeypatch.setattr(coordinator, "store_declines", lambda *a, **k: False)
    monkeypatch.setattr(manager, "is_fork_point", lambda ids: len(ids) == 10000)
    stored = {}

    def store(ids, cache, **kw):
        stored[len(ids)] = cache
        return True

    monkeypatch.setattr(manager, "store_exact_cache", store)
    return coordinator, stored


def test_a_captured_fork_point_pins_no_kv_buffer_and_takes_the_tips_rows_at_the_flush(
    monkeypatch,
):
    """A deferred capture is lazy and pins the live cache's buffer until the flush: three fork points captured mid-prefill of a 120K prompt pinned
    5-7 GiB each (27B peak 76 GB instead of 53). A fork point keeps only its recurrent state at capture and views the tip's rows at the flush."""
    from tests.support.apc_manager_support import _cache

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator, stored = _capture_coordinator(monkeypatch, manager)
    ids = list(range(40000))
    assert coordinator.store_checkpoint(ids[:10000], _cache(10000), extra_hash=7)
    fork = coordinator.__dict__["_deferred_checkpoints"][0][1]
    assert (
        fork[1].keys is None and fork[1].values is None
    )  # no K/V captured: nothing pins the live buffers
    assert fork[0].cache[0] is not None  # the recurrent state is kept
    assert coordinator.store_checkpoint(ids, _cache(40000), extra_hash=7)
    coordinator.flush_deferred_checkpoints()
    assert sorted(stored) == [10000, 40000]
    kv = stored[10000][1]
    assert kv.keys.shape[-2] >= 10000 and kv.offset == 10000
    assert kv.keys.tolist()[0][0][0] == stored[40000][1].keys.tolist()[0][0][0]


def test_a_fork_point_with_no_tip_to_view_is_not_stored(monkeypatch):
    from tests.support.apc_manager_support import _cache

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator, stored = _capture_coordinator(monkeypatch, manager)
    assert coordinator.store_checkpoint(list(range(10000)), _cache(10000), extra_hash=7)
    coordinator.flush_deferred_checkpoints()
    assert stored == {}, "a fork point without rows was stored"


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.9])
def test_a_request_with_a_checkpoint_policy_stores_the_fork_points_too(fraction):
    """Served chat requests carry a policy (head, turn and final points): the plan returned by checkpoint_lengths took the policy branch and
    never reached the fork points, so the single large prompt of a real server stored [24, 43008, 43254] and an edit restored 24 tokens."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(N))
    c = _coordinator(manager)
    policy = {"points": [(896, 0), (57344, 0), (58624, 0)], "written": 0}
    c.set_request(ids, policy)
    lengths = c.checkpoint_lengths(ids, set())
    forks = [n for n in lengths if manager.is_fork_point(ids[:n])]
    assert 3 <= len(forks) <= 8, lengths
    for n in lengths:
        assert not c.store_declines(n), n
        assert manager.store_exact_cache(ids[:n], _cache(n), extra_hash=7)
    edit = int(N * fraction)
    edited = ids[:edit] + [10**6 + k for k in range(N - edit)]
    hit = lookup(_coordinator(manager), edited)
    assert hit is not None, f"an edit at {edit} restored nothing: stored {lengths}"
    assert hit["prefix_len"] == max(p for p in lengths if p <= edit), (edit, lengths)


def test_a_fork_point_store_through_the_coordinator_publishes_no_policy_ttl():
    """Production 12-12 04:53: a fork point stored through ``store_checkpoint`` under a served request's policy raised
    StopIteration in ``_publish_checkpoint_policy`` (the fork length is not one of the policy's breakpoints), so every
    such store failed. A fork point has no client TTL; the publish skips it and the breakpoints still publish."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(N))
    c = _coordinator(manager)
    policy = {"points": [(896, 0), (57344, 0), (58624, 0)], "written": 0}
    c.set_request(ids, policy)
    lengths = c.checkpoint_lengths(ids, set())
    forks = [n for n in lengths if manager.is_fork_point(ids[:n])]
    assert forks
    for n in sorted(lengths):
        c._publish_checkpoint_policy(tuple(ids[:n]), 7, policy, None)
    assert policy["written"] == 58624


def test_a_request_with_a_checkpoint_policy_restores_a_fork_point():
    """The fork points were stored for requests with cache marks and refused at their lookup, because they are none of the
    marks; the test above looks up without marks, as no served chat does."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(N))
    c = _coordinator(manager)
    points = [(896, 300), (58624, 300)]
    policy = {"points": points, "writes": points, "lookup_points": [896, 58624]}
    asked = {**policy, "written": 0}
    c.set_request(ids, asked)
    lengths = c.checkpoint_lengths(ids, set())
    for n in lengths:
        assert manager.store_exact_cache(ids[:n], _cache(n), extra_hash=7)
        c._publish_checkpoint_policy(
            tuple(ids[:n]), 7, asked, None
        )  # as the store does
    edited = ids[:40000] + [10**6 + k for k in range(N - 40000)]
    other = _coordinator(manager)
    other.set_request(edited, {**policy, "written": 0})
    other.checkpoint_lengths(edited, set())
    hit = lookup(other, edited)
    best = max(n for n in lengths if n <= 40000)
    assert best > 896 and hit is not None and hit["prefix_len"] == best
