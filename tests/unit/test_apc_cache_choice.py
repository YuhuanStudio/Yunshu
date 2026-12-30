"""One choice among every source of a restore (H78): the reply cache, RAM, the SSD writer's memory and the SSD. The
longest one the prompt may really use wins; the reply cache is never lost to one it may not."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore, background_row  # noqa: E402

REPLY = 1270
PROMPT = list(range(2000))


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _kv(n):
    cell = KVCache()
    rows = mx.arange(n * 4, dtype=mx.float32).reshape(1, 1, n, 4)
    cell.update_and_fetch(rows, -rows)
    mx.eval(cell.keys, cell.values)
    return [cell]


@pytest.fixture(params=[_kv, _cache], ids=["plain", "hybrid"])
def make(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["no-plan", "plan"])
def plan(request):
    return request.param


@pytest.fixture
def tiers(tmp_path, monkeypatch):
    """A manager over a real SSD store whose writer can be held."""
    gate = threading.Event()
    gate.set()
    write = SpillDiskStore._write_payload

    def held(self, *args):
        gate.wait(60)
        return write(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload", held)
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    manager.disk = disk
    yield SimpleNamespace(m=manager, c=_coordinator(manager), disk=disk, gate=gate)
    gate.set()
    disk.flush()


def _reply(t, make):
    assert t.c.store_decode_tail(PROMPT[:REPLY], make(REPLY), extra_hash=7)
    t.disk.flush()


def _put(t, source, n, make, ids=None, extra=7):
    """A checkpoint of ``n`` tokens that only ``source`` holds."""
    ids = tuple(PROMPT if ids is None else ids)[:n]
    if source == "ram":
        t.m.store_exact_cache(list(ids), make(n), extra_hash=extra)
        return
    if source == "writer":
        t.gate.clear()
    key = _sequence_hash(ids, extra, t.m.block_size)
    t.m._spill(
        key,
        SimpleNamespace(prompt_cache=make(n), token_ids=ids, extra_hash=extra),
    )
    if source == "ssd":
        t.disk.flush()


def _restored(t, plan, points):
    if plan:
        policy = {
            "points": [(n, 300) for n in points],
            "writes": [(n, 300) for n in points],
            "lookup_points": list(points),
            "tail": max(points),
            "written": 0,
        }
        t.c.set_request(PROMPT, policy)
        for n in points:  # what a real store records: the spans it was prefilled in
            key = _sequence_hash(tuple(PROMPT[:n]), 7, t.m.block_size)
            t.m._span_plans[key] = tuple(p for p in points if p < n and p % 2048)
    hit = t.c.lookup(
        PROMPT,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    return 0 if hit is None else hit["prefix_len"]


@pytest.mark.parametrize("source", ["ram", "writer", "ssd"])
def test_the_longest_source_wins_over_the_reply_cache(tiers, make, plan, source):
    _reply(tiers, make)
    _put(tiers, source, 1536, make)
    assert _restored(tiers, plan, [1536]) == 1536


@pytest.mark.parametrize("source", ["ram", "writer", "ssd"])
def test_the_reply_cache_wins_over_a_shorter_one(tiers, make, plan, source):
    _reply(tiers, make)
    _put(tiers, source, 1024, make)
    assert _restored(tiers, plan, [1024]) == REPLY


@pytest.mark.parametrize("source", ["ram", "writer", "ssd"])
def test_a_longer_one_of_another_salt_costs_nothing(tiers, make, plan, source):
    _reply(tiers, make)
    _put(tiers, source, 1536, make, extra=8)
    assert _restored(tiers, plan, [1536]) == REPLY


@pytest.mark.parametrize("source", ["ram", "writer", "ssd"])
def test_a_longer_one_the_plan_refuses_leaves_the_reply_cache(tiers, make, source):
    _reply(tiers, make)
    _put(tiers, source, 1536, make)
    assert _restored(tiers, True, [2048]) == REPLY


@pytest.mark.parametrize("longer", ["ssd", "ram"])
def test_a_shorter_write_does_not_beat_another_tier(tiers, make, plan, longer):
    if longer == "ram" and make is _cache:
        pytest.skip("only a plain cache is cut at a shorter length")
    if longer == "ram" and not plan:
        pytest.skip(
            "without a plan no entry of another turn is cut, with or without a write"
        )
    if longer == "ssd":
        _put(tiers, "ssd", 576, make)
        best = 576
    else:  # a RAM entry of another turn sharing the first 512 tokens
        other = [
            *PROMPT[:512],
            *range(9000, 9192),
        ]  # 704: a stored length is 64-aligned
        _put(tiers, "ram", len(other), make, ids=other)
        best = 512
    _put(tiers, "writer", 256, make)
    assert _restored(tiers, plan, [256, 512, 576]) == best


def _ledger(t):
    m = t.m
    return (len(m.lookups), m.tier_hits["none"], m.stats.misses, m.stats.hits)


@pytest.mark.parametrize("source", ["ram", "writer", "ssd"])
def test_a_refused_longer_one_counts_one_lookup_and_no_miss(tiers, make, source):
    _reply(tiers, make)
    _put(tiers, source, 1536, make)
    before = _ledger(tiers)
    assert _restored(tiers, True, [2048]) == REPLY
    records, none, misses, hits = _ledger(tiers)
    assert (records - before[0], none - before[1], misses - before[2]) == (1, 0, 0)
    assert hits - before[3] == 1


def test_the_standing_reply_beats_its_own_copy_at_the_writer(tiers, make):
    tiers.c.offer_standing(PROMPT[:REPLY], make(REPLY), extra_hash=7)
    _put(tiers, "writer", REPLY, make)
    _put(tiers, "ram", 1536, make)
    hit = tiers.c.lookup(
        PROMPT,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda n: n <= REPLY,  # the longer one is refused
        prefix_has_media=lambda _: False,
    )
    assert hit["prefix_len"] == REPLY and hit.get("standing")


@pytest.mark.parametrize(("read_bps", "want"), [(1.0, REPLY), (1e15, 1536)])
def test_a_longer_one_on_the_ssd_must_save_more_than_reading_it_costs(
    tiers, make, plan, read_bps, want
):
    _reply(tiers, make)
    _put(tiers, "ssd", 1536, make)
    tiers.disk.observe_prefill(5000, 5.0)
    tiers.disk.eff_bps = read_bps
    assert _restored(tiers, plan, [1536]) == want


def test_an_ssd_read_and_a_prefill_are_measured_by_the_plain_store(tiers):
    disk = tiers.disk
    assert disk.worth_reading(0, 1)  # nothing measured yet
    disk.observe_prefill(100, 1.0)  # too short to say anything
    assert not disk.prefill_observed
    disk.observe_prefill(2000, 1.0)
    assert disk.prefill_tps == 2000
    # a chat's follow-up turns: 300 tokens and 0.6 s of fixed cost say nothing about the speed of a long prompt
    for _ in range(50):
        disk.observe_prefill(300, 0.65)
    disk.observe_prefill(5000, float("nan"))
    assert disk.prefill_tps == 2000
    disk.observe_prefill(8000, 8.0)  # a long one is believed, slower or not
    assert disk.prefill_tps == pytest.approx(1800)
    disk.exact_cache_bytes = lambda _h: 128 << 20
    disk._note_read(1, 0.5)
    assert disk.eff_bps == pytest.approx((128 << 20) / 0.5)
    assert not disk.worth_reading(1, 64)  # half a second to save 32 ms
    assert disk.worth_reading(1, 2000 * 2)


@pytest.mark.parametrize("extends", [False, True], ids=["another", "extending"])
def test_a_background_row_leaves_the_standing_reply_alone(tiers, make, extends):
    tiers.c.offer_standing(PROMPT[:REPLY], make(REPLY), extra_hash=7)
    held = tiers.m._standing
    ids = PROMPT if extends else [*range(5000, 6000)]
    with background_row():
        hit = tiers.c.lookup(
            ids,
            extra_hash=7,
            safe_lookup_min=0,
            suffix_is_text_only=lambda _: True,
            prefix_has_media=lambda _: False,
        )
    assert not (hit or {}).get("standing")
    assert tiers.m._standing is held
    assert _restored(tiers, False, [REPLY]) == REPLY  # the person's next turn


def test_a_first_short_turn_does_not_set_a_slow_rate(tiers):
    """The rate decides how much an eviction may leave unwritten and whether a multi-GiB write may stop the GPU thread."""
    tiers.disk.observe_prefill(260, 0.65)  # 400 tokens/s, nearly all of it fixed cost
    assert not tiers.disk.prefill_observed
