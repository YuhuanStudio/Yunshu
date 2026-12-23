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
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402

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
