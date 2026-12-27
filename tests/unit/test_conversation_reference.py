"""Only an affordable conversation tip gets next-turn room below the large-reference floor."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support import cache_cells as cells  # noqa: E402
from tests.support.apc_manager_support import _coordinator, _mgr  # noqa: E402
from yunshu_engine import apc_reference as reference  # noqa: E402
from yunshu_engine import settings  # noqa: E402
from yunshu_engine.round_driver import driver as rd  # noqa: E402


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 4)
    monkeypatch.setattr(reference, "TIP_REFERENCE_MIN_BYTES", 1280)
    monkeypatch.setattr(rd, "REFERENCE_HEADROOM_TOKENS", 40)
    yield
    settings.clear_overrides()
    mx.set_default_device(previous)


@pytest.fixture()
def indexed(monkeypatch):
    from tests.support.qsa_segments import install_reader
    from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap

    install_reader(monkeypatch)
    installed = getattr(
        cap._language().QSAKVCache.__dict__.get("update_indexer"),
        "_yunshu_index_capacity",
        False,
    )
    cap.install()
    yield
    if not installed:
        cap.uninstall()


def driver(slot=False):
    d = rd.RoundDriver.__new__(rd.RoundDriver)
    d.layer = SimpleNamespace(
        caps=SimpleNamespace(slot_decode=slot), apc_view=lambda caches: caches
    )
    d._republishes = lambda: slot
    return d


def row(cache, coordinator, *, n=cells.N, conversation=1):
    return SimpleNamespace(
        req=SimpleNamespace(ids=[conversation] + list(range(1, n + 8))),
        ckpts=[n // 2, n],
        reference_point=None,
        restore_point=None,
        cache=cache,
        mtp_cache=None,
        apc=coordinator,
        salt=0,
    )


def test_large_reference_floor_and_off_keep_their_meaning():
    gib = 1 << 30
    assert reference.wants_reference(4 * gib, 5 * gib, gib)
    assert not reference.wants_reference(3 * gib, 5 * gib, gib)
    assert reference.wants_reference(2 * gib, 3 * gib, 4 * gib)
    assert not reference.wants_reference(2 * gib, 3 * gib, 4 * gib, tip=False)
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 0)
    assert not reference.wants_reference(5 * gib, 6 * gib, 16 * gib)


@pytest.mark.parametrize("slot", [False, True], ids=["end", "join"])
@pytest.mark.parametrize("kind", ["kv", "qsa", "hybrid", "ring", "ring-wrapped"])
def test_only_the_last_ready_checkpoint_moves_below_the_large_floor(
    kind, slot, indexed
):
    cache = cells.make(kind)
    manager = _mgr()
    coordinator = _coordinator(manager)
    d, r = driver(slot), row(cache, coordinator)
    assert not d._reference_capture(r, cells.N // 2)
    ready = kind in {"kv", "qsa", "hybrid"}
    assert d._reference_capture(r, cells.N) is ready
    if not ready:
        return
    before = cells.contents(cache)
    d._republish_reference(r, cache)
    entry = next(iter(manager._exact_cache.values())).prompt_cache
    assert cells.contents(entry) == before
    adopted = manager._try_adopt_exact_entry(r.req.ids, (), {}, cells.N)
    assert adopted is not None
    alone = cells.isolated(adopted[0])
    cells.decode(adopted[0], 100)
    cells.decode(alone, 100)
    assert cells.contents(adopted[0]) == cells.contents(alone)


def test_join_padding_follows_the_first_token_and_slot_copy(monkeypatch):
    """The real join publisher sees real cells only once the slot batch has taken its copy."""
    from contextlib import nullcontext

    cache = cells.make("hybrid")
    manager = _mgr()
    r = row(cache, _coordinator(manager))
    r.finished, r.restore_point = False, None
    d = driver(True)
    assert d._reference_capture(r, cells.N)
    d.rows, d._pending_join, d._pending_heads = [r], [r], {}
    d.head = None
    d._writing = nullcontext
    d._republish_restore = lambda *args: None
    order, slots = ["first token delivered"], []

    def join(rows):
        slots.extend(cells.isolated(rows[0].cache))
        rows[0].cache = rows[0].mtp_cache = None
        order.append("slot copy settled")

    d.batch = SimpleNamespace(join=join, arrays=lambda: [])
    pad = rd._padded_rows

    def padded(a, allowance):
        order.append("padding")
        assert r.cache is None and len(slots) == len(cache)
        return pad(a, allowance)

    monkeypatch.setattr(rd, "_padded_rows", padded)
    assert "padding" not in order
    d._finish_join()
    assert order[:2] == ["first token delivered", "slot copy settled"]
    assert order[2:] == ["padding", "padding"]
    stored = next(iter(manager._exact_cache.values())).prompt_cache
    frozen = cells.contents(stored)
    cells.decode(slots, 200)
    assert cells.contents(stored) == frozen


def test_small_tip_requires_room_in_the_ram_budget_and_on_the_host():
    manager = _mgr()
    cache = cells.make("kv")
    r = row(cache, _coordinator(manager))
    manager.memory_max_bytes = 1
    assert not driver()._reference_capture(r, cells.N)
    manager.memory_max_bytes = 1 << 30
    manager._memory_headroom = lambda: 0
    assert not driver()._reference_capture(r, cells.N)


@pytest.mark.parametrize("budget", [1, 4, 16])
@pytest.mark.parametrize("conversations", [1, 5, 20])
@pytest.mark.parametrize("slot", [False, True], ids=["end", "join"])
def test_padded_conversations_obey_the_total_budget(budget, conversations, slot):
    """1 KiB stands for 1 GiB: 1.5 logical + 0.625 spare per independent tip.

    Real KVCache cells and the real manager evict/refuse stores. No simulated byte
    counter stands in for the tier's accounting.
    """
    from mlx_vlm.models.cache import KVCache

    manager = _mgr()
    manager.memory_max_bytes = budget * 1024
    manager._exact_cache_max = 64
    manager._memory_headroom = lambda: 64 << 30
    settings.set_override("YUNSHU_APC_MEMORY_GB", budget * 1024 / (1 << 30))
    d = driver(slot)
    for conversation in range(conversations):
        cell = KVCache()
        cell.keys = mx.ones((1, 1, 96, 4), mx.bfloat16)
        cell.values = cell.keys + 1
        cell.offset = 96
        r = row([cell], _coordinator(manager), n=96, conversation=conversation)
        if d._reference_capture(r, 96):
            d._republish_reference(r, [cell])
        else:
            manager.store_exact_cache(r.req.ids[:96], [cell])
        assert manager.memory_max_bytes == budget * 1024
        assert manager._resident_bytes_locked() <= budget * 1024
    assert len(manager._exact_cache) <= min(conversations, budget * 1024 // 2176)


def test_small_reference_followup_tokens_equal_the_cold_run(monkeypatch):
    from tests.unit.test_round_driver_reference_checkpoint_flashnext import _session

    monkeypatch.setattr(reference, "TIP_REFERENCE_MIN_BYTES", 1)
    copied, hits, _ = _session(0)
    moved, moved_hits, captures = _session(4)
    assert captures >= 1 and moved_hits[1] == hits[1] > 0
    assert moved == copied and moved[1] == moved[0]
