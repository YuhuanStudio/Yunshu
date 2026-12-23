"""The prefix caches of all loaded models share one RAM budget (B-115, review H94)."""

from __future__ import annotations

import itertools

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.lock_order import Tracker  # noqa: E402
from yunshu_engine import apc_manager as am  # noqa: E402
from yunshu_engine import settings  # noqa: E402
from yunshu_engine.apc.shared_budget import whole  # noqa: E402
from yunshu_engine.memory_ledger import Kind, MemoryLedger  # noqa: E402

GB, MB = 1 << 30, 1 << 20
IDLE_S = 1800.0


@pytest.fixture
def now():
    return [0.0]


@pytest.fixture
def ledger(monkeypatch, now):
    values = {"YUNSHU_APC_MEMORY_GB": None, "YUNSHU_APC_CONVERSATION_IDLE_S": IDLE_S}
    real = settings.get
    monkeypatch.setattr(
        settings, "get", lambda n: values[n] if n in values else real(n)
    )
    monkeypatch.setattr(am, "total_memory_bytes", lambda: 128 * GB)
    it = MemoryLedger(clock=lambda: now[0])
    it.reserve("w", Kind.WEIGHTS, 60 * GB)
    it.values = values
    return it


# --- the arithmetic ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "held, sizes, want, keep, goes",
    [
        (19, (19,), 1, 15, (0, 0)),  # H94 P1a: whole, or not at all
        (19, (4, 15), 1, 15, (1, 4)),
        (19, (4, 15), 9, 15, (1, 4)),
        (19, (4, 15), None, 0, (2, 19)),
        (20, (4, 15), None, 0, (2, 19)),  # one byte belongs to no checkpoint
        (19, (4, 5, 10), 4, 0, (1, 4)),
        (19, (0, 4, 15), 3, 0, (2, 4)),  # a view owns nothing
        (0, (), 5, 0, (0, 0)),
    ],
)
def test_checkpoints_go_whole(held, sizes, want, keep, goes):
    assert whole(held, sizes, want, keep) == goes


class Model:
    """A stand-in cache of whole checkpoints; sizes in GiB."""

    def __init__(self, ledger, name, own):
        self.own, self.entries, self.replies = own * GB, [], 0
        self.share = ledger.caches.join(name, self, lambda: self.replies > 0)

    def own_max_bytes(self):
        return self.own

    def held(self):
        return sum(self.entries), tuple(self.entries)

    def count_held(self):
        pass

    def give(self, want, keep):
        n, freed = whole(*self.held(), want, keep)
        del self.entries[:n]
        return freed

    def store(self, gb, *, background=False):
        """Whether it was kept in RAM (``YunshuAPCManager._make_room`` without the free memory)."""
        size, held = gb * GB, sum(self.entries)
        limit = self.share.limit(background=background)
        limit = self.own if limit is None else min(self.own, limit)
        if size > limit or (background and self.share.in_use() and held + size > limit):
            return False
        self.share.claim(
            min(held + size, limit), background=background, worth=lambda n: True
        )
        while sum(self.entries) + size > limit:
            self.entries.pop(0)
        self.entries.append(size)
        if not background:
            self.share.note_use()
        return True

    @property
    def gb(self):
        return [n // GB for n in self.entries]


@pytest.mark.parametrize("n, weights", itertools.product([2, 3, 5], [0, 40, 60]))
def test_the_1_gib_in_front_of_the_ssd_stays_whole(ledger, n, weights):
    """The default: as before for any number of models, however little is left beside them."""
    ledger.reserve("more", Kind.WEIGHTS, weights * GB)
    models = [Model(ledger, str(i), 1) for i in range(n)]
    for background in (False, True):
        for m in models:
            m.entries.clear()
            assert m.store(1, background=background)
    assert [m.gb for m in models] == [[1]] * n


def test_two_models_no_longer_take_twice_the_room(ledger):
    a, b = Model(ledger, "a", 30), Model(ledger, "b", 30)
    for _ in range(12):
        assert a.store(5) and b.store(5)
    assert a.gb == b.gb == [5, 5, 5]  # 60 before


def test_the_setting_is_the_total(ledger):
    ledger.values["YUNSHU_APC_MEMORY_GB"] = 16.0
    a, b = Model(ledger, "a", 16), Model(ledger, "b", 16)
    for _ in range(12):
        a.store(4)
        b.store(4)
    assert a.gb == b.gb == [4, 4]


def test_what_nobody_uses_goes_first_and_the_oldest_of_it(ledger, now):
    old, older, busy, me = (Model(ledger, n, 32) for n in ("o", "p", "b", "m"))
    assert older.store(6)
    now[0] = 1.0
    assert old.store(6)
    now[0] = IDLE_S + 2
    assert busy.store(8)
    assert me.store(8) and me.store(4)
    assert (older.gb, old.gb, busy.gb, me.gb) == ([6], [6], [8], [8, 4])
    assert me.store(3)
    assert (older.gb, old.gb, busy.gb) == ([], [6], [8])
    assert me.store(6)
    assert (old.gb, busy.gb, me.gb) == ([], [8], [8, 4, 3, 6])


def test_a_person_never_loses_a_checkpoint_to_background_work(ledger):
    """Every size of three checkpoints of a person against a batch on the other model, and on the same one."""
    for sizes in itertools.product([2, 9, 15, 19], repeat=2):
        for batch in (1, 5, 12, 16, 29):
            for same in (False, True):
                ledger.caches.leave("a")
                ledger.caches.leave("b")
                a, b = Model(ledger, "a", 30), Model(ledger, "b", 30)
                for gb in sizes:
                    b.store(gb)
                before = list(b.gb)
                kept = (b if same else a).store(batch, background=True)
                assert b.gb[: len(before)] == before, (sizes, batch, same)
                assert sum(a.gb) + sum(b.gb) <= 30
                assert kept is (sum(before) + batch <= 30)


def test_an_unloaded_model_leaves_the_budget(ledger):
    a, b = Model(ledger, "a", 30), Model(ledger, "b", 30)
    b.store(15)
    assert a.share.limit(background=False) == 15 * GB
    ledger.unregister_source("b")
    assert a.share.limit(background=False) is None


# --- two real caches, one MiB for each GiB of the review's cases ----------------------------------------------------


def _pair(ledger, monkeypatch, total, disk=None):
    ledger.values["YUNSHU_APC_MEMORY_GB"] = total * MB / GB
    monkeypatch.setattr(am.YunshuAPCManager, "_memory_headroom", lambda self: 64 * GB)
    # no SSD: a checkpoint that is dropped is gone
    monkeypatch.setattr(am.YunshuAPCManager, "_tier_unreliable", lambda self, n: True)
    out = []
    for name in ("a", "b"):
        m = am.YunshuAPCManager(
            num_blocks=4,
            block_size=16,
            disk=disk and disk(name),
            overrides={"memory_max_gb": total * MB / GB},
        )
        m.replies = 0
        m.share = ledger.caches.join(name, m, lambda m=m: m.replies > 0)
        out.append(m)
    return out


def _tokens(name, n=1024):
    return tuple(range(name * 100_000, name * 100_000 + n))


def _store(mgr, name, mb, *, background=False):
    """Store a checkpoint of ``mb`` MiB; whether it is in RAM."""
    from mlx_vlm.models.cache import KVCache

    cache = KVCache()
    # 2 arrays of 1 x 2 x 1024 x (128 per MiB) x 2 bytes
    cache.keys = mx.full((1, 2, 1024, 128 * mb), name, dtype=mx.bfloat16)
    cache.values = mx.ones((1, 2, 1024, 128 * mb), dtype=mx.bfloat16)
    cache.offset = 1024
    mx.eval(cache.keys, cache.values)
    with am.background_row(background):
        mgr.store_exact_cache(_tokens(name), [cache])
    return _tokens(name) in [tuple(e.token_ids) for e in mgr._exact_cache.values()]


def _serves(mgr, name):
    got = mgr.lookup_exact_cache((*_tokens(name), 7))
    return got[1] == 1024 and float(got[0][0].keys[0, 0, 0, 0]) == name


def _mb(mgr):
    return mgr.resident_bytes() // MB


@pytest.mark.parametrize("total, person, batch", [(30, 19, 12), (15, 9, 7)])
def test_a_batch_beside_a_long_conversation(ledger, monkeypatch, total, person, batch):
    """H94 P1a. The batch line's first checkpoint threw the person's only one away."""
    a, b = _pair(ledger, monkeypatch, total)
    assert _store(b, 1, person)
    assert not _store(a, 2, batch, background=True)
    assert _mb(a) == 0 and _serves(b, 1)
    assert a._own_max_bytes == total * MB  # nor is the budget raised for it
    assert _store(a, 3, total - person, background=True)  # what nobody holds
    assert _serves(b, 1)


def test_a_batch_on_the_model_a_person_uses(ledger, monkeypatch):
    _, b = _pair(ledger, monkeypatch, 30)
    assert _store(b, 1, 19)
    assert not _store(b, 2, 12, background=True)
    assert _serves(b, 1)
    assert _store(b, 3, 11, background=True) and _serves(b, 1)


@pytest.mark.parametrize("total, first, second", [(30, 19, 12), (15, 9, 7)])
def test_two_long_conversations(ledger, monkeypatch, now, total, first, second):
    """Neither throws the other's only checkpoint away; the later one is not kept."""
    a, b = _pair(ledger, monkeypatch, total)
    assert _store(b, 1, first)
    assert not _store(a, 2, second)
    assert _serves(b, 1) and _mb(a) == 0
    now[0] = IDLE_S + 1  # the first one is over
    assert _store(a, 2, second)
    assert _serves(a, 2) and _mb(b) == 0


@pytest.mark.parametrize("total, filled, person", [(30, 15, 19), (15, 14, 9)])
def test_a_batch_keeps_no_part_from_a_person(
    ledger, monkeypatch, total, filled, person
):
    """H94 P1b."""
    a, b = _pair(ledger, monkeypatch, total)
    assert _store(b, 1, filled, background=True)
    with am.background_row():
        assert _serves(b, 1)  # a batch reads it, too
    assert a.memory_max_bytes == total * MB
    assert _store(a, 2, person)
    assert _serves(a, 2) and _mb(b) == 0


def test_only_what_is_beyond_its_part_goes_for_another_conversation(
    ledger, monkeypatch
):
    a, b = _pair(ledger, monkeypatch, 30)
    for i, mb in enumerate((6, 6, 8, 9), 1):
        assert _store(b, i, mb)
    assert _store(a, 5, 10)  # 9 missing: the two oldest go, and 17 stay
    assert (_mb(a), _mb(b)) == (10, 17)
    assert _serves(b, 3) and _serves(b, 4) and _serves(a, 5)
    assert not _store(a, 6, 14)  # b's next one would leave it with 9 of its 15


@pytest.mark.parametrize("how", ["hit", "reply", "neither"])
def test_reading_and_a_running_reply_are_use(ledger, monkeypatch, now, how):
    """H94 P2b."""
    a, b = _pair(ledger, monkeypatch, 30)
    assert _store(b, 1, 19)
    now[0] = IDLE_S - 1
    if how == "hit":
        assert _serves(b, 1)
    b.replies = int(how == "reply")
    now[0] = 2 * IDLE_S - 2
    kept = _store(a, 2, 12)
    assert kept is (how == "neither")
    b.replies = 0  # the end of the reply counts, not its start
    if how != "neither":
        assert not _store(a, 2, 12)
        assert _serves(b, 1)


def test_a_fork_point_takes_free_room_only(ledger, monkeypatch, now):
    """H94 P2a."""
    a, b = _pair(ledger, monkeypatch, 30)
    monkeypatch.setattr(a, "is_fork_point", lambda ids: ids[0] >= 200_000)
    assert _store(b, 1, 19)
    now[0] = IDLE_S + 1  # nobody uses it, and still
    assert not _store(a, 2, 12)
    assert _serves(b, 1)
    assert _store(a, 3, 11)
    assert _mb(b) == 19


def test_nothing_is_given_for_a_checkpoint_the_free_memory_refuses(
    ledger, monkeypatch, now
):
    a, b = _pair(ledger, monkeypatch, 30)
    assert _store(b, 1, 19)
    now[0] = IDLE_S + 1
    monkeypatch.setattr(am.YunshuAPCManager, "_memory_headroom", lambda self: 0)
    assert not _store(a, 2, 12)
    assert _mb(b) == 19


def test_a_cache_on_its_own_is_as_before(ledger, monkeypatch):
    a, _ = _pair(ledger, monkeypatch, 30)
    ledger.caches.leave("b")
    assert a.memory_max_bytes == 30 * MB
    for i in range(1, 5):
        assert _store(a, i, 12, background=i == 3)
    assert _mb(a) == 24


def test_a_model_that_joins_finds_what_the_first_one_holds(ledger, monkeypatch):
    a, b = _pair(ledger, monkeypatch, 30)
    ledger.caches.leave("b")
    assert _store(a, 1, 19)
    b.share = ledger.caches.join("b", b, lambda: False)
    assert b.memory_max_bytes == 11 * MB


def test_no_lock_of_one_cache_is_taken_under_a_lock_of_the_other(
    ledger, monkeypatch, now, tmp_path
):
    """With an SSD store behind both: what one gives is written there, and still served."""
    tracker = Tracker()
    a, b = _pair(
        ledger,
        monkeypatch,
        30,
        disk=lambda name: am.SpillDiskStore(tmp_path, namespace=name, num_workers=1),
    )
    for name, m in (("a", a), ("b", b)):
        for lock in ("lock", "_plock", "_persist_lock"):
            setattr(m, lock, tracker.wrap(f"{name}.{lock}", getattr(m, lock)))
        for lock in ("_in_flight_lock", "_index_lock"):
            setattr(m.disk, lock, tracker.wrap(f"{name}.{lock}", getattr(m.disk, lock)))
    try:
        assert _store(b, 1, 19)
        now[0] = IDLE_S + 1
        assert _store(a, 2, 12)  # b gives its checkpoint
        assert _mb(b) == 0
        b.disk.flush()
        assert _serves(b, 1)  # from the SSD; a is in use, so it is not kept beside it
        now[0] = 2 * IDLE_S + 3
        assert _serves(b, 1) and _mb(b) == 19  # kept now: a gave its own
        a.disk.flush()
        assert _serves(a, 2)
        assert tracker.edges
        assert [e for e in tracker.edges if e[0][0] != e[1][0]] == []
    finally:
        for m in (a, b):
            m.close()
