"""The prefix caches of all loaded models share one RAM budget (B-115, review H94)."""

from __future__ import annotations

import itertools

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.lock_order import Tracker  # noqa: E402
from yunshu_engine import apc_manager as am  # noqa: E402
from yunshu_engine import settings  # noqa: E402
from yunshu_engine.apc.shared_budget import Held  # noqa: E402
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
    "background, persons, want, keep, goes",
    [
        ((), (19,), 1, 15, (0, 0)),  # H94 P1a: whole, or not at all
        ((), (4, 15), 1, 15, (1, 4)),
        ((), (4, 15), 9, 15, (1, 4)),
        ((), (4, 15), None, 0, (2, 19)),
        ((), (4, 5, 10), 4, 0, (1, 4)),
        ((), (0, 4, 15), 3, 0, (2, 4)),  # a view owns nothing
        ((), (), 5, 0, (0, 0)),
        # what only background work used goes first, and does not count for a person's part (H94 F2)
        ((12, 3), (15,), 14, 15, (2, 15)),
        ((12, 3), (15,), 16, 15, (2, 15)),
        ((12, 3), (4, 15), 16, 15, (3, 19)),
        ((12, 3), (4, 15), None, None, (2, 15)),
        ((), (4, 15), 1, None, (0, 0)),
    ],
)
def test_checkpoints_go_whole(background, persons, want, keep, goes):
    held = Held(sum(background) + sum(persons) + 1, background, persons)
    assert held.goes(want, keep) == goes


class Model:
    """A stand-in cache of whole checkpoints; sizes in GiB."""

    def __init__(self, ledger, name, own):
        self.own, self.background, self.persons, self.replies = own * GB, [], [], 0
        self.share = ledger.caches.join(name, self, lambda: self.replies > 0)

    def own_max_bytes(self):
        return self.own

    def held(self):
        both = (tuple(self.background), tuple(self.persons))
        return Held(sum(map(sum, both)), *both)

    def count_held(self):
        pass

    def give(self, want, keep):
        n, freed = self.held().goes(want, keep)
        ours = min(n, len(self.background))
        del self.background[:ours], self.persons[: n - ours]
        return freed

    def store(self, gb, *, background=False):
        """Whether it was kept in RAM (``YunshuAPCManager._shared_room`` without the free memory)."""
        size, limit = gb * GB, self.share.limit(background=background)
        limit = self.own if limit is None else min(self.own, limit)
        if size > limit:
            return False
        kept = background and self.share.in_use()
        short = self.held().nbytes + size - limit
        if kept and self.held().goes(None, None)[1] < short:
            return False
        self.give(short, None if kept else 0)
        self.share.claim(
            min(self.held().nbytes + size, limit),
            background=background,
            worth=lambda n: True,
        )
        (self.background if background else self.persons).append(size)
        if not background:
            self.share.note_use()
        return True

    @property
    def gb(self):
        return [n // GB for n in (*self.background, *self.persons)]


@pytest.mark.parametrize("n, weights", itertools.product([2, 3, 5], [0, 40, 60]))
def test_the_1_gib_in_front_of_the_ssd_stays_whole(ledger, n, weights):
    """The default: as before for any number of models, however little is left beside them."""
    ledger.reserve("more", Kind.WEIGHTS, weights * GB)
    models = [Model(ledger, str(i), 1) for i in range(n)]
    for background in (False, True):
        for m in models:
            m.background.clear()
            m.persons.clear()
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
    """Every size of two checkpoints of a person and one of a batch, against a batch on the other model and the same one."""
    for *sizes, old in itertools.product([2, 9, 15, 19], [2, 9, 15, 19], [0, 3, 8]):
        for batch in (1, 5, 12, 16, 29):
            for same in (False, True):
                ledger.caches.leave("a")
                ledger.caches.leave("b")
                a, b = Model(ledger, "a", 30), Model(ledger, "b", 30)
                for gb in sizes:
                    b.store(gb)
                if old:
                    b.store(old, background=True)
                before = list(b.persons)
                kept = (b if same else a).store(batch, background=True)
                assert b.persons == before, (sizes, old, batch, same)
                assert sum(a.gb) + sum(b.gb) <= 30
                # what an earlier batch holds is in nobody's way (H94 F2)
                assert kept is (sum(before) // GB + batch <= 30)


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


def _kv(name, mb, n=1024):
    from mlx_vlm.models.cache import KVCache

    cache = KVCache()
    width = 128 * mb * 1024 // n  # 2 arrays of 1 x 2 x n x width x 2 bytes
    cache.keys = mx.full((1, 2, n, width), name, dtype=mx.bfloat16)
    cache.values = mx.ones((1, 2, n, width), dtype=mx.bfloat16)
    cache.offset = n
    mx.eval(cache.keys, cache.values)
    return cache


def _store(mgr, name, mb, *, background=False):
    """Store a checkpoint of ``mb`` MiB; whether it is in RAM."""
    with am.background_row(background):
        mgr.store_exact_cache(_tokens(name), [_kv(name, mb)])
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


@pytest.mark.parametrize("ssd", [True, False])
def test_one_model_alone_keeps_a_persons_checkpoints_from_a_batch(
    ledger, monkeypatch, now, ssd
):
    """H94 F1. A person's own turns replace each other as before."""
    a, _ = _pair(ledger, monkeypatch, 30)
    monkeypatch.setattr(
        am.YunshuAPCManager, "_tier_unreliable", lambda self, n: not ssd
    )
    ledger.caches.leave("b")
    assert a.memory_max_bytes == 30 * MB
    assert _store(a, 1, 12) and _store(a, 2, 12)
    assert not _store(a, 3, 8, background=True)
    assert _store(a, 4, 6, background=True) and _store(a, 5, 5, background=True)
    assert _mb(a) == 29 and _serves(a, 1) and _serves(a, 2)  # the batch's first went
    assert _store(a, 6, 12)  # a person's: the batch's goes first, then the oldest
    assert _mb(a) == 24 and _serves(a, 6) and not _serves(a, 1)
    now[0] = IDLE_S + 1
    assert _store(a, 7, 20, background=True)  # nobody uses it any more


def test_only_the_persons_part_of_a_cache_is_kept(ledger, monkeypatch):
    """H94 F2: a batch's 14 GiB beside a person's 5 in one model went unused by the other one."""
    a, b = _pair(ledger, monkeypatch, 30)
    # the person's turn is the older one, and nothing else protects it
    b._exact_cache.protect = lambda key: False
    assert _store(b, 1, 5) and _store(b, 2, 14, background=True)
    assert _store(a, 3, 20)
    assert (_mb(a), _mb(b)) == (20, 5) and _serves(b, 1)
    # a person reads what a batch stored: it is that person's from then on
    a, b = _pair(ledger, monkeypatch, 30)
    assert _store(b, 1, 14, background=True) and _serves(b, 1)
    assert not _store(a, 3, 20, background=True) and _serves(b, 1)


@pytest.mark.parametrize("flush", [False, True])
def test_a_turn_without_room_leaves_the_one_before_it(
    ledger, monkeypatch, caplog, flush
):
    """No SSD: the longer checkpoint replaced the earlier one and was then not kept, so both were gone (H94 F3)."""
    a, b = _pair(ledger, monkeypatch, 30)
    assert _store(b, 1, 19) and _store(a, 2, 6)
    longer = (*_tokens(2), *range(900_000, 901_024))
    cache = _kv(2, 14, n=2048)
    with caplog.at_level("WARNING"):
        if flush:
            assert a.kept_out([cache])
        else:
            assert not a.store_exact_cache(longer, [cache])
    assert _serves(a, 2) and _serves(b, 1)
    assert "is not kept" in caplog.text and "14.00 GiB" not in caplog.text
    assert not a.kept_out([_kv(2, 10, n=2048)])


def test_a_turn_the_macs_memory_refuses_leaves_the_one_before_it(ledger, monkeypatch):
    """Within the budget, but this Mac is short: both were gone (H97 R6)."""
    a, _ = _pair(ledger, monkeypatch, 30)
    assert _store(a, 1, 6)
    longer = (*_tokens(1), *range(900_000, 901_024))
    a._static_reserve = GB
    with monkeypatch.context() as short:
        short.setattr(am.YunshuAPCManager, "_memory_headroom", lambda self: 0)
        assert not a.store_exact_cache(longer, [_kv(1, 8, n=2048)])
    assert _serves(a, 1)


def test_a_batchs_turn_without_room_leaves_its_earlier_one(ledger, monkeypatch):
    a, _ = _pair(ledger, monkeypatch, 30)
    assert _store(a, 1, 19) and _store(a, 2, 8, background=True)
    longer = (*_tokens(2), *range(900_000, 901_024))
    with am.background_row():
        assert a.kept_out([_kv(2, 12, n=2048)])
        assert not a.store_exact_cache(longer, [_kv(2, 12, n=2048)])
        assert _serves(a, 2) and _serves(a, 1)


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
