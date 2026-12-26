"""B-641 / H142: a finished reply the real prefix cache refuses for room stays held for its follow-up."""

import threading
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from yunshu_engine import apc_manager as apm  # noqa: E402
from yunshu_engine import batch_runner as vbr  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner, _Job  # noqa: E402

PROMPT, REPLY = list(range(1, 41)), list(range(41, 61))


def _coordinator(memory_gb):
    manager = apm.YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        disk=None,
        overrides={"memory_max_gb": memory_gb},
    )
    manager._memory_headroom = lambda: 64 << 30
    if memory_gb < 1:
        manager.memory_max_bytes = (
            16  # no checkpoint fits, and nothing raises the ceiling for it
        )
        manager._raise_ram_ceiling = lambda size: None
    coord = object.__new__(apm._Coordinator)
    coord.manager, coord.model = manager, None
    coord.plan = SimpleNamespace(
        restorable=True, strategy="checkpoint", legacy_mode="exact"
    )
    return coord


def _caches(state=1.0):
    kv = KVCache()
    kv.keys = mx.random.normal((1, 2, 60, 64))
    kv.values = mx.random.normal((1, 2, 60, 64))
    kv.offset = 60
    gdn = ArraysCache(2)
    gdn.cache = [mx.full((1, 4), state), mx.zeros((1, 2, 4))]
    return [kv, gdn]


def _runner():
    r = BatchRunner.__new__(BatchRunner)
    r._lock, r._pending, r._executor = threading.Lock(), [], None
    return r


def _hold(coord, caches, priority=0):
    job = _Job.__new__(_Job)
    job.ids, job.generated, job.apc_salt, job.priority = (
        PROMPT,
        list(REPLY),
        0,
        priority,
    )
    group = SimpleNamespace(gen=SimpleNamespace(apc=coord), driver_salt=0, jobs={})
    r = _runner()
    r._decode_pending = (group, job, caches, None)
    r._decode_token = object()
    r._flush_decode_cache(keep_refused=True)
    return r


@pytest.fixture
def small():
    """A RAM budget no checkpoint fits, and no SSD tier: the real store says no for room."""
    return _coordinator(1e-6)


def test_the_real_store_refuses_for_room_and_the_reply_stays(small):
    r = _hold(small, _caches())
    assert small.manager.last_store_refusal in small.manager.NO_ROOM_REFUSALS
    assert r._reply_kept() and r.held_decode_bytes() > 0


def test_a_reply_the_store_took_is_not_held():
    r = _hold(_coordinator(1), _caches())
    assert "_decode_pending" not in r.__dict__


@pytest.mark.parametrize("memory_gb", [1e-6, 1], ids=["no room", "room"])
def test_a_state_gone_non_finite_is_never_held(memory_gb):
    """K3: the store may refuse it for room before it looks at the state, and the follow-up would resume it."""
    r = _hold(_coordinator(memory_gb), _caches(state=float("nan")))
    assert "_decode_pending" not in r.__dict__


def test_layers_of_different_lengths_are_never_held(small):
    caches = [*_caches(), _caches()[0]]
    caches[-1].offset = 50
    r = _hold(small, caches)
    assert "_decode_pending" not in r.__dict__


def test_a_background_reply_is_never_held(small):
    assert "_decode_pending" not in _hold(small, _caches(), priority=-1).__dict__


def test_it_counts_once_as_memory_in_use(small):
    """K2: no store will copy it, so nothing more is promised for it."""
    r = _hold(small, _caches())
    assert r.held_decode_bytes() > 0 and r.handover_bytes() == 0


def test_it_does_not_stop_other_replies_being_copied(small, monkeypatch):
    """K4: the bound on a held reply's copy is for one that will be copied."""
    r = _hold(small, _caches())
    monkeypatch.setattr(vbr, "BESIDE_COPY_MAX_BYTES", 16)
    r._reply_refusals = lambda row: []
    r.memory_gate = None
    assert r._reply_room(object(), 8)


def test_a_newer_reply_drops_it_without_offering_it_again(small, monkeypatch):
    r = _hold(small, _caches())
    asked = []
    monkeypatch.setattr(small, "store_decode_tail", lambda *a, **k: asked.append(1))
    job = _Job.__new__(_Job)
    job.ids, job.generated, job.priority = PROMPT, [], 0
    r._arm_decode_timer = lambda: None
    r._defer_decode_cache(
        SimpleNamespace(gen=SimpleNamespace(apc=None)), job, caches=[]
    )
    assert asked == [] and not r._reply_kept()


def test_memory_pressure_takes_it_before_the_prefix_cache(small):
    """K1."""
    r = _hold(small, _caches())
    asked = []
    r.apc_manager = SimpleNamespace(shed_ram=lambda want: asked.append(want) or 0)
    r.memory_gate = SimpleNamespace(pressure_shortfall=lambda: 1024)
    r.feature_store, r._last_shed, r._shed_stalled_until = None, 0.0, 0.0
    r._judge_last_shed = lambda now: None
    r._shed_under_pressure()
    assert "_decode_pending" not in r.__dict__ and asked == []


def test_it_is_released_when_no_follow_up_comes(small):
    r = _hold(small, _caches())
    token = r._decode_kept_token
    r._drop_kept_reply(object())  # a timer of an earlier reply
    assert r._reply_kept()
    r._drop_kept_reply(token)
    assert "_decode_pending" not in r.__dict__


@pytest.mark.parametrize("large, ttl", [(1, 600.0), (1 << 40, 1800.0)])
def test_how_long_it_waits(small, monkeypatch, large, ttl):
    started = []

    class _Timer:
        def __init__(self, seconds, fn):
            started.append(seconds)
            self.daemon = True

        def start(self):
            pass

    monkeypatch.setattr(vbr.threading, "Timer", _Timer)
    monkeypatch.setattr(vbr, "KEPT_REPLY_LARGE_BYTES", large)
    r = _runner()
    r._executor = SimpleNamespace(submit=lambda *a: None)
    r._keep_reply((None, None, _caches(), None))
    assert started == [ttl]


def test_a_background_reply_leaves_a_persons_kept_reply_alone(small, monkeypatch):
    """L1: the person's follow-up still resumes in place."""
    caches = _caches()
    r = _hold(small, caches)
    slot = r._decode_pending
    stored = []
    real = small.store_decode_tail
    monkeypatch.setattr(
        small,
        "store_decode_tail",
        lambda t, *a, **k: stored.append(t) or real(t, *a, **k),
    )
    job = _Job.__new__(_Job)
    job.ids, job.generated, job.apc_salt, job.priority = (
        list(range(100, 140)),
        list(range(140, 160)),
        0,
        -1,
    )
    r._arm_decode_timer = lambda: None
    r._defer_decode_cache(
        SimpleNamespace(gen=SimpleNamespace(apc=small), driver_salt=0, jobs={}),
        job,
        caches=_caches(),
    )
    assert len(stored) == 1  # the background reply was offered to the store
    assert r._decode_pending is slot and r._reply_kept()


def test_an_old_no_room_does_not_keep_a_reply(small):
    """L2: a reply that never reaches the store says nothing about room."""
    _hold(small, _caches())
    assert small.manager.last_store_refusal is not None
    caches = [*_caches(), _caches()[0]]
    caches[-1].offset = 50
    r = _hold(small, caches)
    assert "_decode_pending" not in r.__dict__
