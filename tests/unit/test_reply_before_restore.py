"""B-649: a held or standing reply that reaches as far as the SSD checkpoint makes reading that checkpoint pointless."""

import threading
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

from yunshu_engine import apc_manager as apm  # noqa: E402
from yunshu_engine import batch_runner as vbr  # noqa: E402

BLOCK, SALT = 16, 0
CHECKPOINT = list(range(1, 65))  # the SSD holds the first 64 tokens
REPLY = CHECKPOINT + list(range(65, 97))  # the reply cache holds 96
FOLLOW_UP = REPLY + list(range(200, 216))


def _caches(n):
    c = KVCache()
    c.keys, c.values = mx.random.normal((1, 2, n, 64)), mx.random.normal((1, 2, n, 64))
    c.offset = n
    mx.eval(c.keys, c.values)
    return [c]


@pytest.fixture
def manager(tmp_path):
    disk = apm.SpillDiskStore(
        tmp_path / "apc", namespace="own", num_workers=1, max_bytes=1 << 30
    )
    disk.queue_max_bytes = 1 << 30
    mgr = apm.YunshuAPCManager(
        num_blocks=64,
        block_size=BLOCK,
        disk=disk,
        overrides={"memory_max_gb": 1},
        persist_on_store=True,
    )
    mgr._memory_headroom = lambda: 64 << 30
    assert mgr.store_exact_cache(tuple(CHECKPOINT), _caches(64), _any_length=True)
    disk.flush()
    mgr.clear_tier("ram")
    assert mgr._disk_hit(FOLLOW_UP, SALT)[0][1] == 64
    return mgr


def _runner(manager, monkeypatch):
    r = vbr.BatchRunner.__new__(vbr.BatchRunner)
    r._lock, r._executor = threading.Lock(), None
    r.apc_manager = manager
    # a drafting row and a plain one have their own namespaces, as on the driver
    r.driver = SimpleNamespace(
        apc_salt=lambda extra, d, n: SALT + d,
        will_draft=lambda draft, **_: draft,
        ngram_ok=lambda req: False,
    )
    r._driver_extra_hash = lambda job: SALT
    asked = []
    monkeypatch.setattr(
        manager, "restore_begin", lambda ids, salts: asked.append("ticket")
    )
    monkeypatch.setattr(
        manager,
        "prefetch_ready",
        lambda ids, salts, memo=None: asked.append("files") or True,
    )
    return r, asked


class _Fake(SimpleNamespace):
    pass  # weakly referenced by ``_decode_follows``, as a job is


def _job(ids, priority=0):
    return _Fake(
        ids=ids, priority=priority, ngram=False, cache_plan=None, generated=[], driver=None,
        cache_salt=None, adapter=None, key_ids=None, apc_salt=SALT, guide=None, processors=[],
        sampling=None, logprobs=False, allow_draft=False, budget=None, prompt_logprobs=None,
    )  # fmt: skip


def _hold(runner, rows):
    prev = _job(REPLY[: rows - 2])
    prev.generated = REPLY[rows - 2 : rows]
    group = SimpleNamespace(reply_tokens=REPLY[:rows], driver_salt=SALT)
    runner._decode_pending = (group, prev, _caches(rows), None)


def _both_steps(runner, job):
    runner._ssd_wait(job, [])


@pytest.mark.parametrize("where", ["held", "standing"])
def test_nothing_is_read_for_a_turn_the_reply_already_covers(
    manager, monkeypatch, where
):
    r, asked = _runner(manager, monkeypatch)
    if where == "held":
        _hold(r, len(REPLY))
    else:
        manager._standing = (tuple(REPLY), _caches(len(REPLY)), SALT)
    _both_steps(r, _job(FOLLOW_UP))
    assert asked == []


@pytest.mark.parametrize(
    "case", ["diverging", "another salt", "shorter", "background", "nothing held"]
)
def test_otherwise_the_checkpoint_is_read(manager, monkeypatch, case):
    r, asked = _runner(manager, monkeypatch)
    ids, priority = FOLLOW_UP, 0
    if case == "diverging":
        ids = REPLY[:70] + [999] + FOLLOW_UP[71:]
        _hold(r, len(REPLY))
    elif case == "another salt":
        manager._standing = (tuple(REPLY), _caches(len(REPLY)), SALT + 1)
    elif case == "shorter":  # the reply holds less than the SSD checkpoint
        manager._standing = (tuple(REPLY[:32]), _caches(32), SALT)
    elif case == "background":
        priority = -1
        _hold(r, len(REPLY))
    _both_steps(r, _job(ids, priority))
    assert asked == ["files", "ticket"]


def test_the_question_takes_the_salt_of_the_row_itself(manager, monkeypatch):
    """H150 Y1: a reply written without drafting does not cover a turn that drafts, which reads the SSD copy."""
    r, asked = _runner(manager, monkeypatch)
    manager._standing = (tuple(REPLY), _caches(len(REPLY)), SALT)
    assert manager.store_exact_cache(
        tuple(CHECKPOINT), _caches(64), extra_hash=SALT + 1, _any_length=True
    )
    manager.disk.flush()
    manager.clear_tier("ram")
    job = _job(FOLLOW_UP)
    job.allow_draft = True
    _both_steps(r, job)
    assert asked == ["files", "ticket"]


def test_a_guide_that_runs_as_a_processor_keeps_the_row_from_drafting(
    manager, monkeypatch
):
    r, _ = _runner(manager, monkeypatch)
    r._driver_guide = lambda job: False
    job = _job(FOLLOW_UP)
    job.allow_draft, job.guide = True, object()
    assert r._own_salt(job, r.driver) == SALT


def test_the_answer_is_kept_until_the_held_reply_changes(manager, monkeypatch):
    """H150 Y2: matching a long prompt again before every slice costs milliseconds."""
    r, _ = _runner(manager, monkeypatch)
    manager._standing = (tuple(REPLY[:32]), _caches(32), SALT)
    looked = []
    find = manager._disk_hit
    monkeypatch.setattr(manager, "_disk_hit", lambda *a: looked.append(1) or find(*a))
    job = _job(FOLLOW_UP)
    assert not r._reply_covers_disk(job) and not r._reply_covers_disk(job)
    assert len(looked) == 1
    manager._standing = (tuple(REPLY), _caches(len(REPLY)), SALT)
    assert r._reply_covers_disk(job) and len(looked) == 2
    manager._standing = None
    assert not r._reply_covers_disk(job)
