"""Nothing in the prefix cache refers to an array whose evaluation failed.

MLX marks an array of a failed evaluation as evaluated, whatever its buffer holds. A checkpoint copy re-points the older checkpoints
of the conversation at its buffers before it is evaluated; when that failed they stayed in the cache and later requests were answered
from them, wrong and without an error. Here every evaluation of a store fails once, its arrays filled with garbage."""

from __future__ import annotations

import threading

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from tests.support.apc_write_behind_support import _disk_mgr  # noqa: E402
from tests.support.driver_layers import layer  # noqa: E402
from tests.support.round_driver_dense_support import tiny_dense  # noqa: E402
from tests.support.round_driver_generic_support import (  # noqa: E402
    TinyLM,
    prompt,
    prompt_kwargs,
)
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402
from yunshu_engine.round_driver import replay  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

GARBAGE = -7.0
FAILED = "[METAL] Command buffer execution failed: Caused GPU Timeout Error"


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    replay.clear()
    yield
    mx.set_default_device(device)


def _arrays(x):
    if isinstance(x, mx.array):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _arrays(y)


class Evals:
    """Counts the evaluations of this thread while ``on``; the ``at``-th leaves garbage and raises."""

    def __init__(self, monkeypatch, at):
        self.at, self.n, self.on, self.fired = at, 0, False, False
        real, home = mx.eval, threading.get_ident()

        def evaluate(*args):
            if not self.on or threading.get_ident() != home:
                return real(*args)
            n, self.n = self.n, self.n + 1
            if n != self.at:
                return real(*args)
            self.fired = True
            for a in _arrays(args):
                a[...] = mx.full(a.shape, GARBAGE, dtype=a.dtype)
                real(a)
            raise RuntimeError(FAILED)

        monkeypatch.setattr(mx, "eval", evaluate)


# ── the manager: rows that say their own position ──────────────────────────────────────────


def cells(n):
    """A K/V cell whose row ``i`` holds ``i + 1`` and a recurrent state that holds ``n``; the K/V is lazy, as a capture's copy."""
    rows = mx.broadcast_to(mx.arange(1, n + 1)[None, None, :, None], (1, 1, n, 8))
    kv = KVCache()
    kv.update_and_fetch(rows.astype(mx.float32), rows.astype(mx.float32) * 1)
    state = ArraysCache(1)
    state[0] = mx.zeros((1, 8)) + n
    return [kv, state]


def wrong(ids, cache):
    n, kv = len(ids), cache[0]
    rows = mx.arange(1, n + 1).astype(mx.float32)
    good = [
        mx.array_equal(a[0, 0, :n, c], rows).item()
        for a in (kv.keys, kv.values)
        for c in (0, 7)
    ]
    return not (all(good) and mx.all(cache[1][0] == n).item())


ALL = list(range(1, 4000))
TURNS = (1024, 2048, 2560, 3072)


def conversation(manager, evals, *, owned):
    """Every turn restores the one before and stores a longer checkpoint; the last store runs under ``evals``."""
    for n in TURNS:
        manager.begin_request()
        manager.lookup_exact_cache([*ALL[:n], 9], extra_hash=7)
        evals.on = n == TURNS[-1]
        try:
            if owned:  # what the driver does: capture, then flush
                views = manager.share_anchor_rows_lazy(ALL[:n], cache := cells(n), 7)
                try:
                    mx.eval([cache[0].keys, cache[0].values, cache[1][0]])
                    if views:
                        mx.eval(views)
                        manager.anchors_proved()
                    manager.store_exact_cache(ALL[:n], cache, extra_hash=7, _owned=True)
                finally:
                    manager.finish_anchor_sharing()
            else:
                manager.store_exact_cache(ALL[:n], cells(n), extra_hash=7)
        except RuntimeError as exc:
            assert str(exc) == FAILED
        finally:
            evals.on = False


@pytest.mark.parametrize("owned", [False, True], ids=["store", "flush"])
def test_a_store_that_fails_leaves_no_unwritten_rows(tmp_path, monkeypatch, owned):
    at, shared = 0, 0
    while True:
        with monkeypatch.context() as m:
            evals = Evals(m, at)
            manager = _disk_mgr(tmp_path / str(at), persist_on_store=True)
            conversation(manager, evals, owned=owned)
        entries = list(manager._exact_cache.values())
        assert not [
            len(e.token_ids) for e in entries if wrong(e.token_ids, e.prompt_cache)
        ], at
        assert not manager._unproved
        if not owned and not manager.holds_exact(ALL[: TURNS[-1]], 7):
            # re-pointed at the row's live buffers, which nobody frees while such a checkpoint is kept
            assert not set(manager._last_shared_keys) & set(manager._exact_cache), at
        if not evals.fired:
            shared = len(manager._kv_share)
        manager.close()
        # what a restart finds on the SSD
        again = _disk_mgr(tmp_path / str(at), persist_on_store=True)
        for n in TURNS:
            cache, got = again.lookup_exact_cache([*ALL[:n], 9], extra_hash=7)
            assert cache is None or not wrong(ALL[:got], cache), (at, n, got)
        again.close()
        if not evals.fired:
            break
        at += 1
    assert at >= 2 and shared, "no store failed, or no checkpoint shares rows"


def test_a_store_evaluates_everything_before_the_entry_is_in_the_table(monkeypatch):
    """A cache handed over with arrays nobody has evaluated yet, and no SSD tier whose writer would ask for them."""
    manager = _manager()
    manager.exact_cache_min_tokens = 16
    with monkeypatch.context() as m:
        evals = Evals(m, 0)
        evals.on = True
        with pytest.raises(RuntimeError, match="GPU Timeout"):
            manager.store_exact_cache(ALL[:64], cells(64), extra_hash=7, _owned=True)
    assert evals.fired and not manager._exact_cache


@pytest.mark.parametrize("text", [FAILED, "disk gone"])
def test_a_device_failure_while_a_write_is_queued_goes_up(tmp_path, monkeypatch, text):
    """The entry was written before; the rows whose work was queued beside the writer's copy must hear of the failure."""
    manager = _disk_mgr(tmp_path, persist_on_store=True)

    def write_now(*a):
        raise RuntimeError(text)

    monkeypatch.setattr(manager.disk, "write_now", write_now)
    store = lambda: manager.store_exact_cache(ALL[:1024], cells(1024), extra_hash=7)  # noqa: E731
    if text == FAILED:
        with pytest.raises(RuntimeError, match="GPU Timeout"):
            store()
    else:
        assert store()
    (entry,) = manager._exact_cache.values()
    assert not wrong(entry.token_ids, entry.prompt_cache)
    manager.close()


def test_the_writer_waits_for_a_checkpoint_whose_new_rows_are_not_proved(tmp_path):
    manager = _disk_mgr(tmp_path, persist_on_store=False)
    assert manager.store_exact_cache(ALL[:1024], cells(1024), extra_hash=7)
    (key,) = manager._exact_cache
    manager._unpersisted[key] = None
    manager._unproved.add(key)
    manager._drain_unpersisted()
    assert key in manager._unpersisted and not manager.persist_queued
    manager.anchors_proved()
    manager._drain_unpersisted()
    assert key not in manager._unpersisted and manager.persist_queued == 1
    manager.close()


# ── the round driver ───────────────────────────────────────────────────────────────────────


def _build(kind):
    if kind == "generic":
        lm = TinyLM()
        return (
            lambda: RoundDriver(
                lm, layer=layer("generic", lm), stop_tokens=set(), chunk=8
            ),
            lambda ids: prompt_kwargs(lm, ids),
        )
    model = tiny_dense()
    lm = model.language_model
    return (
        lambda: RoundDriver(
            model, layer=layer("dense", lm), stop_tokens=set(), chunk=8
        ),
        lambda ids: {
            "inputs_embeds": lm.model.embed_tokens(mx.array(ids, dtype=mx.int32))[None]
        },
    )


def _manager():
    m = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 16},
    )
    m._memory_headroom = lambda: 64 << 30  # not the host's business here
    m.exact_cache_min_tokens = 4
    return m


def _answers(driver, kwargs, prompts):
    out = {k: [] for k in range(len(prompts))}
    for k, ids in enumerate(prompts):
        driver.add(Request(ids, 9, handle=k, prompt_kwargs=kwargs(ids), draft=False))
        while driver.busy():
            for e in driver.step():
                out[e.handle].append(e.token)
        assert not driver.failed
    return out


@pytest.mark.parametrize("kind", ["generic", "dense"])
def test_later_answers_are_right_after_a_failed_checkpoint_copy(monkeypatch, kind):
    new, kwargs = _build(kind)
    base = (prompt(18) + prompt(11, salt=3) + prompt(23, salt=5)) * 8
    turns = [base[:n] for n in (64, 128, 208, 304)]
    edited = [[*t, 5, 9, 2] for t in turns]  # the conversation goes back to a turn
    want = _answers(new(), kwargs, turns), _answers(new(), kwargs, edited)
    at = 0
    while True:
        replay.clear()
        driver = new()
        driver._apc_manager = driver.apc = _manager()
        with monkeypatch.context() as m:
            evals = Evals(m, at)
            flush = driver._flush_pending

            def flushed(pending, evals=evals, flush=flush):
                evals.on = True
                try:
                    return flush(pending)
                finally:
                    evals.on = False

            m.setattr(driver, "_flush_pending", flushed)
            got = _answers(driver, kwargs, turns)
        assert (got, _answers(driver, kwargs, edited)) == want, at
        if not evals.fired:
            break
        at += 1
    assert at >= 4, "the flushes evaluated nothing"
    assert driver._apc_manager._kv_share, "no checkpoint shares rows"
