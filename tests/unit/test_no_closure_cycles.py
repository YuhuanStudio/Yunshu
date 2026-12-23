"""Nothing a request's cache passes through may leave a reference cycle behind.

12-23: ``own_cache`` had a nested function that called itself. Its closure is a cycle holding the cache it was given,
so each turn's K/V stayed until a full collection (the server defers those): a chat of 20 turns to 171K tokens held one
copy of the context per turn, 35 -> 100 GB. These tests run with the collector off: only reference counting frees.
"""

from __future__ import annotations

import gc
import weakref

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.cache import KVCache  # noqa: E402


@pytest.fixture(autouse=True)
def no_collector():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _kv() -> KVCache:
    cache = KVCache()
    cache.keys = mx.zeros((1, 2, 64, 4))
    cache.values = mx.zeros((1, 2, 64, 4))
    cache.offset = 10
    return cache


def test_owning_a_cache_leaves_the_original_to_be_freed():
    from yunshu_engine.apc_manager import own_cache

    cache = _kv()
    gone = weakref.ref(cache)
    owned = own_cache(cache)
    del cache
    assert gone() is None, "the original cache is still referenced"
    assert owned.offset == 10


def test_a_native_restore_leaves_the_checkpoint_it_read_to_be_freed():
    from yunshu_engine.kernels.cache_restore import clone_native_restore

    cache = _kv()
    gone = weakref.ref(cache)
    restored = clone_native_restore(cache, min_capacity_tokens=32, eval_targets=[])
    del cache
    assert restored is not None
    assert gone() is None, "the restored checkpoint is still referenced"


def test_flattening_a_call_leaves_no_cycle_around_its_arrays():
    from yunshu_engine.kernels import moe_rows

    gc.collect()
    leaves, spec = moe_rows.flatten(([mx.zeros((1, 1)), 3], {"a": 1}))
    moe_rows.unflatten(spec, leaves)
    assert gc.collect() == 0, "flatten / unflatten left cyclic garbage"


def test_planning_a_draft_tree_leaves_no_cycle_around_the_guide():
    from yunshu_engine.constrained_spec import plan_tree

    class Guide:
        words = 1

        def mask(self):
            import numpy as np

            return np.full(1, -1, dtype=np.int32)

        def checkpoint(self):
            return 0

        def restore(self, _):
            pass

        def feed(self, _):
            return True

    guide = Guide()
    gone = weakref.ref(guide)
    plan_tree(guide, [1, 2, 3], [-1, 0, 1])
    del guide
    assert gone() is None


def test_a_job_does_not_keep_the_reply_before_it_alive():
    """``_decode_follows`` remembers which held reply it judged: strongly, each job held the previous turn's job and
    cache through it, a chain as long as the conversation."""
    from yunshu_engine.batch_runner import BatchRunner

    class Job:
        def __init__(self, ids):
            self.ids, self.generated = ids, [7]

    runner = object.__new__(BatchRunner)
    previous = Job([1, 2, 3])
    gone = weakref.ref(previous)
    cache = Job(
        []
    )  # any object that can be weakly referenced stands for the held cache
    held = weakref.ref(cache)
    runner._decode_pending = (None, previous, [cache], None)
    follow = Job([1, 2, 3, 7, 8, 9])
    assert runner._decode_follows(follow) is True
    assert runner._decode_follows(follow) is True  # the memo answers
    del runner._decode_pending, previous, cache
    assert gone() is None and held() is None, "the earlier turn is still referenced"


def _cell(source, rows):
    from types import SimpleNamespace

    return SimpleNamespace(_k=source._k[..., :rows, :], _v=source._v[..., :rows, :])


def _buffer(rows):
    from types import SimpleNamespace

    return SimpleNamespace(_k=mx.zeros((1, 2, rows, 8)), _v=mx.zeros((1, 2, rows, 8)))


def _entry(*cells):
    from types import SimpleNamespace

    return SimpleNamespace(prompt_cache=list(cells))


def _bytes(cell) -> int:
    return cell._k.nbytes + cell._v.nbytes


def test_an_aliased_checkpoint_is_billed_for_the_whole_buffer_it_keeps():
    """A Qwen4 checkpoint is views of the row's K/V buffers: billed by its own rows, an anchor that outlived the row held
    the row's whole buffer (headroom included) for a fraction of its price, and the budget never evicted it."""
    from yunshu_engine import apc_manager as am

    row = _buffer(1000)
    views = {}
    for key, rows in (("a", 100), ("b", 300)):
        cell = _cell(row, rows)
        am._mark_pinned_buffer(cell, row)
        views[key] = _entry(cell)
    viewed = sum(_bytes(e.prompt_cache[0]) for e in views.values())
    held = am._pinned_beyond_views(views, {}, {})
    assert held == _bytes(row) - viewed  # two entries, one buffer: counted once
    token, size = views["a"].prompt_cache[0].__dict__["_yunshu_root"]
    assert isinstance(token, str) and isinstance(size, int)  # own_cache carries them
    new = _buffer(2000)  # the row moved to a new buffer
    moved = _cell(new, 10)
    am._mark_pinned_buffer(moved, new)
    assert am._pinned_beyond_views({**views, "c": _entry(moved)}, {}, {}) > held


def test_a_re_pointed_checkpoint_takes_the_mark_of_the_buffer_it_views():
    """Review H51: a stale mark billed the old buffer on top of the new one (one 4.7 GB buffer as 7.2)."""
    from yunshu_engine import apc_manager as am

    old, donor_row = _buffer(1000), _buffer(2000)
    donor, fork = _cell(donor_row, 1500), _cell(old, 100)
    am._mark_pinned_buffer(donor, donor_row)
    am._mark_pinned_buffer(fork, old)
    fork._k, fork._v = donor._k[..., :100, :], donor._v[..., :100, :]
    am._carry_mark(fork, donor)
    cache = {"tip": _entry(donor), "fork": _entry(fork)}
    shared = {"fork": ("tip", _bytes(fork))}  # billed nothing for its own K/V
    logical = _bytes(donor) + _bytes(fork)
    total = logical - _bytes(fork) + am._pinned_beyond_views(cache, shared, {})
    assert total == _bytes(donor_row), "one buffer, billed once"
    # the donor superseded: the fork point alone keeps the buffer, billed by the share accounting for its rows
    pinned = {"tip": _bytes(donor)}
    alone = {"fork": _entry(fork)}
    extra = am._pinned_beyond_views(alone, shared, pinned)
    assert _bytes(fork) - _bytes(fork) + pinned["tip"] + extra == _bytes(donor_row)
    fork2 = _cell(old, 100)
    am._mark_pinned_buffer(fork2, old)
    am._carry_mark(fork2, _cell(donor_row, 5))  # a donor without a mark
    assert "_yunshu_root" not in fork2.__dict__


# source-scan: a structure guard over the files a cache passes through; a self-calling closure there is a leak (above)
def test_no_self_calling_closure_on_the_paths_a_cache_passes_through():
    """Covered: the prefix cache, its storage and restore, the row batches, the runner, the drafter views and the draft
    tree. The engine's other self-calling closures walk schemas, grammars, kernel headers, settings and tool text."""
    import ast
    from pathlib import Path

    engine = Path(__file__).parents[2] / "python" / "yunshu_engine"
    covered = [
        *engine.glob("apc_*.py"),
        engine / "batch_runner.py",
        engine / "constrained_spec.py",
        engine / "kernels" / "cache_restore.py",
        engine / "kernels" / "moe_rows.py",
        engine / "arch" / "qwen35" / "dflash_fast.py",
        *(engine / "round_driver").glob("*.py"),
        *(engine / "blocks").glob("kv*.py"),
    ]
    found = []
    defs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for path in covered:
        for outer in ast.walk(ast.parse(path.read_text())):
            if not isinstance(outer, defs):
                continue
            inner = {
                n.name: n
                for n in ast.walk(outer)
                if isinstance(n, defs) and n is not outer
            }

            def refs(f, inner=inner):
                return {
                    x.id
                    for x in ast.walk(f)
                    if isinstance(x, ast.Name) and x.id in inner
                }

            for name, fn in inner.items():
                seen, todo = set(), list(refs(fn))
                while todo:
                    n = todo.pop()
                    if n not in seen:
                        seen.add(n)
                        todo += refs(inner[n])
                if name in seen:
                    found.append(f"{path.name}:{fn.lineno} {outer.name} -> {name}")
    assert not found, found
