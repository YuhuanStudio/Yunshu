"""A failure after the warm cache was applied must fall back to a cold, coordinator-free row."""

import contextlib
from types import SimpleNamespace

import mlx.core as mx  # noqa: F401

from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.round_driver.recovery import Recovery


def test_restore_failure_after_warm_apply_goes_cold():
    d = object.__new__(RoundDriver)
    d.recovery = Recovery(d)
    warm = ["w0", "w1"]

    class Apc:
        media_checkpoint = False
        manager = SimpleNamespace(
            lock=contextlib.nullcontext(),
            stats=SimpleNamespace(restored_tokens=0),
            retract_lookup=lambda n: None,
        )

        def lookup(self, *a, **k):
            return {"prefix_len": 8, "warm_cache": warm}

        def prepare_prefill(self, *a, **k):
            raise RuntimeError("prepare failed")

    d.apc = object()
    d._apc_manager = object()
    d._new_coordinator = lambda m: Apc()
    d.apc_salt = lambda *a: 0
    d._media_ids = set()
    d.chunk = 4
    d._new_cache = lambda: ["fresh0", "fresh1"]
    d.head = None
    d.dflash = None
    req = SimpleNamespace(
        speech_tap=None,
        use_apc=True,
        prompt_logprobs=None,
        ids=list(range(16)),
        embeds=None,
        media=False,
        cache_plan=None,
        extra_hash=0,
    )
    row = SimpleNamespace(
        req=req,
        cache=["c0", "c1"],
        mtp_cache=None,
        ngram=None,
        apc=None,
        hit=0,
        done=0,
        restore_point=None,
        ckpts=[1],
        salt=None,
    )
    d._restore(row)
    assert row.hit == 0 and row.done == 0
    assert row.cache == ["fresh0", "fresh1"]
    assert row.apc is None
    assert row.restore_point is None


def test_restore_failure_after_seed_clears_the_drafter_window_and_the_count():
    d = object.__new__(RoundDriver)
    d.recovery = Recovery(d)
    stats = SimpleNamespace(restored_tokens=0)

    class Apc:
        media_checkpoint = False
        manager = SimpleNamespace(
            lock=contextlib.nullcontext(),
            stats=stats,
            exact_cache_min_tokens=0,
            retract_lookup=lambda n: None,
        )

        def lookup(self, *a, **k):
            return {"prefix_len": 8, "warm_cache": ["w0", "w1"]}

        def prepare_prefill(self, *a, **k):
            pass

        def checkpoint_lengths(self, *a, **k):
            raise RuntimeError("plan failed")

    class Dflash:
        def __init__(self):
            self.hidden = {}

        def leave(self, rows):
            for r in rows:
                self.hidden.pop(id(r), None)

    d.apc = object()
    d._apc_manager = object()
    d._new_coordinator = lambda m: Apc()
    d.apc_salt = lambda *a: 0
    d._media_ids = set()
    d.chunk = 4
    d._new_cache = lambda: ["fresh0", "fresh1"]
    d.head = None
    d.dflash = Dflash()
    req = SimpleNamespace(
        speech_tap=None,
        use_apc=True,
        prompt_logprobs=None,
        ids=list(range(16)),
        embeds=None,
        media=False,
        cache_plan=None,
        extra_hash=0,
    )
    row = SimpleNamespace(
        req=req,
        cache=["c0", "c1"],
        mtp_cache=None,
        ngram=None,
        apc=None,
        hit=0,
        done=0,
        restore_point=None,
        ckpts=[1],
        salt=None,
    )
    d._seed_window = lambda r: d.dflash.hidden.__setitem__(id(r), "window")
    d._restore(row)
    assert row.hit == 0 and row.apc is None
    assert d.dflash.hidden == {}
    assert stats.restored_tokens == 0
