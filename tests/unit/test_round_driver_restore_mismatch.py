"""A restore the driver refuses (layer-count mismatch) served nothing: its hit stats are taken back."""

import contextlib
from types import SimpleNamespace

import mlx.core as mx  # noqa: F401

from yunshu_engine.round_driver.driver import RoundDriver


def test_refused_warm_cache_retracts_the_lookup_hit():
    d = object.__new__(RoundDriver)
    retracted = []

    class Apc:
        media_checkpoint = False
        manager = SimpleNamespace(
            lock=contextlib.nullcontext(),
            stats=SimpleNamespace(restored_tokens=0),
            exact_cache_min_tokens=0,
            retract_lookup=retracted.append,
        )

        def lookup(self, *a, **k):
            # three layers where the row's cache has two: a spec on/off layout mismatch
            return {"prefix_len": 8, "warm_cache": ["w0", "w1", "w2"]}

        def prepare_prefill(self, *a, **k):
            pass

        def checkpoint_lengths(self, *a, **k):
            return []

    d.apc = object()
    d._apc_manager = object()
    d._new_coordinator = lambda m: Apc()
    d.apc_salt = lambda *a: 0
    d._media_ids = set()
    d.chunk = 4
    d._seed_window = lambda row: None
    req = SimpleNamespace(
        speech_tap=None,
        use_apc=True,
        cache_store=True,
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
        ckpts=[],
        salt=None,
    )
    d._restore(row)
    assert row.hit == 0 and row.cache == ["c0", "c1"]
    assert retracted == [8]
