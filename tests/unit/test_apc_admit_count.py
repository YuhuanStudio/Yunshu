"""A raising APC admission check keeps APC on and is counted as ``apc_admit_failed``."""

from types import SimpleNamespace

import mlx.core as mx  # noqa: F401  (the admit path builds an mx.array)

from yunshu_engine import fallbacks
from yunshu_engine.batch_runner import BatchRunner


def _raising_admit(ids):
    raise RuntimeError("admission probe exploded")


def test_raising_apc_admit_keeps_apc_on_and_counts_it():
    fallbacks.reset()
    runner = object.__new__(BatchRunner)
    runner.driver = object()
    runner.apc_manager = object()
    runner._apc_admit = _raising_admit
    admitted = []
    runner._admit_driver = lambda job, use_apc: admitted.append(use_apc)
    job = SimpleNamespace(
        ids=[1, 2, 3],
        priority=0,
        cache_plan=None,
        guide=None,
        processors=[],
        stats=SimpleNamespace(),
    )
    runner._admit(job, alone=False)
    assert admitted == [True]
    assert fallbacks.counts()["apc_admit_failed"]["count"] == 1
    fallbacks.reset()
