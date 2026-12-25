"""Five features had no engagement counter, so a served run could not prove they ran (the Omni cells stayed partial).
Each is counted where it is applied: KV precision per quantized row, idle trim per trim, GC policy per install,
empty-prompt refusal per refusal, the prefill stride rule per load."""

import contextlib
import gc

import pytest

from yunshu_engine import engagement


def _count(name):
    return engagement.snapshot().get(name, {}).get("count", 0)


def test_empty_prompt_refusal_is_counted():
    from yunshu_engine.context_budget import EmptyPromptError, require_non_empty_prompt

    engagement.reset()
    require_non_empty_prompt([1])
    assert _count("empty_prompt_refusal") == 0
    with pytest.raises(EmptyPromptError):
        require_non_empty_prompt([])
    assert _count("empty_prompt_refusal") == 1


def test_idle_trim_is_counted(monkeypatch):
    from yunshu_engine import footprint_sampler, idle_memory, mlx_executor
    from yunshu_engine.kernels import buffer_cache

    monkeypatch.setattr(buffer_cache, "clear_restore_buffers", lambda: None)
    monkeypatch.setattr(idle_memory.gc, "collect", lambda: None)
    monkeypatch.setattr(idle_memory, "_gib", lambda: (1, 0))
    monkeypatch.setattr(mlx_executor, "sync_and_clear_cache", lambda: None)
    monkeypatch.setattr(footprint_sampler, "return_freed_heap", lambda: 0)
    engagement.reset()
    idle_memory._trim()
    assert _count("idle_memory_return") == 1


def test_gc_policy_install_is_counted_and_default_is_not():
    from yunshu_engine import gc_policy

    engagement.reset()
    assert gc_policy.install("default") is None
    assert _count("gc_policy") == 0
    try:
        gc_policy.install("freeze")
        assert _count("gc_policy") == 1
    finally:
        gc.unfreeze()


def test_prefill_stride_rule_is_counted_when_the_grid_applies():
    from yunshu_engine.runner_build import apc_prefill_stride

    engagement.reset()
    assert apc_prefill_stride(False, False, False, 2048) == 0
    assert _count("prefill_stride_rule") == 0
    assert apc_prefill_stride(False, False, False, 2048, generic=True) == 2048
    assert _count("prefill_stride_rule") == 1


def test_int8_kv_rows_are_counted_per_row():
    import mlx.core as mx
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.round_driver import generic as g

    class Row:
        n = 4

        def __init__(self):
            c = KVCache()
            c.update_and_fetch(mx.zeros((1, 2, 4, 32)), mx.zeros((1, 2, 4, 32)))
            self.cache = [c]

    batch = g.GenericBatch.__new__(g.GenericBatch)
    batch.kv_format = "int8"
    engagement.reset()
    rows = [Row(), Row()]
    with contextlib.suppress(
        AttributeError
    ):  # the base join needs a full batch; the counter is taken before it
        g.GenericBatch.join(batch, rows)
    assert _count("kv_precision") == 2


def test_ragged_kv_is_counted_per_row_slot():
    from yunshu_engine.round_driver.batch import Slots

    engagement.reset()
    slots = Slots(2)
    slots.alloc()
    slots.alloc()
    assert _count("ragged_kv") == 2


def test_apc_publish_gate_is_counted_before_the_finite_check(monkeypatch):
    from yunshu_engine import apc_manager

    engagement.reset()
    monkeypatch.setattr(apc_manager, "recurrent_state_finite", lambda cache: False)
    m = apc_manager.YunshuAPCManager.__new__(apc_manager.YunshuAPCManager)
    m.prefill_alignment = 0
    m.prefill_grid = None
    m.enforce_anchor_budget = lambda: 0
    m.stats = type("S", (), {"record_reject": lambda *a, **k: None})()
    # a non-finite state is refused, the gate ran
    assert m.store_exact_cache([1, 2, 3], []) is False
    assert _count("finite_state_publish") == 1
