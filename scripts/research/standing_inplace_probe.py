"""What the standing hand-over copies today: for each cache of a finished reply, its class, held rows and capacity,
whether the row snapshot's arrays are the cache's own objects, and the memory the snapshot adds.

Run under pytest (it drives a real tiny engine): m3run --model ... -- python -m pytest -q -s <this file>."""

from __future__ import annotations

import gc

import mlx.core as mx
import pytest
from tests.unit.test_background_pause_real_model import (
    QWEN4,
    QWEN35,
    _checkpoint,
    _drive,
    _job,
    _prompts,
    _with_engine,
)


def arrays(cache) -> list:
    keys, values = getattr(cache, "keys", None), getattr(cache, "values", None)
    return [a for a in (keys, values) if isinstance(a, mx.array)]


@pytest.mark.parametrize("name", [QWEN35, QWEN4], ids=["qwen35", "qwen4"])
@pytest.mark.parametrize("draft", ["mtp", "off"])
def test_probe(name, draft, monkeypatch):
    from mlx_vlm.apc import snapshot_prompt_cache_row

    model = _checkpoint(name)
    if model is None:
        pytest.skip(f"{name} is not installed")
    monkeypatch.setenv("YUNSHU_DRAFT", draft)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")

    def work(runner, tokenizer):
        ids, _ = _prompts(tokenizer, 2 * runner.driver.idle_budget + 77)
        job = _job(runner, ids, 0)
        _drive(runner, job)
        pending = runner.__dict__.get("_decode_pending")
        assert pending is not None, "no reply cache is held"
        caches = pending[2]
        total = 0
        for i, c in enumerate(caches):
            own = arrays(c)
            total += sum(a.nbytes for a in own)
            if i < 3 or i >= len(caches) - 2:
                print(
                    f"layer {i}: {type(c).__name__} offset {getattr(c, 'offset', None)} "
                    f"capacity {own[0].shape[-2] if own else None} batch {own[0].shape[0] if own else None}"
                )
        mx.eval(
            *[x for c in caches for x in arrays(c)]
        )  # what is still lazy is no copy of the hand-over
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        from yunshu_engine import batch_runner as br

        mine = br._own_row(caches)
        assert mine is not None
        mx.eval(*[x for r in mine for x in arrays(r)])
        print(
            f"{name} draft={draft}: own row adds {(mx.get_active_memory() - before) / 2**20:.1f} MiB"
        )
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        rows = snapshot_prompt_cache_row(caches, 0, clone=False)
        assert rows is not None
        added = mx.get_active_memory() - before
        peak = mx.get_peak_memory() - before
        same = sum(
            all(x is y for x, y in zip(arrays(a), arrays(b), strict=True))
            for a, b in zip(caches, rows, strict=True)
            if arrays(a)
        )
        with_kv = sum(1 for c in caches if arrays(c))
        print(
            f"{name} draft={draft}: {len(caches)} caches ({with_kv} with K/V, {total / 2**20:.1f} MiB); snapshot "
            f"adds {added / 2**20:.1f} MiB (peak +{peak / 2**20:.1f}); same array objects in {same} of {with_kv}; "
            f"row capacity {[arrays(r)[0].shape[-2] for r in rows if arrays(r)][:3]} "
            f"offset {[r.offset for r in rows if arrays(r)][:3]}"
        )

    _with_engine(model, work)


@pytest.mark.parametrize("room", [0, 4096], ids=["exact", "spare"])
@pytest.mark.parametrize("kind", ["plain", "qsa"])
def test_what_each_cache_class_copies(kind, room):
    """One evaluated row of 32 MiB K and V, with and without spare capacity: what each hand-over allocates."""
    from mlx_vlm.apc import snapshot_prompt_cache_row
    from mlx_vlm.models.cache import KVCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    from yunshu_engine import batch_runner as br

    for how in ("own row", "row snapshot"):
        c = (QSAKVCache if kind == "qsa" else KVCache)()
        c.keys = mx.random.normal((1, 2, 8192 + room, 512), dtype=mx.bfloat16)
        c.values = mx.random.normal((1, 2, 8192 + room, 512), dtype=mx.bfloat16)
        c.offset = 8192
        mx.eval(c.keys, c.values)
        gc.collect()  # the last round's arrays must not be freed inside this measurement
        mx.synchronize()
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        rows = (
            br._own_row([c])
            if how == "own row"
            else snapshot_prompt_cache_row([c], 0, clone=False)
        )
        mx.eval(*arrays(rows[0]))
        print(
            f"{kind} room={room} {how}: peak +{(mx.get_peak_memory() - before) / 2**20:.1f} MiB, "
            f"row capacity {rows[0].keys.shape[-2]}"
        )
        del rows, c
