"""A long conversation keeps no copy of its K/V per turn (12-23: a 20-turn chat grew from 35 to 100 GB).

One conversation of twelve turns with long "tool results" on a tiny Qwen4, the collector off as the server's deferred
policy leaves it between full collections. After every turn what Metal holds beyond the weights must be what the engine
says it holds (prefix cache, standing reply, held reply, restore pool, writes in flight), plus a fixed overhead: growth of
the unexplained part above the first turn's stays under one checkpoint of the conversation.
"""

from __future__ import annotations

import gc
import os
import random
import time
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

TURNS = 12
STEP = 2000


def _model() -> Path | None:
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    for p in (root / "tiny" / "qwen4_moe_small", root / "qwen4_moe_small"):
        if (p / "config.json").is_file():
            return p
    return None


def _settled() -> int:
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    return mx.get_active_memory()


def _nbytes(rows) -> int:
    from yunshu_engine.round_driver.contracts import cache_buffers

    return sum(a.nbytes for c in rows for a in cache_buffers([c]))


# pause 0: the next turn arrives while the finished reply is still held for it (an agent's tool loop)
@pytest.mark.parametrize("pause", [0.6, 0.0], ids=["idle", "back-to-back"])
@pytest.mark.parametrize("budget_gb", [0.02, 1.0], ids=["over-budget", "in-ram"])
def test_a_long_conversation_keeps_no_copy_per_turn(
    budget_gb, pause, monkeypatch, tmp_path
):
    import asyncio

    from yunshu_engine.batch_runner import RunStats
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import buffer_cache

    model = _model()
    if model is None:
        pytest.skip("tiny/qwen4_moe_small is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(tmp_path / "apc"))
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", str(budget_gb))
    monkeypatch.setenv("YUNSHU_APC_REFERENCE_MIN_GB", "0.001")
    # a small helper under load sheds the entries the accounting is about
    monkeypatch.setattr(
        "yunshu_engine.batch_runner.BatchRunner._shed_under_pressure", lambda self: None
    )
    rng = random.Random(1)

    async def run() -> list[tuple[int, int, int]]:
        engine = Engine(str(model))
        await engine.start()
        runner = engine._batch_runner
        apc = runner.apc_manager
        per_token = runner.memory_gate.kv_per_token

        def known() -> int:
            """What the engine says it holds."""
            standing = apc.__dict__.get("_standing")
            return (
                apc.resident_bytes()
                + (_nbytes(standing[1]) if standing else 0)
                + runner.held_decode_bytes()
                + buffer_cache.restore_buffer_bytes()
            )

        # what an earlier test's engine left in a module (97 MiB, seen since 12-24) goes with this engine's first request:
        # the base is read after one request of its own, when the figure stands still
        warm = [rng.randrange(10, 900) for _ in range(64)]
        list(runner.iter_tokens(warm, max_tokens=8, stats=RunStats()))

        def forget() -> None:
            """The warm request leaves nothing: its reply's buffers have room for a next turn that nobody counts."""
            runner.release_held_decode()
            apc.clear()

        engine._executor.submit(forget).result()
        base = -1
        while base != (base := _settled() - known()):
            time.sleep(0.05)
        ids = [rng.randrange(10, 900) for _ in range(STEP)]
        seen = []
        try:
            for _ in range(TURNS):
                out = list(runner.iter_tokens(ids, max_tokens=8, stats=RunStats()))
                time.sleep(pause)
                engine._executor.submit(lambda: None).result()
                if apc.disk is not None:
                    apc.disk.flush()
                mx.synchronize()
                mx.clear_cache()
                unknown = mx.get_active_memory() - base - known()
                # and the other way: a cache that says it holds more than Metal does would hide a leak above
                # (8 MiB: a buffer of the test before this one may go after ``base`` was read; a checkpoint is far larger)
                assert apc.resident_bytes() <= mx.get_active_memory() - base + (8 << 20)
                assert apc.evictable_bytes() <= apc.resident_bytes()
                seen.append((len(ids), int(unknown), len(ids) * per_token))
                fresh = [rng.randrange(10, 900) for _ in range(STEP)]
                ids = ids + [int(t) for t in out] + fresh
        finally:
            await engine.stop()
        return seen

    gc.collect()
    gc.disable()
    try:
        # SPEC-112: on a short host the gate holds the turn and the idle shedder drops APC RAM entries, so what the
        # engine says it holds and what Metal holds part company; this test is about the accounting, not the host
        with fixed_host(monkeypatch):
            seen = asyncio.run(run())
    finally:
        gc.enable()
    print("turn_memory", budget_gb, pause, [(t, u >> 20) for t, u, _ in seen])
    first = seen[1][1]  # after the second turn: every lazily built table exists
    for tokens, unknown, checkpoint in seen[2:]:
        assert unknown - first < checkpoint, (
            f"{(unknown - first) >> 20} MiB nobody accounts for at {tokens} tokens "
            f"(one checkpoint is {checkpoint >> 20} MiB): {[(t, u >> 20) for t, u, _ in seen]}"
        )
