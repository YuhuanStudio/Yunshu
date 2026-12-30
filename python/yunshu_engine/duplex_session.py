"""Engine API for a session that owns a live row of the existing round driver."""

from __future__ import annotations

import asyncio

from .engine_work import run_engine_work
from .round_driver.duplex import DuplexRow


async def open_session(engine, *, voice, instructions, tools, temperature):
    runner = engine._batch_runner
    if runner is None or not engine.is_running:
        raise RuntimeError("The duplex model is not running")

    def make():
        from .arch.duplex import for_model

        return for_model(engine, voice, instructions, tools, temperature)

    row = DuplexRow(make, runner.wake_duplex)
    from .memory_admission import kv_bytes_per_token

    # Native cache dtype follows the checkpoint embeddings (normally bf16),
    # admitted conservatively at fp32 before any persistent KV is allocated.
    context = min(32768, engine.context_limit)
    persistent = kv_bytes_per_token(engine._config, kv_bytes=4) * context
    row.start_bytes = persistent + (512 << 20)
    # Attaching a mailbox allocates no device tensors. The first driver advance
    # admits this budget before building the backend; later advances ask again.
    # Do not wait in an async workspace lease here: that would pin the socket's
    # receive loop in admission while a disconnect waits behind response.create.
    try:
        await run_engine_work(engine, runner.add_duplex, row)
    except BaseException:
        # add_duplex may already have attached the row when its awaiter vanishes.
        # The cleanup queues behind that call on the same single executor.
        await asyncio.shield(close_session(engine, row))
        raise
    return row


async def close_session(engine, row):
    # Cleanup runs even when the requesting task or its background policy was cancelled.
    from .engine_work import run_unowned

    await run_unowned(row.close)
