"""Engine API for a session that owns a live row of the existing round driver."""

from __future__ import annotations

import asyncio

from .engine_work import run_engine_work
from .round_driver.duplex import DuplexRow

CONTEXT_CAP = 32768


def context_tokens(engine) -> int:
    """The live context of one talk: the model's own length, at most ``CONTEXT_CAP`` (an unknown length is the cap)."""
    return min(CONTEXT_CAP, engine.context_limit() or CONTEXT_CAP)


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
    persistent = kv_bytes_per_token(engine._config, kv_bytes=4) * context_tokens(engine)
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
