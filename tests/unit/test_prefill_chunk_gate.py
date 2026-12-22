"""The check before each prefill chunk (core step 1d): a row that no longer fits ends alone, instead of a Metal OOM for
everyone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    reference,
    request,
)
from yunshu_engine import memory_admission as ma
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_ledger import MemoryLedger

pytest.importorskip("mlx_vlm")

GIB = 1 << 30


def test_the_driver_ends_only_the_row_the_gate_refuses():
    lm = TinyLM()
    ids = prompt(10)
    want = reference(lm, ids, 12)
    d = make(lm)
    d._prefill_budget = lambda decoding: 8
    good = request(lm, ids, n=12, handle="good")
    d.add(good)
    got = []
    while len(got) < 1:
        got += [e.token for e in d.step()]
    refusal = ma.MemoryBusyError("no room", 5)
    seen = []

    def gate(row, tokens):
        seen.append((row.req.handle, row.done, tokens))
        return refusal if row.req.handle == "big" else None

    d.chunk_gate = gate
    d.add(request(lm, prompt(40, salt=3), n=4, handle="big"))
    failed = []
    while d.busy():
        got += [e.token for e in d.step() if e.handle == "good"]
        failed += d.failed
    assert got == want
    assert failed == [("big", refusal)]
    assert seen and all(
        done > 0 for _, done, _ in seen
    )  # admission judged the first chunk


def _runner(*, free, cap=None, cached=0, level=1):
    state = {"free": free}
    gate = ma.MemoryGate(
        kv_per_token=1 << 20,
        act_per_token=1 << 19,
        reserve_bytes=6 * GIB,
        ceiling_free=lambda: cap,
        read=lambda: ma.HostMemory(128 * GIB, state["free"], 0, level),
        ttl_s=60.0,
    )
    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = gate
    r.ledger = MemoryLedger()
    shed = []

    def shed_ram(want):
        shed.append(want)
        state["free"] += cached
        return cached

    r.apc_manager = SimpleNamespace(shed_ram=shed_ram) if cached else None
    row = SimpleNamespace(req=SimpleNamespace(ids=[0] * 8192), done=4096)
    return r, row, shed


def test_a_chunk_that_fits_passes():
    r, row, _ = _runner(free=64 * GIB)
    assert r._chunk_refusal(row, 2048) is None


def test_idle_caches_are_given_back_before_a_row_is_ended():
    r, row, shed = _runner(free=0, cached=32 * GIB)
    assert r._chunk_refusal(row, 2048) is None
    assert shed


def test_a_shortage_of_the_host_is_busy_and_of_the_working_set_is_too_long():
    r, row, _ = _runner(free=0)
    assert isinstance(r._chunk_refusal(row, 2048), ma.MemoryBusyError)
    r, row, _ = _runner(free=64 * GIB, cap=0)
    exc = r._chunk_refusal(row, 2048)
    assert isinstance(exc, ma.PromptTooLongError) and exc.fits_tokens == 4096


def test_one_critical_pressure_reading_does_not_end_a_row():
    r, row, _ = _runner(free=64 * GIB, level=ma.LEVEL_CRITICAL)
    assert r._chunk_refusal(row, 2048) is None
    r.memory_gate.forget()
    assert isinstance(r._chunk_refusal(row, 2048), ma.MemoryBusyError)
