"""SPEC-67 Stage A: the admission boundary diagnostic for memory-gate-held long turns.

The production shape (12-20 serve_log + yunshu.log): 317/960 requests queued > 3 s and 252 of
them with a > 99% hit — admission billed a 99.9% hit exactly like a cold prompt (zero "restore
as a shared prefix" lines in 12 h: the discount path is gated on YUNSHU_SHARED_PREFIX, off by
default) while the previous turn's tip sat in memory as write-behind payload ("pending 22693
MiB") and the request then read the same KV back from SSD. Stage A logs, once per held long
turn, where the prompt's longest boundary lives — (a) the RAM tier (+ why the discount missed:
flag off / evicted by whom / no store event / over the RAM budget / fresh-tip protection),
(b) the in-flight write-behind payload (handoff marks + queued prefix writes, with bytes),
(c) the SSD index — and the bytes each holds. Advisory: never raises, never changes admission.
"""

from __future__ import annotations

import logging
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine.apc_manager import (  # noqa: E402
    ADMISSION_DIAG_MIN_TOKENS,
    SpillDiskStore,
)


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


PROMPT = list(range(120_000))  # above the diagnostic's length floor
assert len(PROMPT) > ADMISSION_DIAG_MIN_TOKENS


def _entry(tokens, extra=0):
    return SimpleNamespace(token_ids=tuple(tokens), extra_hash=extra, prompt_cache=[])


def _bare_disk():
    disk = object.__new__(SpillDiskStore)
    disk._q = queue.Queue()
    disk._handoff = (threading.Lock(), {})
    disk._index_lock = threading.Lock()
    disk._exact_index = {}
    return disk


def _item(tokens, extra=0, ev=None, size=None):
    payload = SimpleNamespace(token_ids=tuple(tokens), extra_hash=extra)
    return (
        "shard",
        [1],
        payload,
        ev or threading.Event(),
        len(tokens) * 4 if size is None else size,
    )


def _diag(mgr, caplog=None, **kw):
    if caplog is not None:
        caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    return mgr.admission_diagnostic(PROMPT, **kw)


# --- the diagnostic itself ----------------------------------------------------------------------


def test_a_short_prompt_is_not_diagnosed(caplog):
    mgr = _mgr()
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    res = mgr.admission_diagnostic(list(range(5_000)))
    assert res == {}
    assert "admission diagnostic" not in caplog.text


def test_the_ram_boundary_and_the_flag_off_reason(caplog):
    mgr = _mgr()
    mgr._exact_cache[11] = _entry(PROMPT[:110_000])
    res = _diag(
        mgr,
        caplog,
        mem_est=40 << 30,
        shared_tokens=0,
        detail="needs 44.48 GiB, headroom 40.38 GiB (keeping 6.4 GiB free)",
    )
    assert res["ram_longest"] == 110_000
    assert res["ram_ns"] == [0]
    assert res["shared_prefix_flag"] is False
    assert any(
        "discount off" in r and "YUNSHU_SHARED_PREFIX off" in r for r in res["reasons"]
    )
    assert any("fresh-tip-protected=False" in r for r in res["reasons"])
    text = caplog.text
    assert "APC admission diagnostic (held): 120000-token prompt" in text
    assert "RAM longest 110000" in text
    assert "needs 44.48 GiB, headroom 40.38 GiB" in text


def test_an_evicted_tip_names_the_actor(caplog):
    mgr = _mgr()
    mgr.disk = _bare_disk()
    mgr.disk._handoff[1][99] = (1 << 20, 119_000, threading.Event())
    mgr.observation.event("eviction", 99, 119_000, "ram", "memory_pressure")
    res = _diag(mgr, caplog)
    assert res["expected_tip"] == 119_000
    assert res["ram_longest"] == 0
    assert any(
        r.startswith("tip not resident: evicted by memory_pressure")
        for r in res["reasons"]
    )
    assert "evicted by memory_pressure" in caplog.text


def test_a_missing_tip_is_reported_as_no_event(caplog):
    mgr = _mgr()
    mgr.disk = _bare_disk()
    mgr.disk._handoff[1][99] = (1 << 20, 119_000, threading.Event())
    res = _diag(mgr, caplog)
    assert any("no store/eviction event" in r for r in res["reasons"])


def test_an_over_budget_tip_is_named(caplog):
    mgr = _mgr()  # memory_max_gb=1 -> memory_max_bytes ~ 1 GiB
    mgr.disk = _bare_disk()
    mgr.disk._handoff[1][99] = (2 << 30, 119_000, threading.Event())
    res = _diag(mgr, caplog)
    assert res["over_ram_budget"] is True
    assert any("exceeds the" in r and "RAM budget" in r for r in res["reasons"])


def test_ssd_and_queued_boundaries_are_reported(caplog):
    mgr = _mgr()
    disk = _bare_disk()
    disk._exact_index = {7: "/nonexistent/checkpoint-file"}
    disk._exact_meta = lambda h, path: (np.arange(119_000), 0, False)
    ev = threading.Event()
    disk._q.put_nowait(_item(PROMPT[:118_000], ev=ev, size=118_000 * 4))
    mgr.disk = disk
    res = _diag(mgr, caplog)
    assert res["ssd_longest"] == 119_000
    assert res["ssd_files"] == 1
    assert res["queued_longest"] == 118_000
    assert res["queued_bytes"] == 118_000 * 4
    assert res["ssd_ns"] == [0]
    assert res["queued_ns"] == [0]
    assert res["expected_tip"] == 119_000
    text = caplog.text
    assert "SSD indexed longest 119000 (1 files" in text
    assert "1 queued prefix write(s) up to 118000" in text


def test_foreign_namespace_entries_are_still_boundaries(caplog):
    """Probe 2's bug as a regression (lead 13:4x: cover the namespace-blind diagnostic with a
    unit test): the admission-time caller cannot resolve the driver's row salt — apc_salt is
    derived at ROW CREATION and folds the drafting/ngram decision + the driver's arithmetic
    identity — so every production entry carries a namespace this side never computed, and the
    ns-filtered scans reported zero boundaries while lookups hit 96%. The scans are
    namespace-blind: a foreign-ns entry that is a token prefix of the prompt is still THE
    boundary, and its namespace is reported as a fact."""
    mgr = _mgr()
    disk = _bare_disk()
    mgr._exact_cache[21] = _entry(PROMPT[:110_000], extra=999)
    disk._exact_index = {8: "/nonexistent/checkpoint-file"}
    disk._exact_meta = lambda h, path: (np.arange(117_000), 999, False)
    disk._q.put_nowait(_item(PROMPT[:115_000], extra=999, size=115_000 * 4))
    mgr.disk = disk
    res = _diag(mgr, caplog)
    assert res["ram_longest"] == 110_000
    assert res["ram_ns"] == [999]
    assert res["ssd_longest"] == 117_000
    assert res["ssd_files"] == 1
    assert res["ssd_ns"] == [999]
    assert res["queued_longest"] == 115_000
    assert res["queued_bytes"] == 115_000 * 4
    assert res["queued_ns"] == [999]
    assert res["expected_tip"] == 117_000
    assert "ns 999" in caplog.text


def test_a_handoff_mark_beyond_the_prompt_is_not_a_boundary(caplog):
    mgr = _mgr()
    mgr.disk = _bare_disk()
    mgr.disk._handoff[1][99] = (
        1 << 20,
        500_000,
        threading.Event(),
    )  # longer than the prompt
    res = _diag(mgr, caplog)
    assert res["handoff_longest"] == 0
    assert res["expected_tip"] == 0


def test_a_broken_disk_never_raises(caplog):
    mgr = _mgr()
    mgr.disk = object.__new__(SpillDiskStore)  # nothing initialized
    res = _diag(mgr, caplog)  # must not raise; advisory contract
    assert res.get("prompt_tokens") == len(PROMPT)
    assert res["ram_longest"] == 0
    assert res["ssd_longest"] == 0


# --- the queued-write primitive (SPEC-66 API + SPEC-67 sizes) ----------------------------------


def test_queued_prefix_writes_carry_the_size_and_delegate():
    disk = _bare_disk()
    ev = threading.Event()
    disk._q.put_nowait(_item(PROMPT[:118_000], ev=ev, size=4242))
    got = disk.queued_prefix_writes(PROMPT, 0, 0, len(PROMPT))
    assert got == [(118_000, 4242, ev)]
    assert disk.queued_useful_writes(PROMPT, 0, 0, len(PROMPT)) == [(118_000, ev)]


# --- the hold-branch wiring (batch_runner) -------------------------------------------------------


def _fake_runner(calls, exc=None):
    class Gate:
        flush_per_token = 0
        kv_per_token = 1000
        holds = 0

        def estimate(self, n, mx_tokens):
            return 40 << 30

        def needs_held_release(self, est):
            return False

        def hard_free(self):
            return None

    class Ledger:
        def would_refuse(self, est, committed, running, host=None):
            return False

        def judge(self, est, committed, running, host=None, repeat=False):
            return SimpleNamespace(
                refuse=False,
                admit=False,
                reason="memory",
                detail="needs 44.48 GiB, headroom 40.38 GiB (keeping 6.4 GiB free)",
            )

    def diag(ids, **kw):
        if exc is not None:
            raise exc
        calls.append((len(ids), kw))
        return {}

    apc = SimpleNamespace(admission_diagnostic=diag, reserve_context=0)
    self = SimpleNamespace(
        memory_gate=Gate(),
        ledger=Ledger(),
        apc_manager=apc,
        driver=SimpleNamespace(reference_supported=lambda: False),
        _decode_follows=lambda job: True,
        _committed_bytes=lambda running: 0,
        _bill_shared_prefix=lambda job, gate: None,
        _bill_adoption=lambda job: None,
        _reference_pad_bytes=lambda job, gate: 0,
    )
    job = SimpleNamespace(
        ids=list(PROMPT),
        max_tokens=100,
        mem_est=0,
        cache_store=False,
        reference_only=False,
        use_apc=True,
        shared_tokens=0,
        mem_held_at=None,
        terminal=False,
        stats=SimpleNamespace(extra={}, queue_reason=None, queue_detail=None),
    )
    return self, job


def test_the_hold_branch_diagnoses_once_and_survives_failures():
    from yunshu_engine.batch_runner import BatchRunner

    calls = []
    runner_self, job = _fake_runner(calls)
    assert BatchRunner._memory_wait(runner_self, job, []) is True
    assert len(calls) == 1
    n, kw = calls[0]
    assert n == len(PROMPT)
    assert kw["shared_tokens"] == 0
    assert "headroom" in kw["detail"]
    # a repeat hold does not diagnose again (the first hold already logged)
    assert BatchRunner._memory_wait(runner_self, job, []) is True
    assert len(calls) == 1

    # a raising diagnostic never escapes to _memory_wait's caller
    calls2 = []
    runner_self2, job2 = _fake_runner(calls2, exc=RuntimeError("boom"))
    assert BatchRunner._memory_wait(runner_self2, job2, []) is True
    assert calls2 == []
