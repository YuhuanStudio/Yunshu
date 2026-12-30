"""SPEC-67 Stage B (B1): a reference_only job must never be lean-skipped.

The lean branch subtracts the flush copy when the prompt fits only without it. A
reference_only job's estimate ALREADY excludes the flush copy (its final checkpoint is the
row's own buffers, no second copy), so subtracting the flush again would admit it flush-bytes
under its real footprint AND skip the very reference store the discount assumed. Production
12-20 09:56:56 (yunshu.log): a 961581-token turn lean-skipped "41.75 -> 5.64 GiB" — 41.75 was
already the post-reference estimate (the 08:46:24 reference line shows the same shape: 73.87 ->
39.71) — so the turn was admitted 36 GiB under its footprint beside a swapping host, and its
tip chain broke (the next turn re-created two turns of growth, cache_creation 34K).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import settings  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_admission import Decision

GIB = 1 << 30
N = 961_581  # the production lean-skip turn's size
FULL = 78 * GIB  # the estimate with the flush copy
FLUSH = 36 * GIB  # flush_bytes(N)
POST_REF = FULL - FLUSH  # 42 GiB — the estimate after the reference discount
BUG_ADMIT = POST_REF - FLUSH  # 6 GiB — what the double subtraction admitted the turn at


def _fake_runner(refuse_at: int, *, supported: bool):
    class Gate:
        flush_per_token = FLUSH // N
        kv_per_token = (
            5 * GIB // N
        )  # N tokens -> ~5 GiB of K/V, above the 4 GiB reference floor
        holds = 0

        def estimate(self, n, max_tokens):
            return FULL

        def flush_bytes(self, n):
            return FLUSH if n == N else 0

        def needs_held_release(self, est):
            return False

        def hard_free(self):
            return None

    class Ledger:
        def want_idle_models(self, decision, waits, **k):
            pass

        def go_for(self, gate, estimate, lives, committed, background):
            pass

        def would_refuse(self, est, committed, running, host=None):
            return est > refuse_at

        def judge(self, est, committed, running, host=None, repeat=False, **k):
            if est > refuse_at:
                return Decision(
                    False,
                    "memory",
                    detail=f"needs {est / GIB:.2f} GiB, headroom {refuse_at / GIB:.2f} GiB",
                )
            return Decision(True)

    runner_self = SimpleNamespace(
        memory_gate=Gate(),
        ledger=Ledger(),
        apc_manager=None,
        driver=SimpleNamespace(reference_supported=lambda: supported),
        _decode_follows=lambda job: True,
        _committed_bytes=lambda running: 0,
        _bill_adoption=lambda job: None,
        _reference_pad_bytes=lambda job, gate: 0,
    )
    job = SimpleNamespace(
        ids=[0] * N,
        max_tokens=32_000,
        mem_est=0,
        cache_store=True,
        reference_only=False,
        use_apc=True,
        mem_held_at=None,
        priority=0,
        terminal=False,
        stats=SimpleNamespace(extra={}, queue_reason=None, queue_detail=None),
    )
    return runner_self, job


def test_a_reference_job_holds_at_its_honest_estimate_not_the_double_subtraction():
    """The production regression: headroom 20 GiB sits between the double-subtracted 6 GiB and
    the honest 42 GiB. Pre-fix the turn was admitted at 6 GiB (under-admission + a broken tip
    chain); post-fix it holds at 42 with its reference store intact."""
    runner_self, job = _fake_runner(
        POST_REF - 22 * GIB, supported=True
    )  # refuse_at = 20 GiB
    held = BatchRunner._memory_wait(runner_self, job, [])
    assert held is True  # held, not admitted under
    assert job.reference_only is True
    assert job.cache_store is True  # the reference store survives
    assert job.mem_est == POST_REF  # no double subtraction
    assert job.mem_est != BUG_ADMIT
    assert job.stats.queue_reason == "memory"


def test_a_copy_job_still_lean_skips_when_the_flush_is_what_does_not_fit():
    """The lean branch's original contract, unchanged for copy jobs: headroom 50 GiB sits
    between the lean estimate (42) and the full one (78) — the copy job serves without its
    flush and is admitted."""
    runner_self, job = _fake_runner(50 * GIB, supported=False)
    held = BatchRunner._memory_wait(runner_self, job, [])
    assert held is False  # admitted (lean)
    assert job.reference_only is False
    assert job.cache_store is False
    assert job.mem_est == POST_REF  # FULL - FLUSH, once


def test_a_reference_job_that_fits_is_untouched():
    """Headroom above the honest estimate: no lean branch, no hold — the reference discount
    stands and the request is admitted with its store."""
    runner_self, job = _fake_runner(50 * GIB, supported=True)
    held = BatchRunner._memory_wait(runner_self, job, [])
    assert held is False
    assert job.reference_only is True
    assert job.cache_store is True
    assert job.mem_est == POST_REF


@pytest.fixture
def tip_below_large_reference_floor():
    # The tip stays gated at 4 GiB pending quality. The former 2 GiB example
    # only selected a tip under the old 1.25 GiB cutoff. Set the independent
    # large-reference floor higher to exercise the tip's copy fallback today.
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 8)
    yield
    settings.clear_overrides()


@pytest.mark.parametrize("refuse_at,held", [(100 * GIB, False), (60 * GIB, True)])
def test_automatic_tip_keeps_the_flush_reservation_until_its_layout_is_known(
    tip_below_large_reference_floor, refuse_at, held
):
    """The measured rate includes auxiliary state: capture can find less K/V than the cutoff."""
    runner, job = _fake_runner(refuse_at, supported=True)
    runner.memory_gate.kv_per_token = 5 * GIB // N
    runner.memory_gate.buffer_kv_per_token = 5 * GIB // N
    runner.apc_manager = SimpleNamespace(memory_max_bytes=16 * GIB)
    runner.driver.reference_tip_supported = lambda: True
    assert BatchRunner._memory_wait(runner, job, []) is held
    assert job.reference_only and job.cache_store
    assert job.__dict__["_reference_tip_only"]
    assert job.mem_est == FULL  # the copy fallback is still covered, not FULL - FLUSH
    if held:
        assert job.stats.queue_reason == "memory"


def test_auxiliary_state_does_not_force_the_reference_tail_below_the_kv_cutoff(
    tip_below_large_reference_floor,
):
    runner, job = _fake_runner(100 * GIB, supported=True)
    runner.memory_gate.kv_per_token = 5 * GIB // N  # includes a large auxiliary state
    runner.memory_gate.buffer_kv_per_token = 3 * GIB // N
    runner.apc_manager = SimpleNamespace(memory_max_bytes=16 * GIB)
    runner.driver.reference_tip_supported = lambda: True
    assert BatchRunner._memory_wait(runner, job, []) is False
    assert not job.reference_only and job.cache_store
    assert job.mem_est == FULL


def test_the_former_two_gib_tip_stays_a_copy_at_the_current_cutoff():
    runner, job = _fake_runner(100 * GIB, supported=True)
    runner.memory_gate.kv_per_token = 2 * GIB // N
    runner.memory_gate.buffer_kv_per_token = 2 * GIB // N
    runner.apc_manager = SimpleNamespace(memory_max_bytes=16 * GIB)
    runner.driver.reference_tip_supported = lambda: True
    assert BatchRunner._memory_wait(runner, job, []) is False
    assert not job.reference_only and job.cache_store
    assert job.mem_est == FULL
