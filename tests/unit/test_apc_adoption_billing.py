"""SPEC-67 B2: in-place adoption of the RAM-resident tip + the admission billing pairing.

The gap-class conversation (turn spacing 3-17 min, the post-deploy production shape) loses its
standing slot to the idle trim and falls back to the checkpoint path: clone a RAM entry (or
padded-build an SSD one) AND bill the whole prompt — the 12:37:47 production shape and the
30-46 s SSD-tier queues. The adopted resume: when the canonical scan's locked boundary is an
exact RAM-resident entry whose capacity-bearing cells cover the prompt (the same reservation
the clone makes via min_capacity_tokens), the row ALIASES the entry's cells in place — the
standing slot's no-copy resume, generalized to the conversation's own tip — and the entry
retires (its buffers move to the row: ONE copy for the conversation). Admission bills the
paired subtraction: the guard-protected resident tip's bytes come off the estimate (the
request adds only its tail), mutually exclusive with the shared-prefix discount.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    """Per-test CPU device (the apc-test convention) — NEVER at module level: a collection-time
    set_default_device becomes the ambient baseline for every later file (the conftest's
    _restore_mlx_default_device docstring's failure class), and device-less kernel tests then
    run their Metal kernels on the CPU — the M3 suite's 395-failure wave of 12-20."""
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


from mlx_vlm.models.cache import _BaseCache  # noqa: E402

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner  # noqa: E402

N = 5_000  # the prompt length in these tests
GIB = 1 << 30


class _FakeKVCell(_BaseCache):
    """A HyV4-shaped cell: capacity-padded keys/values (shape[2] = capacity), an offset, and
    the nbytes contract cache_nbytes reads."""

    def __init__(self, cap: int, filled: int = 0):
        self.keys = mx.zeros((1, 1, cap, 4))
        self.values = mx.zeros((1, 1, cap, 4))
        self.offset = filled

    @property
    def nbytes(self):
        return int(self.keys.nbytes + self.values.nbytes)


class _NoCapacityCell(_BaseCache):
    """A recurrent/state cell: no capacity dimension, no nbytes — skipped by both guards."""

    @property
    def nbytes(self):
        return 1024


def _entry(tokens, extra=7, cap=None, cells=None):
    m = len(tokens)
    return SimpleNamespace(
        token_ids=tuple(tokens),
        extra_hash=extra,
        prompt_cache=cells if cells is not None else [_FakeKVCell(cap or m)],
    )


def _manager_with_tip(tokens, *, extra=7, cap=None, protected=True):
    mgr = _mgr()
    key = 424242
    entry = _entry(tokens, extra=extra, cap=cap)
    mgr._exact_cache[key] = entry
    if protected:
        mgr._note_fresh_tip(key)
    return mgr, key, entry


PROMPT = list(range(N))


# --- the billing probe -------------------------------------------------------------------------


def test_the_probe_reports_the_protected_resident_tip():
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100], cap=N + 500)
    got = mgr.adoptable_protected_prefix(PROMPT)
    assert got == (N - 100, entry.prompt_cache[0].nbytes)


def test_the_probe_records_its_verdict_and_decline_reason():
    """replay-b2: protected RAM tips at admission yet zero billings/adoptions — the guard's
    number must be visible: the verdict records WHY (capacity vs the prompt) for the diagnostic
    line to carry."""
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100], cap=N - 200)
    assert mgr.adoptable_protected_prefix(PROMPT) == (0, 0)
    verdict = mgr.__dict__["_adopt_probe"]
    assert verdict["seen_protected_prefix"] is True
    assert "capacity" in verdict["declined"] and str(N) in verdict["declined"]

    mgr2, key2, entry2 = _manager_with_tip(PROMPT[: N - 100], cap=N + 500)
    got = mgr2.adoptable_protected_prefix(PROMPT)
    verdict2 = mgr2.__dict__["_adopt_probe"]
    assert verdict2["n"] == got[0] and verdict2["declined"] is None


def test_an_unprotected_entry_is_not_predicted():
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100], protected=False)
    assert mgr.adoptable_protected_prefix(PROMPT) == (0, 0)


def test_a_capacity_short_entry_is_not_adoptable():
    # capacity below the prompt: the first append would force the doubling copy — the clone
    # path reserves capacity, adoption must not be cheaper than it
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100], cap=N - 200)
    assert mgr.adoptable_protected_prefix(PROMPT) == (0, 0)


def test_a_diverged_entry_is_not_a_prefix():
    tokens = PROMPT[: N - 100]
    tokens[100] = 777  # same length, one wrong token inside
    mgr, key, entry = _manager_with_tip(tokens)
    assert mgr.adoptable_protected_prefix(PROMPT) == (0, 0)


def test_the_probe_is_total():
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100])
    entry.prompt_cache = [SimpleNamespace()]  # no keys, no nbytes
    assert mgr.adoptable_protected_prefix(PROMPT) == (0, 0)


# --- the adoption interception ------------------------------------------------------------------


def test_adoption_aliases_the_cells_and_retires_the_entry():
    mgr, key, entry = _manager_with_tip(PROMPT[:N], cap=N + 500)
    got = mgr._try_adopt_exact_entry(PROMPT, (), {"extra_hash": 7}, N)
    assert got is not None
    cache, adopt_key = got
    assert adopt_key == key
    assert [id(c.keys) for c in cache] == [
        id(c.keys) for c in entry.prompt_cache
    ]  # aliased, not cloned
    assert all(
        a is not b for a, b in zip(cache, entry.prompt_cache, strict=True)
    )  # the row's own cells
    assert cache[0].offset == N
    assert key not in mgr._exact_cache  # retired: the buffers moved to the row
    assert mgr.stats.hits >= 1 and mgr.stats.matched_tokens >= N


def test_adoption_refuses_a_capacity_short_entry():
    mgr, key, entry = _manager_with_tip(PROMPT[:N], cap=N - 1)
    assert mgr._try_adopt_exact_entry(PROMPT, (), {"extra_hash": 7}, N) is None
    assert key in mgr._exact_cache  # the entry stays for the clone path


def test_adoption_refuses_a_foreign_namespace_and_a_length_mismatch():
    mgr, key, entry = _manager_with_tip(PROMPT[:N], extra=9, cap=N + 10)
    assert mgr._try_adopt_exact_entry(PROMPT, (), {"extra_hash": 7}, N) is None
    mgr2, key2, _ = _manager_with_tip(PROMPT[:N], cap=N + 10)
    assert mgr2._try_adopt_exact_entry(PROMPT, (), {"extra_hash": 7}, N - 50) is None


# --- the lookup wiring --------------------------------------------------------------------------


def test_the_canonical_lookup_adopts_in_place_instead_of_cloning(caplog):
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    mgr, key, entry = _manager_with_tip(PROMPT[: N - 100], cap=N + 500)
    policy = (id(mgr), 16, 0, 0, frozenset(), 0)
    from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

    token = _CANONICAL_LOOKUP.set(policy)
    try:
        with engagement.untraced():
            before = engagement._counts.get("apc_lookup_adopted", 0)
            cache, n = mgr._lookup_exact_cache(PROMPT, extra_hash=7)
            # read inside the block: untraced() puts the counters back on exit
            adopted = engagement._counts.get("apc_lookup_adopted", 0) - before
    finally:
        _CANONICAL_LOOKUP.reset(token)
    assert n == N - 100
    assert key not in mgr._exact_cache  # adopted and retired
    assert [id(c.keys) for c in cache] == [id(c.keys) for c in entry.prompt_cache]
    assert "adopted the resident" in caplog.text
    assert adopted == 1


def test_the_lookup_falls_through_to_the_clone_when_adoption_is_refused(caplog):
    """Capacity short (a real KVCache cell padded to the 256 step, below the prompt): the
    interception declines and the unchanged upstream path clones. The entry length is
    block-aligned so the upstream trim floor clears the min enforcement."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    from tests.support.apc_manager_support import _cache

    mgr = _mgr()
    key = 424242
    # the real KVCache pads capacity to a 256 step: 4608 = 18 x 256 lands exactly on the
    # step, so the cell's capacity (4608) is BELOW the prompt (5000) and the guard refuses.
    ids = PROMPT[:4608]
    entry = SimpleNamespace(
        token_ids=tuple(ids), extra_hash=7, prompt_cache=_cache(4608)
    )
    mgr._exact_cache[key] = entry
    mgr._note_fresh_tip(key)
    policy = (id(mgr), 16, 0, 0, frozenset(), 0)
    from yunshu_engine.apc_manager import _CANONICAL_LOOKUP

    token = _CANONICAL_LOOKUP.set(policy)
    try:
        with engagement.untraced():
            cache, n = mgr._lookup_exact_cache(PROMPT, extra_hash=7)
    finally:
        _CANONICAL_LOOKUP.reset(token)
    assert key in mgr._exact_cache  # not adopted
    assert "adopted the resident" not in caplog.text
    assert n == 4608
    assert cache is not None
    assert [id(c) for c in cache] != [
        id(c) for c in entry.prompt_cache
    ]  # cloned, not aliased


# --- the admission billing wiring ----------------------------------------------------------------


def _fake_runner(probe_result):
    class Gate:
        flush_per_token = 0
        kv_per_token = 1
        holds = 0

        def estimate(self, n, max_tokens):
            return 40 * GIB

        def needs_held_release(self, est):
            return False

        def hard_free(self):
            return None

        def flush_bytes(self, n):
            return 0

    class Ledger:
        def go_for(self, gate, estimate, lives, committed, background):
            pass

        def would_refuse(self, est, committed, running, host=None):
            return False

        def judge(self, est, committed, running, host=None, repeat=False, **k):
            return SimpleNamespace(refuse=False, admit=True, reason=None, detail=None)

    class ApC:
        reserve_context = 0

        def adoptable_protected_prefix(self, ids):
            return probe_result

    runner_self = SimpleNamespace(
        memory_gate=Gate(),
        ledger=Ledger(),
        apc_manager=ApC(),
        driver=SimpleNamespace(reference_supported=lambda: False),
        _decode_follows=lambda job: True,
        _committed_bytes=lambda running: 0,
        _reference_pad_bytes=lambda job, gate: 0,
    )
    job = SimpleNamespace(
        ids=list(PROMPT),
        max_tokens=100,
        priority=0,
        mem_est=0,
        cache_store=False,
        reference_only=False,
        use_apc=True,
        mem_held_at=None,
        terminal=False,
        stats=SimpleNamespace(extra={}, queue_reason=None, queue_detail=None),
    )
    runner_self._bill_adoption = BatchRunner._bill_adoption.__get__(runner_self)
    return runner_self, job


def test_admission_bills_off_the_adoptable_tip():
    runner_self, job = _fake_runner((N - 100, 7 * GIB))
    for _ in range(3):  # re-probed on every check: one discount, never stacked
        assert BatchRunner._memory_wait(runner_self, job, []) is False
    assert job.mem_est == 40 * GIB - 7 * GIB
    assert (job.adopted_tokens, job.adopt_saved) == (N - 100, 7 * GIB)


def test_a_discount_the_tip_no_longer_backs_is_billed_again():
    """The tip was evicted, another request took it, or its write is pending: the probe finds nothing and the whole estimate
    stands again (R2-MEMORY M5)."""
    probe = [(N - 100, 7 * GIB)]
    runner_self, job = _fake_runner((0, 0))
    runner_self.apc_manager.adoptable_protected_prefix = lambda ids: probe[0]
    BatchRunner._memory_wait(runner_self, job, [])
    assert job.mem_est == 33 * GIB
    probe[0] = (0, 0)
    BatchRunner._memory_wait(runner_self, job, [])
    assert (job.mem_est, job.adopted_tokens, job.adopt_saved) == (40 * GIB, 0, 0)


def test_the_lookup_that_did_not_adopt_bills_the_discount_back_and_the_one_that_did_counts_once():
    runner_self, job = _fake_runner((N - 100, 7 * GIB))
    BatchRunner._memory_wait(runner_self, job, [])
    runner_self.apc_manager.adopted_tokens = 0
    BatchRunner._settle_adoption(runner_self, job)
    assert (job.mem_est, job.adopted_tokens) == (40 * GIB, 0)
    BatchRunner._memory_wait(runner_self, job, [])
    runner_self.apc_manager.adopted_tokens = N - 100
    with engagement.untraced():
        before = engagement._counts.get("memory_admission_adopted", 0)
        BatchRunner._settle_adoption(runner_self, job)
        assert engagement._counts.get("memory_admission_adopted", 0) == before + 1
    assert job.mem_est == 33 * GIB


def test_adopted_tokens_are_subtracted_once_from_what_a_running_job_still_grows():
    gate = SimpleNamespace(kv_per_token=1)
    job = SimpleNamespace(
        mem_est=100, adopted_tokens=60,
        stats=SimpleNamespace(cached_tokens=60, prefill_done=10, generated=0),
    )  # fmt: skip
    assert BatchRunner._committed_bytes(SimpleNamespace(memory_gate=gate), [job]) == 90


def test_a_zero_probe_leaves_the_estimate_alone():
    runner_self, job = _fake_runner((0, 0))
    held = BatchRunner._memory_wait(runner_self, job, [])
    assert held is False
    assert job.mem_est == 40 * GIB


def test_the_prompt_is_probed_once_until_the_cache_changes():
    """The probe converts and compares the whole prompt: not on every slice of a held job."""
    runner_self, job = _fake_runner((N - 100, 7 * GIB))
    calls = []
    state = [1]
    runner_self.apc_manager.adoptable_protected_prefix = lambda ids: (
        calls.append(1) or (N - 100, 7 * GIB)
    )
    runner_self.apc_manager.adoption_state = lambda: state[0]
    for _ in range(5):
        BatchRunner._memory_wait(runner_self, job, [])
    assert len(calls) == 1 and job.mem_est == 33 * GIB
    state[0] = 2
    BatchRunner._memory_wait(runner_self, job, [])
    assert len(calls) == 2 and job.mem_est == 33 * GIB


def test_the_adoption_state_changes_with_the_cache():
    m = _mgr()
    before = m.adoption_state()
    assert before == m.adoption_state()
    key, entry = 5, _entry(PROMPT[:64], cap=64)
    with m.lock:
        m._exact_cache[key] = entry
    stored = m.adoption_state()
    assert stored != before
    m._unpersisted[key] = None
    assert m.adoption_state() != stored


def test_the_tokens_a_reply_has_generated_no_longer_count_as_still_to_grow():
    gate = SimpleNamespace(kv_per_token=1)
    job = SimpleNamespace(
        mem_est=100,
        stats=SimpleNamespace(cached_tokens=0, prefill_done=10, generated=25),
    )
    assert BatchRunner._committed_bytes(SimpleNamespace(memory_gate=gate), [job]) == 65


def test_a_model_that_was_not_measured_yet_never_says_too_long():
    """The bound of a load beside running replies refuses with "busy, retry" and asks for the probe (H119 L2)."""
    import threading

    from yunshu_engine.memory_admission import MemoryBusyError

    runner_self, job = _fake_runner((0, 0))
    wanted = threading.Event()
    runner_self.memory_gate.unmeasured = True
    runner_self.memory_gate.probe_wanted = wanted
    runner_self.ledger.RETRY_AFTER_S = 5
    runner_self.ledger.judge = lambda *a, **k: SimpleNamespace(
        refuse=True, admit=False, reason="memory", detail="needs 40 GiB",
        busy=False, limit_bytes=8 * GIB, short_bytes=0,
    )  # fmt: skip
    with pytest.raises(MemoryBusyError, match="not measured yet"):
        BatchRunner._memory_wait(runner_self, job, [])
    assert wanted.is_set()
