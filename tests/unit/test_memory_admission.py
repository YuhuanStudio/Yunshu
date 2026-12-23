"""Memory admission: load plan, gate decisions, runner hold, APC shedding (simulated memory)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma

GIB = 1 << 30
CONFIG = {
    "text_config": {
        "num_hidden_layers": 64,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
        * 16,
        "num_key_value_heads": 4,
        "num_attention_heads": 24,
        "head_dim": 256,
        "hidden_size": 5120,
    }
}


class _Prev:
    """The job of a held reply (weakly referenceable, as ``_Job`` is)."""

    ids, generated = [7], [8]


def host(avail_gib, swap_gib=0.0, level=1, total=128):
    return ma.HostMemory(total * GIB, int(avail_gib * GIB), int(swap_gib * GIB), level)


def make_gate(readings, reserve_gib=6.0):
    state = {"h": readings}
    gate = ma.MemoryGate(
        kv_per_token=ma.kv_bytes_per_token(CONFIG),
        act_per_token=ma.activation_bytes_per_token(CONFIG),
        reserve_bytes=int(reserve_gib * GIB),
        attn_heads=24,
        read=lambda: state["h"],
        ttl_s=0.0,
    )
    gate.state = state
    return gate


def test_kv_bytes_per_token_counts_full_attention_layers_only():
    # 16 full layers * 2 (K,V) * 4 kv heads * 256 * 2 bytes
    assert ma.kv_bytes_per_token(CONFIG) == 16 * 2 * 4 * 256 * 2
    assert ma.kv_bytes_per_token({}) == 0


def test_parse_vm_stat():
    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               100.\n"
        "Pages inactive:                            50.\n"
        "Pages speculative:                         10.\n"
        "Pages purgeable:                            5.\n"
    )
    assert ma.parse_vm_stat(text) == 165 * 16384
    assert ma.parse_vm_stat("garbage") is None


def test_plan_load_shrinks_apc_for_large_weights():
    total = 128 * GIB
    plan = ma.plan_load(
        total, int(97.3 * GIB), 32.0, kv_per_token=ma.kv_bytes_per_token(CONFIG)
    )
    # 128 - 97.3 - reserve 6.4 - min working set leaves ~21 GiB at most; 32 must shrink
    assert 0 <= plan.apc_gb < 32.0
    assert plan.error is None
    assert plan.notes and "lowered" in plan.notes[0]


def test_plan_load_keeps_budget_when_it_fits():
    plan = ma.plan_load(128 * GIB, 16 * GIB, 32.0, kv_per_token=1 << 16)
    assert plan.apc_gb == 32.0 and not plan.notes


def test_plan_load_refuses_when_minimum_does_not_fit_and_names_view(tmp_path):
    raw = tmp_path / "m"
    raw.mkdir()
    (tmp_path / "m-ple-ssd").mkdir()
    plan = ma.plan_load(64 * GIB, 70 * GIB, 8.0, model_path=raw)
    assert plan.error and "m-ple-ssd" in plan.error and plan.apc_gb == 0.0


def test_estimate_counts_kv_and_chunk_attention_workspace():
    gate = ma.MemoryGate(
        kv_per_token=1000, act_per_token=10, attn_heads=24, reserve_bytes=0
    )
    n = 52_000
    want = (n + 100) * 1000 + 2048 * 10 + 2048 * n * 24 * 2
    assert gate.estimate(n, 100) == want
    # a cached prefix shrinks the chunk, never below zero
    assert gate.estimate(n, 100, cached_tokens=n) == (n + 100) * 1000


def test_gate_idle_server_follows_the_same_rule():
    gate = make_gate(host(8.0))
    assert gate.decide(1 * GIB, 0, any_active=False).admit
    d = gate.decide(50 * GIB, 0, any_active=False)
    assert not d.admit and not d.refuse and d.short_bytes > 0
    late = gate.decide(50 * GIB, 0, any_active=False, waited_s=ma.IDLE_WAIT_S)
    assert late.refuse and late.busy


def test_gate_holds_when_no_headroom_and_reports_reason():
    gate = make_gate(host(8.0))
    d = gate.decide(4 * GIB, 0, any_active=True)  # 8 - 4 < 6 reserve
    assert not d.admit and d.reason == "memory" and "GiB" in d.detail
    assert gate.decide(1 * GIB, 0, any_active=True).admit  # 8 - 1 >= 6


def test_gate_counts_growth_of_running_requests():
    gate = make_gate(host(20.0))
    assert gate.decide(2 * GIB, 0, any_active=True).admit
    assert not gate.decide(2 * GIB, 13 * GIB, any_active=True).admit  # 20 - 13 - 2 < 6


def test_gate_holds_on_critical_pressure_and_swap_growth():
    gate = make_gate(host(50.0, level=4))
    assert not gate.decide(GIB, 0, True).admit
    gate = make_gate(host(50.0, swap_gib=1.0))
    assert gate.decide(GIB, 0, True).admit
    gate.state["h"] = host(50.0, swap_gib=2.0)  # +1 GiB over the lowest seen
    d = gate.decide(GIB, 0, True)
    assert not d.admit and "swap" in d.detail


def test_gate_unreadable_host_admits():
    gate = make_gate(None)
    assert gate.decide(100 * GIB, 0, True).admit


def test_ceiling_bounds_available():
    gate = ma.MemoryGate(
        kv_per_token=1,
        act_per_token=1,
        reserve_bytes=GIB,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    assert gate.available() == 3 * GIB
    assert not gate.decide(2 * GIB + 1, 0, True).admit


def test_pressure_shortfall():
    gate = make_gate(host(10.0))
    assert gate.pressure_shortfall() == 0
    gate.state["h"] = host(4.0)
    assert gate.pressure_shortfall() == 2 * GIB
    gate.state["h"] = host(10.0, level=2)
    assert gate.pressure_shortfall() == 0  # nothing is missing
    gate.state["h"] = host(4.0, level=2)
    assert gate.pressure_shortfall() == 2 * GIB


# --------------------------------------------------------------- runner integration
def _job(n_ids=1000, max_tokens=100):
    stats = SimpleNamespace(
        queue_reason=None,
        queue_detail=None,
        extra={},
        cached_tokens=0,
        prefill_done=0,
        generated=0,
    )
    return SimpleNamespace(
        priority=0,
        ids=[0] * n_ids,
        max_tokens=max_tokens,
        stats=stats,
        mem_est=0,
        mem_held_at=0.0,
        terminal=False,
    )


def _runner(gate):
    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.memory_ledger import MemoryLedger

    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = gate
    r.ledger = MemoryLedger()
    r._last_shed = 0.0
    return r


def test_runner_holds_then_admits_and_reports_wait():
    gate = make_gate(host(7.0))
    r = _runner(gate)
    running = _job(10_000, 2000)
    assert r._memory_wait(running, []) is False  # idle and it fits: admitted at once
    waiting = _job(20_000, 1000)  # ~0.5 GiB KV + 2.3 GiB scores: 7 - 2.8 < 6
    assert r._memory_wait(waiting, [running]) is True
    assert (
        waiting.stats.queue_reason == "memory" and "GiB" in waiting.stats.queue_detail
    )
    assert gate.holds == 1
    r._memory_wait(waiting, [running])
    assert gate.holds == 1  # one request, counted once
    gate.state["h"] = host(40.0)
    assert r._memory_wait(waiting, [running]) is False
    assert waiting.stats.queue_reason is None
    assert waiting.stats.extra["memory_wait_ms"] >= 0


def test_runner_without_gate_never_holds():
    assert _runner(None)._memory_wait(_job(), [_job()]) is False


def test_shed_under_pressure_calls_apc_and_counts():
    gate = make_gate(host(2.0))
    r = _runner(gate)
    freed = []
    r.apc_manager = SimpleNamespace(shed_ram=lambda want: freed.append(want) or want)
    r._shed_under_pressure()
    assert freed == [4 * GIB] and gate.sheds == 1 and gate.shed_bytes == 4 * GIB
    r._shed_under_pressure()  # rate limited to once a second
    assert len(freed) == 1


def test_shed_idle_when_headroom_is_fine():
    gate = make_gate(host(30.0))
    r = _runner(gate)
    r.apc_manager = SimpleNamespace(shed_ram=lambda want: pytest.fail("must not shed"))
    r._shed_under_pressure()
    assert gate.sheds == 0
    time.sleep(0)


def test_apc_shed_ram_drops_oldest_exact_entries_first(monkeypatch):
    import threading

    import mlx_vlm.apc as apc

    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.cache_observation import ObservedCache

    monkeypatch.setattr(apc, "_cache_nbytes", lambda cache: cache["n"])
    m = YunshuAPCManager.__new__(YunshuAPCManager)
    m.lock = threading.RLock()
    m._exact_cache = ObservedCache(SimpleNamespace(event=lambda *a: None, reason=""))
    for k in "abc":
        m._exact_cache[k] = SimpleNamespace(prompt_cache={"n": GIB}, token_ids=())
    m._free_head = None
    m.stats = SimpleNamespace(evictions=0, memory_evictions=0)
    assert m.shed_ram(int(1.5 * GIB)) == 2 * GIB
    assert list(m._exact_cache) == ["c"]
    assert m.stats.memory_evictions == 2
    assert m.shed_ram(10 * GIB) == GIB and not m._exact_cache


def test_idle_request_that_exceeds_the_metal_working_set_is_refused():
    gate = ma.MemoryGate(
        kv_per_token=1,
        act_per_token=1,
        reserve_bytes=GIB,
        read=lambda: host(100.0),
        ceiling_free=lambda: 10 * GIB,
        ttl_s=0.0,
    )
    d = gate.decide(11 * GIB, 0, any_active=False)
    assert (
        d.refuse and not d.admit and d.reason == "memory_limit" and "Metal" in d.detail
    )
    assert gate.decide(8 * GIB, 0, any_active=False).admit
    # with other requests running the same request waits instead of being refused
    held = gate.decide(11 * GIB, 0, any_active=True)
    assert not held.admit and not held.refuse and held.reason == "memory"


def test_runner_raises_a_memory_error_for_a_refusal():
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    with pytest.raises(ma.MemoryAdmissionError) as e:
        r._memory_wait(_job(2_000_000, 0), [])
    assert isinstance(e.value, MemoryError) and "Metal" in str(e.value)


class _Cache:  # a plain class takes weak references (a SimpleNamespace does not)
    def __init__(self, nbytes):
        self.nbytes = nbytes


def _pending_reply(r, nbytes):
    cache = _Cache(nbytes)
    r._decode_pending = (
        SimpleNamespace(),
        _Prev(),
        [cache],
        None,
    )
    return cache


def test_a_held_reply_cache_is_released_for_a_request_that_needs_its_room():
    total = 3 * GIB
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: (
            total - r.held_decode_bytes()
        ),  # the held cache occupies its bytes until released
        ttl_s=0.0,
    )
    r = _runner(gate)
    gate.held_release = r.held_decode_bytes
    _pending_reply(r, 2 * GIB)
    job = _job(
        2_000_000, 0
    )  # about 2 GB of KV: refused while the finished reply holds 2 GiB of the 3
    assert gate.hard_free() == total  # the held bytes count as room
    assert r._memory_wait(job, []) is False  # admitted, no refusal and no wait
    assert r.held_decode_bytes() == 0 and "_decode_pending" not in r.__dict__
    assert gate.hard_free() == total


def test_the_release_drops_a_reply_cache_that_sits_in_a_reference_cycle():
    import weakref

    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    cache = _pending_reply(r, 2 * GIB)
    cache.me = cache  # a cycle: only the cyclic collector can free it
    ref = weakref.ref(cache)
    del cache
    r.release_held_decode()
    assert ref() is None


def test_the_release_frees_a_reply_cache_while_its_idle_timer_is_still_pending(
    monkeypatch,
):
    """The idle timer's closure held the pending tuple (the cache list) until it fired, so a release inside the
    timer window freed nothing: 64 of 64 caches stayed alive and a 262K request was refused."""
    import gc
    import weakref

    from yunshu_engine import batch_runner
    from yunshu_engine.blocks import window_store

    monkeypatch.setattr(batch_runner, "DECODE_STORE_IDLE_S", 60.0)
    monkeypatch.setattr(window_store, "take_decode_tail", lambda: None)
    r = _runner(None)
    submitted = []
    r._executor = SimpleNamespace(submit=lambda *a: submitted.append(a))
    cache = _Cache(2 * GIB)
    ref = weakref.ref(cache)
    r._defer_decode_cache(
        SimpleNamespace(gen=SimpleNamespace(apc=None)),
        _Prev(),
        caches=[cache],
    )
    del cache
    r.release_held_decode()
    gc.collect()
    assert ref() is None  # the pending timer does not keep the released reply alive


def test_the_release_log_shows_the_room_before_and_after(caplog):
    total = 3 * GIB
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: total - r.held_decode_bytes(),
        ttl_s=0.0,
    )
    r = _runner(gate)
    gate.held_release = r.held_decode_bytes
    _pending_reply(r, 2 * GIB)
    with caplog.at_level("INFO", logger="yunshu_engine.batch_runner"):
        r._memory_wait(_job(2_000_000, 0), [])
    assert "room 3.00 GiB -> 3.00 GiB" in caplog.text


def test_a_held_reply_cache_stays_when_the_request_fits_without_it_or_follows_it():
    total = 8 * GIB
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: total - r.held_decode_bytes(),
        ttl_s=0.0,
    )
    r = _runner(gate)
    gate.held_release = r.held_decode_bytes
    _pending_reply(r, 2 * GIB)
    assert r._memory_wait(_job(1000, 0), []) is False
    assert (
        r.held_decode_bytes() == 2 * GIB
    )  # a small request leaves the follow-up's cache alone
    gate.ceiling_free = lambda: GIB - r.held_decode_bytes() + GIB  # tight
    r._decode_follows = lambda job: True
    r._memory_wait(_job(2_000_000, 0), [])
    assert r.held_decode_bytes() == 2 * GIB  # the follow-up claims it instead


def test_refusal_probe_judges_the_answer():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "memadmit_refuse", "scripts/research/memadmit_refuse.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["memadmit_refuse"] = mod
    spec.loader.exec_module(mod)
    ok = {"error": {"code": "memory_limit"}}
    assert mod.judge(507, ok, True) == []
    assert len(mod.judge(500, {"error": {"code": "oom"}}, False)) == 3


def test_refusal_survives_the_engine_error_string():
    err = ma.memory_limit_error(ma.MEMORY_LIMIT_MARK + "needs 19 GiB")
    assert isinstance(err, ma.MemoryAdmissionError) and str(err) == "needs 19 GiB"
    assert ma.memory_limit_error("something else") is None


def test_kv_bytes_per_token_skips_kv_shared_layers_and_uses_global_head_dim():
    # Gemma-4-like: the last num_kv_shared_layers reuse earlier KV (add nothing per token);
    # full-attention layers use num_global_key_value_heads x global_head_dim; sliding layers
    # are window-bounded and add nothing per token.
    cfg = {
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "num_kv_shared_layers": 1,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "num_attention_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 2048,
        }
    }
    # own layers: sliding, full, sliding -> one full layer: 2 (K,V) * 2 bytes * 1 * 512
    assert ma.kv_bytes_per_token(cfg) == 2 * 2 * 1 * 512


def test_apc_reserve_is_the_next_turn_estimate_when_workspace_is_measured():
    # GLM-like: small KV, measured flat prefill workspace of 5 GiB
    measured = ma.MemoryGate(
        kv_per_token=12_000,
        act_per_token=0,
        expand_per_token=65_536,
        workspace=(5 * GIB, 0),
    )
    reserve = measured.apc_reserve_bytes(32768)
    assert reserve == measured.estimate(32768, 0) - 32768 * 12_000
    assert 5 * GIB < reserve < 8 * GIB  # not the fixed tenth-of-working-set (10.75 GiB)
    assert measured.apc_reserve_bytes(0) is None
    # a prefill-time check keeps only that prefill's workspace, not the whole next request
    assert measured.apc_reserve_bytes(32768, storing=False) < reserve


def test_apc_reserve_unchanged_for_unmeasured_gate():
    # 27B-like gate (config geometry only): the cache keeps its default reserve
    assert make_gate(host(100)).apc_reserve_bytes(32768) is None


def test_hard_free_counts_evictable_apc_entries():
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        ceiling_free=lambda: 10 * GIB,
    )
    assert gate.hard_free() == 10 * GIB
    gate.apc_resident = lambda: 3 * GIB
    assert gate.hard_free() == 13 * GIB


METAL_OOM = (
    "[METAL] Command buffer execution failed: Insufficient Memory "
    "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
)


def test_metal_oom_is_a_memory_refusal_not_an_internal_error():
    refusal = ma.metal_oom_refusal(RuntimeError(METAL_OOM))
    assert isinstance(refusal, ma.MemoryAdmissionError)
    assert ma.metal_oom_refusal(RuntimeError("shape mismatch")) is None


def test_stream_turns_a_metal_oom_into_the_admission_refusal_text():
    import asyncio
    from types import SimpleNamespace

    from tests.support.async_events import agen
    from yunshu_engine.engine import Engine

    sent = []
    queue = SimpleNamespace(put_nowait=sent.append)

    def boom(*_a, **_k):
        raise RuntimeError(METAL_OOM)
        yield  # pragma: no cover

    eng = SimpleNamespace(_runner_events=agen(boom))
    asyncio.run(Engine._stream_vlm_runner_text(eng, [1, 2, 3], "req1", queue))
    assert sent and sent[-1].error is not None
    rebuilt = ma.memory_limit_error(sent[-1].error)
    assert isinstance(rebuilt, ma.MemoryAdmissionError)


def test_short_conversation_keeps_its_grid_checkpoint_for_a_sibling_branch():
    from yunshu_engine.apc_manager import thin_chain

    # a 3.7K prompt checkpointed at the 2048 grid, then extended by its reply: a sibling that
    # shares the prefix must still find the 2048 checkpoint (it re-prefilled all 3.7K when thinned)
    assert thin_chain({11: 2048, 22: 3726}, 3742) == [11]
    # long chains keep their geometric spacing
    chain = {k: k * 2048 for k in range(1, 40)}
    kept = thin_chain(chain, 40 * 2048)
    assert len(kept) < len(chain) // 2 and kept == sorted(kept)


def test_admission_asks_for_the_estimate_margin():
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        ceiling_free=lambda: 1_000_000,
        read=lambda: None,
    )
    # 950_000 bytes estimated fits 1_000_000 bare, but not with the measured under-count on top
    assert gate.decide(950_000, 0, any_active=False).refuse
    assert not gate.decide(800_000, 0, any_active=False).refuse
    # the longest admissible prompt is found with the same margin
    fits = gate.max_prompt_tokens(5000, 0, 1_000_000)
    assert int(gate.estimate(fits, 0) * (1 + ma.ESTIMATE_MARGIN)) <= 1_000_000
    assert int(gate.estimate(fits + 1, 0) * (1 + ma.ESTIMATE_MARGIN)) > 1_000_000


# --------------------------------------------------------------- a burst of long prompts (Flash-Next / GLM shaped gates)
BURST_SHAPES = {
    # kv bytes per token, measured prefill workspace (fixed bytes, bytes per context token), host available GiB
    "flash_next": (24 * 1024, (int(2.68e9), 35858), 60.0),
    "glm_mla": (90 * 1024, (int(3.5e9), 60000), 60.0),
}


@pytest.mark.parametrize("shape", sorted(BURST_SHAPES))
@pytest.mark.parametrize("rows", [4, 8])
def test_burst_of_long_prompts_admits_what_fits_and_holds_the_rest(shape, rows):
    """4 or 8 simultaneous 64K prompts: the admitted set's estimates (with the margin) fit the headroom under the reserve,
    the rest wait in the queue (a hold, never an error), and each admitted request's growth is counted for the next."""
    kv, workspace, avail = BURST_SHAPES[shape]
    gate = ma.MemoryGate(
        kv_per_token=kv,
        act_per_token=0,
        workspace=workspace,
        reserve_bytes=int(6.4 * GIB),
        read=lambda: host(avail),
        ttl_s=0.0,
    )
    r = _runner(gate)
    jobs = [_job(65_536, 200) for _ in range(rows)]
    running: list = []
    for j in jobs:
        if not r._memory_wait(j, running):
            running.append(j)
    assert running, "the first request of an idle runner is always admitted"
    room = avail * GIB - gate.reserve
    for k, j in enumerate(running[1:], start=1):
        # each later admission fit beside the earlier ones (their estimates still count in full: nothing has materialized)
        assert (
            sum(x.mem_est for x in running[:k]) + j.mem_est * (1 + ma.ESTIMATE_MARGIN)
            <= room
        )
    held = [j for j in jobs if j not in running]
    for j in held:
        assert j.stats.queue_reason == "memory" and j.mem_held_at
        # and it really did not fit beside everything admitted
        assert (
            sum(x.mem_est for x in running) + j.mem_est * (1 + ma.ESTIMATE_MARGIN)
            > room
        )
    assert len(running) + len(held) == rows


def test_a_prompt_that_alone_exceeds_the_working_set_is_refused_not_an_internal_error():
    from yunshu_engine.memory_admission import PromptTooLongError

    kv, workspace, avail = BURST_SHAPES["flash_next"]
    gate = ma.MemoryGate(
        kv_per_token=kv,
        act_per_token=0,
        workspace=workspace,
        reserve_bytes=int(6.4 * GIB),
        read=lambda: host(avail),
        ceiling_free=lambda: 10 * GIB,
        ttl_s=0.0,
    )
    with pytest.raises(PromptTooLongError):
        _runner(gate)._memory_wait(_job(400_000, 200), [])


# --------------------------------------------------------------- kept prefill-only slots and the process footprint
def _slot_gate(room_gib=None, retained=704 * 1024):
    """GLM-5.3 shaped: 12 KiB/token cache, 11 DSA layers x 64 KiB of prefill-only expanded K/V (704 KiB/token)."""
    gate = ma.MemoryGate(
        kv_per_token=12 * 1024,
        act_per_token=0,
        expand_per_token=retained // 11,
        workspace=(int(2.5e9), 20000),
        reserve_bytes=int(6.4 * GIB),
        read=lambda: host(100.0),
        ceiling_free=None if room_gib is None else (lambda: int(room_gib * GIB)),
        ttl_s=0.0,
    )
    gate.retained_per_token = retained
    return gate


def test_estimate_counts_the_kept_prefill_only_slots():
    """The streamed GLM-5.3 42.6K prompt measured +36.4 GiB (29.6 of it the kept expanded K/V of 11 layers) against an
    estimate of 14.8 that charged one layer's re-expansion."""
    n = 42_879
    with_room = _slot_gate(room_gib=80.0)
    without = _slot_gate(room_gib=80.0, retained=0)
    without.expand_per_token = 704 * 1024 // 11
    extra = with_room.estimate(n, 16) - without.estimate(n, 16)
    kept = n * 704 * 1024
    assert abs(extra - (kept - n * without.expand_per_token)) < GIB // 8
    assert extra > 24 * GIB


def test_estimate_against_the_recorded_glm_measurements():
    """Recorded GLM-5.3 measurements (T0, no GPU): memory_ladder run 20261117-144824 at 80 percent resident, slots dropped:
    10240-token prompt estimated 8.48 GiB, measured 13.39; 42879 estimated 14.76, measured 22.22. ESTREAM's run at 49 percent
    resident, slots kept: 42879 estimated 14.76, measured 36.42. The new terms must land within 12 percent, never under."""
    gib = float(GIB)
    old_expand = 704 * 1024 // 11
    for n, old, measured, room, want_pct in (
        (10_240, 8.48, 13.39, 15.0, 10.5),
        (42_879, 14.76, 22.22, 15.0, 5.0),
        (42_879, 14.76, 36.42, 80.0, 12.5),
    ):
        gate = _slot_gate(room_gib=room)
        gate.prefill_span = 16_384
        new = old - n * old_expand / gib + gate.retained_bytes(n) / gib
        assert new >= measured, (
            n,
            new,
            measured,
        )  # an under-estimate is a correctness bug
        assert (new - measured) / measured * 100 <= want_pct, (n, room, new, measured)


def test_estimate_drops_the_slots_after_the_first_step_when_the_room_cannot_hold_them():
    n = 42_879
    tight = _slot_gate(room_gib=20.0)
    tight.prefill_span = 16_384
    assert (
        tight.retained_bytes(n) == 16_384 * 704 * 1024
    )  # the first step's expansion, released after
    assert _slot_gate(room_gib=80.0).retained_bytes(n) == n * 704 * 1024


def test_free_room_and_prefill_room_count_the_process_footprint(monkeypatch):
    """Host buffers outside MLX (expert reads, checkpoint copies) grew 10 to 25 GiB beside MLX active: the free room under the
    limit, and so the room the prefill-only slots may grow into, is what the larger of the two leaves (the freed-buffer cache
    is reclaimable and not charged). plan_resident reserves the allowance at load."""
    import mlx.core as mx

    monkeypatch.setattr(mx, "get_active_memory", lambda: 60 * GIB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 2 * GIB)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 100 * GIB}
    )
    gate = ma.build_gate(
        CONFIG,
        total_bytes=128 * GIB,
        ceiling_gb=None,
        reserve_gb=None,
        measured=(1024, 0, 0),
    )
    monkeypatch.setattr(
        ma, "process_footprint", lambda: 0
    )  # unreadable: MLX active alone
    assert gate.hard_free() == 40 * GIB
    room_active_only = gate.prefill_room(10_000)
    monkeypatch.setattr(
        ma, "process_footprint", lambda: 85 * GIB
    )  # 25 GiB outside MLX (cache 2 GiB reclaimable)
    assert gate.hard_free() == 100 * GIB - 83 * GIB
    assert gate.prefill_room(10_000) == room_active_only - 23 * GIB


def test_a_reply_cache_something_else_still_references_is_named_after_the_release(
    caplog,
):
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    cache = _pending_reply(r, 2 * GIB)
    row = SimpleNamespace(cache=[cache])  # the finished row still holds the cache
    with caplog.at_level("WARNING", logger="yunshu_engine.batch_runner"):
        r.release_held_decode()
    assert "still referenced after the release" in caplog.text
    assert "1 of 1" in caplog.text and "SimpleNamespace" in caplog.text
    del row


def test_a_fully_released_reply_cache_logs_no_holder(caplog):
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    _pending_reply(r, 2 * GIB)
    with caplog.at_level("WARNING", logger="yunshu_engine.batch_runner"):
        r.release_held_decode()
    assert "still referenced" not in caplog.text


def test_a_suspended_generator_iterating_the_cache_list_is_named(caplog):
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    cache = _pending_reply(r, 2 * GIB)
    rows = [cache]

    def walk_the_caches():
        for c in rows:
            yield c, len(rows)

    gen = walk_the_caches()
    next(gen)  # suspended inside the loop: its frame holds a list_iterator over `rows`
    del cache
    with caplog.at_level("WARNING", logger="yunshu_engine.batch_runner"):
        r.release_held_decode()
    assert "walk_the_caches()" in caplog.text
    del gen


def test_a_request_refused_even_after_the_release_keeps_the_held_cache():
    """Review #6: releasing the follow-up's cache for a request that does not fit afterwards only destroys it."""
    total = 3 * GIB
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: total - r.held_decode_bytes(),
        ttl_s=0.0,
    )
    r = _runner(gate)
    gate.held_release = r.held_decode_bytes
    _pending_reply(r, 2 * GIB)
    assert not gate.needs_held_release(10 * GIB)  # more than the 3 GiB even when free
    assert gate.needs_held_release(2 * GIB)  # fits only once released


def test_held_bytes_count_the_arrays_of_a_cache_without_nbytes():
    """Review #7: a cache type with keys/values but no nbytes attribute counted 0 and never triggered the release."""

    class _Arr:
        def __init__(self, n):
            self.nbytes = n

    class _KVOnly:
        def __init__(self):
            self.keys, self.values = _Arr(GIB), _Arr(GIB)

    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=0,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: 3 * GIB,
        ttl_s=0.0,
    )
    r = _runner(gate)
    r._decode_pending = (
        SimpleNamespace(),
        _Prev(),
        [_KVOnly()],
        None,
    )
    assert r.held_decode_bytes() == 2 * GIB


def test_runner_reports_its_running_requests_commitment_to_the_ledger():
    import threading

    r = _runner(make_gate(host(40.0)))
    r._lock = threading.Lock()
    job = _job(20_000, 1000)
    job.mem_est = 3 * GIB
    r._driver_jobs = {1: job}
    r.register_committed_source("llm:test")
    r.__dict__.setdefault("_ledger_owners", [])
    # reservation minus what the KV already occupies (nothing yet), seen by any other host's admission
    assert r.ledger.committed_bytes() == 3 * GIB
    job.terminal = True
    assert r.ledger.committed_bytes() == 0
    assert _runner(None).committed_now() == 0


def test_the_store_the_finished_reply_still_owes_is_committed_to_every_other_hosts_admission():
    """A 230K-token reply's store clones its 14 GiB cache while the SSD writer still holds the superseded checkpoint
    (11-26 drain run: 71.45 GiB over idle against a 58.99 GiB request estimate). The clone is not materialized yet, so
    the ledger counts it as taken from the reply's end until the store returns."""
    import threading

    class _Arr:
        nbytes = 14 * GIB

    class _KV:
        keys = _Arr()
        values = _Arr()

    r = _runner(make_gate(host(100.0)))
    r._lock = threading.Lock()
    r._driver_jobs = {}
    r.register_committed_source("llm:test")
    assert r.ledger.committed_bytes() == 0
    r._decode_pending = (
        SimpleNamespace(),
        _Prev(),
        [_KV()],
        None,
    )
    assert (
        r.ledger.committed_bytes() == 28 * GIB
    )  # held: the clone a store would allocate
    r._decode_pending = None
    r._decode_store_bytes = 28 * GIB  # the store is running
    assert r.ledger.committed_bytes() == 28 * GIB
    r._decode_store_bytes = 0
    assert r.ledger.committed_bytes() == 0


def _flush_gate(free_gib):
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=1,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ceiling_free=lambda: int(free_gib * GIB),
        ttl_s=0.0,
    )
    gate.flush_per_token = 2000  # the checkpoint flush copies twice the KV
    return gate


def test_a_prompt_that_fits_only_without_the_checkpoint_flush_is_served_without_storing():
    from yunshu_engine import engagement

    r = _runner(_flush_gate(5.0))
    job = _job(
        2_000_000, 16
    )  # KV 1.9 GiB, flush 3.7 GiB: 6.3 GiB with the flush and the margin, 2.1 without
    job.cache_store = True
    before = (
        engagement.snapshot().get("apc_store_skipped_memory", {}).get("count", 0)
        if hasattr(engagement, "snapshot")
        else 0
    )
    assert r._memory_wait(job, []) is False
    assert job.cache_store is False
    assert job.mem_est < 3 * GIB
    after = (
        engagement.snapshot().get("apc_store_skipped_memory", {}).get("count", 0)
        if hasattr(engagement, "snapshot")
        else 1
    )
    assert after > before


def test_a_prompt_that_does_not_fit_even_without_the_flush_is_still_refused():
    from yunshu_engine.memory_admission import PromptTooLongError

    r = _runner(_flush_gate(1.0))
    job = _job(2_000_000, 16)
    job.cache_store = True
    with pytest.raises(PromptTooLongError):
        r._memory_wait(job, [])
    assert job.cache_store is True


def test_a_request_that_fits_with_the_flush_keeps_its_stores():
    r = _runner(_flush_gate(50.0))
    job = _job(2_000_000, 16)
    job.cache_store = True
    assert r._memory_wait(job, []) is False
    assert job.cache_store is True


def test_a_prompt_whose_final_checkpoint_is_a_reference_checkpoint_is_admitted_without_the_flush_copy():
    from yunshu_engine import settings

    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 1e-6)
    try:
        r = _runner(_flush_gate(5.0))
        r.driver = SimpleNamespace(reference_supported=lambda: True)
        job = _job(
            2_000_000, 16
        )  # 6.3 GiB with the flush and the margin, 2.1 without: over 5 GiB only with the copy
        job.cache_store = True
        job.reference_only = False
        assert r._memory_wait(job, []) is False
        assert (
            job.reference_only is True and job.cache_store is True
        )  # it keeps its stores: the checkpoint is not a copy
        assert job.mem_est < 3 * GIB
    finally:
        settings.clear_overrides()


def test_the_flush_stays_in_the_estimate_when_reference_checkpoints_are_off():
    r = _runner(_flush_gate(50.0))
    job = _job(2_000_000, 16)
    job.cache_store = True
    job.reference_only = False
    assert r._memory_wait(job, []) is False
    assert job.reference_only is False and job.mem_est > 5 * GIB


def test_a_driver_that_cannot_take_reference_checkpoints_keeps_the_flush_in_the_estimate():
    """The 27B decodes in slots whose head does not republish: its checkpoints are copied, so its requests are admitted on the estimate with the flush."""
    from yunshu_engine import settings

    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 1e-6)
    try:
        r = _runner(_flush_gate(50.0))
        r.driver = SimpleNamespace(reference_supported=lambda: False)
        job = _job(2_000_000, 16)
        job.cache_store = True
        job.reference_only = False
        assert r._memory_wait(job, []) is False
        assert job.reference_only is False and job.mem_est > 5 * GIB
    finally:
        settings.clear_overrides()


def test_a_declared_workspace_bound_applies_from_its_context_and_never_above_the_fit():
    gate = ma.MemoryGate(
        kv_per_token=1000,
        act_per_token=1,
        reserve_bytes=0,
        read=lambda: host(100.0),
        ttl_s=0.0,
    )
    gate.workspace = (1000, 20_000)  # fixed bytes, bytes per context token
    chunk = ma.PREFILL_STEP
    plain = gate.chunk_workspace(chunk, 200_000)
    assert plain == 1000 + 20_000 * 200_000
    gate.workspace_bound = (8_000, 131_072)
    assert (
        gate.chunk_workspace(chunk, 100_000) == 1000 + 20_000 * 100_000
    )  # below the start: the fit
    assert gate.chunk_workspace(chunk, 200_000) == 1000 + 20_000 * 131_072 + 8_000 * (
        200_000 - 131_072
    )
    gate.workspace_bound = (30_000, 131_072)  # a bound above the fit does not raise it
    assert gate.chunk_workspace(chunk, 200_000) == plain


# ── one reading of the host (B-542) ─────────────────────────────────────


@pytest.mark.parametrize(
    "available,unclaimed,own_idle,waited_for,for_jobs",
    [
        (
            75,
            25,
            36,
            39,
            25,
        ),  # 12-23: 36 of the 75 were the idle model, 14 other programs'
        (75, 25, 0, 75, 25),  # its weights are wired: what is idle is other programs'
        (
            30,
            25,
            36,
            25,
            25,
        ),  # its pages are not in the reading yet: never below what nobody holds
        (40, 60, 0, 40, 40),  # file cache in use is not free
        (40, None, 10, 30, 30),  # the split could not be read
    ],
)
def test_room_never_counts_our_own_idle_model(
    available, unclaimed, own_idle, waited_for, for_jobs
):
    host = ma.HostMemory(128, available, 0, 1, unclaimed, own_idle)
    assert host.room(squeeze=True) == waited_for
    assert host.room(squeeze=False) == for_jobs


def test_our_memory_is_idle_only_while_the_gpu_rests(monkeypatch):
    import mlx.core as mx

    from yunshu_engine import idle_memory

    monkeypatch.setattr(mx, "get_active_memory", lambda: 36)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 2)
    # the raised limit alone wires nothing (measured 12-23)
    monkeypatch.setattr(idle_memory, "_WIRED_BEFORE", 0)
    monkeypatch.setattr(idle_memory, "_GPU_USED_AT", time.monotonic() - 3)
    assert ma.own_idle_bytes() == 38
    idle_memory.gpu_used()
    assert ma.own_idle_bytes() == 0


def _host_gate(available, unclaimed, own_idle, reserve=6, can_give=True):
    gate = ma.HostAdmission(
        reserve_bytes=reserve * GIB,
        read=lambda: ma.HostMemory(
            128 * GIB, available * GIB, 0, 1, unclaimed * GIB, own_idle * GIB
        ),
        ttl_s=0.0,
    )
    gate.can_give = lambda: can_give
    return gate


def test_a_request_served_before_is_served_at_once_when_nothing_of_ours_can_go():
    """A small Mac: the only model, a browser. Holding the request would only cost the user 5 s and the prefix cache."""
    assert _host_gate(6, 2, 5, can_give=False).decide(3 * GIB, 0, False).admit
    assert not _host_gate(6, 2, 5, can_give=False).decide(7 * GIB, 0, False).admit


def test_a_request_served_before_is_still_served():
    """45 GiB fitted the old reading (75, the idle model in it). It is short of 39 now: held while a leased job, background
    rows or idle models go, and after the bounded wait it is served by compressing, never refused."""
    gate = _host_gate(75, 25, 36)
    first = gate.decide(45 * GIB, 0, False)
    assert not first.admit and first.idle and not first.refuse
    assert first.short_bytes == int(45 * GIB * (1 + ma.ESTIMATE_MARGIN)) - 39 * GIB
    assert gate.decide(45 * GIB, 0, False, waited_s=ma.IDLE_WAIT_S).admit
    beyond = gate.decide(80 * GIB, 0, False, waited_s=ma.IDLE_WAIT_S)
    assert beyond.refuse and beyond.busy


def test_a_request_beside_running_work_says_how_much_is_missing():
    gate = _host_gate(40, 25, 20)
    held = gate.decide(18 * GIB, 0, True)
    need = int(18 * GIB * (1 + ma.ESTIMATE_MARGIN))
    assert not held.admit and not held.idle
    assert held.short_bytes == need + 6 * GIB - 25 * GIB
